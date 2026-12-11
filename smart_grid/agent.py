"""Tabular Q-learning agent, implemented from scratch with NumPy.

State (discretised):
    time-of-day period   -> 10 tariff-aware bins (night / morning / midday /
                            afternoon / pre-peak / evening peak / late)
    battery SOC          ->  5 bins
    net renewable power  ->  7 bins (renewable - demand, kW)
Total 10 * 5 * 7 = 350 states, 5 actions -> a 350 x 5 Q-table. Grouping
hours into tariff periods (instead of 24 raw hours) gives each state far
more visits for the same training budget.

Update rule (one-step TD)::

    Q(s, a) += alpha * (r + gamma * max_a' Q(s', a') - Q(s, a))

Exploration is epsilon-greedy with exponential epsilon decay. Q-values are
initialised pessimistically (near a typical discounted return) so that an
unvisited action never looks artificially attractive at evaluation time;
exploration is driven by epsilon, not by optimistic initialisation.

Credit assignment is the hard part: charging at 03:00 only pays off at
the 19:00 peak. Two standard aids are used, both implemented here:
  * Potential-based reward shaping (Ng et al., 1999): the agent also
    receives F = gamma * Phi(s') - Phi(s) with Phi(s) = v * stored_kWh,
    i.e. stored energy carries an explicit value v per kWh. Charging is
    rewarded immediately and discharging is charged immediately, while
    the optimal policy of the original task is unchanged.
  * Optional Watkins Q(lambda) eligibility traces (lam > 0).
"""
from __future__ import annotations

import numpy as np

from .microgrid import (ACTIONS_KW, MicrogridConfig, MicrogridEnv,
                        generate_series)

SOC_BINS = 5
NET_EDGES = (-6.0, -3.0, -1.0, 0.0, 1.0, 3.0)  # -> 7 net-power bins
# Hour -> tariff-aware period. Boundaries follow the price schedule and
# the solar/demand shape (see microgrid.time_of_use_price).
HOUR_TO_PERIOD = (0, 0, 0, 0, 0, 0,      # 00-05 overnight off-peak
                  1, 1,                  # 06-07 morning ramp
                  2, 2,                  # 08-09 morning shoulder
                  3, 3, 3,               # 10-12 midday solar
                  4, 4, 4,               # 13-15 afternoon
                  5,                     # 16 pre-peak
                  6, 6,                  # 17-18 evening peak begins
                  7, 7,                  # 19-20 evening peak
                  8,                     # 21 peak ends
                  9, 9)                  # 22-23 late evening
N_PERIODS = 10
N_STATES = N_PERIODS * SOC_BINS * (len(NET_EDGES) + 1)
N_ACTIONS = len(ACTIONS_KW)


def discretise(obs: dict) -> int:
    """Map a continuous observation dict to a tabular state index."""
    period = HOUR_TO_PERIOD[int(obs["hour"]) % 24]
    soc_bin = min(int(obs["soc"] * SOC_BINS), SOC_BINS - 1)
    net = obs["renewable_kw"] - obs["demand_kw"]
    net_bin = int(np.searchsorted(NET_EDGES, net, side="right"))
    return (period * SOC_BINS + soc_bin) * (len(NET_EDGES) + 1) + net_bin


class QLearningAgent:
    def __init__(self, alpha: float = 0.05, gamma: float = 0.97,
                 lam: float = 0.0,
                 epsilon_start: float = 1.0, epsilon_end: float = 0.01,
                 stored_energy_value: float = 0.18,
                 seed: int = 7):
        self.alpha = alpha
        self.gamma = gamma
        self.lam = lam
        self.stored_energy_value = stored_energy_value
        self._capacity_kwh = MicrogridConfig().battery_capacity_kwh
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon = epsilon_start
        self.rng = np.random.default_rng(seed)
        # Pessimistic init near a typical discounted return: an unvisited
        # action must never look better than a learned one.
        self.q = np.full((N_STATES, N_ACTIONS), -10.0, dtype=np.float64)
        self.visits = np.zeros((N_STATES, N_ACTIONS), dtype=np.int64)
        self.traces = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)

    def act(self, obs: dict, explore: bool = True) -> int:
        state = discretise(obs)
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        best = np.flatnonzero(self.q[state] == self.q[state].max())
        idle = ACTIONS_KW.index(0.0)
        if idle in best:      # unseen state -> safest action is idle
            return idle
        return int(best[0])

    def reset_traces(self) -> None:
        self.traces[:] = 0.0

    def update(self, obs: dict, action: int, reward: float,
               next_obs: dict, done: bool) -> float:
        state, next_state = discretise(obs), discretise(next_obs)
        # Potential-based shaping: value the change in stored energy now
        # instead of waiting hours for it to show up as a bill saving.
        phi = self.stored_energy_value * obs["soc"] * self._capacity_kwh
        phi_next = (self.stored_energy_value * next_obs["soc"]
                    * self._capacity_kwh)
        shaped = reward + self.gamma * phi_next - phi
        target = shaped if done else shaped + self.gamma * self.q[next_state].max()
        td_error = target - self.q[state, action]
        # Watkins Q(lambda): accumulate trace for this pair, apply the TD
        # error to every traced pair, then decay (or reset if the action
        # just taken was exploratory, i.e. not greedy in its state).
        alpha = self.alpha
        if self.lam == 0.0:
            self.q[state, action] += alpha * td_error
            self.visits[state, action] += 1
            return float(td_error)
        self.traces[state, action] += 1.0
        self.q += alpha * td_error * self.traces
        if done or self.q[state, action] < self.q[state].max() - 1e-12:
            self.reset_traces()
        else:
            self.traces *= self.gamma * self.lam
        self.visits[state, action] += 1
        return float(td_error)

    def decay_epsilon(self, episode: int, total_episodes: int) -> None:
        # Decay over the first 70% of training, then exploit.
        frac = min(1.0, episode / max(0.7 * (total_episodes - 1), 1))
        self.epsilon = self.epsilon_start * (
            self.epsilon_end / self.epsilon_start) ** frac


def train_agent(episodes: int = 400, days_per_episode: int = 14,
                seed: int = 7, verbose: bool = False) -> tuple[QLearningAgent, list[float]]:
    """Train on freshly generated synthetic weather/demand each episode.

    Training horizons use different seeds from the evaluation horizon, so
    the reported evaluation is on unseen synthetic conditions.
    Returns the trained agent and the per-episode total reward history.
    """
    agent = QLearningAgent(seed=seed)
    history: list[float] = []
    for ep in range(episodes):
        agent.decay_epsilon(ep, episodes)
        series = generate_series(days=days_per_episode, seed=10_000 + ep)
        env = MicrogridEnv(series)
        obs = env.reset()
        agent.reset_traces()
        total = 0.0
        while True:
            action = agent.act(obs, explore=True)
            result = env.step(action)
            next_obs = env.observation()
            agent.update(obs, action, result.reward, next_obs, result.done)
            total += result.reward
            obs = next_obs
            if result.done:
                break
        history.append(total)
        if verbose and (ep % 50 == 0 or ep == episodes - 1):
            print(f"  episode {ep:4d}  epsilon={agent.epsilon:.3f}  "
                  f"reward={total:9.2f}")
    agent.epsilon = 0.0
    return agent, history
