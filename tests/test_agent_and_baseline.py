import numpy as np
import pytest

from smart_grid.agent import (N_ACTIONS, N_STATES, QLearningAgent, discretise,
                              train_agent)
from smart_grid.baseline import RuleBasedController
from smart_grid.metrics import run_controller
from smart_grid.microgrid import ACTIONS_KW, generate_series


def obs(hour=12, soc=0.5, renewable=6.0, demand=4.0, price=0.18):
    return {"hour": hour, "soc": soc, "renewable_kw": renewable,
            "demand_kw": demand, "price": price}


def test_discretise_bounds_and_sensitivity():
    assert 0 <= discretise(obs()) < N_STATES
    assert 0 <= discretise(obs(hour=23, soc=0.99, renewable=0.0,
                               demand=12.0)) < N_STATES
    # Different hour / SOC / net power must give different states.
    assert discretise(obs(hour=3)) != discretise(obs(hour=19))
    assert discretise(obs(soc=0.1)) != discretise(obs(soc=0.9))
    assert discretise(obs(renewable=10.0)) != discretise(obs(renewable=0.0))


def test_q_update_moves_value_toward_target():
    agent = QLearningAgent(alpha=0.5, gamma=0.0)
    before = agent.q[discretise(obs()), 2]
    agent.update(obs(), 2, reward=-4.0, next_obs=obs(hour=13), done=False)
    after = agent.q[discretise(obs()), 2]
    # Shaped reward = -4 - Phi(s) with Phi = 0.18 * 0.5 * 20 = 1.8 and
    # gamma=0, so the target is -5.8 and alpha=0.5 moves Q halfway there
    # from the -10 initialisation... measured relative to that init:
    assert before == -10.0
    assert after == pytest.approx(-10.0 + 0.5 * (-5.8 - (-10.0)))


def test_greedy_action_picks_best_q():
    agent = QLearningAgent()
    agent.epsilon = 0.0
    agent.q[discretise(obs())] = [-3, -2, -1, 0, 5]
    assert agent.act(obs(), explore=False) == 4


def test_epsilon_decays_monotonically():
    agent = QLearningAgent()
    values = []
    for ep in range(0, 101, 10):
        agent.decay_epsilon(ep, 101)
        values.append(agent.epsilon)
    assert values == sorted(values, reverse=True)
    assert values[0] == 1.0 and abs(values[-1] - 0.01) < 1e-9


def test_rule_based_charges_on_surplus_discharges_on_deficit():
    ctrl = RuleBasedController()
    assert ACTIONS_KW[ctrl.act(obs(renewable=9.0, demand=4.0))] < 0
    assert ACTIONS_KW[ctrl.act(obs(renewable=1.0, demand=6.0))] > 0
    assert ACTIONS_KW[ctrl.act(obs(renewable=4.0, demand=4.0))] == 0.0


def test_metrics_are_consistent():
    series = generate_series(days=30, seed=42)
    metrics, log = run_controller(RuleBasedController(), series, name="base")
    assert len(log.soc) == 720
    assert metrics.total_cost_usd == np.sum(log.cost)
    assert 0.0 <= metrics.renewable_utilisation_pct <= 100.0
    assert metrics.unmet_demand_kwh >= 0.0
    assert metrics.battery_cycles > 0.0
    assert metrics.peak_import_kw <= 6.0 + 1e-9  # grid cap respected


def test_short_training_improves_and_beats_or_matches_baseline_cost():
    """A short training run should already learn a sensible policy."""
    agent, history = train_agent(episodes=600, days_per_episode=14)
    assert len(history) == 600
    assert np.mean(history[-20:]) > np.mean(history[:20])
    series = generate_series(days=30, seed=42)
    rl, _ = run_controller(agent, series, name="rl")
    base, _ = run_controller(RuleBasedController(), series, name="base")
    assert rl.total_cost_usd < base.total_cost_usd
    assert rl.unmet_demand_kwh <= base.unmet_demand_kwh + 1.0
