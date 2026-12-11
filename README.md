# Smart-Grid RL Balancer

Smart-grid load balancing for a microgrid with **tabular Q-learning implemented
from scratch** (Python + NumPy only — no RL libraries). A reinforcement-learning
agent decides every hour whether to charge or discharge a battery, import from
the grid, or export surplus renewable energy, and is compared against a classic
rule-based self-consumption controller.

> **All data in this project is synthetic.** Solar, wind, demand, and prices are
> generated in code from seeded random processes (`smart_grid/microgrid.py`).
> No real grid, household, or market data is used, and the results below are
> simulation results, not measurements from a real installation.

## Results (held-out 30-day evaluation)

The agent was trained for 1,500 episodes of 14 synthetic days each, with fresh
weather/demand in every episode (seeds 10000+). It was then evaluated greedily
on a separate 30-day hourly horizon (720 steps, seed 42) that it never trained
on. In that horizon, total demand was 3,317.9 kWh, solar generation 958.7 kWh,
and wind generation 1,169.2 kWh (renewables = 64.1% of demand).

| Metric | Q-learning | Rule-based | Delta |
| --- | ---: | ---: | ---: |
| **Total electricity cost (USD)** | **316.97** | **374.06** | **−57.09 (−15.3%)** |
| Cost per day (USD) | 10.57 | 12.47 | −1.90 |
| Grid import (kWh) | 1,604.3 | 1,299.1 | +305.2 |
| Grid export (kWh) | 302.9 | 89.5 | +213.4 |
| Peak import (kW) | 6.00 | 6.00 | 0.00 |
| **Unmet demand (kWh)** | **2.62** | **6.79** | **−4.17** |
| Unmet demand (% of demand) | 0.079% | 0.205% | −0.126% |
| Renewable utilisation | 85.6% | 95.8% | −10.2% |
| Curtailed renewable (kWh) | 3.57 | 0.00 | +3.57 |
| Battery cycles (equivalent full) | 35.7 | 10.5 | +25.2 |
| CO₂ from imports (kg, at 0.70 kg/kWh) | 1,123.0 | 909.4 | +213.6 |

**Reading the trade-off honestly:** the Q-learning agent cuts the electricity
bill by **15.3%** and reduces unmet demand by about **61%**, mainly by learning
to charge the battery overnight at the off-peak price (USD 0.06/kWh) and
discharge it through the evening peak (USD 0.55/kWh) — something the rule-based
controller never does, because it only charges from renewable surplus and
drains the battery on the first deficit it sees. The cost of that strategy is
also visible: the agent imports and exports more energy overall, cycles the
battery roughly 3.4× as much (35.7 vs 10.5 equivalent full cycles in 30 days),
and its renewable utilisation is lower (85.6% vs 95.8%), because a battery
filled from the grid overnight has less room to absorb midday solar, so more
solar is exported. Whether that trade is worth it depends on battery wear costs
and on how clean the overnight grid mix is — the reward function makes those
weights explicit and tunable (see below).

![Q-learning vs rule-based comparison](docs/images/comparison.png)

*Figure 1 — Headline metrics on the held-out 30-day synthetic horizon.
Q-learning wins on cost and unmet demand; the rule-based controller wins on
renewable utilisation and battery wear.*

![First week of operation](docs/images/week_operation.png)

*Figure 2 — First 7 days of the evaluation horizon. Top: demand, solar, and
wind. Middle: battery state of charge — the Q-learning agent (green) charges
overnight and holds energy for the evening, while the rule-based controller
(brown dashed) sits empty for long stretches. Bottom: grid import against the
time-of-use price (grey).*

![Training curve](docs/images/training_curve.png)

*Figure 3 — Training progress over 1,500 episodes (14 synthetic days each,
fresh weather per episode). Mean episode reward improves from −258.7 (first 20
episodes) to −186.9 (last 20 episodes) as epsilon decays from 1.0 to 0.01.*

Machine-readable results from the same run are in
[`docs/results.json`](docs/results.json).

## The microgrid

Hourly time steps. The simulated system (`MicrogridConfig`) is:

| Component | Parameter |
| --- | --- |
| Solar | 6 kW peak, diurnal bell, per-day cloud factor, hourly noise |
| Wind | 4.5 kW rated, AR(1) capacity-factor process |
| Battery | 20 kWh, ±5 kW, 92% charge/discharge efficiency, SOC window 10–90% |
| Demand | Morning + evening peaks, weekend shape change, lognormal noise |
| Grid connection | Import capped at 6 kW, export capped at 5 kW |
| Tariff | Time-of-use: 0.06 overnight, 0.16 morning, 0.20 daytime, 0.55 evening peak (17:00–22:00), 0.14 late evening (USD/kWh) |
| Export price | USD 0.03/kWh |

Energy balance each hour: supply (renewables + battery discharge) minus load
(demand + battery charging) is exported up to the export cap (the rest is
curtailed) or imported up to the import cap (the rest is **unmet demand**).
Battery charging is a flexible load: it is curtailed before household demand
goes unmet, so charging can never cause a blackout in the simulation.

## The agent

Tabular Q-learning from scratch (`smart_grid/agent.py`):

- **State** (350 states): tariff-aware time-of-day period (10 bins) × battery
  SOC (5 bins) × net renewable power, i.e. renewable − demand (7 bins).
- **Actions** (5): charge at 5 kW, charge at 2.5 kW, idle, discharge at
  2.5 kW, discharge at 5 kW.
- **Reward**: negative operating cost — electricity bill, plus penalties for
  unmet demand (USD 1.50/kWh), curtailed renewables, exported energy, and
  battery degradation per kWh of throughput. All weights live in
  `MicrogridConfig`.
- **Update**: `Q(s,a) += α · (r + γ · max Q(s′,·) − Q(s,a))` with α = 0.05,
  γ = 0.97, epsilon-greedy exploration decaying exponentially from 1.0 to 0.01,
  and pessimistic Q initialisation so unvisited actions never look artificially
  attractive at evaluation time.
- **Potential-based reward shaping** (Ng et al., 1999): because charging at
  03:00 only pays off at the 19:00 peak, the agent also receives
  `F = γ·Φ(s′) − Φ(s)` with `Φ(s) = 0.18 · stored_kWh`, valuing stored energy
  immediately. This preserves the optimal policy of the original task while
  making credit assignment far easier. Optional Watkins Q(λ) eligibility
  traces are also implemented (`lam > 0`).

The **baseline** (`smart_grid/baseline.py`) is the standard self-consumption
heuristic: charge from renewable surplus, discharge into any deficit, never
charge from the grid. It is simple and robust, but myopic — it empties the
battery on the first morning deficit and has nothing left for the evening peak.

## Quick start

```bash
pip install -r requirements.txt
python scripts/demo.py        # trains the agent (~25 s), prints the table above,
                              # writes figures to docs/images/ and docs/results.json
python -m pytest tests/ -q    # 17 tests
```

## Project structure

```
smart_grid/
  microgrid.py   Synthetic data generation + microgrid environment (physics, tariffs)
  agent.py       Tabular Q-learning agent (state discretisation, shaping, traces)
  baseline.py    Rule-based self-consumption controller
  metrics.py     Controller evaluation: cost, unmet demand, utilisation, cycles, CO2
  plotting.py    Matplotlib figures for the demo/README
scripts/
  demo.py        Train, evaluate on held-out horizon, print metrics, save figures
tests/           17 pytest tests (physics, SOC limits, Q-update, baseline, end-to-end)
docs/
  images/        Figures from the actual demo run
  results.json   Machine-readable metrics from the same run
```

## Limitations and next steps

- Tabular Q-learning needs a coarse state; a function approximator (e.g. a
  small DQN) could use continuous SOC, price forecasts, and weather forecasts.
- The agent has no forecast of tomorrow's weather — it reacts to the current
  hour's net power and time of day only.
- Prices are a fixed time-of-use tariff with small noise; real-time pricing
  would make the arbitrage problem richer.
- Battery degradation is a flat per-kWh cost, not a cycle-depth ageing model.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Abhinav Gupta.
