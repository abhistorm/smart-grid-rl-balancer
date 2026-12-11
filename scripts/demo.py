"""Train the Q-learning agent and compare it with the rule-based baseline.

Usage (from the repository root):
    python scripts/demo.py

Everything is synthetic: training weather/demand is generated with seeds
10000+, and evaluation uses a separate held-out 30-day horizon (seed 42)
that the agent never trained on. Figures are written to docs/images/.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from smart_grid import (RuleBasedController, comparison_rows, generate_series,
                        run_controller, train_agent)
from smart_grid.plotting import (plot_comparison, plot_training_curve,
                                 plot_week_operation)

EPISODES = 1500
DAYS_PER_EPISODE = 14
EVAL_DAYS = 30
EVAL_SEED = 42


def main() -> None:
    root = os.path.join(os.path.dirname(__file__), "..")
    images = os.path.join(root, "docs", "images")

    print("=" * 72)
    print("SMART-GRID RL BALANCER - synthetic microgrid, Q-learning from scratch")
    print("=" * 72)
    print(f"Training Q-learning agent: {EPISODES} episodes x "
          f"{DAYS_PER_EPISODE} synthetic days (fresh weather each episode)...")
    agent, history = train_agent(episodes=EPISODES,
                                 days_per_episode=DAYS_PER_EPISODE,
                                 verbose=True)
    visited = int((agent.visits > 0).sum())
    print(f"Q-table: {agent.q.shape[0]} states x {agent.q.shape[1]} actions, "
          f"{visited} state-action pairs visited")
    print(f"Mean reward, first 20 episodes: {sum(history[:20]) / 20:.2f} | "
          f"last 20 episodes: {sum(history[-20:]) / 20:.2f}")

    series = generate_series(days=EVAL_DAYS, seed=EVAL_SEED)
    print(f"\nHeld-out evaluation: {EVAL_DAYS} days hourly "
          f"({len(series)} steps, seed {EVAL_SEED}, never trained on)")
    print(f"  total demand    : {series.demand_kw.sum():8.1f} kWh")
    print(f"  total solar     : {series.solar_kw.sum():8.1f} kWh")
    print(f"  total wind      : {series.wind_kw.sum():8.1f} kWh")
    print(f"  renewable share : "
          f"{100 * series.renewable_kw.sum() / series.demand_kw.sum():8.1f} % of demand")

    rl, rl_log = run_controller(agent, series, name="Q-learning")
    base, base_log = run_controller(RuleBasedController(), series,
                                    name="Rule-based")

    print(f"\n{'Metric':<34}{'Q-learning':>14}{'Rule-based':>14}{'Delta':>14}")
    print("-" * 76)
    for label, a, b, delta in comparison_rows(rl, base):
        print(f"{label:<34}{a:>14}{b:>14}{delta:>14}")

    saving = base.total_cost_usd - rl.total_cost_usd
    pct = 100.0 * saving / base.total_cost_usd if base.total_cost_usd else 0.0
    print(f"\nCost saved by Q-learning vs rule-based: USD {saving:.2f} "
          f"({pct:.1f}% lower) over {EVAL_DAYS} days")
    print(f"Renewable utilisation: {rl.renewable_utilisation_pct:.1f}% (RL) vs "
          f"{base.renewable_utilisation_pct:.1f}% (rule-based)")
    print(f"Unmet demand: {rl.unmet_demand_kwh:.2f} kWh (RL) vs "
          f"{base.unmet_demand_kwh:.2f} kWh (rule-based)")

    paths = [
        plot_training_curve(history, os.path.join(images, "training_curve.png"),
                            days_per_episode=DAYS_PER_EPISODE),
        plot_week_operation(series, rl_log, base_log,
                            os.path.join(images, "week_operation.png")),
        plot_comparison(rl, base, os.path.join(images, "comparison.png")),
    ]
    print("\nFigures written:")
    for p in paths:
        print(" ", os.path.relpath(p, root))

    results = {
        "note": "All data synthetic. Evaluation seed 42, 30 days hourly.",
        "training_episodes": EPISODES,
        "days_per_episode": DAYS_PER_EPISODE,
        "q_learning": rl.__dict__,
        "rule_based": base.__dict__,
        "cost_saved_usd": saving,
        "cost_saved_pct": pct,
    }
    out = os.path.join(root, "docs", "results.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(" ", os.path.relpath(out, root))


if __name__ == "__main__":
    main()
