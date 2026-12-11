"""Matplotlib figures for the demo / README (saved under docs/images/)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import Metrics, RunLog
from .microgrid import TimeSeries

RL_COLOUR = "#1b7f5a"
BASE_COLOUR = "#b3541e"


def _save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_training_curve(history: list[float], path: str,
                        days_per_episode: int = 14) -> str:
    rewards = np.asarray(history, dtype=float)
    window = 20
    smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(rewards, color=RL_COLOUR, alpha=0.25, lw=1,
            label=f"episode reward ({days_per_episode} synthetic days)")
    ax.plot(np.arange(window - 1, len(rewards)), smoothed,
            color=RL_COLOUR, lw=2.2, label=f"{window}-episode moving average")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Total reward (USD-equivalent, higher is better)")
    ax.set_title("Q-learning training progress (synthetic microgrid)")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, path)


def plot_week_operation(series: TimeSeries, rl_log: RunLog,
                        base_log: RunLog, path: str, days: int = 7) -> str:
    n = days * 24
    t = np.arange(n) / 24.0
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)

    ax = axes[0]
    ax.plot(t, series.demand_kw[:n], color="#333333", lw=1.6, label="demand")
    ax.plot(t, series.solar_kw[:n], color="#e0a100", lw=1.4, label="solar")
    ax.plot(t, series.wind_kw[:n], color="#2e6fb7", lw=1.4, label="wind")
    ax.set_ylabel("Power (kW)")
    ax.set_title(f"First {days} days of the held-out synthetic horizon")
    ax.legend(ncol=3, fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(t, 100 * rl_log.soc[:n], color=RL_COLOUR, lw=1.8,
            label="battery SOC - Q-learning")
    ax.plot(t, 100 * base_log.soc[:n], color=BASE_COLOUR, lw=1.4,
            ls="--", label="battery SOC - rule-based")
    ax.axhline(10, color="grey", lw=0.8, ls=":")
    ax.axhline(90, color="grey", lw=0.8, ls=":")
    ax.set_ylabel("SOC (%)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(t, rl_log.grid_import_kwh[:n], color=RL_COLOUR, lw=1.6,
            label="grid import - Q-learning")
    ax.plot(t, base_log.grid_import_kwh[:n], color=BASE_COLOUR, lw=1.3,
            ls="--", label="grid import - rule-based")
    ax2 = ax.twinx()
    ax2.plot(t, series.price[:n], color="#888888", lw=1.0, alpha=0.7,
             label="import price")
    ax2.set_ylabel("Price (USD/kWh)", color="#666666")
    ax.set_ylabel("Import (kWh/h)")
    ax.set_xlabel("Day of evaluation horizon")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_comparison(rl: Metrics, baseline: Metrics, path: str) -> str:
    labels = ["Total cost\n(USD)", "Grid import\n(kWh/10)",
              "Unmet demand\n(kWh)", "Renewable\nutilisation (%)",
              "Battery cycles\n(equiv. full)"]
    rl_vals = [rl.total_cost_usd, rl.grid_import_kwh / 10.0,
               rl.unmet_demand_kwh, rl.renewable_utilisation_pct,
               rl.battery_cycles]
    base_vals = [baseline.total_cost_usd, baseline.grid_import_kwh / 10.0,
                 baseline.unmet_demand_kwh,
                 baseline.renewable_utilisation_pct, baseline.battery_cycles]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    bars1 = ax.bar(x - 0.2, rl_vals, width=0.4, color=RL_COLOUR,
                   label="Q-learning agent")
    bars2 = ax.bar(x + 0.2, base_vals, width=0.4, color=BASE_COLOUR,
                   label="Rule-based baseline")
    for bars in (bars1, bars2):
        for bar in bars:
            ax.annotate(f"{bar.get_height():.1f}",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_title("30-day held-out evaluation: Q-learning vs rule-based "
                 "(synthetic data)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    return _save(fig, path)
