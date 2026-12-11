"""Run a controller over a horizon and summarise what happened."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .microgrid import MicrogridConfig, MicrogridEnv, TimeSeries


@dataclass
class RunLog:
    """Hourly trace of one controller run (for plotting)."""

    soc: np.ndarray
    grid_import_kwh: np.ndarray
    grid_export_kwh: np.ndarray
    unmet_kwh: np.ndarray
    curtailed_kwh: np.ndarray
    charge_kwh: np.ndarray
    discharge_kwh: np.ndarray
    cost: np.ndarray
    actions: np.ndarray


@dataclass
class Metrics:
    name: str
    total_cost_usd: float
    cost_per_day_usd: float
    grid_import_kwh: float
    grid_export_kwh: float
    peak_import_kw: float
    unmet_demand_kwh: float
    unmet_pct_of_demand: float
    renewable_utilisation_pct: float
    curtailed_kwh: float
    battery_cycles: float        # equivalent full cycles (discharge basis)
    co2_kg: float
    final_soc_pct: float


def run_controller(controller, series: TimeSeries,
                   config: MicrogridConfig | None = None,
                   name: str = "controller") -> tuple[Metrics, RunLog]:
    """Evaluate ``controller`` greedily (no exploration) on ``series``."""
    cfg = config or MicrogridConfig()
    env = MicrogridEnv(series, cfg)
    obs = env.reset()

    rows = {k: [] for k in ("soc", "grid_import_kwh", "grid_export_kwh",
                            "unmet_kwh", "curtailed_kwh", "charge_kwh",
                            "discharge_kwh", "cost", "actions")}
    while True:
        action = controller.act(obs, explore=False)
        r = env.step(action)
        rows["soc"].append(r.soc)
        rows["grid_import_kwh"].append(r.grid_import_kwh)
        rows["grid_export_kwh"].append(r.grid_export_kwh)
        rows["unmet_kwh"].append(r.unmet_kwh)
        rows["curtailed_kwh"].append(r.curtailed_kwh)
        rows["charge_kwh"].append(r.charge_kwh)
        rows["discharge_kwh"].append(r.discharge_kwh)
        rows["cost"].append(r.cost)
        rows["actions"].append(action)
        obs = env.observation()
        if r.done:
            break

    log = RunLog(**{k: np.asarray(v, dtype=float) for k, v in rows.items()})
    days = len(series) / 24.0
    total_renewable = float(series.renewable_kw.sum())
    total_demand = float(series.demand_kw.sum())
    # Renewable energy used on site = generated - exported - curtailed.
    used_on_site = total_renewable - log.grid_export_kwh.sum() - log.curtailed_kwh.sum()
    metrics = Metrics(
        name=name,
        total_cost_usd=float(log.cost.sum()),
        cost_per_day_usd=float(log.cost.sum() / days),
        grid_import_kwh=float(log.grid_import_kwh.sum()),
        grid_export_kwh=float(log.grid_export_kwh.sum()),
        peak_import_kw=float(log.grid_import_kwh.max()),
        unmet_demand_kwh=float(log.unmet_kwh.sum()),
        unmet_pct_of_demand=float(100.0 * log.unmet_kwh.sum() / total_demand),
        renewable_utilisation_pct=float(
            np.clip(100.0 * used_on_site / total_renewable, 0.0, 100.0)),
        curtailed_kwh=float(log.curtailed_kwh.sum()),
        battery_cycles=float(log.discharge_kwh.sum()
                             / cfg.discharge_efficiency
                             / cfg.battery_capacity_kwh),
        co2_kg=float(log.grid_import_kwh.sum() * cfg.co2_kg_per_kwh_import),
        final_soc_pct=float(100.0 * log.soc[-1]),
    )
    return metrics, log


def comparison_rows(rl: Metrics, baseline: Metrics) -> list[tuple[str, str, str, str]]:
    """(label, RL, baseline, delta) strings for a printed/README table."""
    def row(label, a, b, fmt="{:.2f}", unit=""):
        delta = a - b
        return (label, fmt.format(a) + unit, fmt.format(b) + unit,
                ("+" if delta > 0 else "") + fmt.format(delta) + unit)

    return [
        row("Total electricity cost (USD)", rl.total_cost_usd, baseline.total_cost_usd),
        row("Cost per day (USD)", rl.cost_per_day_usd, baseline.cost_per_day_usd),
        row("Grid import (kWh)", rl.grid_import_kwh, baseline.grid_import_kwh, "{:.1f}"),
        row("Grid export (kWh)", rl.grid_export_kwh, baseline.grid_export_kwh, "{:.1f}"),
        row("Peak import (kW)", rl.peak_import_kw, baseline.peak_import_kw),
        row("Unmet demand (kWh)", rl.unmet_demand_kwh, baseline.unmet_demand_kwh),
        row("Unmet demand (% of demand)", rl.unmet_pct_of_demand,
            baseline.unmet_pct_of_demand, "{:.3f}", "%"),
        row("Renewable utilisation", rl.renewable_utilisation_pct,
            baseline.renewable_utilisation_pct, "{:.1f}", "%"),
        row("Curtailed renewable (kWh)", rl.curtailed_kwh, baseline.curtailed_kwh),
        row("Battery cycles (equiv. full)", rl.battery_cycles,
            baseline.battery_cycles, "{:.1f}"),
        row("CO2 from imports (kg)", rl.co2_kg, baseline.co2_kg, "{:.1f}"),
    ]
