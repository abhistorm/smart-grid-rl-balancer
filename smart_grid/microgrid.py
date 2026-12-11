"""Synthetic microgrid environment: solar + wind + battery + grid.

All data is SYNTHETIC and generated in-code from seeded random processes.
No real grid, household, or market data is used anywhere in this project.

Time is modelled in hourly steps. Power is in kW, energy in kWh (so a
1-hour step at P kW moves P kWh), prices in USD/kWh.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Discrete battery actions: signed power in kW.
# Negative = charge (draw from the bus), positive = discharge (feed the bus).
ACTIONS_KW = (-5.0, -2.5, 0.0, 2.5, 5.0)


@dataclass(frozen=True)
class MicrogridConfig:
    """Physical and economic parameters of the microgrid."""

    solar_capacity_kw: float = 6.0
    wind_capacity_kw: float = 4.5
    battery_capacity_kwh: float = 20.0
    battery_max_power_kw: float = 5.0
    charge_efficiency: float = 0.92
    discharge_efficiency: float = 0.92
    soc_min: float = 0.10          # fraction of capacity
    soc_max: float = 0.90
    soc_init: float = 0.50
    grid_import_cap_kw: float = 6.0   # limited grid connection
    grid_export_cap_kw: float = 5.0
    export_price: float = 0.03        # USD/kWh paid for exported energy
    unmet_penalty: float = 1.50       # USD/kWh penalty in the RL reward
    curtail_penalty: float = 0.02     # USD/kWh wasted renewable (reward)
    export_penalty: float = 0.05      # USD/kWh exported (reward only):
    #                                   discourages filling the battery from
    #                                   the grid and then exporting solar
    degradation_cost: float = 0.03   # USD per kWh of battery throughput
    co2_kg_per_kwh_import: float = 0.70


@dataclass
class TimeSeries:
    """One synthetic horizon of exogenous signals (hourly)."""

    solar_kw: np.ndarray
    wind_kw: np.ndarray
    demand_kw: np.ndarray
    price: np.ndarray          # USD/kWh import price
    hour_of_day: np.ndarray

    def __len__(self) -> int:
        return len(self.demand_kw)

    def __post_init__(self):
        self._renewable_kw = self.solar_kw + self.wind_kw

    @property
    def renewable_kw(self) -> np.ndarray:
        return self._renewable_kw


def time_of_use_price(hour: int) -> float:
    """Deterministic time-of-use tariff (USD/kWh)."""
    if hour < 6:
        return 0.06    # overnight off-peak
    if hour < 10:
        return 0.16    # morning shoulder
    if hour < 17:
        return 0.20    # daytime
    if hour < 22:
        return 0.55    # evening peak
    return 0.14        # late evening


def generate_series(days: int = 30, seed: int = 42,
                    config: MicrogridConfig | None = None) -> TimeSeries:
    """Generate a synthetic hourly series for ``days`` days.

    Solar follows a diurnal bell with a per-day cloud factor and hourly
    noise. Wind is an AR(1) process mapped through a capacity factor.
    Demand has morning and evening peaks, a weekend shape change, and
    multiplicative noise. Prices are time-of-use with small noise.
    """
    cfg = config or MicrogridConfig()
    rng = np.random.default_rng(seed)
    hours = days * 24
    hod = np.arange(hours) % 24
    day_index = np.arange(hours) // 24

    # --- Solar -----------------------------------------------------------
    cloud_by_day = rng.uniform(0.55, 1.0, size=days)
    sun = np.clip(np.sin(np.pi * (hod - 6) / 12.0), 0.0, None) ** 1.3
    solar = (cfg.solar_capacity_kw * sun * cloud_by_day[day_index]
             * rng.uniform(0.85, 1.05, size=hours))
    solar = np.clip(solar, 0.0, cfg.solar_capacity_kw)

    # --- Wind (AR(1) latent -> capacity factor) --------------------------
    latent = np.zeros(hours)
    shocks = rng.normal(0.0, 1.0, size=hours)
    for t in range(1, hours):
        latent[t] = 0.85 * latent[t - 1] + np.sqrt(1 - 0.85 ** 2) * shocks[t]
    capacity_factor = np.clip(0.35 + 0.22 * latent, 0.0, 1.0)
    wind = cfg.wind_capacity_kw * capacity_factor

    # --- Demand ----------------------------------------------------------
    def bump(centre: float, width: float, amp: float) -> np.ndarray:
        dist = np.minimum(np.abs(hod - centre), 24 - np.abs(hod - centre))
        return amp * np.exp(-0.5 * (dist / width) ** 2)

    weekend = (day_index % 7) >= 5
    demand = (3.2 + bump(7.5, 1.6, 2.2) + bump(13.0, 3.0, 1.0)
              + bump(19.5, 2.0, 3.8))
    demand = np.where(weekend, demand * 0.92 + bump(11.0, 2.5, 0.8), demand)
    demand = demand * rng.lognormal(mean=0.0, sigma=0.08, size=hours)
    demand = np.clip(demand, 1.5, 12.0)

    # --- Price -----------------------------------------------------------
    base_price = np.array([time_of_use_price(int(h)) for h in hod])
    price = base_price * rng.uniform(0.95, 1.05, size=hours)

    return TimeSeries(solar_kw=solar, wind_kw=wind, demand_kw=demand,
                      price=price, hour_of_day=hod)


@dataclass
class StepResult:
    reward: float
    cost: float                # electricity cost this hour (USD, can be < 0)
    grid_import_kwh: float
    grid_export_kwh: float
    unmet_kwh: float
    curtailed_kwh: float
    charge_kwh: float          # energy drawn from bus into battery
    discharge_kwh: float       # energy delivered from battery to bus
    soc: float                 # state of charge after the step (0..1)
    done: bool


class MicrogridEnv:
    """Hourly microgrid simulator with a discrete battery action space.

    Energy balance each hour (dt = 1 h)::

        supply = renewable + battery_discharge
        load   = demand + battery_charge
        net    = supply - load
        net >= 0 -> export up to the export cap, curtail the rest
        net <  0 -> import up to the import cap, the rest is unmet demand
    """

    def __init__(self, series: TimeSeries,
                 config: MicrogridConfig | None = None):
        self.series = series
        self.cfg = config or MicrogridConfig()
        self.t = 0
        self.soc_kwh = self.cfg.soc_init * self.cfg.battery_capacity_kwh

    # -- state ------------------------------------------------------------
    @property
    def soc(self) -> float:
        return self.soc_kwh / self.cfg.battery_capacity_kwh

    def observation(self) -> dict:
        """Exogenous signals for the current hour plus battery SOC."""
        t = min(self.t, len(self.series) - 1)
        return {
            "t": self.t,
            "hour": int(self.series.hour_of_day[t]),
            "solar_kw": float(self.series.solar_kw[t]),
            "wind_kw": float(self.series.wind_kw[t]),
            "renewable_kw": float(self.series.renewable_kw[t]),
            "demand_kw": float(self.series.demand_kw[t]),
            "price": float(self.series.price[t]),
            "soc": self.soc,
        }

    def reset(self, soc_init: float | None = None) -> dict:
        self.t = 0
        frac = self.cfg.soc_init if soc_init is None else soc_init
        self.soc_kwh = frac * self.cfg.battery_capacity_kwh
        return self.observation()

    # -- dynamics ---------------------------------------------------------
    def step(self, action_index: int) -> StepResult:
        if not 0 <= action_index < len(ACTIONS_KW):
            raise ValueError(f"action_index {action_index} out of range")
        if self.t >= len(self.series):
            raise RuntimeError("episode finished; call reset()")

        cfg = self.cfg
        obs = self.observation()
        desired_kw = float(np.clip(ACTIONS_KW[action_index],
                                   -cfg.battery_max_power_kw,
                                   cfg.battery_max_power_kw))

        charge_kwh = discharge_kwh = 0.0
        if desired_kw < 0:  # charge: draw from bus, store with losses
            headroom = cfg.soc_max * cfg.battery_capacity_kwh - self.soc_kwh
            charge_kwh = min(-desired_kw, max(headroom, 0.0) / cfg.charge_efficiency)
            # Charging is a flexible load: it is curtailed before household
            # demand goes unmet, so total import never exceeds the grid cap
            # because of charging.
            grid_headroom = (obs["renewable_kw"] - obs["demand_kw"]
                             + cfg.grid_import_cap_kw)
            charge_kwh = min(charge_kwh, max(grid_headroom, 0.0))
            self.soc_kwh += charge_kwh * cfg.charge_efficiency
        elif desired_kw > 0:  # discharge: deliver to bus, deplete with losses
            available = self.soc_kwh - cfg.soc_min * cfg.battery_capacity_kwh
            discharge_kwh = min(desired_kw,
                                max(available, 0.0) * cfg.discharge_efficiency)
            self.soc_kwh -= discharge_kwh / cfg.discharge_efficiency

        # Numerical safety: SOC must stay inside its physical window.
        self.soc_kwh = float(np.clip(
            self.soc_kwh,
            cfg.soc_min * cfg.battery_capacity_kwh,
            cfg.soc_max * cfg.battery_capacity_kwh))

        supply = obs["renewable_kw"] + discharge_kwh
        load = obs["demand_kw"] + charge_kwh
        net = supply - load

        grid_import = grid_export = unmet = curtailed = 0.0
        if net >= 0:
            grid_export = min(net, cfg.grid_export_cap_kw)
            curtailed = net - grid_export
        else:
            grid_import = min(-net, cfg.grid_import_cap_kw)
            unmet = -net - grid_import

        cost = grid_import * obs["price"] - grid_export * cfg.export_price
        throughput = charge_kwh + discharge_kwh
        reward = -(cost
                   + cfg.unmet_penalty * unmet
                   + cfg.curtail_penalty * curtailed
                   + cfg.export_penalty * grid_export
                   + cfg.degradation_cost * throughput)

        self.t += 1
        return StepResult(
            reward=float(reward), cost=float(cost),
            grid_import_kwh=float(grid_import),
            grid_export_kwh=float(grid_export),
            unmet_kwh=float(unmet), curtailed_kwh=float(curtailed),
            charge_kwh=float(charge_kwh), discharge_kwh=float(discharge_kwh),
            soc=self.soc, done=self.t >= len(self.series))
