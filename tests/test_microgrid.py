import numpy as np
import pytest

from smart_grid.microgrid import (ACTIONS_KW, MicrogridConfig, MicrogridEnv,
                                  TimeSeries, generate_series,
                                  time_of_use_price)


def flat_series(hours=24, solar=0.0, wind=0.0, demand=4.0, price=0.20):
    return TimeSeries(
        solar_kw=np.full(hours, solar), wind_kw=np.full(hours, wind),
        demand_kw=np.full(hours, demand), price=np.full(hours, price),
        hour_of_day=np.arange(hours) % 24)


def test_generated_series_shapes_and_ranges():
    s = generate_series(days=30, seed=42)
    assert len(s) == 720
    assert (s.solar_kw >= 0).all() and (s.solar_kw <= 6.0).all()
    assert (s.wind_kw >= 0).all() and (s.wind_kw <= 4.5).all()
    assert (s.demand_kw >= 1.5).all() and (s.demand_kw <= 12.0).all()
    # No solar at night.
    assert s.solar_kw[s.hour_of_day == 0].max() == 0.0


def test_generation_is_reproducible():
    a = generate_series(days=5, seed=123)
    b = generate_series(days=5, seed=123)
    c = generate_series(days=5, seed=124)
    assert np.allclose(a.demand_kw, b.demand_kw)
    assert not np.allclose(a.demand_kw, c.demand_kw)


def test_time_of_use_price_peak_is_evening():
    prices = [time_of_use_price(h) for h in range(24)]
    assert max(prices) == time_of_use_price(19)
    assert time_of_use_price(3) < time_of_use_price(12) < time_of_use_price(19)


def test_charging_raises_soc_and_imports_from_grid():
    env = MicrogridEnv(flat_series(demand=0.0))
    env.reset(soc_init=0.5)
    r = env.step(ACTIONS_KW.index(-5.0))  # charge at 5 kW
    assert r.charge_kwh == pytest.approx(5.0)
    assert r.soc > 0.5
    assert r.grid_import_kwh == pytest.approx(5.0)  # capped grid supplies it


def test_discharging_lowers_soc_and_covers_demand():
    env = MicrogridEnv(flat_series(demand=4.0))
    env.reset(soc_init=0.9)
    r = env.step(ACTIONS_KW.index(5.0))
    assert r.discharge_kwh == pytest.approx(5.0)
    assert r.soc < 0.9
    assert r.grid_import_kwh == 0.0
    assert r.grid_export_kwh == pytest.approx(1.0)  # 5 - 4 surplus exported


def test_soc_never_leaves_physical_window():
    cfg = MicrogridConfig()
    env = MicrogridEnv(flat_series(hours=200, demand=10.0), cfg)
    env.reset(soc_init=cfg.soc_max)
    for _ in range(100):
        r = env.step(ACTIONS_KW.index(5.0))  # keep discharging
        assert cfg.soc_min - 1e-9 <= r.soc <= cfg.soc_max + 1e-9
    env2 = MicrogridEnv(flat_series(hours=200, demand=0.0), cfg)
    env2.reset(soc_init=cfg.soc_min)
    for _ in range(100):
        r = env2.step(ACTIONS_KW.index(-5.0))  # keep charging
        assert cfg.soc_min - 1e-9 <= r.soc <= cfg.soc_max + 1e-9


def test_unmet_demand_when_grid_cap_is_exceeded():
    # Demand 12 kW, no renewables, empty battery, grid cap 6 kW -> 6 unmet.
    env = MicrogridEnv(flat_series(demand=12.0))
    env.reset(soc_init=0.10)
    r = env.step(ACTIONS_KW.index(0.0))
    assert r.grid_import_kwh == pytest.approx(6.0)
    assert r.unmet_kwh == pytest.approx(6.0)
    assert r.reward < -r.cost  # unmet penalty makes reward worse than cost


def test_surplus_is_exported_then_curtailed():
    # 20 kW renewable, 2 kW demand, idle battery, export cap 5 -> 13 curtailed.
    env = MicrogridEnv(flat_series(solar=20.0, demand=2.0))
    env.reset()
    r = env.step(ACTIONS_KW.index(0.0))
    assert r.grid_export_kwh == pytest.approx(5.0)
    assert r.curtailed_kwh == pytest.approx(13.0)
    assert r.cost < 0  # export revenue


def test_invalid_action_and_finished_episode_raise():
    env = MicrogridEnv(flat_series(hours=1))
    env.reset()
    with pytest.raises(ValueError):
        env.step(99)
    env.step(2)
    with pytest.raises(RuntimeError):
        env.step(2)


def test_charging_is_curtailed_before_demand_goes_unmet():
    # Demand 5 kW, no renewables, grid cap 6 kW: only 1 kW of headroom
    # remains for charging, so a 5 kW charge request is clipped to 1 kW
    # and household demand is fully served.
    env = MicrogridEnv(flat_series(demand=5.0))
    env.reset(soc_init=0.5)
    r = env.step(ACTIONS_KW.index(-5.0))
    assert r.charge_kwh == pytest.approx(1.0)
    assert r.grid_import_kwh == pytest.approx(6.0)
    assert r.unmet_kwh == 0.0
