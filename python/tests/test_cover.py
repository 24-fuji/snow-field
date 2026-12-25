import numpy as np
import pytest

from snow_field import SnowCover, SnowParams


def flat(n=40, cell=0.05, **kw):
    return SnowCover(np.zeros((n, n)), cell, SnowParams(**kw))


def test_snowfall_mass_and_depth():
    c = flat(snowfall=5.0, temperature=-5.0)
    for _ in range(60):
        c.step(60.0)
    assert c.swe == pytest.approx(5.0, rel=1e-6)
    assert 0.04 < c.depth.mean() < 0.09


def test_wet_snow_is_denser():
    assert flat(water_content=0.1).fresh_density() > flat(water_content=0.0).fresh_density() + 50


def test_settling_conserves_mass_and_limits_slope():
    c = flat(60)
    c.depth[30, 30], c.swe[30, 30] = 1.0, 100.0
    c.settle(6000)
    assert c.swe.sum() == pytest.approx(100.0)
    assert np.abs(np.diff(c.depth, axis=0)).max() < 0.8 * c.cell * 1.1


def test_snow_stays_on_roof_but_slides_off_steep_slope():
    roof = np.zeros((40, 40))
    roof[10:30, 10:30] = 1.0
    c = SnowCover(roof, 0.05)
    c.add_snow(0.1)
    c.settle(500)
    assert c.depth[20, 20] > 0.08
    ramp = np.tile(np.arange(40) * 0.05 * 1.5, (40, 1))
    c = SnowCover(ramp, 0.05)
    c.add_snow(0.1)
    c.settle(3000)
    assert c.depth[20, 30] < 0.02


def test_drift_forms_in_lee_only_when_windy_and_dry():
    ridge = np.zeros((20, 80))
    ridge[:, 35:40] = 0.2

    def lee(**kw):
        c = SnowCover(ridge, 0.05, SnowParams(time_scale=60, **kw))
        c.add_snow(0.05)
        for _ in range(200):
            c.step(0.1)
        return c.depth[10, 40:46].mean() - c.depth[10, 28:34].mean()

    assert lee(wind_speed=12.0) > 0.01
    assert abs(lee(wind_speed=3.0)) < 0.005
    assert lee(wind_speed=12.0, water_content=0.15) < lee(wind_speed=12.0) / 2


def test_compress_reaches_yield_pressure_and_keeps_mass():
    c = flat()
    c.add_snow(0.2)
    mass = c.swe.sum()
    p = np.full_like(c.depth, 20e3)
    c.compress(p, 1.0)
    assert c.yield_pressure() == pytest.approx(20e3)
    assert c.swe.sum() == mass
    assert c.compress(p * 0.9, 1.0).max() == 0.0


def test_friction_order():
    def mu(ice=0.0, snow=0.0, density=None, **kw):
        c = flat(**kw)
        c.add_ice(ice)
        c.add_snow(snow, density)
        return c.friction(0.8).mean()

    dry, loose, packed = mu(), mu(snow=0.1), mu(snow=0.1, density=450.0)
    ice, wet_ice = mu(ice=0.002, temperature=-10.0), mu(ice=0.002, temperature=0.0)
    assert dry == pytest.approx(0.8)
    assert dry > loose > packed > ice > wet_ice


def test_rain_freezes_and_thaws():
    c = flat(rain=2.0, temperature=-12.0)
    for _ in range(60):
        c.step(60.0)
    assert c.ice.mean() == pytest.approx(2.0 / 917.0, rel=0.05)
    c.params.rain, c.params.temperature = 0.0, 10.0
    for _ in range(24):
        c.step(3600.0)
    assert c.ice.max() == pytest.approx(0.0, abs=1e-9)


def test_ice_patches_cover_requested_fraction():
    c = flat(80)
    c.add_ice(0.002, coverage=0.3)
    assert (c.ice > 0).mean() == pytest.approx(0.3, abs=0.02)


def test_torch_batch_matches_numpy():
    torch = pytest.importorskip("torch")
    ground = np.random.default_rng(0).random((3, 24, 24)) * 0.1
    values = dict(snowfall=[0.0, 5.0, 20.0], wind_speed=[0.0, 9.0, 14.0], water_content=[0.0, 0.03, 0.12])
    fixed = dict(wind_direction=0.7, gust=0.3, time_scale=100.0)
    a = SnowCover(ground, 0.05, SnowParams(**{k: np.array(v) for k, v in values.items()}, **fixed))
    b = SnowCover(
        torch.tensor(ground), 0.05,
        SnowParams(**{k: torch.tensor(v, dtype=torch.float64) for k, v in values.items()}, **fixed),
    )
    for c in (a, b):
        c.add_snow(0.05)
        c.add_ice(0.001, 0.5)
        for _ in range(50):
            c.step(0.05)
        c.compress(c.depth * 0 + 5e3, 0.01)
    assert a.depth[2].mean() > a.depth[1].mean() > 0
    for name in ("depth", "swe", "ice", "water"):
        assert np.allclose(getattr(a, name), getattr(b, name).numpy())
    assert np.allclose(a.friction(0.8), b.friction(0.8).numpy())
