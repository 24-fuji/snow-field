import numpy as np

from snow_field import Icicles, SnowParams


def grow(hours=6, swe=8.0, **kw):
    ice = Icicles(np.zeros((400, 3)), 0.025, np.full(400, 2.0))
    for _ in range(int(hours * 60)):
        ice.step(60.0, np.full(400, swe), SnowParams(**kw))
    return ice


def test_wetter_snow_grows_longer_icicles():
    dry, damp, wet = (grow(temperature=-3.0, water_content=w).length.mean() for w in (0.0, 0.03, 0.10))
    assert dry == 0.0
    assert 0.02 < damp < wet < 0.45


def test_no_growth_when_too_cold_or_without_snow():
    best = grow(temperature=-3.0, water_content=0.1).length.mean()
    assert grow(temperature=-25.0, water_content=0.1).length.mean() < best / 2
    assert grow(temperature=-3.0, water_content=0.1, swe=0.0).length.max() == 0.0


def test_icicles_melt_and_never_touch_the_ground():
    ice = Icicles(np.zeros((50, 3)), 0.025, np.full(50, 0.1))
    for _ in range(3000):
        ice.step(60.0, np.full(50, 8.0), SnowParams(temperature=-3.0, water_content=0.15))
    assert 0 < ice.length.max() <= 0.07 + 1e-9
    for _ in range(1000):
        ice.step(60.0, np.full(50, 8.0), SnowParams(temperature=5.0))
    assert ice.length.max() == 0.0


def test_mesh_faces_match_vertices():
    ice = grow(temperature=-3.0, water_content=0.1)
    vert, normal = ice.mesh()
    assert vert.shape == normal.shape and np.isfinite(vert).all()
    assert Icicles.faces(400).max() == len(vert) - 1
