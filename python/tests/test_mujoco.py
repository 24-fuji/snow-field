import numpy as np
import pytest

mj = pytest.importorskip("mujoco")

from snow_field import SnowParams
from snow_field.mujoco import Snow

FLOOR = '<geom name="floor" type="plane" size="5 5 .1" friction="0.8"/>'
BOX = '<body name="b" pos="0 0 {z}"><freejoint/><geom name="b" type="box" size=".1 .1 .05" mass="{m}" friction="0.8"/></body>'


def scene(body, floor=FLOOR, setup=None, params=None, **kw):
    spec = mj.MjSpec.from_string(
        f'<mujoco><option timestep="0.002"/><worldbody>{floor}{body}</worldbody></mujoco>'
    )
    snow = Snow(spec, size=(2, 2), cell=0.04, params=params, **kw)
    model = spec.compile()
    data = mj.MjData(model)
    snow.bind(model, data)
    if setup:
        setup(snow)
    return model, data, snow


def run(model, data, snow, secs):
    for _ in range(int(secs / model.opt.timestep)):
        mj.mj_step(model, data)
        snow.step()


def rest_height(mass, **params):
    m, d, s = scene(BOX.format(z=0.3, m=mass), setup=lambda c: c.add_snow(0.15), params=SnowParams(**params))
    run(m, d, s, 1.5)
    assert np.abs(d.qvel).max() < 0.02
    return d.qpos[2] - 0.05, s


def test_heavier_box_sinks_deeper_and_leaves_a_track():
    light, _ = rest_height(1.0)
    heavy, s = rest_height(40.0)
    assert 0.005 < heavy < light - 0.02 < 0.15
    assert s.depth_at(0, 0) < s.depth_at(0.6, 0) - 0.05
    assert s.cover.density[25, 25] > 200


def test_stronger_snow_holds_better():
    assert rest_height(20.0, strength=200e3)[0] > rest_height(20.0)[0] + 0.01


def test_box_slides_further_on_ice():
    def slide(setup, **params):
        m, d, s = scene(BOX.format(z=0.0505, m=2), setup=setup, params=SnowParams(**params))
        run(m, d, s, 0.1)
        d.qvel[0] = 1.0
        x = d.qpos[0]
        run(m, d, s, 0.6)
        return d.qpos[0] - x

    dry = slide(None)
    ice = slide(lambda c: c.add_ice(0.002), temperature=-10.0)
    wet = slide(lambda c: c.add_ice(0.002), temperature=0.0)
    # 摩擦だけで止まる距離 v^2 / (2 mu g) と比べる
    assert dry == pytest.approx(1 / (2 * 0.8 * 9.81), rel=0.15)
    assert ice == pytest.approx(0.6 - 0.12 * 9.81 * 0.36 / 2, rel=0.05)
    assert wet > ice


def test_without_snow_motion_is_unchanged():
    body = BOX.format(z=0.4, m=2).replace("<freejoint/>", '<freejoint/>').replace('name="b" pos', 'name="b" euler="20 30 0" pos')
    m, d, s = scene(body)
    run(m, d, s, 1.0)
    plain = mj.MjModel.from_xml_string(
        f'<mujoco><option timestep="0.002"/><worldbody>{FLOOR}{body}</worldbody></mujoco>'
    )
    e = mj.MjData(plain)
    for _ in range(500):
        mj.mj_step(plain, e)
    assert np.allclose(d.qpos, e.qpos, atol=1e-6)


def test_ground_scan_ignores_robot_and_finds_roof():
    floor = FLOOR + '<geom type="box" size=".3 .3 .2" pos=".6 .6 .2"/>'
    _, _, s = scene(BOX.format(z=0.3, m=1), floor=floor)
    assert s.cover.ground[25, 25] == pytest.approx(0.0, abs=1e-6)
    assert s.cover.ground[s._row(0.6), s._col(0.6)] == pytest.approx(0.4, abs=1e-6)


def test_robot_can_pass_under_a_roof_and_snow_stays_on_it():
    roof = FLOOR + '<geom type="box" size=".4 .9 .02" pos=".3 0 .8"/>'
    m, d, s = scene(BOX.format(z=0.06, m=2).replace('pos="0', 'pos="-.8'), floor=roof, setup=lambda c: c.add_snow(0.05))
    mid = s._row(0), s._col(0.3)
    assert s.cover.depth[mid] < 1e-3 and s.overhead.depth[mid] > 0.04
    assert s.cover.ground[mid] == pytest.approx(0, abs=1e-6)
    for _ in range(1200):
        d.qvel[0] = 0.6
        mj.mj_step(m, d)
        s.step()
    assert d.qpos[0] > 0.4


def test_wind_pushes_bodies():
    def drift(speed):
        m, d, s = scene(BOX.format(z=1.0, m=0.05), params=SnowParams(wind_speed=speed))
        run(m, d, s, 0.3)
        return d.qpos[0]

    assert drift(0.0) == 0.0
    assert drift(15.0) > 0.01


def test_reset_is_handled():
    m, d, s = scene(BOX.format(z=0.3, m=5), setup=lambda c: c.add_snow(0.1))
    run(m, d, s, 0.3)
    mj.mj_resetData(m, d)
    run(m, d, s, 0.3)
    assert np.isfinite(d.qpos).all()


@pytest.mark.parametrize(
    "kind,size",
    [("SPHERE", [0.1, 0, 0]), ("ELLIPSOID", [0.1, 0.05, 0.07]), ("CAPSULE", [0.04, 0.1, 0]),
     ("CYLINDER", [0.08, 0.03, 0]), ("BOX", [0.1, 0.05, 0.03])],
)
def test_underside_matches_mujoco_rays(kind, size):
    from snow_field.mujoco import _enter

    kind, size = getattr(mj.mjtGeom, "mjGEOM_" + kind), np.array(size, float)
    rng = np.random.default_rng(1)
    hits = 0
    for tilt in (0.0, 1.0, 1.0, 1.0):
        quat, mat = np.array([1.0, 0, 0, 0]) + tilt * rng.normal(size=4), np.zeros(9)
        mj.mju_normalize4(quat)
        mj.mju_quat2Mat(mat, quat)
        points = np.c_[rng.uniform(-0.12, 0.12, (200, 2)), np.full(200, -0.5)]
        ours = _enter(kind, size, points @ mat.reshape(3, 3), mat.reshape(3, 3)[2])
        up = np.array([0.0, 0, 1])
        theirs = np.array([mj.mju_rayGeom(np.zeros(3), mat, size, p, up, kind) for p in points])
        hits += (theirs >= 0).sum()
        assert np.allclose(np.where(np.isinf(ours), -1, ours), theirs, atol=1e-6)
    assert hits > 50
