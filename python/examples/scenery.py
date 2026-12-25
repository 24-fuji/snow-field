"""デモの景色。物理に関わるのは地面、小屋の芯、屋根、木、岩、柵の柱だけで、ほかは飾り。"""

import mujoco as mj
import numpy as np

HALF = (3.5, 3.0)  # 雪を積もらせる範囲の半分 [m]

XML = """
<mujoco>
  <option timestep=".002"/>
  <statistic center="0 0 .4" extent="1"/>
  <visual>
    <headlight ambient=".36 .40 .48" diffuse=".06 .07 .08" specular="0 0 0"/>
    <global offwidth="1920" offheight="1080" azimuth="122" elevation="-20"/>
    <quality shadowsize="8192" offsamples="8" numslices="40" numstacks="24"/>
    <map fogstart="6" fogend="24" shadowclip="9" zfar="60"/>
    <rgba fog=".70 .75 .81 1" haze=".70 .75 .81 1"/>
  </visual>
  <default>
    <default class="deco"><geom contype="0" conaffinity="0" mass="0"/></default>
    <default class="wheel"><geom type="cylinder" size=".11 .035" mass=".8" friction=".9" material="rubber"/></default>
  </default>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".70 .75 .81" rgb2=".42 .52 .66" width="512" height="512"/>
    <texture name="soil" type="2d" builtin="flat" rgb1=".27 .25 .21" mark="random" markrgb=".38 .36 .28" random=".25" width="512" height="512"/>
    <texture name="asphalt" type="2d" builtin="flat" rgb1=".17 .17 .18" mark="random" markrgb=".30 .30 .31" random=".2" width="512" height="512"/>
    <texture name="plank" type="2d" builtin="checker" rgb1=".23 .17 .13" rgb2=".27 .20 .15" mark="edge" markrgb=".12 .09 .07" width="128" height="128"/>
    <material name="soil" texture="soil" texrepeat="4 4" specular=".05"/>
    <material name="asphalt" texture="asphalt" texrepeat="5 1" specular=".15"/>
    <material name="plank" texture="plank" texrepeat="5 3" specular=".05"/>
    <material name="log" rgba=".40 .26 .16 1" specular=".1" shininess=".1"/>
    <material name="log2" rgba=".34 .22 .14 1" specular=".1" shininess=".1"/>
    <material name="wood" rgba=".29 .20 .13 1" specular=".05"/>
    <material name="bark" rgba=".20 .15 .11 1" specular="0"/>
    <material name="stone" rgba=".36 .36 .37 1" specular=".1"/>
    <material name="glow" rgba=".95 .60 .25 1" emission=".75"/>
    <material name="rubber" rgba=".07 .07 .075 1" specular=".2" shininess=".2"/>
    <material name="paint" rgba=".78 .24 .08 1" specular=".5" shininess=".6"/>
    <material name="metal" rgba=".55 .57 .60 1" specular=".8" shininess=".7"/>
    <material name="dark" rgba=".10 .11 .12 1" specular=".5" shininess=".6"/>
  </asset>
  <worldbody>
    <light directional="true" pos="-4 -3 5" dir=".62 .48 -.60" diffuse=".86 .75 .62" specular=".25 .22 .18" castshadow="true"/>
    <light pos="-.35 .55 .55" dir="0 -.4 -1" cutoff="80" exponent="1" diffuse=".42 .26 .10" attenuation=".4 1 2.5" castshadow="false"/>
    <geom type="plane" size="3.5 3 .1" friction=".8" material="soil"/>
    <geom type="box" size="3.5 .45 .005" pos="0 -.6 0" friction=".9" material="asphalt"/>
    <geom type="box" size=".9 .5 .05" pos="2.1 .95 .12" euler="0 -13 0" friction=".8" material="stone"/>
    <body name="car" pos="-2.5 -.6 .3">
      <freejoint/>
      <geom type="box" size=".25 .13 .045" mass="8" material="paint"/>
      <geom class="deco" type="capsule" size=".045" fromto=".25 -.11 0 .25 .11 0" material="paint"/>
      <geom class="deco" type="capsule" size=".045" fromto="-.25 -.11 0 -.25 .11 0" material="paint"/>
      <geom class="deco" type="box" size=".20 .134 .008" pos="0 0 .018" material="dark"/>
      <geom type="box" size=".13 .10 .035" pos="-.05 0 .08" mass="1" material="dark"/>
      <geom class="deco" type="box" size=".10 .08 .006" pos="-.06 0 .118" material="metal"/>
      <geom class="deco" type="cylinder" size=".008 .06" pos=".12 0 .10" material="metal"/>
      <geom class="deco" type="cylinder" size=".04 .022" pos=".12 0 .175" material="dark"/>
      <geom class="deco" type="cylinder" size=".041 .006" pos=".12 0 .175" material="metal"/>
      <geom class="deco" type="capsule" size=".003" fromto="-.2 .09 .05 -.2 .09 .33" material="dark"/>
      <geom class="deco" type="cylinder" size=".020 .006" pos=".293 .075 0" euler="0 90 0" material="glow"/>
      <geom class="deco" type="cylinder" size=".020 .006" pos=".293 -.075 0" euler="0 90 0" material="glow"/>
    </body>
    <camera name="view" pos="2.35 -3.15 1.25" xyaxes=".80 .60 0 -.17 .23 .96" fovy="48"/>
    <camera name="chase" mode="trackcom" pos="-3.9 -1.9 .75" xyaxes=".45 -.89 0 .25 .12 .96" fovy="45"/>
  </worldbody>
</mujoco>"""


def deg(v):
    return (np.asarray(v) * np.pi / 180).tolist()


def bough(rng, points=11, ring=66, rows=7):
    """針葉樹の枝1段。縁がぎざぎざに垂れた、底のある円錐"""
    a = np.linspace(0, 2 * np.pi, ring, endpoint=False)
    saw = np.abs(((a * points / (2 * np.pi) + rng.uniform()) % 1.0) * 2 - 1)
    edge = 0.72 + 0.28 * saw**0.8 + rng.normal(0, 0.035, ring)
    t = np.linspace(0.08, 1.0, rows)[:, None]
    rad = t * (1 + (edge - 1) * t**1.5)
    # 先端に向かってなだらかになり、枝先でまた垂れる
    z = 1.0 - 1.25 * t + 0.33 * t**2 - 0.16 * t**6 * saw + rng.normal(0, 0.012, (rows, ring)) * t
    top = np.stack([rad * np.cos(a), rad * np.sin(a), z], -1).reshape(-1, 3)
    vert = np.vstack([top, [0, 0, 1.0], [0, 0, 0.22]])
    i, j = np.arange(ring), (np.arange(ring) + 1) % ring
    tip, base, last = len(top), len(top) + 1, (rows - 1) * ring
    faces = [np.stack([np.full(ring, tip), i, j], 1), np.stack([np.full(ring, base), last + j, last + i], 1)]
    for k in range(rows - 1):
        p, q = k * ring, (k + 1) * ring
        faces += [np.stack([p + i, q + i, q + j], 1), np.stack([p + i, q + j, p + j], 1)]
    return vert, np.concatenate(faces)


def rock(rng, n=28):
    """でこぼこの岩"""
    m = n * 2 // 3
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0.05, np.pi - 0.05, m))
    p = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)], -1).reshape(-1, 3)
    axes = rng.normal(size=(9, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    # いくつかの平面で削ると岩らしくなる
    cut = np.maximum((p @ axes.T).max(1) / rng.uniform(0.72, 0.9), 1.0)
    p = p / cut[:, None] * (1 + 0.022 * bumps(p * 3, rng, 5))[:, None]
    i, j = np.arange(n), (np.arange(n) + 1) % n
    faces = []
    for k in range(m - 1):
        a, b = k * n, (k + 1) * n
        faces += [np.stack([a + i, b + i, b + j], 1), np.stack([a + i, b + j, a + j], 1)]
    tip = len(p)
    p = np.vstack([p, p[:n].mean(0), p[-n:].mean(0)])
    faces += [np.stack([np.full(n, tip), i, j], 1), np.stack([np.full(n, tip + 1), (m - 1) * n + j, (m - 1) * n + i], 1)]
    return p, np.concatenate(faces)


def bumps(p, rng, octaves=4):
    """位置 p (n,3) に応じた、おおむね -1〜1 の滑らかな凹凸"""
    out = 0.0
    for k in range(octaves):
        for _ in range(4):
            axis = rng.normal(size=3)
            out = out + np.sin(p @ axis * 1.9**k + rng.uniform(0, 7)) * 0.62**k / 4
    return out


def timber(rng, radius, half, ring, rows, rough=0.05):
    """木肌の凹凸がある z 軸向きの丸太。両端つき"""
    a = np.linspace(0, 2 * np.pi, ring, endpoint=False)
    z = np.linspace(-half, half, rows)
    aa, zz = np.meshgrid(a, z)
    p = np.stack([np.cos(aa), np.sin(aa), zz * 1.5], -1).reshape(-1, 3)
    # 縦に長い溝
    groove = np.sin(aa.ravel() * 13 + 2.5 * bumps(p, rng, 3)) + 0.7 * np.sin(aa.ravel() * 29 + 4 * bumps(p, rng, 3))
    rad = radius * (1 + rough * (0.45 * groove + 0.8 * bumps(p * 1.5, rng, 3)))
    vert = np.stack([rad * np.cos(aa.ravel()), rad * np.sin(aa.ravel()), zz.ravel()], 1)
    i, j = np.arange(ring), (np.arange(ring) + 1) % ring
    faces = []
    for k in range(rows - 1):
        b, t = k * ring, (k + 1) * ring
        faces += [np.stack([b + i, b + j, t + j], 1), np.stack([b + i, t + j, t + i], 1)]
    n = len(vert)
    faces += [np.stack([np.full(ring, n), j, i], 1), np.stack([np.full(ring, n + 1), n - ring + i, n - ring + j], 1)]
    return np.vstack([vert, [0, 0, -half], [0, 0, half]]), np.concatenate(faces)


def needles(rng, tiers, height, size, branches, twigs, per_twig):
    """針葉樹の小枝と針葉。1本の針葉は細い三角錐の2面"""
    tip, root, width = [], [], []
    for k in range(tiers):
        t = k / (tiers - 1)
        reach, thick = 0.50 * (1 - t) ** 0.85 + 0.09, 0.30 * (1 - 0.35 * t)
        n = max(int(branches * (1 - 0.6 * t)), 8)
        # 枝: 段の円錐に沿って外へ伸び、先で垂れる
        a = (np.arange(n) + rng.uniform(-0.35, 0.35, n)) * 2 * np.pi / n
        long = reach * rng.uniform(0.82, 1.16, n)
        u = np.sqrt(rng.uniform(0.10, 1.0, (n, twigs)))
        side = rng.choice([-1, 1], (n, twigs))
        out = np.stack([np.cos(a), np.sin(a), 0 * a], 1)[:, None]
        across = np.stack([-np.sin(a), np.cos(a), 0 * a], 1)[:, None]
        z = thick * (1.0 - 1.25 * u + 0.33 * u**2 - 0.12 * u**6) - 0.012
        start = out * (long[:, None] * u)[..., None] + np.array([0, 0, 1.0]) * z[..., None]
        # 小枝: 枝から斜め前へ
        span = (0.055 + 0.075 * (1 - u) + 0.02 * rng.random(u.shape)) * (1 - 0.4 * t)
        way = out * 0.75 + across * side[..., None] * 0.65 + np.array([0, 0, -0.30]) + rng.normal(0, 0.12, (n, twigs, 3))
        s = (np.arange(per_twig) + 0.5) / per_twig
        base = start[:, :, None] + way[:, :, None] * (span[..., None] * s)[..., None]
        point = way[:, :, None] * 0.7 + rng.normal(0, 0.55, (n, twigs, per_twig, 3))
        point /= np.linalg.norm(point, axis=-1, keepdims=True)
        up = [0, 0, 0.06 + k * height / tiers * size]
        root.append((base + up).reshape(-1, 3))
        tip.append((base + up + point * rng.uniform(0.018, 0.034, (n, twigs, per_twig, 1))).reshape(-1, 3))
        width.append(np.full(base[..., 0].size, 0.0016 if per_twig > 6 else 0.006))
    root, tip, width = np.concatenate(root), np.concatenate(tip), np.concatenate(width)[:, None]
    along = tip - root
    wide = np.cross(along, rng.normal(size=along.shape))
    wide *= width / np.linalg.norm(wide, axis=1, keepdims=True)
    lift = np.cross(along, wide)
    lift *= width / np.linalg.norm(lift, axis=1, keepdims=True)
    vert = np.stack([root - wide, root + wide, root + lift, tip], 1).reshape(-1, 3)
    face = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]]) + 4 * np.arange(len(root))[:, None, None]
    return vert, face.reshape(-1, 3)


def merge(parts):
    """(頂点, 面) の並びを1個にまとめる。部品ごとに描くより桁違いに速い"""
    start = np.cumsum([0] + [len(v) for v, _ in parts[:-1]])
    return np.concatenate([v for v, _ in parts]), np.concatenate([f + k for (_, f), k in zip(parts, start)])


def rotate_z(vert, a):
    c, s = np.cos(a), np.sin(a)
    return vert @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def trunk(radius, height, n=10):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a), 0 * a], 1)
    i, j = np.arange(n), (np.arange(n) + 1) % n
    faces = [np.stack([i, j, n + j], 1), np.stack([i, n + j, n + i], 1)]
    return np.vstack([ring, ring + [0, 0, height]]), np.concatenate(faces)


def lugs():
    """車輪の溝。y 軸まわりに並ぶ小さな箱"""
    corner = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * [0.005, 0.016, 0.007]
    face = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                     [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    parts = []
    for k in range(22):
        for side in (-1, 1):
            b = 2 * np.pi * (k + (0.5 if side > 0 else 0)) / 22
            c, s = np.cos(b), np.sin(b)
            turn = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
            parts.append((corner @ turn + [0.109 * s, side * 0.018, 0.109 * c], face))
    return merge(parts)


def build(depth=0.08, rich=True) -> mj.MjSpec:
    """景色の spec を作る。depth は周囲の雪原の高さ。rich は数百万ポリゴンの作り込み"""
    xml = XML if rich else XML.replace('shadowsize="8192" offsamples="8"', 'shadowsize="2048" offsamples="0"')
    spec = mj.MjSpec.from_string(xml)
    spec.compiler.degree = True
    rng = np.random.default_rng(4)
    G = mj.mjtGeom
    world = spec.worldbody

    def mesh(name, shape, scale=(1, 1, 1)):
        vert, face = shape
        spec.add_mesh(name=name, uservert=(vert * scale).ravel(), userface=face.ravel(),
                      inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)

    def add(kind, size, pos, solid=False, body=world, **kw):
        on = int(solid)
        return body.add_geom(type=kind, size=list(size) + [0] * (3 - len(size)), pos=pos, contype=on, conaffinity=on,
                             **({} if solid else {"mass": 0}), **kw)

    # --- 針葉樹 ---
    tiers, height = 9, 1.75
    for kind in range(2):
        for k in range(tiers):
            t = k / (tiers - 1)
            r = 0.50 * (1 - t) ** 0.85 + 0.09
            mesh(f"bough{kind}_{k}", bough(rng, points=int(12 - 4 * t), ring=66 if rich else 44, rows=9 if rich else 5), (r, r, 0.30 * (1 - 0.35 * t)))

    def tree(x, y, size):
        # mesh の大きさは共有なので、size は高さの詰まり具合で変える
        kind = int(rng.integers(2))
        spin = rng.uniform(0, 360)
        g = add(G.mjGEOM_CYLINDER, (0.045, 0.45), [x, y, 0.45], True, material="bark")
        if rich:
            g.group = 3  # 描画は凹凸のある幹に任せる
            vert, face = timber(rng, 0.047, 0.5, 72, 90, 0.10)
            stems.append((vert + [x, y, 0.5], face))
            vert, face = needles(rng, tiers, height, size, 34, 26, 12)
            sprays.append((vert + [x, y, 0.62], face))
        for k in range(tiers):
            tone = np.array([0.075, 0.17, 0.11]) * rng.uniform(0.8, 1.15) * (1 + 0.3 * k / tiers)
            yaw = np.deg2rad(spin + 40 * k) / 2
            g = add(G.mjGEOM_MESH, (), [x, y, 0.68 + k * height / tiers * size], True, meshname=f"bough{kind}_{k}",
                    rgba=[*tone, 1], quat=[np.cos(yaw), 0, 0, np.sin(yaw)])
            g.mass = 1.0

    stems, sprays = [], []
    for x, y, size in ((0.75, 2.25, 0.95), (-2.75, 1.35, 1.0), (3.0, 2.35, 1.05), (-3.1, -2.5, 0.9), (1.75, 2.55, 0.8)):
        tree(x, y, size)
    for k, parts in enumerate(sprays):
        mesh(f"needles{k}", parts)
        add(G.mjGEOM_MESH, (), [0, 0, 0], meshname=f"needles{k}", rgba=[0.10, 0.21 + 0.012 * k, 0.12, 1])
    if stems:
        mesh("stems", merge(stems))
        add(G.mjGEOM_MESH, (), [0, 0, 0], meshname="stems", material="bark")

    # --- 丸太小屋 ---
    cx, cy, w, d, h = -0.9, 1.55, 0.72, 0.52, 0.78
    add(G.mjGEOM_BOX, (w, d, h / 2), [cx, cy, h / 2], True, material="log2")
    turn_y = [np.sqrt(0.5), np.sqrt(0.5), 0, 0]
    beams = {"log": [], "log2": []}

    def beam(half, pos, along_x, material):
        vert, face = timber(rng, 0.052, half, 60 if rich else 12, 110 if rich else 2, 0.05 if rich else 0.0)
        # (x, y, z) を巡回させると向きを保ったまま軸が変わる
        beams[material].append((np.roll(vert, 1 if along_x else 2, axis=1) + pos, face))

    for i in range(8):
        z = 0.05 + i * 0.1
        m = "log" if i % 2 else "log2"
        for s in (-1, 1):
            beam(w + 0.09, [cx, cy + s * d, z], True, m)
            if z + 0.05 < h + 0.05:
                beam(d + 0.09, [cx + s * w, cy, z + 0.05], False, m)
    for m, parts in beams.items():
        mesh("beam_" + m, merge(parts))
        add(G.mjGEOM_MESH, (), [0, 0, 0], meshname="beam_" + m, material=m)
    pitch = np.deg2rad(33)
    for s in (-1, 1):
        tilt = [np.cos(pitch / 2), -s * np.sin(pitch / 2), 0, 0]
        add(G.mjGEOM_BOX, (w + 0.16, 0.43, 0.025), [cx, cy + s * 0.355, h + 0.205], True, material="plank", quat=tilt)
    for k in range(5):  # 妻壁
        half = d * (1 - (k + 0.5) / 5)
        for s in (-1, 1):
            add(G.mjGEOM_BOX, (0.03, half, 0.036), [cx + s * w, cy, h + 0.05 + k * 0.068], material="log")
    add(G.mjGEOM_BOX, (0.085, 0.085, 0.26), [cx - 0.42, cy + 0.22, h + 0.36], True, material="stone")
    front = cy - d - 0.05
    add(G.mjGEOM_BOX, (0.125, 0.012, 0.235), [cx + 0.36, front, 0.26], material="wood")
    add(G.mjGEOM_SPHERE, (0.014,), [cx + 0.27, front - 0.02, 0.26], material="metal")
    add(G.mjGEOM_BOX, (0.20, 0.012, 0.13), [cx - 0.28, front, 0.42], material="wood")
    for a in (-1, 1):
        for b in (-1, 1):
            add(G.mjGEOM_BOX, (0.082, 0.004, 0.05), [cx - 0.28 + a * 0.092, front - 0.012, 0.42 + b * 0.058], material="glow")
    add(G.mjGEOM_BOX, (0.2, 0.12, 0.03), [cx + 0.36, front - 0.12, 0.03], True, material="stone")

    # --- 柵、岩 ---
    rails = []
    posts = np.linspace(-3.2, 0.9, 8)
    for x in posts:
        g = add(G.mjGEOM_CYLINDER, (0.032, 0.18), [x, 0.12, 0.18], True, material="wood")
        if rich:
            g.group = 3
            vert, face = timber(rng, 0.032, 0.18, 60, 50, 0.08)
            rails.append((vert + [x, 0.12, 0.18], face))
    for a, b in zip(posts, posts[1:]):
        for z in (0.17, 0.29):
            vert, face = timber(rng, 0.022, (b - a) / 2 + 0.03, 40 if rich else 8, 80 if rich else 2, 0.10 if rich else 0.0)
            rails.append((np.roll(vert, 1, axis=1) * [1, 0.5, 1] + [(a + b) / 2, 0.082, z + rng.normal(0, 0.006)], face))
    mesh("rails", merge(rails))
    add(G.mjGEOM_MESH, (), [0, 0, 0], meshname="rails", material="wood")
    for i, (x, y, s) in enumerate(((1.2, -1.75, 0.24), (1.55, -1.9, 0.14), (-0.6, -2.0, 0.19), (0.45, 0.55, 0.13))):
        mesh(f"rock{i}", rock(rng, 120 if rich else 28), (s * 1.35, s * 1.1, s * 0.62))
        add(G.mjGEOM_MESH, (), [x, y, s * 0.12], True, meshname=f"rock{i}", material="stone").mass = 1.0

    # --- 周囲の雪原と丘 ---
    n, reach = 961 if rich else 241, 30.0
    axis = np.linspace(-reach, reach, n)
    x, y = np.meshgrid(axis, axis)
    away = np.hypot(np.maximum(np.abs(x) - HALF[0], 0), np.maximum(np.abs(y) - HALF[1], 0))
    waves = sum(np.sin(x * a + y * b + c) * amp for a, b, c, amp in
                ((0.5, 0.3, 0, 1.0), (-0.31, 0.52, 1.7, 0.9), (0.9, -0.7, 0.6, 0.35), (1.7, 1.3, 2.1, 0.12)))
    ease = np.clip(away / 14, 0, 1) ** 1.6
    z = depth - 0.004 + ease * (2.2 + 1.1 * waves)
    z[(np.abs(x) < HALF[0] - 0.01) & (np.abs(y) < HALF[1] - 0.01)] = -0.15
    base, span = z.min(), np.ptp(z)
    spec.add_hfield(name="hills", nrow=n, ncol=n, size=[reach, reach, span, 0.01], userdata=((z - base) / span).ravel())
    snowy = [0.88, 0.885, 0.895, 1] if depth > 0 else [0.30, 0.29, 0.25, 1]
    add(G.mjGEOM_HFIELD, (), [0, 0, base], hfieldname="hills", rgba=snowy)
    # 遠くの木は色ごとに1個の mesh にまとめる
    groups, trunks = [[], [], []], []
    far = [bough(rng, points=int(12 - 4 * k / (tiers - 1)), ring=66 if rich else 24, rows=7 if rich else 3) for k in range(tiers)]
    for n_tree in range(46):
        a, r = rng.uniform(0.05, 1.05) * np.pi, rng.uniform(5.0, 13.0)
        px, py = r * np.cos(a), r * np.sin(a)
        if abs(px) < HALF[0] + 0.6 and abs(py) < HALF[1] + 0.6:
            continue
        at = np.array([px, py, z[np.argmin(abs(axis - py)), np.argmin(abs(axis - px))] - 0.03])
        size, spin = rng.uniform(0.9, 1.25), rng.uniform(0, 7)
        trunks.append((trunk(0.045, 0.9)[0] + at, trunk(0.045, 0.9)[1]))
        if rich:
            vert, face = needles(rng, tiers, height, size, 22, 12, 5)
            groups[n_tree % 3].append((vert + at + [0, 0, 0.56], face))
        for k, (vert, face) in enumerate(far):
            t = k / (tiers - 1)
            rad = 0.50 * (1 - t) ** 0.85 + 0.09
            vert = rotate_z(vert * [rad, rad, 0.30 * (1 - 0.35 * t)], spin + 0.7 * k)
            groups[n_tree % 3].append((vert + at + [0, 0, 0.62 + k * height / tiers * size], face))
    for k, parts in enumerate(groups):
        mesh(f"forest{k}", merge(parts))
        tone = np.array([0.041, 0.094, 0.061]) * (0.85 + 0.15 * k) + [0.33, 0.37, 0.42]
        add(G.mjGEOM_MESH, (), [0, 0, 0], meshname=f"forest{k}", rgba=[*tone, 1])
    mesh("trunks", merge(trunks))
    add(G.mjGEOM_MESH, (), [0, 0, 0], meshname="trunks", material="bark")

    # --- 車輪 ---
    car = spec.body("car")
    mesh("lugs", lugs())
    for name, sx, sy in (("fl", 1, 1), ("fr", 1, -1), ("rl", -1, 1), ("rr", -1, -1)):
        wheel = car.add_body(name=name, pos=[sx * 0.19, sy * 0.185, -0.05])
        wheel.add_joint(name=name, axis=[0, 1, 0], damping=0.05)
        wheel.add_geom(spec.find_default("wheel"), quat=turn_y)
        add(G.mjGEOM_CYLINDER, (0.062, 0.037), [0, 0, 0], body=wheel, material="metal", quat=turn_y)
        add(G.mjGEOM_CYLINDER, (0.022, 0.041), [0, 0, 0], body=wheel, material="dark", quat=turn_y)
        add(G.mjGEOM_MESH, (), [0, 0, 0], body=wheel, meshname="lugs", material="rubber")
        act = spec.add_actuator(name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT)
        act.set_to_velocity(kv=1.2)
        act.forcerange = [-4, 4]
    return spec
