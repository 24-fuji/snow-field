"""MuJoCo の環境に雪を積もらせる。

    spec = mujoco.MjSpec.from_file("scene.xml")
    snow = Snow(spec, size=(6, 6), params=SnowParams(snowfall=5))
    model = spec.compile()
    data = mujoco.MjData(model)
    snow.bind(model, data)
    while True:
        mujoco.mj_step(model, data)
        snow.step()

雪は2層で扱う。
- 地面の雪: ロボットが触れる層。height field で、物体の圧力が雪の強さを超えると沈む
  描画には、同じ雪を detail 倍細かくした別の height field を使う
- 頭上の雪: 屋根や木など、下をくぐれる物の上の層。見た目だけの mesh で、触れない
"""

from __future__ import annotations

import weakref

import mujoco as mj
import numpy as np

from ._surface import FineLayer, refine, shift
from .cover import _DIRS, CLIFF, SnowCover
from .icicles import Icicles
from .params import SnowParams

_HIDDEN = 0.01  # 雪のない所で雪面を地面の下に隠す深さ [m]
_THIN = 0.0015  # これより薄い雪は描かない [m]
_SINK_SPEED = 1.0  # 雪が潰れる速さの上限 [m/s]
_FORCE_TAU = 0.01  # 接触力をならす時定数 [s]
_MAX_FLAKES = 2500
_HEX = np.arange(6) * np.pi / 3
_FLAKE = np.vstack([np.stack([np.cos(_HEX), np.sin(_HEX), 0 * _HEX], 1), [0, 0, 0.6], [0, 0, -0.6]])
_FLAKE_FACES = np.array([[i, (i + 1) % 6, 6] for i in range(6)] + [[(i + 1) % 6, i, 7] for i in range(6)])
_MAX_ICICLES = 1500
_REPAINT = 0.25  # 全体の見た目を作り直す間隔 [シミュレーション内の s]


class Snow:
    def __init__(
        self,
        spec: mj.MjSpec,
        size: tuple[float, float] = (4.0, 4.0),
        center: tuple[float, float] = (0.0, 0.0),
        cell: float = 0.03,
        params: SnowParams | None = None,
        max_depth: float = 0.5,
        clearance: float = 0.5,
        detail: int = 3,
        weather_dt: float = 0.05,
        wind_on_bodies: bool = True,
        name: str = "snow",
    ):
        """spec に雪面を加える。地面の形をここで測るので、他の物体を全部加えたあとに呼ぶ。

        size は雪を積もらせる範囲 [m]。clearance [m] 以上の隙間が下にある物は、
        くぐれる物とみなして頭上の層に分ける。detail は描画だけを細かくする倍率で、
        大きいほど写実的になり描画が重くなる。
        """
        self.params = params or SnowParams()
        self.name = name
        self.max_depth = max_depth
        self.weather_dt = weather_dt
        self.wind_on_bodies = wind_on_bodies

        self.nx, self.ny = (int(round(s / cell)) + 1 for s in size)
        self.cell = cell
        half = ((self.nx - 1) * cell / 2, (self.ny - 1) * cell / 2)
        self.x = center[0] - half[0] + np.arange(self.nx) * cell
        self.y = center[1] - half[1] + np.arange(self.ny) * cell

        scan = _Scanner(spec.compile(), clearance)
        ground, top, self._ground_mu = scan(self.x, self.y)
        valid = np.isfinite(ground)
        if not valid.any():
            raise ValueError("雪を積もらせる範囲に、固定された地面が見つかりません")
        fine = self._scan_fine(scan, ground, top, max(int(detail), 1))
        low = ground[valid].min()
        ground, top = np.where(valid, ground, low), np.where(valid, top, low)
        self._z0 = low - 2 * _HIDDEN
        self._range = ground.max() - self._z0 + max_depth
        self.cover = SnowCover(ground, cell, self.params, valid)
        self.overhead = SnowCover(top, cell, self.params, valid)
        self._roofed = top > ground + 1e-6
        self.cover.exposure = self._shelter()
        self._aloft = self._roofed.copy()
        while True:
            grown = self._aloft.copy()
            for d in _DIRS:
                grown |= shift(self._aloft, *d) & (np.abs(shift(top, *d) - top) < CLIFF * cell)
            if (grown == self._aloft).all():
                break
            self._aloft = grown

        # 崖の縁の点を崖下まで下げ、つなぎの急斜面が物体の内側に隠れるようにする
        self._floor = ground.copy()
        self._rim = np.zeros_like(valid)
        for d, cliff in zip(_DIRS, self.cover._cliff):
            self._rim |= cliff
            self._floor = np.minimum(self._floor, self.cover._shift(ground, *d))

        spec.add_hfield(
            name=name,
            nrow=self.ny,
            ncol=self.nx,
            size=[*half, self._range, 0.001],
            userdata=np.zeros(self.nx * self.ny),
        )
        # グループ3は描画されない。見せるのは細かい方の height field
        spec.worldbody.add_geom(
            name=name,
            type=mj.mjtGeom.mjGEOM_HFIELD,
            hfieldname=name,
            pos=[center[0], center[1], self._z0],
            contype=1,
            conaffinity=1,
            group=3,
        )
        self._add_view(spec, fine, half, center)
        self._add_flake_mesh(spec)
        self._add_icicles(spec, *fine)

    def bind(self, model: mj.MjModel, data: mj.MjData):
        """compile 後のモデルにつなぐ"""
        self.model, self.data = model, data
        self.geom = model.geom(self.name).id
        self._hfield = model.hfield(self.name).id
        self._view = model.hfield(self.name + "_view").id
        self._texture = model.texture(self.name).id
        self._texture_top = model.texture(self.name + "_overhead").id
        self._mesh = model.mesh(self.name).id if len(self._mesh_nodes) else None
        self._icicle_mesh = model.mesh(self.name + "_icicles").id if len(self.icicles.points) else None
        self._flake_mesh = model.mesh(self.name + "_flakes").id
        mj.mj_forward(model, data)

        moving = model.body_weldid[model.geom_bodyid] != 0
        self._moving = np.flatnonzero(moving & ((model.geom_contype | model.geom_conaffinity) != 0))
        self._friction0 = model.geom_friction[self._moving, 0].copy()
        self._priority0 = model.geom_priority[self._moving].copy()
        self._medium0 = (model.opt.density, model.opt.viscosity, model.opt.wind.copy())

        self._force: dict[int, float] = {}
        self._settled: dict[int, tuple] = {}
        self._painted = -np.inf
        self._trodden: list | None = None
        self._target = None
        self._weather_time = 0.0
        self._last_time = data.time
        self._rng = np.random.default_rng(0)
        self._flakes = np.empty((0, 3))
        self._flake_time = data.time
        self.refresh()

    def step(self):
        """mj_step のたびに呼ぶ"""
        dt = self.data.time - self._last_time
        self._last_time = self.data.time
        if dt < 0:  # mj_resetData で時刻が戻った
            self._force.clear()
            self._settled.clear()
            self._flake_time = self.data.time
            dt = 0.0
        self._press(dt)
        self._weather_time += dt
        if self._weather_time >= self.weather_dt:
            self.overhead.step(self._weather_time)
            self._grow_icicles(self._weather_time * self.params.time_scale)
            self.cover.step(self._weather_time)
            self._weather_time = 0.0
            self.cover.occupied[:] = 0.0
            self._write_surface()
            self._apply_wind()
        self._apply_friction()

    def add_snow(self, depth: float, density: float | None = None):
        """深さ depth [m] の雪を一度に積む"""
        for c in (self.cover, self.overhead):
            c.add_snow(depth, density)
            c.settle(50)
        self.refresh()

    def add_ice(self, thickness: float = 0.002, coverage: float = 1.0, patch: float = 0.5, seed: int = 0):
        """路面を凍らせる。引数は SnowCover.add_ice と同じ"""
        self.cover.add_ice(thickness, coverage, patch, seed)
        self.refresh()

    def grow_icicles(self, hours: float):
        """今の水分量と気温のまま hours 時間たったときのつららを作る"""
        for _ in range(50):
            self._grow_icicles(hours * 72.0)
        self.refresh()

    def clear(self):
        """雪、氷、つららをすべて消す"""
        self.icicles.length[:] = 0.0
        self.cover.clear()
        self.overhead.clear()
        self.refresh()

    def refresh(self):
        """params や cover を直接書き換えたあとに呼ぶと、雪面、摩擦、風にすぐ反映する"""
        self._painted = -np.inf
        self._write_surface()
        self._apply_wind()
        self._apply_friction()

    def friction_at(self, x: float, y: float) -> float:
        """その地点の地面側の摩擦係数"""
        return float(self._friction_map()[self._row(y), self._col(x)])

    def depth_at(self, x: float, y: float) -> float:
        return float(self.cover.depth[self._row(y), self._col(x)])

    # --- 描画 ---

    def sync(self, target):
        """雪面を描画側に送る。target は mujoco.Renderer か viewer.launch_passive の戻り値。

        ビューアーでは viewer.lock() の外で呼ぶ(更新用の関数が内部でロックを取るため)。
        """
        whole = not 0 <= self.data.time - self._painted < _REPAINT
        if whole:
            self._painted = self.data.time
            self._paint_all()
        elif self._trodden:
            self._paint_trodden()
        surface = whole or self._trodden is not None
        self._trodden = None
        flakes = self._write_flakes()
        if hasattr(target, "update_hfield"):
            # どの更新もビューアーが1コマ描くまで待つので、変わったものだけ送る
            if surface:
                target.update_hfield(self._view)
                target.update_texture(self._texture)
            if whole and self._mesh is not None:
                target.update_mesh(self._mesh)
                target.update_texture(self._texture_top)
            if whole and self._icicle_mesh is not None:
                target.update_mesh(self._icicle_mesh)
            if flakes:
                target.update_mesh(self._flake_mesh)
        else:
            if target._gl_context:
                target._gl_context.make_current()
            context = target._mjr_context
            new = self._target is None or self._target() is not target
            self._target = weakref.ref(target)
            if new or surface:
                mj.mjr_uploadHField(self.model, context, self._view)
                mj.mjr_uploadTexture(self.model, context, self._texture)
            if self._mesh is not None and (new or whole):
                mj.mjr_uploadMesh(self.model, context, self._mesh)
                mj.mjr_uploadTexture(self.model, context, self._texture_top)
            if self._icicle_mesh is not None and (new or whole):
                mj.mjr_uploadMesh(self.model, context, self._icicle_mesh)
            if new or flakes:
                mj.mjr_uploadMesh(self.model, context, self._flake_mesh)
            # 装飾扱いにして、雪片が影を落とさないようにする
            flake = self.model.geom(self.name + "_flakes").id
            for g in target.scene.geoms[: target.scene.ngeom]:
                if g.objid == flake and g.objtype == mj.mjtObj.mjOBJ_GEOM:
                    g.category = mj.mjtCatBit.mjCAT_DECOR

    def _write_flakes(self, height: float = 3.0) -> bool:
        """降っている雪を動かして mesh に書く。描き直しが要るなら True"""
        now = self.data.time
        dt, self._flake_time = now - self._flake_time, now
        ground = self.overhead.ground
        lo = np.array([self.x[0], self.y[0], ground.min()])
        span = np.array([self.x[-1], self.y[-1], ground.max() + height]) - lo
        # 見やすさ優先の数で、実際の粒の密度ではない
        count = int(min(_MAX_FLAKES, 20.0 * float(self.params.snowfall) ** 0.7 * span[0] * span[1]))
        had = len(self._flakes)
        if had != count:
            self._flakes = lo + self._rng.random((count, 3)) * span
        if count == had == 0:
            return False
        water = min(float(self.params.water_content), 0.15)
        wx, wy = self.cover.wind()
        # 地面近くの風は10m高さの6割ほど。湿った雪ほど大きく、速く落ちる
        move = np.array([0.6 * wx, 0.6 * wy, -1.0 - 10.0 * water]) * dt
        jitter = self._rng.normal(size=(count, 3)) * 0.2 * abs(dt)
        self._flakes = lo + (self._flakes + move + jitter - lo) % span
        rows, cols = self._row(self._flakes[:, 1]), self._col(self._flakes[:, 0])
        falling = self._flakes[self._flakes[:, 2] > self.overhead.surface[rows, cols]]
        # 使わない粒は地面の下で点に潰す
        world = np.tile([self.x[0], self.y[0], self._z0], (_MAX_FLAKES * len(_FLAKE), 1))
        shape = self._flake_shapes[: len(falling)] * (0.0045 + 0.02 * water)
        world[: shape.shape[0] * len(_FLAKE)] = (falling[:, None] + shape).reshape(-1, 3)
        self._write_mesh(self.name + "_flakes", world)
        return True

    # --- 内部 ---

    def _col(self, x):
        return np.clip(np.rint((np.asarray(x) - self.x[0]) / self.cell).astype(int), 0, self.nx - 1)

    def _row(self, y):
        return np.clip(np.rint((np.asarray(y) - self.y[0]) / self.cell).astype(int), 0, self.ny - 1)

    def _scan_fine(self, scan, ground, top, k):
        """描画用の細かい地面。平らな所は補間で済ませ、形のある所だけ測り直す"""
        x, y = (np.linspace(v[0], v[-1], (len(v) - 1) * k + 1) for v in (self.x, self.y))
        self._fx, self._fy, self._k = x, y, k
        if k == 1:
            return ground, top
        if k > 5 and k % 2 == 0:
            # 光線は時間がかかるので半分の細かさで測り、崖をまたがないように倍にする
            half = self._scan_fine(scan, ground, top, k // 2)
            self._fx, self._fy, self._k = x, y, k
            out = []
            for a in half:
                a = np.nan_to_num(a, nan=-1e3)
                smooth, i = refine(a, 2), np.arange(len(y)) // 2
                sharp = a[i][:, np.arange(len(x)) // 2]
                a = np.where(np.abs(smooth - sharp) < CLIFF * self.cell / k, smooth, sharp)
                out.append(np.where(a < -900.0, np.nan, a))
            return tuple(out)
        shaped = np.zeros(ground.shape, bool)
        for a in (ground, top):
            a = np.nan_to_num(a, nan=-1e3)
            for dx, dy in ((1, 0), (0, 1), (1, 1)):
                shaped |= np.abs(shift(a, dx, dy) + shift(a, -dx, -dy) - 2 * a) > 1e-5
        for d in _DIRS:
            shaped = shaped | shift(shaped, *d)
        rays = refine(shaped.astype(float), k) > 0
        out = [refine(np.nan_to_num(a), k) for a in (ground, top)]
        fine_ground, fine_top, _ = scan(x, y, rays)
        for a, b in zip(out, (fine_ground, fine_top)):
            a[rays] = b[rays]
        return tuple(out)

    def _add_view(self, spec, fine, half, center):
        """描画用の雪面、色、頭上の雪を加える"""
        name, k = self.name, self._k
        valid = np.isfinite(fine[0])
        ground, top = (np.where(valid, a, self._z0) for a in fine)
        self._fine = FineLayer(self.cover.ground, ground, self.cell, k)
        self._fine_top = FineLayer(self.overhead.ground, top, self.cell, k, seed=10, sink=False)
        # 頭上の層は、くぐれる所だけでなく地続きの面全体(屋根の中央など)に使う
        near = [np.rint(np.arange(n) / k).astype(int) for n in ground.shape]
        nearest = lambda a: a[near[0]][:, near[1]]
        same = np.abs(nearest(self.overhead.ground) - top) < CLIFF * self.cell
        self._upper = (top > ground + 1e-6) | self._fine.sunk | (nearest(self._aloft) & same)
        self._open = top > ground + 1e-6
        rows, cols = ground.shape
        spec.add_hfield(
            name=name + "_view", nrow=rows, ncol=cols, size=[*half, self._range, 0.001], userdata=np.zeros(rows * cols)
        )
        # 屋根の上と下は同じ場所にあるので、色の画像は層ごとに分ける
        for look in (name, name + "_overhead"):
            spec.add_texture(
                name=look,
                type=mj.mjtTexture.mjTEXTURE_2D,
                builtin=mj.mjtBuiltin.mjBUILTIN_FLAT,
                width=cols,
                height=rows,
                rgb1=[1, 1, 1],
                rgb2=[1, 1, 1],
            )
            material = spec.add_material(name=look, specular=0.12, shininess=0.15)
            material.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = look
        spec.worldbody.add_geom(
            name=name + "_view",
            type=mj.mjtGeom.mjGEOM_HFIELD,
            hfieldname=name + "_view",
            pos=[center[0], center[1], self._z0],
            material=name,
            contype=0,
            conaffinity=0,
        )

        # 頭上の層と、height field では隠れる崖の縁に張る mesh
        quad = lambda a: np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]])
        steep = np.ptp(quad(top), axis=0) > 2 * CLIFF * self.cell / k
        use = quad(self._upper).any(0) & quad(valid).all(0) & ~steep
        index = quad(np.arange(top.size).reshape(top.shape))[:, use]
        self._mesh_nodes = np.unique(index)
        if not len(self._mesh_nodes):
            return
        a, b, c, d = np.searchsorted(self._mesh_nodes, index)
        row, col = np.divmod(self._mesh_nodes, cols)
        x, y = self._fx[col], self._fy[row]
        # 少し反らせて、平らな面でも mesh の慣性が計算できるようにする
        vert = np.stack([x, y, top.ravel()[self._mesh_nodes] + 1e-3 * (x**2 + y**2)], 1)
        spec.add_mesh(
            name=name,
            uservert=vert.ravel(),
            userface=np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).ravel(),
            usernormal=np.tile([0.0, 0.0, 1.0], len(vert)),
            usertexcoord=np.stack([(col + 0.5) / cols, 1 - (row + 0.5) / rows], 1).ravel(),
            inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )
        spec.worldbody.add_geom(
            name=name + "_overhead",
            type=mj.mjtGeom.mjGEOM_MESH,
            meshname=name,
            material=name + "_overhead",
            contype=0,
            conaffinity=0,
        )

    def _add_flake_mesh(self, spec):
        """降っている雪を1個の mesh にまとめる。1粒ずつ描くと非常に遅い"""
        rng = np.random.default_rng(0)
        span = [np.ptp(self.x), np.ptp(self.y), 0.0]
        # センサーの光線に当たらないよう、compile 時の位置は地面の下にする
        at = [self.x[0], self.y[0], self._z0 - 0.02] + rng.random((_MAX_FLAKES, 1, 3)) * span
        # 少し潰れた六角の粒を1粒ごとに違う向きと大きさにする
        turn = np.linalg.qr(rng.normal(size=(_MAX_FLAKES, 3, 3)))[0]
        self._flake_shapes = _FLAKE @ turn * rng.lognormal(0.0, 0.35, (_MAX_FLAKES, 1, 1))
        n = len(_FLAKE)
        name = self.name + "_flakes"
        spec.add_mesh(
            name=name,
            uservert=(at + self._flake_shapes * 0.005).ravel(),
            userface=(_FLAKE_FACES + n * np.arange(_MAX_FLAKES)[:, None, None]).ravel(),
            usernormal=np.tile([0.0, 0.0, 1.0], _MAX_FLAKES * n),
            inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )
        spec.add_material(name=name, rgba=[1, 1, 1, 1], emission=0.8)
        spec.worldbody.add_geom(
            name=name, type=mj.mjtGeom.mjGEOM_MESH, meshname=name, material=name, contype=0, conaffinity=0
        )

    def _add_icicles(self, spec, ground, top):
        """くぐれる物の縁につららの場所を用意する"""
        cell = self.cell / self._k
        edge = np.zeros(top.shape, bool)
        roofed = top > ground + 1e-6
        for d in _DIRS:
            edge |= roofed & (top - shift(top, *d) > 0.10)
        rows, cols = np.nonzero(edge)
        order = np.random.default_rng(3).permutation(len(rows))
        # 縁に沿って約 2.5cm おきに間引く
        gap = max(0.025, float(np.sqrt(len(rows) * cell * 0.025 / _MAX_ICICLES)))
        kept, taken = [], set()
        for i in order:
            key = int(self._fx[cols[i]] / gap // 1), int(self._fy[rows[i]] / gap // 1)
            if key not in taken:
                taken.add(key)
                kept.append(i)
        kept = np.array(kept[:_MAX_ICICLES], int)
        rows, cols = rows[kept], cols[kept]
        points = np.stack([self._fx[cols], self._fy[rows], top[rows, cols] - 0.004], 1)
        self.icicles = Icicles(points, gap, points[:, 2] - ground[rows, cols])
        # 広い屋根ほど水が集まる。枝のような小さな面では短くまばらになる
        reach = max(int(0.2 / cell), 1)
        near = np.linspace(-reach, reach, 9).astype(int)
        area = np.zeros(len(points))
        for dr in near:
            for dc in near:
                r, c = np.clip(rows + dr, 0, top.shape[0] - 1), np.clip(cols + dc, 0, top.shape[1] - 1)
                area += np.abs(top[r, c] - points[:, 2]) < 0.9 * np.hypot(dr, dc) * cell + 0.02
        catch = np.clip((area / near.size**2 - 0.22) / 0.2, 0.0, 1.0)
        self.icicles.share *= 0.02 + 0.98 * catch
        self.icicles.limit *= 0.25 + 0.75 * catch
        # 縁から少し奥の雪が水を出す
        self._drip = self._row(points[:, 1]), self._col(points[:, 0])
        if not len(points):
            return
        name = self.name + "_icicles"
        self.icicles.length[:] = 0.02
        vert, normal = self.icicles.mesh()
        self.icicles.length[:] = 0.0
        spec.add_mesh(
            name=name,
            uservert=vert.ravel(),
            userface=Icicles.faces(len(points)).ravel(),
            usernormal=normal.ravel(),
            inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        )
        spec.add_material(name=name, rgba=[0.80, 0.90, 0.98, 0.72], specular=1.0, shininess=0.9, emission=0.12)
        spec.worldbody.add_geom(
            name=name, type=mj.mjtGeom.mjGEOM_MESH, meshname=name, material=name, contype=0, conaffinity=0
        )

    def _grow_icicles(self, seconds):
        # 縁は雪が落ちて薄いので、周りの最大を使う
        swe = _spread(_spread(self.overhead.swe, np.maximum), np.maximum)
        self.icicles.step(seconds, swe[self._drip], self.params)

    def _write_mesh(self, geom, world, normal=None):
        """mesh の頂点を世界座標で書き換える"""
        # compile 時に mesh は重心と慣性主軸の座標に直されている
        m, g = self.model, self.model.geom(geom).id
        pos, mat = self.data.geom_xpos[g], self.data.geom_xmat[g].reshape(3, 3)
        mesh = m.geom_dataid[g]
        v, k = m.mesh_vertadr[mesh], m.mesh_normaladr[mesh]
        m.mesh_vert[v : v + len(world)] = (world - pos) @ mat
        if normal is not None:
            m.mesh_normal[k : k + len(world)] = normal @ mat

    def _paint_all(self):
        """雪の見た目をすべて作り直す"""
        c, o = self.cover, self.overhead
        # 地面の層とつながる所は同じ雪にして、継ぎ目を消す
        rest = ~self._aloft & ~self._rim
        for name in ("depth", "swe", "ice"):
            getattr(o, name)[rest] = getattr(c, name)[rest]
        z, rgb = self._fine.build(c)
        if self._mesh is not None:
            # 頭上の層が覆う所では、下の面が突き抜けないように下げる
            z = np.where(self._upper & ~self._fine.sunk & ~self._open, z - 0.05, z)
        self._put_view(z)
        if self._mesh is not None:
            top, upper = self._fine_top.build(o)
            self._colors(self._texture_top)[::-1] = upper
            nodes = self._mesh_nodes
            dy, dx = (np.clip(d.ravel()[nodes], -2.0, 2.0) for d in np.gradient(top, self.cell / self._k))
            normal = np.stack([-dx, -dy, np.ones(len(nodes))], 1)
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            row, col = np.divmod(nodes, len(self._fx))
            world = np.stack([self._fx[col], self._fy[row], top.ravel()[nodes]], 1)
            self._write_mesh(self.name + "_overhead", world, normal)
        self._colors(self._texture)[::-1] = rgb
        if self._icicle_mesh is not None:
            self._write_mesh(self.name + "_icicles", *self.icicles.mesh())

    def _paint_trodden(self):
        """踏まれた範囲だけ作り直す"""
        r0, r1, c0, c1 = self._trodden
        k, pad = self._k, 3
        at = (slice(max(r0 - pad, 0) * k, (r1 + pad) * k), slice(max(c0 - pad, 0) * k, (c1 + pad) * k))
        z, rgb = self._fine.build(self.cover, at)
        self._put_view(z, at)
        self._colors(self._texture)[::-1][at] = rgb

    def _colors(self, texture):
        """色の画像。行は上が +y なので、上下を反転して使う"""
        rows, cols = self._fine.ground.shape
        start = self.model.tex_adr[texture]
        return self.model.tex_data[start : start + rows * cols * 3].reshape(rows, cols, 3)

    def _put_view(self, z, at=(slice(None), slice(None))):
        rows, cols = self._fine.ground.shape
        start = self.model.hfield_adr[self._view]
        grid = self.model.hfield_data[start : start + rows * cols].reshape(rows, cols)
        grid[at] = np.clip((z - self._z0) / self._range, 0.0, 1.0)

    def _shelter(self, reach: float = 0.25):
        """雪は斜めにも降るので、屋根の縁から reach [m] までは少しずつ吹き込む"""
        n = max(int(reach / self.cell), 1)
        exposure, near = np.ones(self._roofed.shape), ~self._roofed
        exposure[self._roofed] = 0.0
        for step in range(n):
            grown = near.copy()
            for d in _DIRS:
                grown |= shift(near, *d)
            exposure[grown & ~near] = (1.0 - (step + 1) / (n + 1)) ** 2
            near = grown
        for _ in range(6):  # 入り組んだ縁の影響をならす
            around = sum(shift(exposure, *d) for d in _DIRS)
            exposure = (2 * exposure + around) / 6
        return exposure

    def _write_surface(self, at=(slice(None), slice(None))):
        c = self.cover
        depth, ice = c.depth[at], c.ice[at]
        shown = ((depth > _THIN) | (ice > 1e-4)) & ~self._rim[at] & (c.valid[at] > 0)
        z = np.where(shown, c.ground[at] + np.maximum(ice + depth, _THIN), self._floor[at] - _HIDDEN)
        start = self.model.hfield_adr[self._hfield]
        grid = self.model.hfield_data[start : start + self.nx * self.ny].reshape(self.ny, self.nx)
        grid[at] = np.clip((z - self._z0) / self._range, 0.0, 1.0)

    def _friction_map(self):
        return self.cover.friction(self._ground_mu)

    def _apply_friction(self):
        """足元の雪や氷に応じて、動く物体それぞれの摩擦を変える"""
        m, g = self.model, self._moving
        if not len(g):
            return
        pos = self.data.geom_xpos[g]
        inside = (np.abs(pos[:, 0] - self.x.mean()) <= np.ptp(self.x) / 2) & (
            np.abs(pos[:, 1] - self.y.mean()) <= np.ptp(self.y) / 2
        )
        rows, cols = self._row(pos[:, 1]), self._col(pos[:, 0])
        c = self.cover
        covered = (c.swe[rows, cols] > 1e-3) | (c.ice[rows, cols] > 1e-6)
        surface = c.ground[rows, cols] + c.ice[rows, cols] + c.depth[rows, cols]
        near = pos[:, 2] - m.geom_rbound[g] < surface + 0.05
        active = inside & covered & near
        friction, priority = self._friction0.copy(), self._priority0.copy()
        if active.any():
            r, k = rows[active], cols[active]
            here = _Sample(c, r, k)
            friction[active] = here.friction(np.maximum(self._friction0[active], self._ground_mu[r, k]))
            # 優先度を上げると、大きい方ではなくこの値がそのまま使われる
            priority[active] = max(m.geom_priority[self.geom], self._priority0.max()) + 1
        m.geom_friction[g, 0] = friction
        m.geom_priority[g] = priority

    def _apply_wind(self):
        if not self.wind_on_bodies:
            return
        wind = self.cover.wind()
        density, viscosity, base = self._medium0
        opt = self.model.opt
        blowing = float(self.params.wind_speed) > 0
        opt.wind[:] = base + (np.array([*wind, 0.0]) if blowing else 0.0)
        # 空気抵抗は媒質の密度がないと働かない
        opt.density = density or (1.2 if blowing else 0.0)
        opt.viscosity = viscosity or (1.8e-5 if blowing else 0.0)

    def _press(self, dt):
        """接触している物体の圧力で雪を踏み固める"""
        d = self.data
        loads: dict[int, float] = {}
        if d.ncon:
            pairs = d.contact.geom
            force = np.zeros(6)
            for i in np.flatnonzero((pairs == self.geom).any(axis=1)):
                other = int(pairs[i, 0] if pairs[i, 1] == self.geom else pairs[i, 1])
                mj.mj_contactForce(self.model, d, i, force)
                # 荷重は鉛直成分。各行が接触座標の軸(法線、接線2本)
                lift = abs(float(d.contact.frame[i].reshape(3, 3)[:, 2] @ force[:3]))
                loads[other] = loads.get(other, 0.0) + lift
        blend = 1.0 - np.exp(-dt / _FORCE_TAU)
        self._force = {
            g: (old := self._force.get(g, 0.0)) + (f - old) * blend for g, f in loads.items()
        }
        for g, f in self._force.items():
            self._press_geom(g, f, _SINK_SPEED * dt)

    def _press_geom(self, g, force, max_sink):
        m, d, c = self.model, self.data, self.cover
        pos, mat = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
        pose = np.concatenate([pos, d.geom_xmat[g] * m.geom_rbound[g]])
        last = self._settled.get(g)
        if last and force <= last[1] and np.abs(pose - last[0]).max() < 2e-5:
            # 前回沈まなかった時から姿勢も荷重も変わっていない
            c.occupied[last[2]] = 1.0
            return
        reach = np.abs(mat) @ m.geom_aabb[g, 3:]
        mid = pos + mat @ m.geom_aabb[g, :3]
        # 雪面は点の間を斜面でつなぐので、物体の1マス外の点も物体を支えている
        r0, r1 = max(self._row(mid[1] - reach[1]) - 1, 0), self._row(mid[1] + reach[1]) + 2
        c0, c1 = max(self._col(mid[0] - reach[0]) - 1, 0), self._col(mid[0] + reach[0]) + 2
        at = (slice(r0, r1), slice(c0, c1))
        surface = c.ground[at] + c.ice[at] + c.depth[at]
        bottom = self._underside(g, self.x[c0:c1], self.y[r0:r1], mid[2] - reach[2] - 0.01)
        if not np.isfinite(bottom).any():  # 格子より小さい物体
            bottom[self._row(mid[1]) - r0, self._col(mid[0]) - c0] = mid[2] - reach[2]
        bearing = bottom < _spread(surface, np.maximum) + 0.002
        pressure = force / (max(bearing.sum(), 1) * self.cell**2)
        gap = _spread(bottom, np.minimum) - surface
        pressure = np.where(gap < 0.002, pressure, 0.0)
        under = gap < 0.002
        c.occupied[at] = np.where(under, 1.0, c.occupied[at])
        # 側面から食い込んだ雪は押しのけられる
        pressure = np.where(gap < -0.01, np.maximum(pressure, 1e6), pressure)
        # 物体の下に隙間を掘らないよう、底より少し下までで止める
        sink = np.clip(max_sink / 2 - gap, 0.0, max_sink)
        if c.compress(pressure, sink, at).any():
            self._write_surface(at)
            t = self._trodden or [r0, r1, c0, c1]
            self._trodden = [min(t[0], r0), max(t[1], r1), min(t[2], c0), max(t[3], c1)]
            self._settled.pop(g, None)
        else:
            rows, cols = np.nonzero(under)
            self._settled[g] = (pose, force, (rows + r0, cols + c0))

    def _underside(self, g, xs, ys, z):
        """物体の下面の高さ。物体がない所は inf"""
        m, d = self.model, self.data
        pos, mat, kind = d.geom_xpos[g], d.geom_xmat[g], m.geom_type[g]
        out = np.empty((len(ys), len(xs), 3))
        out[..., 0], out[..., 1], out[..., 2] = xs, ys[:, None], z
        if kind in _CONVEX:
            r = mat.reshape(3, 3)
            return z + _enter(kind, m.geom_size[g], (out - pos) @ r, r[2])
        up = np.array([0.0, 0.0, 1.0])
        height = np.full(out.shape[:2], np.inf)
        for i in np.ndindex(height.shape):
            if kind == mj.mjtGeom.mjGEOM_MESH:
                dist = mj.mj_rayMesh(m, d, g, out[i], up)
            else:
                dist = mj.mju_rayGeom(pos, mat, m.geom_size[g], out[i], up, kind)
            if dist >= 0:
                height[i] = z + dist
        return height


_CONVEX = {
    int(t)
    for t in (
        mj.mjtGeom.mjGEOM_SPHERE,
        mj.mjtGeom.mjGEOM_ELLIPSOID,
        mj.mjtGeom.mjGEOM_CAPSULE,
        mj.mjtGeom.mjGEOM_CYLINDER,
        mj.mjtGeom.mjGEOM_BOX,
    )
}


def _enter(kind, size, p, v):
    """物体の座標で p から v へ進む光線が、外から基本形状に入るまでの距離。外れたら inf"""

    def quadric(q, w):  # |q + t w| = 1 の範囲
        a, b, c = w @ w, q @ w, (q * q).sum(-1) - 1.0
        if a < 1e-12:
            return np.where(c <= 0, -np.inf, np.inf), np.where(c <= 0, np.inf, -np.inf)
        disc = b * b - a * c
        root = np.sqrt(np.maximum(disc, 0.0))
        return np.where(disc >= 0, (-b - root) / a, np.inf), np.where(disc >= 0, (-b + root) / a, -np.inf)

    def slab(k, half):  # 軸 k の向かい合う2面の間
        if abs(v[k]) < 1e-9:
            inside = np.abs(p[..., k]) <= half
            return np.where(inside, -np.inf, np.inf), np.where(inside, np.inf, -np.inf)
        a, b = (-half - p[..., k]) / v[k], (half - p[..., k]) / v[k]
        return np.minimum(a, b), np.maximum(a, b)

    def both(*spans):  # すべての範囲に入る所
        near = np.maximum.reduce([s[0] for s in spans])
        far = np.minimum.reduce([s[1] for s in spans])
        return np.where((near <= far) & (near >= 0), near, np.inf)

    geom = mj.mjtGeom
    if kind == geom.mjGEOM_SPHERE:
        return both(quadric(p / size[0], v / size[0]))
    if kind == geom.mjGEOM_ELLIPSOID:
        return both(quadric(p / size, v / size))
    if kind == geom.mjGEOM_BOX:
        return both(*(slab(k, size[k]) for k in range(3)))
    side = both(quadric(p[..., :2] / size[0], v[:2] / size[0]), slab(2, size[1]))
    if kind == geom.mjGEOM_CYLINDER:
        return side
    caps = [both(quadric((p - [0, 0, h]) / size[0], v / size[0])) for h in (-size[1], size[1])]
    return np.minimum.reduce([side, *caps])


def _spread(a, pick):
    """上下左右と斜めの隣も含めた最大または最小"""
    for _ in range(2):  # 列方向に広げて転置、を2回
        out = a.copy()
        pick(out[1:], a[:-1], out=out[1:])
        pick(out[:-1], a[1:], out=out[:-1])
        a = out.T
    return a


class _Sample(SnowCover):
    """格子の一部の点だけを取り出して摩擦を計算する"""

    def __init__(self, cover, rows, cols):
        self.torch, self.xp, self.params = None, np, cover.params
        self.swe, self.depth, self.ice = (a[rows, cols] for a in (cover.swe, cover.depth, cover.ice))


class _Scanner:
    """真上から光線を当て、動かない物体の面を測る。

    くぐれる隙間の下にある面を地面とし、(地面, 一番上の面, 地面の摩擦) を返す。
    """

    def __init__(self, m, clearance):
        self.m, self.d, self.clearance = m, mj.MjData(m), clearance
        mj.mj_forward(m, self.d)
        self.above = float((self.d.geom_xpos[:, 2] + m.geom_rbound).max()) + 10.0
        self.solid = (m.body_weldid[m.geom_bodyid] == 0) & ((m.geom_contype | m.geom_conaffinity) != 0)
        # 触れない物や動く物は透明にして、光線の対象から外す
        m.geom_matid[~self.solid] = -1
        m.geom_rgba[~self.solid, 3] = 0.0
        self.endless = np.isin(m.geom_type, (mj.mjtGeom.mjGEOM_PLANE, mj.mjtGeom.mjGEOM_HFIELD))

    def __call__(self, xs, ys, where=None):
        shape = (len(ys), len(xs))
        ground, top, mu = np.full(shape, np.nan), np.full(shape, np.nan), np.zeros(shape)
        for r, c in np.argwhere(np.ones(shape, bool) if where is None else where):
            ground[r, c], top[r, c], mu[r, c] = self._ray(xs[c], ys[r])
        return ground, top, mu

    def _ray(self, x, y):
        ground, top, mu = np.nan, np.nan, 0.0
        p, down, hit = np.array([x, y, self.above]), np.array([0.0, 0.0, -1.0]), np.zeros(1, dtype=np.int32)
        gap_from, inside = np.inf, set()
        while True:
            dist = mj.mj_ray(self.m, self.d, p, down, None, True, -1, hit)
            if dist < 0:
                return ground, top, mu
            p[2] -= dist
            g = int(hit[0])
            if self.solid[g] and g in inside:  # 物体の底から抜けた
                inside.remove(g)
                gap_from = p[2]
            elif self.solid[g]:
                if not inside and gap_from - p[2] >= self.clearance:
                    ground, mu = p[2], self.m.geom_friction[g, 0]
                    top = ground if np.isnan(top) else top
                if self.endless[g]:
                    return ground, top, mu
                inside.add(g)
            p[2] -= 1e-5
