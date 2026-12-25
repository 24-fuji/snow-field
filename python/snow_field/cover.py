"""積雪のモデル。numpy と torch のどちらの配列でも動く。

格子の配列は形 (..., ny, nx) で、行が +y、列が +x。先頭の次元に環境を並べられる。
単位は m, kg, s。
"""

from __future__ import annotations

import numpy as np

from .params import SnowParams

RHO_MAX = 600.0  # 踏み固めの限界密度 [kg/m^3]
RHO_ICE = 917.0
CLIFF = 2.5  # 隣との高低差が格子幅の何倍を超えたら崖とみなすか
MAX_WATER = 2.0  # 路面に残る水 [kg/m^2]。超えた分は流れ去る
MELT = 4.0 / 86400.0  # 融雪 [kg/m^2/s/K]
DRIFT_LENGTH = 0.5  # 風に乗った雪の量が風速に追いつくまでの距離 [m]
FREEZE = 20.0 / 334e3  # 薄い水膜の凍結 [kg/m^2/s/K]


class SnowCover:
    def __init__(self, ground, cell: float, params: SnowParams | None = None, valid=None):
        """ground は地面の高さ [m]、cell は格子間隔 [m]。valid が False の点には積もらない。"""
        self.torch = None
        if type(ground).__module__.startswith("torch"):
            import torch

            self.torch = torch
        else:
            ground = np.asarray(ground, dtype=float)
        self.xp = self.torch or np
        self.ground = ground
        self.cell = float(cell)
        self.params = params or SnowParams()
        self.valid = self.xp.ones_like(ground) if valid is None else self._array(valid)
        zeros = self.xp.zeros_like(ground)
        self.swe = zeros + 0.0
        """雪の質量 [kg/m^2]"""
        self.depth = zeros + 0.0
        """雪の深さ [m]"""
        self.water = zeros + 0.0
        """路面の水 [kg/m^2]"""
        self.ice = zeros + 0.0
        """氷の厚さ [m]"""
        self.exposure = self.xp.ones_like(ground)
        """雪や雨の当たりやすさ。屋根の下は 0"""
        self._airborne = None
        self.occupied = zeros + 0.0
        """1 の点には物体が載っていて、周りの雪が崩れ込まない"""
        self.time = 0.0
        # 崖をまたぐ向きでは、崖下の低さに引かれて雪が全部落ちるのを防ぐ
        self._cliff = [ground - self._shift(ground, *d) > CLIFF * self.cell for d in _DIRS]

    # --- 状態の読み出し ---

    @property
    def density(self):
        """雪の密度 [kg/m^3]。雪がない所は 0"""
        return self.swe / self.xp.clip(self.depth, 1e-9, None)

    @property
    def surface(self):
        """雪と氷を含めた表面の高さ [m]"""
        return self.ground + self.ice + self.depth

    def fresh_density(self):
        """今降っている雪の密度。暖かく湿っているほど重い"""
        t = self.xp.clip(self._param("temperature"), -25.0, 2.0)
        rho = 67.9 + 51.3 * self.xp.exp(t / 2.59)
        return self.xp.clip(rho + 1000.0 * self._param("water_content"), 50.0, 500.0)

    def friction(self, dry):
        """各点の摩擦係数。dry は雪も氷もないときの値"""
        xp, p = self.xp, self._param
        wet = xp.clip((p("water_content") - 0.05) / 0.10, 0.0, 1.0)
        packed = xp.clip((self.density - 150.0) / 300.0, 0.0, 1.0)
        snow = _mix(_mix(p("mu_loose"), p("mu_packed"), packed), p("mu_slush"), wet)
        warm = xp.clip(1.0 + p("temperature") / 10.0, 0.0, 1.0)
        ice = _mix(p("mu_ice"), p("mu_wet_ice"), warm)
        bare = _mix(dry, ice, xp.clip(self.ice / 5e-4, 0.0, 1.0))
        return _mix(bare, snow, 1.0 - xp.exp(-self.swe / 1.5))

    def yield_pressure(self):
        """これを超える圧力で踏むと雪が締まる [Pa]"""
        r = self.xp.clip(self.density / RHO_MAX, 0.0, 0.98)
        return self._hardness() * r * r / (1.0 - r)

    # --- 状態の変更 ---

    def add_snow(self, depth, density=None):
        """深さ depth [m] の雪を一度に積む。屋根の下には積もらない"""
        density = self.fresh_density() if density is None else density
        self.depth = self.depth + depth * self.valid * self.exposure
        self.swe = self.swe + depth * density * self.valid * self.exposure

    def add_ice(self, thickness: float = 0.002, coverage: float = 1.0, patch: float = 0.5, seed: int = 0):
        """路面を凍らせる。coverage が 1 未満なら、大きさ patch [m] ほどのまだら模様にする"""
        mask = 1.0
        if coverage < 1.0:
            shape = tuple(self.ground.shape)
            noise = np.random.default_rng(seed).normal(size=shape)
            fy = np.fft.fftfreq(shape[-2], self.cell)[:, None]
            fx = np.fft.fftfreq(shape[-1], self.cell)[None, :]
            smooth = np.exp(-((fx**2 + fy**2) * patch**2) * 2.0)
            noise = np.fft.ifft2(np.fft.fft2(noise) * smooth).real
            level = np.quantile(noise, 1.0 - coverage, axis=(-2, -1), keepdims=True)
            mask = self._array(noise >= level)
        self.ice = self.ice + thickness * mask * self.valid

    def clear(self):
        """雪、氷、水をすべて消す"""
        self._airborne = None
        for name in ("swe", "depth", "water", "ice"):
            setattr(self, name, self.xp.zeros_like(self.ground))

    def compress(self, pressure, max_sink, at=(Ellipsis,)):
        """圧力 [Pa] で踏み固める。max_sink [m] は今回沈む量の上限、at は対象の範囲。沈んだ深さを返す"""
        xp = self.xp
        depth, swe = self.depth[at], self.swe[at]
        a = self._hardness()
        # yield_pressure(r) = pressure を r について解いた密度
        r = (xp.sqrt(pressure**2 + 4.0 * a * pressure) - pressure) / (2.0 * a)
        target = swe / xp.clip(r * RHO_MAX, 1e-6, None)
        sink = xp.clip(depth - target, 0.0, None)
        sink = xp.where(sink > max_sink, max_sink, sink)
        self.depth[at] = depth - sink
        return sink

    def wind(self) -> tuple:
        """突風を含めた今の風速 (x, y) [m/s]"""
        t = self.time
        wave = 0.6 * np.sin(0.9 * t) + 0.4 * np.sin(2.3 * t + 1.0)
        p = self.params
        speed = p.wind_speed * (1.0 + p.gust * wave)
        lib = self.torch if self.torch and self.torch.is_tensor(p.wind_direction) else np
        return speed * lib.cos(p.wind_direction), speed * lib.sin(p.wind_direction)

    def step(self, dt: float):
        """天候を dt 秒(実際には dt * time_scale 秒)進める"""
        self.time += dt
        dt = dt * self.params.time_scale
        self._precipitate(dt)
        self._drift(dt)
        self._melt_and_freeze(dt)
        self.settle()
        self.depth = self.xp.clip(self.depth * self.valid, 0.0, None)
        self.swe = self.xp.clip(self.swe * self.valid, 0.0, None)

    def settle(self, iterations: int = 2):
        """急すぎる斜面の雪を崩す"""
        xp = self.xp
        limit = self._repose() * self.cell
        room = self.valid * (1.0 - self.occupied)
        for _ in range(iterations):
            base = self.ground + self.ice
            top = base + self.depth
            rho = self.density
            out = xp.zeros_like(top)
            in_depth, in_swe = xp.zeros_like(top), xp.zeros_like(top)
            for d, cliff in zip(_DIRS, self._cliff):
                other = self._shift(top, *d)
                other = xp.where(cliff & (other < base), base, other)
                flux = xp.clip((top - other - limit) * 0.2, 0.0, None)
                flux = xp.minimum(flux, self.depth * 0.25) * self._shift(room, *d)
                out = out + flux
                back = (-d[0], -d[1])
                in_depth = in_depth + self._shift(flux, *back, edge=False)
                in_swe = in_swe + self._shift(flux * rho, *back, edge=False)
            self.depth = self.depth - out + in_depth
            self.swe = self.swe - out * rho + in_swe

    # --- 内部 ---

    def _precipitate(self, dt):
        mass = self._param("snowfall") / 3600.0 * dt * self.valid * self.exposure
        self.swe = self.swe + mass
        self.depth = self.depth + mass / self.fresh_density()
        self.water = self.water + self._param("rain") / 3600.0 * dt * self.valid * self.exposure

    def _drift(self, dt):
        """地吹雪。風上側と凸部で削り、風が弱まる風下側に積もらせる"""
        xp = self.xp
        wx, wy = (self._grid(w) for w in self.wind())
        speed = xp.sqrt(wx * wx + wy * wy)
        # 湿った雪と締まった雪は飛びにくい
        threshold = 6.0 + 100.0 * self._param("water_content") + xp.clip(self.density - 300.0, 0.0, None) * 0.03
        if not bool((speed * 1.6 > 6.0).any()):
            return
        ux, uy = wx / xp.clip(speed, 1e-9, None), wy / xp.clip(speed, 1e-9, None)
        # 格子ほどの細かい凹凸は風に影響しない
        s = self.surface
        for _ in range(4):
            s = (s * 2.0 + sum(self._shift(s, *d) for d in _DIRS)) / 6.0
        e, w, n, so = (self._shift(s, *d) for d in _DIRS)
        slope = (ux * (e - w) + uy * (n - so)) / (2.0 * self.cell)
        convex = (4.0 * s - e - w - n - so) / self.cell
        local = speed * (1.0 + xp.clip(slope, -0.4, 0.4) + xp.clip(convex, -0.2, 0.2))
        # 跳躍層が運べる雪の量 (Pomeroy & Gray)。摩擦速度は風速の約 4%
        us, ut = 0.043 * xp.clip(local, 1e-6, None), 0.043 * threshold
        full = 0.68 * 1.2 / 9.81 * ut / us * xp.clip(us * us - ut * ut, 0.0, None)
        full = full * xp.clip(self.swe / 0.5, 0.0, 1.0)

        # 運ばれている量 q は dq/dx = (full - q) / DRIFT_LENGTH に従って風下へ追いつく。
        # 前回の q から始めるので、少ない反復で足りる。領域の外からは縁と同じ量が吹き込む
        ax, ay, k = xp.abs(ux), xp.abs(uy), self.cell / DRIFT_LENGTH
        q = full if self._airborne is None else self._airborne
        for _ in range(4):
            from_x = xp.where(ux > 0, self._shift(q, -1, 0), self._shift(q, 1, 0))
            from_y = xp.where(uy > 0, self._shift(q, 0, -1), self._shift(q, 0, 1))
            q = (full * k + from_x * ax + from_y * ay) / (k + ax + ay)
        self._airborne = q
        out = xp.minimum((full - q) * dt / DRIFT_LENGTH, self.swe * 0.3)
        # 削れるときは元の密度で、積もるときは風で締まった密度で深さが変わる
        rho = xp.clip(self.density, 1.0, None)
        self.depth = self.depth - out / xp.where(out > 0, rho, xp.clip(rho, 200.0, None))
        self.swe = self.swe - out

    def _melt_and_freeze(self, dt):
        xp = self.xp
        t = self._param("temperature")
        warm, cold = xp.clip(t, 0.0, None), xp.clip(-t, 0.0, None)
        melt = xp.minimum(self.swe, MELT * warm * dt + xp.zeros_like(self.swe))
        self.depth = self.depth * (1.0 - melt / xp.clip(self.swe, 1e-9, None))
        self.swe = self.swe - melt
        thaw = xp.where(self.swe > 0.0, xp.zeros_like(self.ice), xp.minimum(self.ice * RHO_ICE, MELT * warm * dt + 0.0 * self.ice))
        water = self.water + melt + thaw
        freeze = xp.minimum(water, FREEZE * cold * dt + xp.zeros_like(water))
        self.ice = self.ice + (freeze - thaw) / RHO_ICE
        self.water = xp.clip(water - freeze, 0.0, MAX_WATER)

    def _hardness(self):
        wet = self.xp.clip((self._param("water_content") - 0.05) / 0.15, 0.0, 1.0)
        return self._param("strength") * (1.0 - 0.7 * wet)

    def _repose(self):
        """崩れずに保てる勾配。少し湿ると粘り、シャーベットになると流れる"""
        w = self._param("water_content")
        clip = self.xp.clip
        return 0.8 + 0.6 * clip(w / 0.04, 0.0, 1.0) - 1.2 * clip((w - 0.08) / 0.10, 0.0, 1.0)

    def _array(self, v):
        if self.torch:
            return self.torch.as_tensor(v, dtype=self.ground.dtype, device=self.ground.device)
        return np.asarray(v, dtype=float)

    def _grid(self, v):
        v = self._array(v)
        return v.reshape(tuple(v.shape) + (1, 1)) if v.ndim else v

    def _param(self, name):
        return self._grid(getattr(self.params, name))

    def _shift(self, a, dx: int, dy: int, edge: bool = True):
        """各点から見て (dx, dy) だけ隣の値。領域の外は縁の値か、edge=False なら 0"""
        cat = self.torch.cat if self.torch else np.concatenate
        for d, axis in ((dx, -1), (dy, -2)):
            if d == 0:
                continue
            n = a.shape[axis]
            cut = lambda lo, hi: a[(Ellipsis, slice(lo, hi)) + (slice(None),) * (-1 - axis)]
            rest, rim = (cut(1, n), cut(n - 1, n)) if d > 0 else (cut(0, n - 1), cut(0, 1))
            rim = rim if edge else rim * 0
            a = cat([rest, rim] if d > 0 else [rim, rest], axis)
        return a


_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _mix(a, b, t):
    return a + (b - a) * t
