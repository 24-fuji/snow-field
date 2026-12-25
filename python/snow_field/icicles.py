"""軒先や枝先のつらら。シミュレーターに依存しない。

縁の上の雪から水がしみ出し、垂れる間に凍って伸びる。
しみ出す量は雪の水分量と気温で決まり、乾いた雪(水分量 0)が氷点下で凍ったままなら育たない。
"""

from __future__ import annotations

import numpy as np

from .params import SnowParams

SEEP = 2.2e-4  # 水分量 0.1 の雪からの滴下 [kg/s/m]
RHO_ICE = 900.0


class Icicles:
    def __init__(self, points, spacing: float, room, max_length: float = 0.45, seed: int = 0):
        """points は縁の点 (n,3)、spacing は点の間隔 [m]、room は下の空き [m]"""
        rng = np.random.default_rng(seed)
        self.points = np.asarray(points, float).reshape(-1, 3)
        n = len(self.points)
        self.spacing = spacing
        # 水の集まりやすさ。よく滴る所とほとんど滴らない所ができる
        self.share = rng.lognormal(-0.35, 0.85, n)
        self.limit = np.minimum(max_length * rng.uniform(0.5, 1.0, n), np.asarray(room, float) * 0.7)
        self.length = np.zeros(n)
        self._shape = rng.random((n, 4))

    def step(self, dt: float, swe, params: SnowParams):
        """swe は各点の縁に載っている雪 [kg/m^2]。dt は天候の時間 [s]"""
        if not len(self.points):
            return
        t, w = float(params.temperature), float(params.water_content)
        if t > 0.0:
            self.length = np.maximum(self.length - 2.5e-6 * t * dt, 0.0)
            return
        # 冷え込むほど雪の中の水も凍り、滴らなくなる。-3℃前後が最も育つ
        wet = np.clip(w / 0.1, 0.0, 2.0) * np.exp(t / 6.0)
        freeze = 1.0 - np.exp(t / 1.5)
        supply = SEEP * wet * freeze * np.clip(np.asarray(swe) / 3.0, 0.0, 1.0) * self.share * self.spacing
        # 長さに比例して太るので、伸びは体積の3乗根に従う
        volume = self.volume(self.length) + supply * dt / RHO_ICE
        self.length = np.minimum(np.cbrt(volume / self.volume(1.0)), np.maximum(self.limit, self.length))

    @staticmethod
    def volume(length):
        """長さの4%の半径を持つ円錐の体積"""
        return np.pi / 3.0 * 0.04**2 * length**3

    def mesh(self, sides: int = 8, rings: int = 9):
        """(頂点 (n*(sides*rings+1),3), 法線)。長さ 0 のものは点に潰れる"""
        n = len(self.points)
        a = np.arange(sides) * 2 * np.pi / sides
        s = np.linspace(0.0, 1.0, rings, endpoint=False)[None, :, None]
        size = np.where(self.length > 0.004, self.length, 0.0)[:, None, None]
        wave = self._shape[:, None, None, :] * 2 * np.pi
        # 根元が広がり、節のある、先の細い形
        lumps = 1.0 + 0.10 * np.sin(s * size * 260 + wave[..., 0]) * (1 - s)
        radius = size * 0.042 * ((1 - s) ** 0.75 + 0.9 * np.exp(-s * 14)) * lumps
        bend = size * 0.03 * s**2
        cx, cy = bend * np.cos(wave[..., 1]), bend * np.sin(wave[..., 1])
        ring = np.empty((n, rings, sides, 3))
        ring[..., 0] = cx + radius * np.cos(a)
        ring[..., 1] = cy + radius * np.sin(a)
        ring[..., 2] = -s * size
        tip = np.stack([size * 0.03 * np.cos(wave[..., 1]), size * 0.03 * np.sin(wave[..., 1]), -size], -1)
        vert = np.concatenate([ring.reshape(n, -1, 3), tip.reshape(n, 1, 3)], 1) + self.points[:, None]
        flat = np.stack([np.cos(a), np.sin(a), 0 * a - 0.05], 1)
        normal = np.concatenate([np.tile(flat, (rings, 1)), [[0, 0, -1.0]]])
        return vert.reshape(-1, 3), np.tile(normal, (n, 1))

    @staticmethod
    def faces(count: int, sides: int = 8, rings: int = 9):
        i, j = np.arange(sides), (np.arange(sides) + 1) % sides
        out = []
        for k in range(rings - 1):
            p, q = k * sides, (k + 1) * sides
            out += [np.stack([p + i, q + i, q + j], 1), np.stack([p + i, q + j, p + j], 1)]
        last = (rings - 1) * sides
        out.append(np.stack([last + i, np.full(sides, rings * sides), last + j], 1))
        return (np.concatenate(out) + (sides * rings + 1) * np.arange(count)[:, None, None]).reshape(-1, 3)
