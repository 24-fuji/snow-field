"""粗い格子の積雪から、描画用の細かい雪面と色を作る。物理には影響しない。"""

from __future__ import annotations

import numpy as np

from .cover import _DIRS, CLIFF

THIN = 0.001  # これより薄い雪は描かない [m]
_ALL = (slice(None), slice(None))


def shift(a, dx, dy):
    """(dx, dy) だけ隣の値。領域の外は縁の値"""
    p = np.pad(a, 1, mode="edge")
    return p[1 + dy : 1 + dy + a.shape[0], 1 + dx : 1 + dx + a.shape[1]]


def refine(a, k):
    """格子を k 倍に細かくする(線形補間)"""
    for _ in range(2):
        t = np.arange((a.shape[0] - 1) * k + 1) / k
        i = np.minimum(t.astype(int), a.shape[0] - 2)
        f = (t - i)[:, None]
        a = (a[i] * (1 - f) + a[i + 1] * f).T
    return a


def blur(a, r):
    """一辺 2r+1 の移動平均"""
    for _ in range(2):
        n = a.shape[0]
        c = np.concatenate([np.zeros((1, a.shape[1]), a.dtype), np.cumsum(a, 0, dtype=np.float64)])
        hi, lo = np.minimum(np.arange(n) + r + 1, n), np.maximum(np.arange(n) - r, 0)
        a = ((c[hi] - c[lo]) / (hi - lo)[:, None]).astype(np.float32).T
    return a


def noise(shape, cell, low, high, seed, power=1.5):
    """波長が low から high [m] の、標準偏差 1 の凹凸"""
    white = np.random.default_rng(seed).normal(size=shape)
    f = np.hypot(np.fft.fftfreq(shape[0], cell)[:, None], np.fft.rfftfreq(shape[1], cell)[None])
    gain = np.where((f > 1 / high) & (f < 1 / low), np.maximum(f, 1e-6) ** -power, 0.0)
    out = np.fft.irfft2(np.fft.rfft2(white) * gain, shape)
    return (out / max(out.std(), 1e-12)).astype(np.float32)


class FineLayer:
    def __init__(self, coarse, fine, cell, k, seed=0, sink=True):
        """coarse と fine は同じ地面の高さで、fine は k 倍細かい。

        sink なら崖の縁の点を崖下に沈める(穴を開けられない height field 用)。
        """
        self._sink = sink
        self.ground = fine.astype(np.float32)
        self.k = k
        self.cell = cell / k
        ny, nx = coarse.shape
        shape = fine.shape

        # 2次のBスプラインで滑らかに補間する。崖の反対側の点は混ぜない
        near, weight = [], []
        for n, m in zip((ny, nx), shape):
            t = np.arange(m) / k
            i = np.rint(t).astype(int)
            f = t - i
            near.append([np.clip(i + d, 0, n - 1) for d in (-1, 0, 1)])
            weight.append([0.5 * (0.5 - f) ** 2, 0.75 - f**2, 0.5 * (0.5 + f) ** 2])
        flat = coarse.ravel()
        index, w = np.empty((9, *shape), np.int32), np.empty((9, *shape), np.float32)
        gap = np.empty((9, *shape), np.float32)
        for j in range(9):
            r, c = divmod(j, 3)
            index[j] = near[0][r][:, None] * nx + near[1][c][None]
            gap[j] = np.abs(flat[index[j]] - fine)
            w[j] = weight[0][r][:, None] * weight[1][c][None] * np.clip(2.0 - gap[j] / (CLIFF * 0.8 * cell), 0.0, 1.0)
        total = w.sum(0)
        alone = total < 1e-3
        best = np.argmin(gap, 0)
        w /= np.maximum(total, 1e-3)
        for j in range(9):
            w[j][alone] = best[alone] == j
        self._index, self._weight = index, w

        # 岩のような低い物の脇は、雪が裾を引いてなだらかにつながる
        drape = self._drape(coarse, k) if sink else self.ground
        self._fill = drape - self.ground
        self._skirt = np.clip(3.0 * blur((self._fill > 0.001).astype(np.float32), max(int(0.02 / self.cell), 1)), 0.0, 1.0)
        bare_rim, bare_floor = self._edges(self.ground)
        self.sunk, self.floor = self._edges(drape)
        self._bare = bare_rim & ~self.sunk
        self._bare_floor = bare_floor
        # 崖の縁からの距離に応じて厚みを丸める
        self.rim = np.zeros(shape, bool)
        for d in _DIRS:
            self.rim |= drape - shift(drape, *d) > CLIFF * self.cell

        reach = max(int(round(0.045 / self.cell)), 1)
        dist, edge = np.full(shape, reach, np.float32), self.rim.copy()
        for step in range(reach):
            dist[edge & (dist > step)] = step
            grown = edge.copy()
            for d in _DIRS:
                # 崖の下側へは広げない
                grown |= shift(edge, *d) & (np.abs(shift(drape, *d) - drape) < CLIFF * self.cell)
            edge = grown
        self._round = np.sqrt(1.0 - (1.0 - dist / reach) ** 2)

        # 60度を超える面には積もらない。崖のすぐ隣を急斜面と誤らないよう、緩い側の勾配を使う
        self._round *= np.clip((2.0 - self._slope(drape)) / 0.8, 0.0, 1.0)
        slope = self._slope(self.ground)
        # 急な凸面では点をつなぐ面が物体の外にはみ出すので、雪のない所を深めに隠す
        self._tuck = np.minimum(slope * self.cell, 0.05) * np.clip(slope - 0.8, 0.0, 1.0)

        # 深い雪は、道路の縁のような小さな段差を埋めて均す
        even = blur(blur(self.ground, max(int(0.04 / self.cell), 1)), max(int(0.04 / self.cell), 1)) - self.ground
        self._even = even * np.clip((0.010 - np.abs(even)) / 0.006, 0.0, 1.0)

        rng = np.random.default_rng(seed)
        self._soft = noise(shape, self.cell, 0.10, 1.2, seed + 1, 2.2)
        self._grain = noise(shape, self.cell, 2.0 * self.cell, 0.06, seed + 2, 0.6)
        self._speck = rng.random(shape, dtype=np.float32)

    def _slope(self, z):
        steps = [np.minimum(np.abs(shift(z, dx, dy) - z), np.abs(shift(z, -dx, -dy) - z)) for dx, dy in ((1, 0), (0, 1))]
        return np.hypot(*steps) / self.cell

    def _edges(self, z):
        """崖の縁の点と、その下の高さ。縁を2点ぶん沈め、つなぎの面が物体の表面に出ないようにする"""
        rim, low = np.zeros(z.shape, bool), z.copy()
        for d in _DIRS:
            other = shift(z, *d)
            rim |= z - other > CLIFF * self.cell
            low = np.minimum(low, other)
        wide, floor = rim.copy(), low.copy()
        for d in _DIRS:
            touch = shift(rim, *d) & (np.abs(shift(z, *d) - z) < CLIFF * self.cell)
            wide |= touch
            floor = np.where(touch, np.minimum(floor, shift(low, *d)), floor)
        return wide, floor

    def _drape(self, coarse, k, tall=0.22, steep=1.2):
        """周りより tall [m] まで高い物の脇に、勾配 steep の裾を付けた地面"""
        base = coarse.astype(np.float32)
        for _ in range(max(int(0.4 / (self.cell * k)), 1)):
            base = np.minimum.reduce([base, *(shift(base, *d) for d in _DIRS)])
        base = refine(base, k)
        high = self.ground - base
        z = base + high * np.clip((1.2 * tall - high) / (0.3 * tall), 0.0, 1.0)  # 高い物の脇には付けない
        for _ in range(int(tall / steep / self.cell) + 1):
            z = np.maximum.reduce([z, *(shift(z, dx, dy) - steep * self.cell * float(np.hypot(dx, dy)) for dx, dy in _DIRS)])
        return np.maximum(blur(z, 2), self.ground).astype(np.float32)

    def _up(self, a, at):
        a, box = a.ravel().astype(np.float32), (slice(None), *at)
        return np.einsum("i...,i...->...", a[self._index[box]], self._weight[box])

    def build(self, cover, at=_ALL):
        """範囲 at の (表面の高さ, 色) を返す"""
        depth, ice = self._up(cover.depth, at), self._up(cover.ice, at)
        density = self._up(cover.swe, at) / np.maximum(depth, 1e-5)
        packed = np.clip((density - 150.0) / 300.0, 0.0, 1.0)
        soft, grain = self._soft[at], self._grain[at]

        # 新雪はなだらかに、踏まれた雪は細かく荒れる
        bump = soft * 0.0030 * (1 - 0.6 * packed) + grain * (0.00012 + 0.0011 * packed)
        depth = np.maximum(depth * self._round[at] + bump * np.clip(depth / 0.03, 0.0, 1.0), 0.0)
        # 裾の部分は、すぐ周りの積雪に合わせて付ける
        fill = self._fill[at]
        around = blur(depth, max(int(0.05 / self.cell), 1))
        skirt = np.clip(around / 0.03, 0.0, 1.0)
        depth = np.maximum(depth, 0.6 * around * self._skirt[at])
        thick = depth + ice
        ground = self.ground[at] + self._even[at] * np.clip(depth / 0.03, 0.0, 1.0) + fill * skirt
        # 薄い所は地面の下へ滑らかに潜らせ、縁が格子状に欠けないようにする
        z = ground + np.minimum(thick, (thick - THIN) * 6.0)
        z = z - self._tuck[at] * (1.0 - np.clip(depth / 0.01, 0.0, 1.0))
        if self._sink:
            z = np.where(self.sunk[at], self.floor[at] - 0.01, z)
            z = np.where(self._bare[at] & (skirt < 0.3), self._bare_floor[at] - 0.01, z)
        return z, self._color(thick, depth, packed, soft, grain, self._speck[at], cover.params)

    def _color(self, thick, depth, packed, soft, grain, speck, params):
        # 周りより低い所ほど空の光が届かず、暗く青くなる
        hollow = np.zeros_like(thick)
        for size, strength in ((0.012, 0.35), (0.05, 0.45)):
            r = max(int(round(size / self.cell)), 1)
            hollow += strength * np.clip((blur(thick, r) - thick) / (size * 0.8), -0.25, 1.0)
        wet = float(np.clip(np.mean(params.water_content) / 0.2, 0.0, 1.0))
        light = 0.90 - 0.10 * wet - 0.07 * packed - 0.30 * hollow + 0.006 * soft + (0.003 + 0.009 * packed) * grain
        tint = np.clip(0.02 + 0.25 * hollow + 0.03 * packed + 0.05 * wet, 0.0, 0.4)
        # 結晶の面がたまたま光る
        light = light + np.where(speck > 0.996, 0.10 * (1 - wet), 0.0)
        # 氷は暗く透け、霜でむらになる
        frost = np.clip(0.5 + 0.28 * soft + 0.10 * grain, 0.0, 1.0)
        cover = 1.0 - np.exp(-depth / 0.004)
        rgb = np.empty((*thick.shape, 3), np.float32)
        for i, (absorb, clear, white) in enumerate(((1.0, 0.30, 0.70), (0.55, 0.40, 0.78), (0.10, 0.48, 0.84))):
            snow = light * (1.0 - tint * absorb)
            rgb[..., i] = (clear + (white - clear) * frost) * (1 - cover) + snow * cover
        return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
