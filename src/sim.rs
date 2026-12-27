//! 雪のシミュレーション。OSに依存せず、座標は仮想デスクトップの物理ピクセル（y は下向き）。

/// 積雪の1列の幅(px)
pub const COL: f32 = 3.0;
/// 隣の列との高低差がこれを超えると崩れる
const MAX_STEP: f32 = COL * 1.25;
const MAX_FLAKES: usize = 4000;
const MAX_CHUNKS: usize = 2500;
const RELAX_HZ: f32 = 120.0;
/// 雪片の見た目の面積に対する積雪量の倍率
const FLAKE_GAIN: f32 = 3.4;
/// 崩した所がならされ続ける時間(秒)
const STIR: f32 = 0.5;
/// 着地した塊が雪になじむまでの時間(秒)
const MELT: f32 = 0.35;

struct Rng(u32);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.unit()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub l: f32,
    pub t: f32,
    pub r: f32,
    pub b: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Monitor {
    pub rect: Rect,
    /// 雪が積もる底（タスクバーの上端）
    pub floor: f32,
    /// 96dpi を 1.0 とする倍率
    pub scale: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub id: isize,
    pub rect: Rect,
    /// 上端に雪が積もるか。false でも後ろの雪は隠す
    pub ledge: bool,
    pub scale: f32,
}

/// 空中の粒。`chunk` は崩れて飛んだ雪。
#[derive(Clone, Copy)]
pub struct Particle {
    pub x: f32,
    pub y: f32,
    pub r: f32,
    vx: f32,
    vy: f32,
    /// 自然な落下速度
    fall: f32,
    phase: f32,
    scale: f32,
    /// 見た目の形を選ぶ番号
    pub shape: u8,
    /// 着地して斜面を転げている時間
    landed: f32,
}

impl Particle {
    /// 見た目の半径。着地した塊は縮みながら消える
    pub fn size(&self) -> f32 {
        self.r * (1.0 - self.landed / MELT * 0.65)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum PileKind {
    Floor,
    Window(isize),
}

pub struct Pile {
    pub kind: PileKind,
    pub left: f32,
    pub base: f32,
    pub scale: f32,
    pub cap: f32,
    pub h: Vec<f32>,
    /// 手前のウィンドウに隠れていない列
    pub visible: Vec<bool>,
    /// 列ごとの積もる高さの目安。なだらかな起伏をつくる
    pub limit: Vec<f32>,
    /// 手前のウィンドウの下端までの高さ。これより上は隠れている
    pub ceiling: Vec<f32>,
    spill: [f32; 2],
    /// 崩れた直後の列。残り時間(秒)
    stir: Vec<f32>,
}

impl Pile {
    fn new(kind: PileKind, left: f32, width: f32, base: f32, scale: f32) -> Self {
        let n = columns(width);
        let cap = if kind == PileKind::Floor { 70.0 } else { 48.0 } * scale;
        Pile {
            kind,
            left,
            base,
            scale,
            cap,
            h: vec![0.0; n],
            visible: vec![true; n],
            limit: profile(kind, n, cap, scale),
            ceiling: vec![f32::INFINITY; n],
            spill: [0.0; 2],
            stir: vec![0.0; n],
        }
    }

    fn col(&self, x: f32) -> Option<usize> {
        let i = ((x - self.left) / COL).floor();
        (i >= 0.0 && (i as usize) < self.h.len()).then_some(i as usize)
    }

    pub fn x(&self, i: usize) -> f32 {
        self.left + (i as f32 + 0.5) * COL
    }

    /// 雪が届いている高さ。普段の積もり方で収まる高さを下回らない
    pub fn reach(&self) -> f32 {
        self.h.iter().copied().fold(self.cap * 1.5, f32::max)
    }

    /// 面積 `area` を x の周囲になだらかに載せる
    fn deposit(&mut self, x: f32, area: f32, radius: f32, taper: bool) {
        let span = (radius / COL).ceil().max(1.0) as i32;
        let c = ((x - self.left) / COL).floor() as i32;
        let weight = |d: i32| 1.0 - (d as f32 / (span + 1) as f32).powi(2);
        let total: f32 = (-span..=span).map(weight).sum();
        for d in -span..=span {
            let i = c + d;
            if i < 0 || i as usize >= self.h.len() {
                continue;
            }
            let limit = self.limit[i as usize];
            let h = &mut self.h[i as usize];
            // 起伏の高い所ほど多く積もらせる
            let keep = if taper { ((limit - *h) / self.cap).max(0.0) } else { 1.0 };
            *h += area * weight(d) / total / COL * keep;
        }
    }

    /// 急斜面を崩す。ウィンドウの端からこぼれた量は spill に溜める
    fn relax(&mut self) {
        for i in 1..self.h.len() {
            let d = self.h[i - 1] - self.h[i];
            // 丸い肩の部分だけは急な傾きを許す
            let step = MAX_STEP.max((self.limit[i - 1] - self.limit[i]).abs() * 1.1);
            if d.abs() > step {
                let m = (d - step * d.signum()) * 0.25;
                self.h[i - 1] -= m;
                self.h[i] += m;
                if m.abs() > 0.1 {
                    self.stir[i] = self.stir[i].max(STIR * 0.5);
                }
            }
            // 崩れた所は角を丸くならす
            if self.stir[i - 1].max(self.stir[i]) > 0.0 {
                let m = (self.h[i - 1] - self.h[i]) * 0.12;
                self.h[i - 1] -= m;
                self.h[i] += m;
            }
        }
        for s in &mut self.stir {
            *s = (*s - 1.0 / RELAX_HZ).max(0.0);
        }
        if self.kind != PileKind::Floor {
            let last = self.h.len() - 1;
            for (side, i) in [0, last].into_iter().enumerate() {
                let over = (self.h[i] - self.limit[i]).max(0.0) * 0.2;
                self.h[i] -= over;
                self.spill[side] += over * COL;
            }
        }
    }
}

/// 積もる高さの目安。ゆるやかな起伏で、ウィンドウの上では両端を丸める
fn profile(kind: PileKind, n: usize, cap: f32, scale: f32) -> Vec<f32> {
    let seed = match kind {
        PileKind::Floor => 0.0,
        PileKind::Window(id) => (id as u64 % 997) as f32,
    };
    (0..n)
        .map(|i| {
            let x = (i as f32 + 0.5) * COL;
            let u = x / scale;
            let dune = 0.93 + 0.17 * (u / 62.0 + seed).sin() + 0.10 * (u / 103.0 + seed * 1.7).sin();
            let end = if kind == PileKind::Floor {
                1.0
            } else {
                let width = n as f32 * COL;
                let round = (cap * 1.1).min(width / 2.0);
                let d = 1.0 - (x.min(width - x) / round).min(1.0);
                (1.0 - d.powf(2.4)).sqrt()
            };
            cap * dune * end
        })
        .collect()
}

fn columns(width: f32) -> usize {
    (width / COL).ceil().max(1.0) as usize
}

pub struct World {
    rng: Rng,
    time: f32,
    relax_time: f32,
    pub monitors: Vec<Monitor>,
    pub piles: Vec<Pile>,
    pub flakes: Vec<Particle>,
    pub chunks: Vec<Particle>,
    /// 降雪量。1.0 が標準、0 で降りやむ
    pub intensity: f32,
}

impl World {
    pub fn new(seed: u32) -> Self {
        World {
            rng: Rng(seed | 1),
            time: 0.0,
            relax_time: 0.0,
            monitors: vec![],
            piles: vec![],
            flakes: vec![],
            chunks: vec![],
            intensity: 1.0,
        }
    }

    /// 画面構成を反映する。形の変わらない床の雪は残す
    pub fn set_monitors(&mut self, monitors: Vec<Monitor>) {
        let (mut old, mut piles): (Vec<_>, Vec<_>) =
            self.piles.drain(..).partition(|p| p.kind == PileKind::Floor);
        for m in &monitors {
            let width = m.rect.r - m.rect.l;
            let mut pile = Pile::new(PileKind::Floor, m.rect.l, width, m.floor, m.scale);
            if let Some(i) = old.iter().position(|p| p.left == m.rect.l && p.h.len() == pile.h.len()) {
                pile.h = old.swap_remove(i).h;
            }
            piles.push(pile);
        }
        self.piles = piles;
        self.monitors = monitors;
    }

    pub fn clear(&mut self) {
        self.chunks.clear();
        for p in &mut self.piles {
            p.h.fill(0.0);
        }
    }

    /// 手前から順に並んだウィンドウ一覧を反映する
    pub fn set_windows(&mut self, windows: &[Window]) {
        let mut piles = std::mem::take(&mut self.piles);

        // 閉じた・最小化した・最大化したウィンドウの雪は落とす
        piles.retain(|p| {
            let PileKind::Window(id) = p.kind else { return true };
            let alive = windows.iter().any(|w| w.id == id && w.ledge);
            if !alive {
                // 粒の上限で片側だけ消えないよう、全体を均等に間引く
                let area = p.h.iter().sum::<f32>() * COL;
                let room = (MAX_CHUNKS - self.chunks.len()) as f32 * 20.0 * p.scale * p.scale;
                let share = (room / area.max(1.0)).min(1.0);
                for i in 0..p.h.len() {
                    if p.visible[i] {
                        self.burst(p.x(i), p.base - p.h[i] * 0.5, p.h[i] * COL * share, (0.0, 0.0), 40.0, p.scale);
                    }
                }
            }
            alive
        });

        for (z, w) in windows.iter().enumerate().filter(|(_, w)| w.ledge) {
            let left = w.rect.l;
            let width = w.rect.r - w.rect.l;
            let kind = PileKind::Window(w.id);
            let i = piles.iter().position(|p| p.kind == kind).unwrap_or_else(|| {
                piles.push(Pile::new(kind, left, width, w.rect.t, w.scale));
                piles.len() - 1
            });
            let p = &mut piles[i];
            let n = columns(width);
            let (dx, dy) = (left - p.left, w.rect.t - p.base);
            if n != p.h.len() {
                // 左端を動かすサイズ変更では、右側の雪の位置を保つ
                if dx != 0.0 {
                    let shift = n as isize - p.h.len() as isize;
                    if shift > 0 {
                        p.h.splice(0..0, std::iter::repeat_n(0.0, shift as usize));
                    } else {
                        p.h.drain(..(-shift) as usize);
                    }
                }
                p.h.resize(n, 0.0);
                p.stir.clear();
                p.stir.resize(n, 0.0);
            } else if dx != 0.0 || dy != 0.0 {
                // 速く動かすほど多く振り落とす
                let dist = dx.hypot(dy) / w.scale;
                let frac = ((dist - 1.0) * 0.012).clamp(0.0, 0.35);
                for c in 0..n {
                    let lost = p.h[c] * frac;
                    if lost > 0.0 {
                        p.h[c] -= lost;
                        let (x, y) = (p.x(c), p.base - p.h[c]);
                        self.burst(x, y, lost * COL, (dx * 6.0, dy.min(0.0) * 6.0), 50.0, w.scale);
                    }
                }
            }
            p.left = left;
            p.base = w.rect.t;
            if n != p.limit.len() || p.scale != w.scale {
                p.cap *= w.scale / p.scale;
                p.limit = profile(kind, n, p.cap, w.scale);
            }
            p.scale = w.scale;

            p.visible.clear();
            p.visible.resize(n, true);
            p.ceiling.clear();
            p.ceiling.resize(n, f32::INFINITY);
            let reach = p.reach();
            for front in &windows[..z] {
                let r = front.rect;
                if r.t <= p.base - 1.0 && p.base - 1.0 < r.b {
                    for c in 0..n {
                        let x = p.x(c);
                        if r.l <= x && x < r.r {
                            p.visible[c] = false;
                        }
                    }
                } else if r.b < p.base && p.base - r.b < reach {
                    // 手前のウィンドウの内容に雪をかぶせない
                    for c in 0..n {
                        let x = p.x(c);
                        if r.l <= x && x < r.r {
                            p.ceiling[c] = p.ceiling[c].min(p.base - r.b);
                        }
                    }
                }
            }
        }
        self.piles = piles;
    }

    /// 面積 `area` の雪を粒にして飛ばす
    fn burst(&mut self, x: f32, y: f32, mut area: f32, vel: (f32, f32), spread: f32, scale: f32) {
        while area > 0.0 && self.chunks.len() < MAX_CHUNKS {
            // 小さい塊を多め、大きい塊を少なめにする
            let r = (1.0 + 4.0 * self.rng.unit().powi(2)) * scale;
            let a = std::f32::consts::PI * r * r;
            // 端数は確率で粒にして、平均の雪量を保つ
            if area < a && self.rng.unit() > area / a {
                break;
            }
            area -= a;
            let k = self.rng.range(0.3, 1.0);
            self.chunks.push(Particle {
                x: x + self.rng.range(-3.0, 3.0) * scale,
                y: y + self.rng.range(-3.0, 3.0) * scale,
                r,
                vx: vel.0 * k + self.rng.range(-spread, spread) * scale,
                vy: vel.1 * k - self.rng.range(0.0, spread * 1.6) * scale,
                fall: 0.0,
                phase: 0.0,
                scale,
                shape: (k * 997.0) as u8,
                landed: 0.0,
            });
        }
    }

    /// カーソルが from から to へ動いた。通り道の雪を削り、押しのけ、飛ばす
    pub fn sweep(&mut self, from: (f32, f32), to: (f32, f32), dt: f32) {
        let (dx, dy) = (to.0 - from.0, to.1 - from.1);
        let dist = dx.hypot(dy);
        if dist < 0.5 || dist > 2500.0 || dt <= 0.0 {
            return;
        }
        let scale = self
            .monitors
            .iter()
            .find(|m| m.rect.l <= to.0 && to.0 < m.rect.r && m.rect.t <= to.1 && to.1 < m.rect.b)
            .map_or(1.0, |m| m.scale);
        let radius = 32.0 * scale;
        let speed = dist / dt;
        let k = speed.min(1400.0 * scale) / speed / dt;
        let vel = (dx * k, dy * k);

        // 近くを舞う雪も風で押す
        for f in &mut self.flakes {
            let (ox, oy) = (f.x - to.0, f.y - to.1);
            let near = 1.0 - ox.hypot(oy) / (radius * 3.0);
            if near > 0.0 {
                f.vx += vel.0 * near * 0.12;
                f.vy += vel.1 * near * 0.12;
            }
        }

        let steps = (dist / (radius * 0.35)).ceil() as usize;
        let mut piles = std::mem::take(&mut self.piles);
        for p in &mut piles {
            let below = p.base + radius * 0.6;
            if from.1.max(to.1) < p.base - p.reach() || from.1.min(to.1) > below {
                continue;
            }
            for s in 1..=steps {
                let t = s as f32 / steps as f32;
                let (cx, cy) = (from.0 + dx * t, from.1 + dy * t);
                if cy > below {
                    continue;
                }
                // 触れた高さまで表面を下げる。それより下の雪は薄く残る
                let rest = (p.base - cy - 4.0 * scale).max(0.0);
                let first = ((cx - radius - p.left) / COL).floor().max(0.0) as usize;
                let end = ((cx + radius - p.left) / COL).ceil().max(0.0) as usize;
                let mut removed = 0.0;
                for i in first..end.min(p.h.len()) {
                    let near = 1.0 - ((p.x(i) - cx) / radius).powi(2);
                    let cut = (p.h[i] - rest) * near * 0.5;
                    if cut > 0.0 && p.visible[i] {
                        p.h[i] -= cut;
                        p.stir[i] = STIR;
                        removed += cut * COL;
                    }
                }
                if removed <= 0.0 {
                    continue;
                }
                // 一部は進行方向へ押し出し、一部は塊になって斜面を転げる。残りは踏み固まる
                let ahead = cx + dx.signum() * radius * self.rng.range(1.0, 1.6);
                p.deposit(ahead, removed * 0.10 * dx.abs() / dist, radius * 0.5, false);
                let parts = 3;
                for _ in 0..parts {
                    let x = cx + self.rng.range(-1.7, 1.7) * radius;
                    let Some(i) = p.col(x).filter(|&i| p.visible[i]) else { continue };
                    let y = p.base - p.h[i].min(p.ceiling[i]) - 4.0 * scale;
                    self.burst(x, y, removed * 0.13 / parts as f32, (vel.0 * 0.06, 0.0), 45.0, scale);
                }
            }
        }
        self.piles = piles;
    }

    pub fn step(&mut self, dt: f32) {
        self.time += dt;
        self.spawn(dt);

        // ゆっくり向きの変わる風
        let wind = (self.time * 0.13).sin() * 14.0 + (self.time * 0.37).sin() * 7.0;
        for f in &mut self.flakes {
            f.phase += dt * 1.3;
            let ease = (dt * 1.8).min(1.0);
            f.vx += ((wind + f.phase.sin() * 16.0) * f.scale - f.vx) * ease;
            f.vy += (f.fall - f.vy) * ease;
        }
        for c in &mut self.chunks {
            c.vy += 520.0 * c.scale * dt;
            let drag = (-1.6 * dt).exp();
            c.vx *= drag;
            c.vy *= drag;
        }

        let mut flakes = std::mem::take(&mut self.flakes);
        let mut chunks = std::mem::take(&mut self.chunks);
        flakes.retain_mut(|f| self.advance(f, dt, true));
        chunks.retain_mut(|c| self.advance(c, dt, false));
        self.flakes = flakes;
        self.chunks = chunks;

        self.relax_time = (self.relax_time + dt).min(4.0 / RELAX_HZ);
        while self.relax_time >= 1.0 / RELAX_HZ {
            self.relax_time -= 1.0 / RELAX_HZ;
            for p in &mut self.piles {
                p.relax();
            }
        }

        let mut piles = std::mem::take(&mut self.piles);
        for p in &mut piles {
            for side in 0..2 {
                if p.spill[side] > 20.0 * p.scale * p.scale {
                    let area = std::mem::take(&mut p.spill[side]);
                    let (i, dir) = if side == 0 { (0, -1.0) } else { (p.h.len() - 1, 1.0) };
                    if p.visible[i] {
                        // 自分の縁に積もり直さないよう外側へ出す
                        let x = p.x(i) + dir * 10.0 * p.scale;
                        self.burst(x, p.base, area, (dir * 20.0, 0.0), 8.0, p.scale);
                    }
                }
            }
        }
        self.piles = piles;
    }

    fn spawn(&mut self, dt: f32) {
        for m in self.monitors.clone() {
            let mut n = (m.rect.r - m.rect.l) / m.scale * 0.0095 * self.intensity * dt;
            while self.rng.unit() < n && self.flakes.len() < MAX_FLAKES {
                n -= 1.0;
                // 小さい粒ほど遠くにあるように遅く落とす
                let size = self.rng.unit().powi(2);
                let phase = self.rng.range(0.0, std::f32::consts::TAU);
                let fall = (45.0 + 55.0 * size + self.rng.range(0.0, 15.0)) * m.scale;
                self.flakes.push(Particle {
                    x: self.rng.range(m.rect.l, m.rect.r),
                    y: m.rect.t,
                    r: (0.9 + 1.7 * size) * m.scale,
                    vx: 0.0,
                    vy: fall,
                    fall,
                    phase,
                    scale: m.scale,
                    shape: (phase * 40.0) as u8,
                    landed: 0.0,
                });
            }
        }
    }

    /// 粒を進める。着地したか画面外に出たら false
    fn advance(&mut self, p: &mut Particle, dt: f32, flake: bool) -> bool {
        let before = p.y;
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        if p.vy > 0.0 {
            for pile in &mut self.piles {
                let Some(i) = pile.col(p.x) else { continue };
                if pile.visible[i] && before <= pile.base && p.y >= pile.base - pile.h[i] {
                    let area = std::f32::consts::PI * p.r * p.r;
                    if flake {
                        pile.deposit(p.x, area * FLAKE_GAIN, p.r * 14.0, true);
                        return false;
                    }
                    // 塊は斜面を少し転げてから雪になじむ
                    p.landed += dt;
                    if p.landed >= MELT {
                        pile.deposit(p.x, area, p.r * 4.0, false);
                        return false;
                    }
                    let (l, r) = (i.saturating_sub(2), (i + 2).min(pile.h.len() - 1));
                    let slope = (pile.h[l] - pile.h[r]) / ((r - l).max(1) as f32 * COL);
                    p.vx += slope * 500.0 * p.scale * dt;
                    p.vy = 0.0;
                    p.y = pile.base - pile.h[i];
                    break;
                }
            }
        }
        self.monitors.iter().any(|m| {
            let r = m.rect;
            p.x > r.l - 60.0 && p.x < r.r + 60.0 && p.y < r.b + 10.0 && p.y > r.t - 600.0
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    fn world() -> World {
        let mut w = World::new(7);
        w.set_monitors(vec![Monitor {
            rect: Rect { l: 0.0, t: 0.0, r: 1920.0, b: 1080.0 },
            floor: 1032.0,
            scale: 1.0,
        }]);
        w
    }

    fn window(id: isize, l: f32, t: f32, r: f32, b: f32) -> Window {
        Window { id, rect: Rect { l, t, r, b }, ledge: true, scale: 1.0 }
    }

    fn volume(p: &Pile) -> f32 {
        p.h.iter().sum::<f32>() * COL
    }

    fn run(w: &mut World, secs: f32) {
        for _ in 0..(secs / DT) as usize {
            w.step(DT);
        }
    }

    #[test]
    fn snow_accumulates_and_stays_bounded() {
        let mut w = world();
        run(&mut w, 60.0);
        let one_minute = volume(&w.piles[0]) / 1920.0;
        assert!((3.0..30.0).contains(&one_minute), "1分で平均 {one_minute}px");
        w.intensity = 3.0;
        run(&mut w, 1800.0);
        let p = &w.piles[0];
        assert!(p.h.iter().all(|h| h.is_finite() && *h >= 0.0 && *h <= p.cap * 1.5));
        assert!(volume(p) / 1920.0 < p.cap);
        assert!(w.flakes.len() < MAX_FLAKES);
    }

    #[test]
    fn fallen_snow_piles_up_without_a_flat_top() {
        let mut w = world();
        w.intensity = 0.0;
        w.piles[0].h = w.piles[0].limit.clone();
        let win = window(1, 1200.0, 500.0, 1800.0, 900.0);
        for _ in 0..8 {
            w.set_windows(&[win]);
            let ledge = &mut w.piles[1];
            ledge.h = ledge.limit.clone();
            w.set_windows(&[]);
            run(&mut w, 4.0);
        }
        let p = &w.piles[0];
        let top = p.h.iter().cloned().fold(0.0, f32::max);
        assert!(top > p.cap * 1.6, "頂上 {top}");
        let flat = p.h.iter().filter(|h| top - **h < 0.01).count();
        assert!(flat < 5, "同じ高さで並ぶ列 {flat}");
    }

    #[test]
    fn cursor_digs_and_snow_lands_again() {
        let mut w = world();
        w.intensity = 0.0;
        w.piles[0].h.fill(40.0);
        let before = volume(&w.piles[0]);
        w.sweep((900.0, 1010.0), (960.0, 1010.0), DT);
        let i = w.piles[0].col(930.0).unwrap();
        assert!(w.piles[0].h[i] < 20.0);
        assert!(!w.chunks.is_empty());
        run(&mut w, 5.0);
        assert!(w.chunks.is_empty());
        let after = volume(&w.piles[0]);
        assert!(after < before && after > before * 0.9, "{before} -> {after}");
    }

    #[test]
    fn digging_leaves_a_thin_layer_and_a_steep_slope() {
        let mut w = world();
        w.intensity = 0.0;
        w.piles[0].h.fill(60.0);
        for k in 0..60 {
            let x = 900.0 + k as f32 * 4.0;
            w.sweep((x, 1012.0), (x + 4.0, 1012.0), DT);
            w.step(DT);
        }
        run(&mut w, 1.0);
        let p = &w.piles[0];
        let mid = p.h[p.col(1010.0).unwrap()];
        assert!((8.0..30.0).contains(&mid), "残る層 {mid}");
        let steep = p.h.windows(2).map(|s| (s[0] - s[1]).abs()).fold(0.0, f32::max);
        assert!(steep > COL * 0.7, "斜面 {steep}");
    }

    #[test]
    fn cursor_away_from_snow_does_nothing() {
        let mut w = world();
        w.piles[0].h.fill(20.0);
        w.sweep((100.0, 300.0), (400.0, 500.0), DT);
        assert!(w.chunks.is_empty());
        assert!(w.piles[0].h.iter().all(|h| *h == 20.0));
    }

    #[test]
    fn steep_slopes_collapse() {
        let mut w = world();
        w.intensity = 0.0;
        w.piles[0].h[300] = 60.0;
        run(&mut w, 5.0);
        for s in w.piles[0].h.windows(2) {
            assert!((s[0] - s[1]).abs() < MAX_STEP * 1.2);
        }
    }

    #[test]
    fn window_collects_snow_and_drops_it_when_closed() {
        let mut w = world();
        let win = window(1, 400.0, 500.0, 1200.0, 900.0);
        for _ in 0..60 * 60 {
            w.set_windows(&[win]);
            w.step(DT);
        }
        let ledge = w.piles.iter().find(|p| p.kind == PileKind::Window(1)).unwrap();
        assert!(volume(ledge) > 500.0);
        w.set_windows(&[]);
        assert!(w.piles.iter().all(|p| p.kind == PileKind::Floor));
        assert!(!w.chunks.is_empty());
    }

    #[test]
    fn resizing_left_edge_keeps_snow_in_place() {
        let mut w = world();
        w.set_windows(&[window(1, 400.0, 500.0, 1000.0, 900.0)]);
        let i = w.piles[1].col(900.0).unwrap();
        w.piles[1].h[i] = 9.0;
        w.set_windows(&[window(1, 300.0, 500.0, 1000.0, 900.0)]);
        let near = w.piles[1].h.iter().position(|h| *h == 9.0).unwrap();
        assert!((w.piles[1].x(near) - 900.0).abs() <= COL * 2.0);
        w.set_windows(&[window(1, 600.0, 500.0, 1000.0, 900.0)]);
        let near = w.piles[1].h.iter().position(|h| *h == 9.0).unwrap();
        assert!((w.piles[1].x(near) - 900.0).abs() <= COL * 2.0);
    }

    #[test]
    fn snow_forms_dunes_with_round_shoulders() {
        let mut w = world();
        w.intensity = 3.0;
        let win = window(1, 400.0, 500.0, 1400.0, 900.0);
        for _ in 0..60 * 600 {
            w.set_windows(&[win]);
            w.step(DT);
        }
        let h = &w.piles[1].h;
        let middle = &h[40..h.len() - 40];
        let high = middle.iter().cloned().fold(0.0, f32::max);
        let low = middle.iter().cloned().fold(f32::MAX, f32::min);
        assert!(high - low > 6.0, "起伏 {low}..{high}");
        assert!(h[0] < high * 0.6 && h[8] > low * 0.5, "肩 {} {}", h[0], h[8]);
    }

    #[test]
    fn snow_does_not_cover_front_window_above() {
        let mut w = world();
        let front = window(1, 600.0, 200.0, 900.0, 480.0);
        let back = window(2, 400.0, 500.0, 1200.0, 900.0);
        w.set_windows(&[front, back]);
        let p = w.piles.iter().find(|p| p.kind == PileKind::Window(2)).unwrap();
        assert_eq!(p.ceiling[p.col(700.0).unwrap()], 20.0);
        assert!(p.ceiling[p.col(500.0).unwrap()].is_infinite());
        assert!(p.visible[p.col(700.0).unwrap()]);
    }

    #[test]
    fn front_window_hides_snow_behind() {
        let mut w = world();
        let front = window(1, 600.0, 300.0, 900.0, 800.0);
        let back = window(2, 400.0, 500.0, 1200.0, 900.0);
        w.set_windows(&[front, back]);
        let p = w.piles.iter().find(|p| p.kind == PileKind::Window(2)).unwrap();
        assert!(!p.visible[p.col(700.0).unwrap()]);
        assert!(p.visible[p.col(500.0).unwrap()]);
    }
}
