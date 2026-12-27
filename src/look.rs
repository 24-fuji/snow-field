//! 雪の見た目。OSに依存せず、乗算済みBGRAの画像を作る。

use crate::sim::{Pile, PileKind, COL};

/// 雪片の画像1つの一辺(px)
pub const CELL: u32 = 32;
/// 雪片の形の数
pub const SHAPES: u32 = 4;

/// 青みの強い影の色と、輪郭の色（BGR）。明るい面は白
const SHADE: [f32; 3] = [250.0 / 255.0, 237.0 / 255.0, 227.0 / 255.0];
const LINE: [f32; 3] = [245.0 / 255.0, 230.0 / 255.0, 216.0 / 255.0];
/// 舞う雪と、崩れて飛ぶ雪の色（BGR）
const FLAKE: [f32; 3] = [232.0 / 255.0, 197.0 / 255.0, 168.0 / 255.0];
const CHUNK: [f32; 3] = [246.0 / 255.0, 230.0 / 255.0, 217.0 / 255.0];

pub struct Image {
    pub width: u32,
    pub height: u32,
    /// 積もっている面より下に垂れる部分の高さ
    pub below: u32,
    pub px: Vec<u8>,
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 画素ごとに決まった乱数。描き直しても粒がちらつかない
fn grain(x: u32, y: u32) -> f32 {
    let mut h = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    ((h ^ (h >> 15)) & 0xFFFF) as f32 / 65535.0
}

/// 列ごとの影の濃さと、そのうち崩れた斜面による分。峰を越えた所で最も濃く、次の峰へ向けて薄れる
fn shadows(p: &Pile) -> Vec<(f32, f32)> {
    let n = p.limit.len();
    let edge = if p.kind == PileKind::Floor { 1 } else { ((p.cap / COL) as usize).max(1) };
    let mut crests: Vec<f32> = (edge..n.saturating_sub(edge))
        .filter(|&i| p.limit[i - 1] < p.limit[i] && p.limit[i] >= p.limit[i + 1])
        .map(|i| i as f32)
        .collect();
    let typical = 390.0 * p.scale / COL;
    crests.insert(0, crests.first().map_or(-typical * 0.4, |c| (c - typical).min(-1.0)));
    crests.push(crests[crests.len() - 1].max(n as f32) + typical);
    let mut k = 0;
    // 崩れてできた斜面は、右向きを暗く、左向きを明るくする
    let slope = |v: &[f32], i: usize| {
        let (l, r) = (i.saturating_sub(4), (i + 4).min(n - 1));
        (v[l] - v[r]) / ((r - l).max(1) as f32 * COL)
    };
    (0..n)
        .map(|i| {
            let x = i as f32;
            while x >= crests[k + 1] {
                k += 1;
            }
            let t = (x - crests[k]) / (crests[k + 1] - crests[k]);
            let after = 1.0 - smoothstep(0.02, 0.72, t);
            let before = smoothstep(0.90, 1.0, t);
            let dug = slope(&p.h, i) - slope(&p.limit, i) * (p.h[i] / p.limit[i].max(1.0)).min(1.0);
            let dug = dug.signum() * (dug.abs() - 0.15).max(0.0);
            ((after.max(before) + dug * 1.3).clamp(0.0, 1.0), (dug * 1.3).clamp(0.0, 1.0))
        })
        .collect()
}

/// 積雪の画像
pub fn pile(p: &Pile) -> Image {
    let mut image = Image { width: 0, height: 0, below: 0, px: vec![] };
    repaint(p, &mut image, 0..p.h.len());
    image
}

/// 列 `changed` の雪が変わったときに塗り直す。大きさが違えば全体を塗る
pub fn repaint(p: &Pile, image: &mut Image, changed: std::ops::Range<usize>) {
    let n = p.h.len();
    let width = (n as f32 * COL) as usize;
    let hangs = p.kind != PileKind::Floor;
    let below = if hangs { (7.0 * p.scale).ceil() as usize } else { 0 };
    // 高く積もった分は、作り直しが続かないよう段階的に画像を広げる
    let block = p.cap * 0.5;
    let above = ((p.reach() / block).ceil() * block).ceil() as usize + 1;
    let height = above + below;
    let shown = |i: usize| p.visible[i] && p.h[i] > 0.15;

    // 列の段差を均して滑らかに見せる。隠れた列や雪のない列とは混ぜない
    let mut smooth = p.h.clone();
    for _ in 0..3 {
        let from = smooth.clone();
        let near = |i: usize, j: usize| if shown(j) { from[j] } else { from[i] };
        for i in 0..n {
            // 両端は肩の丸みが崩れないようそのまま残す
            if i > 0 && i + 1 < n {
                smooth[i] = (near(i, i - 1) + from[i] * 2.0 + near(i, i + 1)) / 4.0;
            }
        }
    }
    let shadow = shadows(p);
    let cell = p.scale.max(1.0);

    let mut columns = 0..width;
    if (image.width, image.height, image.below) == (width as u32, height as u32, below as u32) {
        // 均しと斜めの影が届く範囲まで広げる
        let reach = 10 + (above as f32 * 1.15 / COL) as usize;
        let step = COL as usize;
        columns = changed.start.saturating_sub(reach) * step..((changed.end + 10) * step).min(width);
        for row in image.px.chunks_exact_mut(width * 4) {
            row[columns.start * 4..columns.end * 4].fill(0);
        }
    } else {
        let px = vec![0; width * height * 4];
        *image = Image { width: width as u32, height: height as u32, below: below as u32, px };
    }
    let px = &mut image.px;
    for x in columns {
        let fx = x as f32 + 0.5;
        let at = fx / COL;
        let i = (at as usize).min(n - 1);
        if !shown(i) {
            continue;
        }
        let side = at - i as f32 - 0.5;
        let j = if side < 0.0 { i.saturating_sub(1) } else { (i + 1).min(n - 1) };
        let j = if shown(j) { j } else { i };
        let top = smooth[i] + (smooth[j] - smooth[i]) * side.abs();

        // 下端は波打たせてウィンドウの縁に少しだけ垂らす。左右の端は丸める
        let hang = if hangs {
            let s = p.scale;
            let wave = 4.2 + 1.5 * (fx / (47.0 * s)).sin() + 0.8 * (fx / (19.0 * s) + 1.0).sin();
            let corner = 5.0 * s;
            let d = (fx.min(width as f32 - fx) / corner).min(1.0);
            let round = corner * (1.0 - (1.0 - (1.0 - d).powi(2)).sqrt());
            (wave * s - round) * (top / (6.0 * s)).min(1.0)
        } else {
            0.0
        };

        // y は積もっている面からの高さ
        let ceiling = p.ceiling[i].min(above as f32);
        let first = -(hang.max(0.0).ceil() as i32);
        let last = top.min(ceiling).ceil() as i32;
        for y in first..last {
            let depth = top - y as f32;
            let under = y as f32 + 1.0 + hang;
            let cover = depth.min(1.0) * under.clamp(0.0, 1.0);
            if cover <= 0.0 {
                continue;
            }
            // 光は左上から。影の境目は峰から左下へ伸びる
            let col = ((fx + depth * 1.15) / COL) as usize;
            let foot = 0.45 * (1.0 - under / (14.0 * p.scale)).max(0.0);
            let cast = shadow[col.min(n - 1)].0.max(shadow[i].1);
            let dark = (cast * 0.70).max(foot) + 0.10;
            let row = (y + below as i32) as u32;
            let (gx, gy) = ((fx / cell) as u32, (row as f32 / cell) as u32);
            let noise = grain(gx, gy) * 0.6 + grain(gx / 2, gy / 2 + 9999) * 0.4;
            let dark = (dark + (noise - 0.5) * 1.1 * smoothstep(0.05, 0.35, dark)).clamp(0.0, 1.0);
            let line = (1.0 + p.scale * 0.6 - depth).clamp(0.0, 1.0) * 0.75;

            let o = ((height - 1 - row as usize) * width + x) * 4;
            for c in 0..3 {
                let snow = 1.0 + (SHADE[c] - 1.0) * dark;
                px[o + c] = ((snow + (LINE[c] - snow) * line) * cover * 255.0) as u8;
            }
            px[o + 3] = (cover * 255.0) as u8;
        }
    }
}

/// 雪片の画像を並べたもの。横に形、上段が舞う雪、下段が崩れた雪
pub fn flakes() -> Image {
    // 2つの円をつないだいびつな小片: (dx, dy, 太い側, 細い側)
    const FORMS: [(f32, f32, f32, f32); SHAPES as usize] =
        [(2.3, 1.1, 3.6, 2.6), (-0.9, 2.5, 3.3, 2.6), (2.2, -1.9, 3.1, 2.7), (0.7, 1.1, 3.7, 3.2)];
    let (width, height) = (CELL * SHAPES, CELL * 2);
    let mut px = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let (dx, dy, a, b) = FORMS[(x / CELL) as usize];
            // 形は一辺16の升目で定義する
            let at = |i: u32| ((i % CELL) as f32 + 0.5) * 16.0 / CELL as f32 - 8.0;
            let (u, v) = (at(x), at(y));
            // 崩れた塊は丸みを強める
            let (dx, dy, b) = if y < CELL { (dx, dy, b) } else { (dx * 0.6, dy * 0.6, b * 1.15) };
            let d = ((u + dx).hypot(v + dy) - a).min((u - dx).hypot(v - dy) - b);
            let alpha = (0.5 - d / 1.2).clamp(0.0, 1.0);
            let tint = if y < CELL { FLAKE } else { CHUNK };
            px.extend(tint.map(|t| (t * alpha * 255.0) as u8));
            px.push((alpha * 255.0) as u8);
        }
    }
    Image { width, height, below: 0, px }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{Monitor, Rect, World};

    #[test]
    fn partial_repaint_matches_full_paint() {
        let mut w = World::new(3);
        let rect = Rect { l: 0.0, t: 0.0, r: 1500.0, b: 900.0 };
        w.set_monitors(vec![Monitor { rect, floor: 860.0, scale: 1.0 }]);
        let p = &mut w.piles[0];
        p.h = p.limit.clone();
        let mut image = pile(p);
        p.h[240..275].fill(12.0);
        repaint(p, &mut image, 240..275);
        assert!(image.px == pile(p).px);

        // 普段の高さを超えても頂上まで描き、低くなれば元の大きさに戻る
        let usual = image.height;
        p.h[240..275].fill(300.0);
        repaint(p, &mut image, 240..275);
        assert!(image.height > 300 && image.px == pile(p).px);
        let x = (257.5 * COL) as usize;
        let row = image.height as usize - 299;
        assert!(image.px[(row * image.width as usize + x) * 4 + 3] > 0);
        p.h[240..275].fill(12.0);
        repaint(p, &mut image, 240..275);
        assert!(image.height == usual && image.px == pile(p).px);
    }
}
