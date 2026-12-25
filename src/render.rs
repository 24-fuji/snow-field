//! モニターごとの透明オーバーレイへの描画（Direct2D + DirectComposition）。

use crate::sim::{Particle, Pile, PileKind, World, COL};
use std::cell::RefCell;
use std::collections::HashMap;
use std::time::{Duration, Instant};
use windows::core::{Interface, Result};
use windows::Win32::Foundation::{HMODULE, HWND};
use windows::Win32::Graphics::Direct2D::Common::*;
use windows::Win32::Graphics::Direct2D::*;
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE, D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::DirectComposition::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;

const SPRITE: u32 = 32;

/// 全モニター共通のGPUリソース
pub struct Gpu {
    d3d: ID3D11Device,
    dxgi: IDXGIDevice,
    factory: IDXGIFactory2,
    comp: IDCompositionDevice,
    ctx: ID2D1DeviceContext,
    sprite: ID2D1Bitmap1,
    shapes: RefCell<HashMap<ShapeKey, Shape>>,
}

/// 床は種類が同じなので左端の位置でも区別する
type ShapeKey = (PileKind, i32);

/// 積雪を塗った画像。形が変わるまで使い回す
struct Shape {
    h: Vec<f32>,
    visible: Vec<bool>,
    scale: f32,
    built: Instant,
    width: u32,
    height: u32,
    bitmap: ID2D1Bitmap1,
}

impl Shape {
    fn fits(&self, p: &Pile) -> bool {
        if self.visible != p.visible || self.scale != p.scale || self.h.len() != p.h.len() {
            return false;
        }
        // 雪片が載った程度の変化は少し遅らせてまとめて反映する
        let diff = self.h.iter().zip(&p.h).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        diff < 0.05 || (diff < 2.0 * p.scale && self.built.elapsed() < Duration::from_millis(120))
    }
}

fn key(p: &Pile) -> ShapeKey {
    (p.kind, if p.kind == PileKind::Floor { p.left as i32 } else { 0 })
}

/// 1つのウィンドウに対応する描画先
pub struct Surface {
    swapchain: IDXGISwapChain1,
    target: ID2D1Bitmap1,
    _comp_target: IDCompositionTarget,
    _visual: IDCompositionVisual,
}

fn color(r: f32, g: f32, b: f32, a: f32) -> D2D1_COLOR_F {
    D2D1_COLOR_F { r, g, b, a }
}

const PIXEL_FORMAT: D2D1_PIXEL_FORMAT =
    D2D1_PIXEL_FORMAT { format: DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED };

impl Gpu {
    pub fn new() -> Result<Self> {
        unsafe {
            let create = |driver: D3D_DRIVER_TYPE| {
                let mut device = None;
                D3D11CreateDevice(
                    None,
                    driver,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    None,
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    None,
                )
                .map(|_| device.unwrap())
            };
            let d3d: ID3D11Device = create(D3D_DRIVER_TYPE_HARDWARE).or_else(|_| create(D3D_DRIVER_TYPE_WARP))?;
            let dxgi: IDXGIDevice = d3d.cast()?;
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let comp: IDCompositionDevice = DCompositionCreateDevice(&dxgi)?;
            let ctx = D2D1CreateDevice(&dxgi, None)?.CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE)?;

            let sprite = ctx.CreateBitmap(
                D2D_SIZE_U { width: SPRITE, height: SPRITE },
                Some(sprite_pixels().as_ptr() as *const _),
                SPRITE * 4,
                &D2D1_BITMAP_PROPERTIES1 { pixelFormat: PIXEL_FORMAT, dpiX: 96.0, dpiY: 96.0, ..Default::default() },
            )?;
            Ok(Gpu { d3d, dxgi, factory, comp, ctx, sprite, shapes: Default::default() })
        }
    }

    pub fn surface(&self, hwnd: HWND, width: u32, height: u32) -> Result<Surface> {
        unsafe {
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                Scaling: DXGI_SCALING_STRETCH,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
                AlphaMode: DXGI_ALPHA_MODE_PREMULTIPLIED,
                ..Default::default()
            };
            let swapchain = self.factory.CreateSwapChainForComposition(&self.d3d, &desc, None)?;
            let back: IDXGISurface = swapchain.GetBuffer(0)?;
            let props = D2D1_BITMAP_PROPERTIES1 {
                pixelFormat: PIXEL_FORMAT,
                dpiX: 96.0,
                dpiY: 96.0,
                bitmapOptions: D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
                ..Default::default()
            };
            let target = self.ctx.CreateBitmapFromDxgiSurface(&back, Some(&props))?;
            let comp_target = self.comp.CreateTargetForHwnd(hwnd, true)?;
            let visual = self.comp.CreateVisual()?;
            visual.SetContent(&swapchain)?;
            comp_target.SetRoot(&visual)?;
            self.comp.Commit()?;
            Ok(Surface { swapchain, target, _comp_target: comp_target, _visual: visual })
        }
    }

    pub fn lost(&self) -> bool {
        unsafe { self.d3d.GetDeviceRemovedReason().is_err() }
    }

    /// (ox, oy) を左上とする範囲を描く
    pub fn draw(&self, s: &Surface, world: &World, ox: f32, oy: f32, w: f32, h: f32) -> Result<()> {
        unsafe {
            self.shapes.borrow_mut().retain(|k, _| world.piles.iter().any(|p| key(p) == *k));
            self.ctx.SetTarget(&s.target);
            self.ctx.BeginDraw();
            self.ctx.Clear(Some(&color(0.0, 0.0, 0.0, 0.0)));
            for p in &world.flakes {
                self.particle(p, ox, oy, w, h);
            }
            let mut drawn = Ok(());
            for p in &world.piles {
                let right = p.left + p.h.len() as f32 * COL;
                let near = p.base > oy && p.base - p.cap * 1.5 < oy + h && right > ox && p.left < ox + w;
                if near {
                    drawn = drawn.and(self.pile(p, ox, oy));
                }
            }
            for p in &world.chunks {
                self.particle(p, ox, oy, w, h);
            }
            self.ctx.EndDraw(None, None)?;
            self.ctx.SetTarget(None);
            drawn?;
            s.swapchain.Present(0, DXGI_PRESENT(0)).ok()
        }
    }

    unsafe fn particle(&self, p: &Particle, ox: f32, oy: f32, w: f32, h: f32) {
        // スプライトは縁の影を含むので、雪片の半径より大きく置く
        let r = p.r * 1.6;
        let (x, y) = (p.x - ox, p.y - oy);
        if x < -r || y < -r || x > w + r || y > h + r {
            return;
        }
        let rect = D2D_RECT_F { left: x - r, top: y - r, right: x + r, bottom: y + r };
        let mode = D2D1_INTERPOLATION_MODE_LINEAR;
        self.ctx.DrawBitmap(&self.sprite, Some(&rect), 1.0, mode, None, None);
    }

    unsafe fn pile(&self, p: &Pile, ox: f32, oy: f32) -> Result<()> {
        let mut shapes = self.shapes.borrow_mut();
        let k = key(p);
        if !shapes.get(&k).is_some_and(|s| s.fits(p)) {
            let old = shapes.remove(&k);
            shapes.insert(k, self.shape(p, old)?);
        }
        let s = &shapes[&k];
        let (left, bottom) = ((p.left - ox).round(), p.base - oy);
        let rect = D2D_RECT_F { left, top: bottom - s.height as f32, right: left + s.width as f32, bottom };
        let mode = D2D1_INTERPOLATION_MODE_NEAREST_NEIGHBOR;
        self.ctx.DrawBitmap(&s.bitmap, Some(&rect), 1.0, mode, None, None);
        Ok(())
    }

    /// 積雪を塗り直す。大きさが同じなら前の画像を再利用する
    unsafe fn shape(&self, p: &Pile, old: Option<Shape>) -> Result<Shape> {
        let (width, height, px) = pile_pixels(p);
        let bitmap = match old {
            Some(o) if (o.width, o.height) == (width, height) => {
                o.bitmap.CopyFromMemory(None, px.as_ptr() as *const _, width * 4)?;
                o.bitmap
            }
            _ => self.ctx.CreateBitmap(
                D2D_SIZE_U { width, height },
                Some(px.as_ptr() as *const _),
                width * 4,
                &D2D1_BITMAP_PROPERTIES1 { pixelFormat: PIXEL_FORMAT, dpiX: 96.0, dpiY: 96.0, ..Default::default() },
            )?,
        };
        let (h, visible) = (p.h.clone(), p.visible.clone());
        Ok(Shape { h, visible, scale: p.scale, built: Instant::now(), width, height, bitmap })
    }
}

/// 積雪の画像（乗算済みBGRA）。下端が積もっている面にあたる
fn pile_pixels(p: &Pile) -> (u32, u32, Vec<u8>) {
    let n = p.h.len();
    let width = (n as f32 * COL) as usize;
    let height = (p.cap * 1.5).ceil() as usize + 1;
    let shown = |i: usize| p.visible[i] && p.h[i] > 0.15;
    // 列の段差を均して滑らかに見せる
    let near = |i: usize, j: usize| if shown(j) { p.h[j] } else { p.h[i] };
    let smooth: Vec<f32> = (0..n)
        .map(|i| (near(i, i.saturating_sub(1)) + p.h[i] * 2.0 + near(i, (i + 1).min(n - 1))) / 4.0)
        .collect();

    let mut px = vec![0u8; width * height * 4];
    for x in 0..width {
        let at = (x as f32 + 0.5) / COL;
        let i = (at as usize).min(n - 1);
        if !shown(i) {
            continue;
        }
        let side = at - i as f32 - 0.5;
        let j = if side < 0.0 { i.saturating_sub(1) } else { (i + 1).min(n - 1) };
        let j = if shown(j) { j } else { i };
        let top = smooth[i] + (smooth[j] - smooth[i]) * side.abs();
        for above in 0..(top.ceil() as usize).min(height) {
            let depth = top - above as f32;
            let cover = depth.min(1.0) * 0.98;
            // 上ほど白く、下ほど青く。白い背景でも形が分かるよう表面に薄い線を入れる
            let shade = 1.0 - (above as f32 / (p.cap * 0.7)).min(1.0);
            let edge = (1.0 + p.scale - depth).clamp(0.0, 1.0) * 0.55;
            let o = ((height - 1 - above) * width + x) * 4;
            for (c, (deep, line)) in [(0.95, 0.80), (0.87, 0.66), (0.80, 0.55)].into_iter().enumerate() {
                let snow = 1.0 + (deep - 1.0) * shade;
                px[o + c] = ((snow + (line - snow) * edge) * cover * 255.0) as u8;
            }
            px[o + 3] = (cover * 255.0) as u8;
        }
    }
    (width as u32, height as u32, px)
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // 溜まった解放処理を済ませる
        unsafe {
            if let Ok(ctx) = self.d3d.GetImmediateContext() {
                ctx.ClearState();
                ctx.Flush();
            }
        }
        let _ = &self.dxgi;
    }
}

/// 白い粒と、白い背景でも見えるようにする青みがかった影（乗算済みBGRA）
fn sprite_pixels() -> Vec<u8> {
    let c = (SPRITE as f32 - 1.0) / 2.0;
    let mut px = Vec::with_capacity((SPRITE * SPRITE * 4) as usize);
    for y in 0..SPRITE {
        for x in 0..SPRITE {
            let d = (x as f32 - c).hypot(y as f32 - c) / (SPRITE as f32 / 2.0);
            let white = ((0.72 - d) / 0.18).clamp(0.0, 1.0) * 0.96;
            let halo = ((1.0 - d) / 0.4).clamp(0.0, 1.0) * 0.38 * (1.0 - white);
            for tint in [0.70, 0.56, 0.45] {
                px.push(((white + halo * tint) * 255.0) as u8);
            }
            px.push(((white + halo) * 255.0) as u8);
        }
    }
    px
}
