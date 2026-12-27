//! モニターごとの透明オーバーレイへの描画（Direct2D + DirectComposition）。

use crate::look;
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
    ceiling: Vec<f32>,
    scale: f32,
    built: Instant,
    image: look::Image,
    bitmap: ID2D1Bitmap1,
}

impl Shape {
    fn fits(&self, p: &Pile) -> bool {
        if self.visible != p.visible
            || self.ceiling != p.ceiling
            || self.scale != p.scale || self.h.len() != p.h.len() {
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

            let bitmap = |i: look::Image| {
                ctx.CreateBitmap(
                    D2D_SIZE_U { width: i.width, height: i.height },
                    Some(i.px.as_ptr() as *const _),
                    i.width * 4,
                    &D2D1_BITMAP_PROPERTIES1 {
                        pixelFormat: PIXEL_FORMAT,
                        dpiX: 96.0,
                        dpiY: 96.0,
                        ..Default::default()
                    },
                )
            };
            let sprite = bitmap(look::flakes())?;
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
                self.particle(p, 0, ox, oy, w, h);
            }
            let mut drawn = Ok(());
            for p in &world.piles {
                let right = p.left + p.h.len() as f32 * COL;
                let near = p.base > oy && p.base - p.reach() < oy + h && right > ox && p.left < ox + w;
                if near {
                    drawn = drawn.and(self.pile(p, ox, oy));
                }
            }
            for p in &world.chunks {
                self.particle(p, 1, ox, oy, w, h);
            }
            self.ctx.EndDraw(None, None)?;
            self.ctx.SetTarget(None);
            drawn?;
            s.swapchain.Present(0, DXGI_PRESENT(0)).ok()
        }
    }

    unsafe fn particle(&self, p: &Particle, row: u32, ox: f32, oy: f32, w: f32, h: f32) {
        let r = p.size() * 2.2;
        let (x, y) = (p.x - ox, p.y - oy);
        if x < -r || y < -r || x > w + r || y > h + r {
            return;
        }
        let rect = D2D_RECT_F { left: x - r, top: y - r, right: x + r, bottom: y + r };
        let cell = look::CELL as f32;
        let (sx, sy) = ((p.shape as u32 % look::SHAPES) as f32 * cell, row as f32 * cell);
        let source = D2D_RECT_F { left: sx, top: sy, right: sx + cell, bottom: sy + cell };
        let mode = D2D1_INTERPOLATION_MODE_MULTI_SAMPLE_LINEAR;
        self.ctx.DrawBitmap(&self.sprite, Some(&rect), 1.0, mode, Some(&source), None);
    }

    unsafe fn pile(&self, p: &Pile, ox: f32, oy: f32) -> Result<()> {
        let mut shapes = self.shapes.borrow_mut();
        let k = key(p);
        if !shapes.get(&k).is_some_and(|s| s.fits(p)) {
            let old = shapes.remove(&k);
            shapes.insert(k, self.shape(p, old)?);
        }
        let s = &shapes[&k];
        let (left, bottom) = ((p.left - ox).round(), p.base - oy + s.image.below as f32);
        let rect = D2D_RECT_F { left, top: bottom - s.image.height as f32, right: left + s.image.width as f32, bottom };
        let mode = D2D1_INTERPOLATION_MODE_NEAREST_NEIGHBOR;
        self.ctx.DrawBitmap(&s.bitmap, Some(&rect), 1.0, mode, None, None);
        Ok(())
    }

    /// 積雪を塗り直す。大きさが同じなら変わった列だけを塗る
    unsafe fn shape(&self, p: &Pile, old: Option<Shape>) -> Result<Shape> {
        let (image, reuse) = match old {
            Some(o) if o.h.len() == p.h.len() && o.scale == p.scale => {
                let differs = |&i: &usize| {
                    o.h[i] != p.h[i] || o.visible[i] != p.visible[i] || o.ceiling[i] != p.ceiling[i]
                };
                let first = (0..p.h.len()).find(differs).unwrap_or(0);
                let end = (0..p.h.len()).rev().find(differs).map_or(first, |i| i + 1);
                let mut image = o.image;
                let height = image.height;
                look::repaint(p, &mut image, first..end);
                // 雪の高さに合わせて画像の大きさが変わったら、ビットマップも作り直す
                let same = image.height == height;
                (image, same.then_some(o.bitmap))
            }
            _ => (look::pile(p), None),
        };
        let pixels = image.px.as_ptr() as *const _;
        let bitmap = match reuse {
            Some(bitmap) => {
                bitmap.CopyFromMemory(None, pixels, image.width * 4)?;
                bitmap
            }
            None => self.ctx.CreateBitmap(
                D2D_SIZE_U { width: image.width, height: image.height },
                Some(pixels),
                image.width * 4,
                &D2D1_BITMAP_PROPERTIES1 { pixelFormat: PIXEL_FORMAT, dpiX: 96.0, dpiY: 96.0, ..Default::default() },
            )?,
        };
        Ok(Shape {
            h: p.h.clone(),
            visible: p.visible.clone(),
            ceiling: p.ceiling.clone(),
            scale: p.scale,
            built: Instant::now(),
            image,
            bitmap,
        })
    }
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
