//! オーバーレイウィンドウの管理とメインループ。

use crate::render::{Gpu, Surface};
use crate::sim::{Monitor, Rect, Window, World};
use crate::tray;
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};
use windows::core::{w, Result, BOOL};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Dwm::*;
use windows::Win32::Graphics::Gdi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::CreateMutexW;
use windows::Win32::UI::HiDpi::*;
use windows::Win32::UI::WindowsAndMessaging::*;

pub fn main() {
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        // ハンドルは終了まで保持され、二重起動を防ぐ
        let _mutex = CreateMutexW(None, false, w!("Local\\snow-field"));
        if GetLastError() == ERROR_ALREADY_EXISTS {
            let text = w!("すでに起動しています。\nタスクトレイの雪のアイコンから操作できます。");
            MessageBoxW(None, text, w!("snow-field"), MB_ICONINFORMATION);
            return;
        }
    }
    let ui = std::thread::spawn(|| {
        if tray::run().is_err() {
            tray::QUIT.store(true, Relaxed);
        }
    });
    if let Err(e) = run() {
        let text = windows::core::HSTRING::from(format!("雪を表示できませんでした。\n{e}"));
        unsafe { MessageBoxW(None, &text, w!("snow-field"), MB_ICONERROR) };
        std::process::exit(1);
    }
    let _ = ui.join();
}

struct Overlay {
    hwnd: HWND,
    rect: RECT,
    work: RECT,
    scale: f32,
    surface: Option<Surface>,
    shown: bool,
}

impl Drop for Overlay {
    fn drop(&mut self) {
        self.surface = None;
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

struct TopWindow {
    rect: RECT,
    window: Window,
    foreground: bool,
    caption: bool,
}

fn run() -> Result<()> {
    unsafe {
        RegisterClassW(&WNDCLASSW {
            lpfnWndProc: Some(overlay_proc),
            hInstance: GetModuleHandleW(None)?.into(),
            lpszClassName: w!("SnowFieldOverlay"),
            ..Default::default()
        });
    }
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.subsec_nanos());
    let mut world = World::new(seed);
    let mut gpu = Gpu::new()?;
    let mut overlays = build(&gpu, &mut world)?;
    let mut last = Instant::now();
    let mut raised = Instant::now();
    let mut cursor = cursor_pos();
    let mut failures = 0;
    let mut windows = top_windows();
    let (mut scanned, mut moved) = (Instant::now(), Instant::now());

    #[cfg(debug_assertions)]
    let started = Instant::now();
    #[cfg(debug_assertions)]
    let mut prefill = std::env::var("SNOW_PREFILL").ok().and_then(|v| v.parse::<f32>().ok());

    while !tray::QUIT.load(Relaxed) {
        pump();
        if tray::REBUILD.swap(false, Relaxed) && layout_changed(&overlays) {
            overlays.clear();
            overlays = build(&gpu, &mut world)?;
        }
        if tray::CLEAR.swap(false, Relaxed) {
            world.clear();
        }

        // 動いているウィンドウがある間は毎フレーム、なければ間引いて調べる
        if moved.elapsed() < Duration::from_secs(1) || scanned.elapsed() > Duration::from_millis(60) {
            scanned = Instant::now();
            let now = top_windows();
            if !now.iter().map(|w| w.window).eq(windows.iter().map(|w| w.window)) {
                moved = scanned;
            }
            windows = now;
        }
        for o in &mut overlays {
            let covered = windows.iter().any(|w| w.foreground && is_fullscreen(w, o));
            if covered == o.shown {
                o.shown = !covered;
                unsafe {
                    let _ = ShowWindow(o.hwnd, if o.shown { SW_SHOWNOACTIVATE } else { SW_HIDE });
                }
            }
        }
        if overlays.iter().all(|o| !o.shown) {
            // 全画面のゲームや動画の間は休む
            std::thread::sleep(Duration::from_millis(250));
            last = Instant::now();
            cursor = cursor_pos();
            continue;
        }

        let dt = last.elapsed().as_secs_f32().min(0.05);
        last = Instant::now();
        let level = [0.4, 1.0, 2.5][tray::LEVEL.load(Relaxed).min(2) as usize];
        world.intensity = if tray::SNOWING.load(Relaxed) { level } else { 0.0 };

        let on_windows = tray::ON_WINDOWS.load(Relaxed);
        let list: Vec<Window> =
            windows.iter().map(|w| Window { ledge: w.window.ledge && on_windows, ..w.window }).collect();
        world.set_windows(&list);

        #[cfg(debug_assertions)]
        if let Some(depth) = prefill.take() {
            for p in &mut world.piles {
                let (depth, len) = (depth.min(p.cap), p.h.len());
                for (i, h) in p.h.iter_mut().enumerate() {
                    *h = depth * (0.8 + 0.2 * (i as f32 * 0.03).sin()) * if i == 0 || i + 1 == len { 0.0 } else { 1.0 };
                }
            }
        }

        let now = cursor_pos();
        #[cfg(debug_assertions)]
        let now = debug_cursor(started.elapsed().as_secs_f32()).unwrap_or(now);
        world.sweep(cursor, now, dt);
        cursor = now;
        world.step(dt);

        for o in overlays.iter().filter(|o| o.shown) {
            let r = o.rect;
            let (w, h) = ((r.right - r.left) as f32, (r.bottom - r.top) as f32);
            if let Some(s) = &o.surface {
                if let Err(e) = gpu.draw(s, &world, r.left as f32, r.top as f32, w, h) {
                    failures += 1;
                    if failures > 5 {
                        return Err(e);
                    }
                    if gpu.lost() {
                        tray::REBUILD.store(false, Relaxed);
                        break;
                    }
                } else {
                    failures = 0;
                }
            }
        }
        if gpu.lost() {
            // ドライバー更新やスリープ復帰でGPUが失われたら作り直す
            std::thread::sleep(Duration::from_millis(500));
            overlays.clear();
            gpu = Gpu::new()?;
            overlays = build(&gpu, &mut world)?;
        }

        if raised.elapsed() > Duration::from_secs(2) {
            raised = Instant::now();
            let flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOSENDCHANGING;
            for o in overlays.iter().filter(|o| o.shown) {
                unsafe {
                    let _ = SetWindowPos(o.hwnd, Some(HWND_TOPMOST), 0, 0, 0, 0, flags);
                }
            }
        }

        // 画面更新に合わせる。待たずに戻る環境では自分で間隔を空ける
        // 高リフレッシュレートの画面では1回おきにして負荷を抑える
        unsafe {
            let _ = DwmFlush();
            if last.elapsed() < Duration::from_millis(11) {
                let _ = DwmFlush();
            }
        }
        let spent = last.elapsed();
        if spent < Duration::from_millis(6) {
            std::thread::sleep(Duration::from_millis(14) - spent);
        }
    }
    Ok(())
}

fn cursor_pos() -> (f32, f32) {
    let mut p = POINT::default();
    unsafe {
        let _ = GetCursorPos(&mut p);
    }
    (p.x as f32, p.y as f32)
}

/// SNOW_CURSOR="左,上,右,下" の範囲を往復する仮のカーソル（動作確認用）
#[cfg(debug_assertions)]
fn debug_cursor(t: f32) -> Option<(f32, f32)> {
    let v: Vec<f32> = std::env::var("SNOW_CURSOR").ok()?.split(',').filter_map(|s| s.parse().ok()).collect();
    let [l, top, r, b] = v[..] else { return None };
    let k = (t * 1.6).sin() * 0.5 + 0.5;
    Some((l + (r - l) * k, top + (b - top) * ((t * 2.3).cos() * 0.5 + 0.5)))
}

fn pump() {
    let mut msg = MSG::default();
    unsafe {
        while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

unsafe extern "system" fn overlay_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    match msg {
        WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

fn monitors() -> Vec<(RECT, RECT, f32)> {
    unsafe extern "system" fn each(m: HMONITOR, _: HDC, _: *mut RECT, out: LPARAM) -> BOOL {
        let out = &mut *(out.0 as *mut Vec<(RECT, RECT, f32)>);
        let mut info = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
        if GetMonitorInfoW(m, &mut info).as_bool() {
            let (mut dx, mut dy) = (96, 96);
            let _ = GetDpiForMonitor(m, MDT_EFFECTIVE_DPI, &mut dx, &mut dy);
            out.push((info.rcMonitor, info.rcWork, dx as f32 / 96.0));
        }
        true.into()
    }
    let mut out = Vec::new();
    unsafe {
        let _ = EnumDisplayMonitors(None, None, Some(each), LPARAM(&mut out as *mut _ as isize));
    }
    out
}

fn layout_changed(overlays: &[Overlay]) -> bool {
    let now = monitors();
    now.len() != overlays.len() || !now.iter().zip(overlays).all(|(m, o)| *m == (o.rect, o.work, o.scale))
}

fn to_rect(r: RECT) -> Rect {
    Rect { l: r.left as f32, t: r.top as f32, r: r.right as f32, b: r.bottom as f32 }
}

fn build(gpu: &Gpu, world: &mut World) -> Result<Vec<Overlay>> {
    let mut overlays = Vec::new();
    for (rect, work, scale) in monitors() {
        let (w, h) = (rect.right - rect.left, rect.bottom - rect.top);
        unsafe {
            let hwnd = CreateWindowExW(
                WS_EX_NOREDIRECTIONBITMAP
                    | WS_EX_LAYERED
                    | WS_EX_TRANSPARENT
                    | WS_EX_TOPMOST
                    | WS_EX_TOOLWINDOW
                    | WS_EX_NOACTIVATE,
                w!("SnowFieldOverlay"),
                w!("snow-field"),
                WS_POPUP,
                rect.left,
                rect.top,
                w,
                h,
                None,
                None,
                Some(GetModuleHandleW(None)?.into()),
                None,
            )?;
            let mut overlay = Overlay { hwnd, rect, work, scale, surface: None, shown: true };
            SetLayeredWindowAttributes(hwnd, COLORREF(0), 255, LWA_ALPHA)?;
            overlay.surface = Some(gpu.surface(hwnd, w as u32, h as u32)?);
            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            overlays.push(overlay);
        }
    }
    world.set_monitors(
        overlays
            .iter()
            .map(|o| Monitor { rect: to_rect(o.rect), floor: o.work.bottom as f32, scale: o.scale })
            .collect(),
    );
    Ok(overlays)
}

fn is_fullscreen(w: &TopWindow, o: &Overlay) -> bool {
    let (a, m) = (w.rect, o.rect);
    let covers = a.left <= m.left && a.top <= m.top && a.right >= m.right && a.bottom >= m.bottom;
    // タスクバーを自動的に隠す設定では、最大化しただけでも画面全体を覆う
    covers && (o.work != o.rect || !w.caption)
}

/// 見えているウィンドウを手前から順に返す
fn top_windows() -> Vec<TopWindow> {
    unsafe extern "system" fn each(hwnd: HWND, out: LPARAM) -> BOOL {
        let out = &mut *(out.0 as *mut Vec<TopWindow>);
        if let Some(w) = inspect(hwnd) {
            out.push(w);
        }
        true.into()
    }
    let mut out = Vec::new();
    unsafe {
        let _ = EnumWindows(Some(each), LPARAM(&mut out as *mut _ as isize));
    }
    out
}

unsafe fn inspect(hwnd: HWND) -> Option<TopWindow> {
    if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
        return None;
    }
    let ex = WINDOW_EX_STYLE(GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32);
    if ex.contains(WS_EX_TRANSPARENT) {
        return None;
    }
    let mut cloaked = 0u32;
    let _ = DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, &mut cloaked as *mut _ as *mut _, 4);
    if cloaked != 0 {
        return None;
    }
    let mut class = [0u16; 32];
    let n = GetClassNameW(hwnd, &mut class) as usize;
    let class = String::from_utf16_lossy(&class[..n]);
    if matches!(class.as_str(), "Progman" | "WorkerW") {
        return None;
    }
    // 影を含まない見た目どおりの枠
    let mut rect = RECT::default();
    let size = size_of::<RECT>() as u32;
    DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, &mut rect as *mut _ as *mut _, size).ok()?;
    let (width, height) = (rect.right - rect.left, rect.bottom - rect.top);
    if width <= 0 || height <= 0 {
        return None;
    }
    let scale = GetDpiForWindow(hwnd).max(96) as f32 / 96.0;
    let mut info = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
    let _ = GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut info);
    let ledge = !ex.contains(WS_EX_TOOLWINDOW)
        && !matches!(class.as_str(), "Shell_TrayWnd" | "Shell_SecondaryTrayWnd")
        && !IsZoomed(hwnd).as_bool()
        && GetWindowTextLengthW(hwnd) > 0
        && width as f32 >= 160.0 * scale
        && height as f32 >= 60.0 * scale
        && rect.top as f32 >= info.rcMonitor.top as f32 + 8.0 * scale;
    let style = WINDOW_STYLE(GetWindowLongPtrW(hwnd, GWL_STYLE) as u32);
    Some(TopWindow {
        rect,
        window: Window { id: hwnd.0 as isize, rect: to_rect(rect), ledge, scale },
        foreground: GetForegroundWindow() == hwnd,
        caption: style.contains(WS_CAPTION),
    })
}
