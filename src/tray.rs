//! タスクトレイのアイコンとメニュー。メニュー表示中も雪が止まらないよう専用スレッドで動かす。

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use windows::core::{w, Result, PCWSTR};
use windows::Win32::Foundation::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Shell::*;
use windows::Win32::UI::WindowsAndMessaging::*;

pub static SNOWING: AtomicBool = AtomicBool::new(true);
pub static ON_WINDOWS: AtomicBool = AtomicBool::new(true);
/// 0: 弱 1: 普通 2: 強
pub static LEVEL: AtomicU32 = AtomicU32::new(1);
pub static CLEAR: AtomicBool = AtomicBool::new(false);
pub static REBUILD: AtomicBool = AtomicBool::new(false);
pub static QUIT: AtomicBool = AtomicBool::new(false);

static TASKBAR_CREATED: AtomicU32 = AtomicU32::new(0);
const WM_TRAY: u32 = WM_APP + 1;

const ID_SNOW: usize = 1;
const ID_WINDOWS: usize = 2;
const ID_CLEAR: usize = 3;
const ID_QUIT: usize = 4;
const ID_LEVEL: usize = 10;

/// 終了が選ばれるまで戻らない
pub fn run() -> Result<()> {
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = w!("SnowFieldTray");
        RegisterClassW(&WNDCLASSW {
            lpfnWndProc: Some(proc),
            hInstance: instance.into(),
            lpszClassName: class,
            ..Default::default()
        });
        TASKBAR_CREATED.store(RegisterWindowMessageW(w!("TaskbarCreated")), Relaxed);
        // 画面構成の変更通知を受け取るため、メッセージ専用ではなく非表示の通常ウィンドウにする
        let hwnd = CreateWindowExW(
            WS_EX_TOOLWINDOW,
            class,
            w!("snow-field"),
            WS_POPUP,
            0,
            0,
            0,
            0,
            None,
            None,
            Some(instance.into()),
            None,
        )?;
        let mut data = icon_data(hwnd)?;
        add_icon(&data);
        let mut msg = MSG::default();
        while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
            if msg.message == WM_APP {
                // エクスプローラーの再起動後にアイコンを戻す
                add_icon(&data);
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        data.uFlags = NOTIFY_ICON_DATA_FLAGS(0);
        let _ = Shell_NotifyIconW(NIM_DELETE, &data);
    }
    Ok(())
}

unsafe fn add_icon(data: &NOTIFYICONDATAW) {
    let _ = Shell_NotifyIconW(NIM_ADD, data);
}

unsafe fn icon_data(hwnd: HWND) -> Result<NOTIFYICONDATAW> {
    let mut data = NOTIFYICONDATAW {
        cbSize: size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: hwnd,
        uID: 1,
        uFlags: NIF_ICON | NIF_MESSAGE | NIF_TIP,
        uCallbackMessage: WM_TRAY,
        hIcon: snow_icon()?,
        ..Default::default()
    };
    for (d, s) in data.szTip.iter_mut().zip("snow-field（クリックでメニュー）".encode_utf16()) {
        *d = s;
    }
    Ok(data)
}

/// 青い丸に白い六花のアイコンを作る
unsafe fn snow_icon() -> Result<HICON> {
    const N: i32 = 32;
    let mut bgra = Vec::with_capacity((N * N * 4) as usize);
    for y in 0..N {
        for x in 0..N {
            let (dx, dy) = (x as f32 - 15.5, y as f32 - 15.5);
            let d = dx.hypot(dy);
            let arm = (0..3).any(|k| {
                let (s, c) = (k as f32 * std::f32::consts::PI / 3.0).sin_cos();
                (dx * c - dy * s).abs() < 1.5 && d < 12.0
            });
            let a = ((16.0 - d) * 255.0).clamp(0.0, 255.0) as u8;
            bgra.extend(if arm { [255, 255, 255, a] } else { [214, 132, 56, a] });
        }
    }
    let mask = [0u8; (N * N / 8) as usize];
    CreateIcon(None, N, N, 1, 32, mask.as_ptr(), bgra.as_ptr())
}

fn toggle(flag: &AtomicBool) {
    flag.fetch_xor(true, Relaxed);
}

unsafe fn menu(hwnd: HWND) -> Result<()> {
    let menu = CreatePopupMenu()?;
    let item = |id: usize, checked: bool, text: PCWSTR| {
        let check = if checked { MF_CHECKED } else { MF_UNCHECKED };
        AppendMenuW(menu, MF_STRING | check, id, text)
    };
    let level = LEVEL.load(Relaxed) as usize;
    item(ID_SNOW, SNOWING.load(Relaxed), w!("雪を降らせる"))?;
    item(ID_WINDOWS, ON_WINDOWS.load(Relaxed), w!("ウィンドウの上にも積もらせる"))?;
    AppendMenuW(menu, MF_SEPARATOR, 0, None)?;
    for (i, text) in [w!("降雪量: 弱"), w!("降雪量: 普通"), w!("降雪量: 強")].into_iter().enumerate() {
        item(ID_LEVEL + i, level == i, text)?;
    }
    AppendMenuW(menu, MF_SEPARATOR, 0, None)?;
    item(ID_CLEAR, false, w!("積もった雪を消す"))?;
    item(ID_QUIT, false, w!("終了"))?;

    let mut at = POINT::default();
    GetCursorPos(&mut at)?;
    // メニューの外をクリックしたときに閉じるために必要
    let _ = SetForegroundWindow(hwnd);
    let id = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_NONOTIFY | TPM_RIGHTBUTTON, at.x, at.y, None, hwnd, None);
    match id.0 as usize {
        ID_SNOW => toggle(&SNOWING),
        ID_WINDOWS => toggle(&ON_WINDOWS),
        ID_CLEAR => CLEAR.store(true, Relaxed),
        ID_QUIT => DestroyWindow(hwnd)?,
        n @ 10..=12 => LEVEL.store((n - ID_LEVEL) as u32, Relaxed),
        _ => {}
    }
    DestroyMenu(menu)
}

unsafe extern "system" fn proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    match msg {
        WM_TRAY if matches!(lp.0 as u32, WM_RBUTTONUP | WM_LBUTTONUP) => {
            let _ = menu(hwnd);
        }
        WM_DISPLAYCHANGE | WM_SETTINGCHANGE | WM_DPICHANGED => REBUILD.store(true, Relaxed),
        WM_DESTROY => {
            QUIT.store(true, Relaxed);
            PostQuitMessage(0);
        }
        m if m != 0 && m == TASKBAR_CREATED.load(Relaxed) => {
            let _ = PostMessageW(Some(hwnd), WM_APP, WPARAM(0), LPARAM(0));
        }
        _ => return DefWindowProcW(hwnd, msg, wp, lp),
    }
    LRESULT(0)
}
