#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

#[cfg_attr(not(windows), allow(dead_code))]
mod look;
#[cfg_attr(not(windows), allow(dead_code))]
mod sim;

#[cfg(windows)]
mod app;
#[cfg(windows)]
mod render;
#[cfg(windows)]
mod tray;

#[cfg(windows)]
fn main() {
    app::main();
}

#[cfg(not(windows))]
fn main() {
    eprintln!("snow-field は Windows 専用です（x86_64-pc-windows-gnu などでビルドしてください）");
}
