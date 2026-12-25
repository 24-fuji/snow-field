# snow-field
銀世界を作り出す

Windowsのデスクトップに雪を降らせ、画面の下端とウィンドウの上に積もらせる常駐アプリです。
カーソルで触れると雪が崩れ、ウィンドウを動かしたり閉じたりすると雪が落ちます。

## 使い方

[Releases](https://github.com/24-fuji/snow-field/releases/latest) から `snow-field.exe` をダウンロードし、
ダブルクリックします。インストールは不要です。
クリックや入力は雪を素通りするので、そのまま普段の作業ができます。

操作はタスクトレイの雪のアイコンから行います（見えないときは「^」の中にあります）。

- 雪を降らせる / 止める
- ウィンドウの上にも積もらせるか
- 降雪量（弱・普通・強）
- 積もった雪を消す
- 終了

全画面のゲームや動画の間は、その画面の雪を自動で隠します。
設定は保存されず、起動するたびに初期値に戻ります。

署名のないexeなので、ダウンロードしたものを初めて開くとSmartScreenの警告が出ることがあります。

## ビルド

Windows（Rustが必要）:

```
cargo build --release
```

Linux / WSL（Rust、Zig、cargo-zigbuildが必要）:

```
rustup target add x86_64-pc-windows-gnu
cargo zigbuild --release --target x86_64-pc-windows-gnu
```

シミュレーション（`src/sim.rs`）のテストは、どのOSでも `cargo test` で動きます。

デバッグビルドでは、動作確認用に `SNOW_PREFILL=45`（最初から積もらせる深さ）と
`SNOW_CURSOR=左,上,右,下`（仮のカーソルを往復させる範囲）を環境変数で指定できます。
