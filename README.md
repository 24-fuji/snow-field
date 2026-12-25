# snow-field
銀世界を作り出す

- [デスクトップ版](#デスクトップ版): Windowsの画面に雪を積もらせる常駐アプリ
- [Webアプリ版](#webアプリ版): ブラウザで動く3Dの雪原。設定画面で雪、風、凍結を変えて車を走らせる
- [3D版](#3d版): MuJoCoなどのロボットシミュレーターに雪を積もらせるPythonパッケージ

| | |
|---|---|
| ![晴れた雪の村（Web）](docs/web-day.jpg) | ![雪の夜とつらら（Web）](docs/web-night.jpg) |
| ![強い雪（Web）](docs/web-heavy-snow.jpg) | ![夕方の凍った路面（Web）](docs/web-ice.jpg) |
| ![つららの下がった小屋（MuJoCo）](docs/mujoco-icicles.jpg) | ![新雪に残る轍（MuJoCo）](docs/mujoco-tracks.jpg) |

## デスクトップ版

Windowsのデスクトップに雪を降らせ、画面の下端とウィンドウの上に積もらせる常駐アプリです。
カーソルで触れると雪が崩れ、ウィンドウを動かしたり閉じたりすると雪が落ちます。

### 使い方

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

### ビルド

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

## Webアプリ版

![設定画面](docs/web-app.jpg)

`web/index.html` をブラウザ（WebGL2対応）で開くと動きます。インストールは不要です。
three.jsを読み込むため、ネット接続が必要です。1個のファイルでオフラインでも使うときは、
`python web/bundle.py` で `dist/snow-field-web.html` を作ります。

- 運転: 矢印キーかWASD、または画面のボタン
- 視点: 左ドラッグで回し、ホイールか2本指で近づける
- 雪かき: 右ドラッグ。視点は変わらず、地面の雪は押して集められ、枝、屋根、柵、車の雪は払い落とせる
  （タッチ画面では「指で雪かき」を押してからなぞる）
- 車に載った雪は、急な加減速や旋回、衝突で滑り落ちる。粉雪は落ちやすく、少し湿った雪は貼り付く。
  柵、木、小屋、岩にぶつかると、当たった速さに応じて、ぶつかった物の雪も落ちる
- 天気、雪と氷、摩擦係数、時間と表示をスライダーで変える。「吹雪」「つらら日和」などのひと押しの設定もある
- 「Python版の設定としてコピー」で、調整した値を3D版の `SnowParams` に貼り付けられる

動きが重い端末では、影、解像度、ポリゴン数を自動で下げます。
積雪と摩擦の計算は3D版に合わせてありますが、車の動きは簡略化したものです。ロボットの検証には3D版を使ってください。

## 3D版

![凍った路面を走る4輪車](docs/mujoco-ice.jpg)

既存の環境に雪を降らせます。積もった雪は踏むと沈んで跡が残り、足元の摩擦係数は雪質や凍結に応じて場所ごとに変わります。

### 導入

```
git submodule add https://github.com/24-fuji/snow-field.git
pip install -e "./snow-field[mujoco]"
```

デモ:

```
pip install -e "./snow-field[examples]"
python snow-field/python/examples/village.py --snowfall 8 --wind 12
python snow-field/python/examples/village.py --depth 0 --ice 0.5 --temperature -1
python snow-field/python/examples/village.py --water 0.06 --temperature -3 --icicles 14   # つらら
python snow-field/python/examples/village.py --save out.png   # 画面なしで画像に保存
python snow-field/python/examples/village.py --quality high   # ビューアーでも高精細に（GPUが必要）
```

### 使い方（MuJoCo）

```python
import mujoco
from snow_field import SnowParams
from snow_field.mujoco import Snow

spec = mujoco.MjSpec.from_file("scene.xml")
params = SnowParams(snowfall=5, temperature=-5, wind_speed=4, water_content=0.02)
snow = Snow(spec, size=(6, 6), cell=0.03, params=params)  # 他の物体を全部加えたあとに
model = spec.compile()
data = mujoco.MjData(model)
snow.bind(model, data)

snow.add_snow(0.1)                   # 最初から10cm積もらせる
snow.add_ice(0.002, coverage=0.4)    # 路面の4割を凍らせる
snow.grow_icicles(12)                # 12時間ぶんのつららを付ける（水分量が0だと育たない）

while True:
    mujoco.mj_step(model, data)
    snow.step()
    # 描画するときだけ: snow.sync(viewer) または snow.sync(renderer)
```

`params` の値は実行中に変えられます。

### パラメーター

| 名前 | 意味 | 目安 |
|---|---|---|
| `snowfall` | 降雪 [mm/h、水換算] | 弱い雪 1、強い雪 5。乾いた雪は1mmが約1cm |
| `rain` | 雨 [mm/h] | 氷点下では路面で凍る |
| `temperature` | 気温 [℃] | 新雪の重さ、融雪、凍結、氷の滑りやすさに効く |
| `wind_speed`, `wind_direction`, `gust` | 風速 [m/s]、向き [rad]、突風 | 乾いた雪は6m/s前後から吹きだまりができる。機体も風を受ける |
| `water_content` | 雪の水分量（体積比） | 乾雪 0、湿雪 0.03、シャーベット 0.15〜。氷点下では多いほどつららが長く育つ |
| `strength` | 踏んだときの硬さ [Pa] | 既定 40000 |
| `mu_loose`, `mu_packed`, `mu_slush`, `mu_ice`, `mu_wet_ice` | 摩擦係数 | 0.30, 0.20, 0.12, 0.12, 0.05 |
| `time_scale` | 天候だけの早回し | 60なら1秒で1分ぶん積もる |

摩擦係数と硬さは一般的な範囲に合わせた目安で、実測値との照合はしていません。
実機に合わせるときは調整してください。

### 仕組みと制限

- 地面の雪は、物体の圧力が雪の強さを超えると沈みます。横に押し出された雪の盛り上がりは再現しません。
- 下に `clearance`（既定0.5m）以上の隙間がある屋根や木の上の雪は、見た目だけで触れません。
- 雪を積もらせる地面は、動かない物体だけです。
- 雪面は `cell` 間隔の格子です。`cell` より小さい足では、沈む深さの精度が落ちます。
- 描画には、物理より `detail` 倍（既定3倍）細かい雪面を別に使います。上げると写実的になり、起動と描画が
  重くなります。物理の結果は変わりません。
- 岩のような急な側面では、雪の縁に筋が見えることがあります。
- つららは見た目だけで、物には当たりません。0℃を超えると解けて短くなります。
- CPUで動き、環境は1つずつです。MJXには対応していません。

### Isaac Lab

接続部はまだありません。雪の計算をする `SnowCover` はシミュレーターに依存せず、torchのテンソルを
`(環境数, ny, nx)` の形で渡せます。環境ごとに違うパラメーターも使えます。

```python
import torch
from snow_field import SnowCover, SnowParams

ground = torch.zeros(1024, 64, 64)
cover = SnowCover(ground, cell=0.05, params=SnowParams(snowfall=torch.rand(1024) * 5))
cover.step(0.02)
mu = cover.friction(dry=0.8)  # (1024, 64, 64)
```

### テスト

```
pip install -e ".[test]"
pytest
```

torchが入っていれば、numpyとtorchの結果が一致することも確かめます。
ROSを読み込んだ端末でpytestが起動に失敗するときは、先に `unset PYTHONPATH` を実行してください。
