"""雪の村を4輪車が走るデモ。

    python village.py                                  # ビューアーで見る
    python village.py --snowfall 8 --wind 12 --depth 0.02
    python village.py --depth 0 --ice 0.5 --temperature -1
    python village.py --water 0.08 --temperature -3 --icicles 12
    python village.py --save out.png --seconds 6       # 画像に保存(.gif なら動画)
    python village.py --quality high                   # ビューアーでも高精細に(GPUが必要)
"""

import argparse
import time

import mujoco as mj
import mujoco.viewer

from snow_field import SnowParams
from snow_field.mujoco import Snow

from scenery import HALF, build


def drive(t):
    """左右の車輪の速さ [rad/s]。ゆるく曲がりながら進む"""
    if t < 1.0:
        return 0.0, 0.0
    turn = 0.0 if t < 3.0 else 2.0
    return 6.0 - turn, 6.0 + turn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snowfall", type=float, default=4.0, help="降雪 [mm/h 水換算]")
    ap.add_argument("--depth", type=float, default=0.08, help="最初の積雪 [m]")
    ap.add_argument("--wind", type=float, default=3.0, help="風速 [m/s]")
    ap.add_argument("--water", type=float, default=0.0, help="雪の水分量 (0〜0.2)")
    ap.add_argument("--temperature", type=float, default=-5.0, help="気温 [℃]")
    ap.add_argument("--ice", type=float, default=0.0, help="凍結した路面の割合 (0〜1)")
    ap.add_argument("--icicles", type=float, default=0.0, help="何時間ぶんのつららを最初から付けるか (--water が 0 だと育たない)")
    ap.add_argument("--time-scale", type=float, default=60.0, help="天候の早回し")
    ap.add_argument("--detail", type=int, help="雪面の細かさ (既定は high で 6、low で 1)")
    ap.add_argument("--quality", choices=("high", "low"), help="景色の作り込み (既定は --save で high、ビューアーで low)")
    ap.add_argument("--camera", default="view", choices=("view", "chase"))
    ap.add_argument("--seconds", type=float, default=6.0, help="--save のときの長さ")
    ap.add_argument("--save", help="保存先 (.png / .gif)")
    a = ap.parse_args()

    rich = a.quality == "high" if a.quality else bool(a.save)
    spec = build(a.depth, rich)
    params = SnowParams(
        snowfall=a.snowfall, wind_speed=a.wind, wind_direction=0.5, gust=0.3,
        water_content=a.water, temperature=a.temperature, time_scale=a.time_scale,
    )
    snow = Snow(spec, size=(2 * HALF[0], 2 * HALF[1]), cell=0.035, params=params, clearance=0.35, detail=a.detail or (6 if rich else 1))
    model = spec.compile()
    data = mj.MjData(model)
    snow.bind(model, data)
    if a.ice > 0:
        snow.add_ice(0.002, a.ice)
    if a.depth > 0:
        snow.add_snow(a.depth)
    if a.icicles > 0:
        snow.grow_icicles(a.icicles)

    def advance():
        left, right = drive(data.time)
        data.ctrl[:] = left, right, left, right
        mj.mj_step(model, data)
        snow.step()

    if a.save:
        from PIL import Image

        frames, every = [], 0.05
        with mj.Renderer(model, 1080, 1920) as renderer:
            began = time.perf_counter()
            while data.time < a.seconds:
                advance()
                if a.save.endswith(".gif") and data.time >= len(frames) * every:
                    renderer.update_scene(data, a.camera)
                    snow.sync(renderer)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
                    frames.append(Image.fromarray(renderer.render()).resize((640, 360)))
            spent = time.perf_counter() - began
            renderer.update_scene(data, a.camera)
            snow.sync(renderer)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
            last = Image.fromarray(renderer.render())
        if frames:
            frames[0].save(a.save, save_all=True, append_images=frames[1:], duration=int(every * 1000), loop=0)
        else:
            last.save(a.save)
        x, y = data.body("car").xpos[:2]
        faces = model.nmeshface + 2 * int(((model.hfield_nrow - 1) * (model.hfield_ncol - 1)).sum())
        print(f"約 {faces / 1e4:.0f} 万ポリゴン")
        print(f"{a.save} に保存しました (実時間の {a.seconds / spent:.1f} 倍速、車の位置 x={x:.2f} y={y:.2f})")
        return

    with mujoco.viewer.launch_passive(model, data) as viewer:
        began = time.perf_counter() - data.time
        while viewer.is_running():
            behind = time.perf_counter() - began - data.time
            with viewer.lock():
                for _ in range(min(int(behind / model.opt.timestep), 25)):
                    advance()
            if behind > 0.2:  # 追いつけないときは、ためずにゆっくり進める
                began += behind - 0.2
            snow.sync(viewer)
            viewer.sync()


if __name__ == "__main__":
    main()
