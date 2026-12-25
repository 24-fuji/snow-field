from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SnowParams:
    """天候と雪質。実行中に書き換えてよい。

    SnowCover を多数の環境で使うときは、各値に形 (環境数,) の配列も渡せる。
    摩擦係数や強度は文献でよく見る範囲に合わせた目安で、実測に合わせて調整する前提の値。
    """

    # --- 天候 ---
    snowfall: Any = 0.0
    """降雪強度 [mm/h, 水換算]。1 で弱い雪、5 で強い雪。乾いた新雪なら 1mm が約 1cm 積もる"""
    rain: Any = 0.0
    """降雨強度 [mm/h]。氷点下では路面で凍る"""
    temperature: Any = -5.0
    """気温 [℃]。0 を超えると解け、下回ると路面の水が凍る"""
    wind_speed: Any = 0.0
    """地上10mの風速 [m/s]。乾いた雪は 6 前後から地吹雪になる"""
    wind_direction: Any = 0.0
    """風が吹いていく向き [rad]。0 が +x、π/2 が +y"""
    gust: Any = 0.0
    """突風の強さ。0.3 なら風速が最大 ±30% 揺れる"""
    time_scale: float = 1.0
    """天候だけを早回しする倍率。ロボットの物理の時間は変わらない"""

    # --- 雪質 ---
    water_content: Any = 0.0
    """雪に含まれる水の割合(体積比)。0 は乾雪、0.03 前後が締まりやすい湿雪、0.15 以上はシャーベット"""
    strength: Any = 40e3
    """踏んだときの硬さ [Pa]。大きいほど沈みにくい"""

    # --- 摩擦係数 ---
    mu_loose: Any = 0.30
    """新雪"""
    mu_packed: Any = 0.20
    """圧雪"""
    mu_slush: Any = 0.12
    """シャーベット"""
    mu_ice: Any = 0.12
    """よく冷えた氷(-10℃以下)"""
    mu_wet_ice: Any = 0.05
    """0℃付近の、水膜のある氷"""
