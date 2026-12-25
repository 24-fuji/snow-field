"""ロボットシミュレーターの環境に雪を積もらせる。

SnowCover はシミュレーターに依存しない。MuJoCo では snow_field.mujoco の Snow を使う。
"""

from .cover import SnowCover
from .icicles import Icicles
from .params import SnowParams

__all__ = ["Icicles", "SnowCover", "SnowParams"]
