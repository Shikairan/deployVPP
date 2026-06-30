"""vppforward 数据类型。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from deployv3.EncodeAndDecode.types import DecodedChunk, ReplanContext


@dataclass
class ForwardConfig:
    control_hz: float = 5.0
    max_execute_frames: int = 8


@dataclass
class ForwardResult:
    replan: ReplanContext
    pred_norm: np.ndarray
    chunk: DecodedChunk
