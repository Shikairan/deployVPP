"""VPP 归一化 action → 硬件绝对指令。"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import numpy as np

from deployv3.utils.bounds import load_bounds
from deployv3.utils.state_codec import (
    clip_delta_cmd19,
    cmd19_to_arm_pose6_m_rad,
    decode_action_chunk,
    decode_action_v2_step,
)

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config


class VppActionDecoder:
    def __init__(self, config: Optional["DeployV3Config"] = None) -> None:
        if config is None:
            from deployv3.conf.loader import load_config

            config = load_config()
        self._cfg = config
        uc = config.utils
        self.max_xyz_delta_m = float(uc.get("max_xyz_delta_mm", 5.0)) / 1000.0
        self.max_hand_delta_rad = float(uc.get("max_hand_delta_rad", 0.15))
        self._bounds = load_bounds(config.bounds_path)

    def decode_step(self, action_norm_18: np.ndarray, anchor_state_19: np.ndarray) -> np.ndarray:
        return decode_action_v2_step(action_norm_18, anchor_state_19, self._bounds)

    def decode_chunk(self, pred_norm: np.ndarray, anchor_state_19: np.ndarray) -> np.ndarray:
        return decode_action_chunk(pred_norm, anchor_state_19, self._bounds)

    def to_arm_pose6(self, cmd19: np.ndarray) -> List[float]:
        return cmd19_to_arm_pose6_m_rad(cmd19)

    def to_hand_q12(self, cmd19: np.ndarray) -> List[float]:
        return np.asarray(cmd19[7:19], dtype=np.float64).reshape(-1).tolist()

    def clip_delta(self, prev_cmd19: np.ndarray, next_cmd19: np.ndarray) -> np.ndarray:
        return clip_delta_cmd19(
            prev_cmd19,
            next_cmd19,
            max_xyz_delta_m=self.max_xyz_delta_m,
            max_hand_delta_rad=self.max_hand_delta_rad,
        )
