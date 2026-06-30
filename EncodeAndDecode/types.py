"""EncodeAndDecode 数据类型。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from deployv3.utils.input_builder import VppModelInput
from deployv3.xarm.types import XArmState
from deployv3.xhand.types import XHandState


@dataclass
class HardwareSnapshot:
    d435_rgb: np.ndarray
    d405_rgb: np.ndarray
    arm: XArmState
    hand: XHandState


@dataclass
class ReplanContext:
    snapshot: HardwareSnapshot
    anchor_pose6: np.ndarray
    vpp_input: VppModelInput


@dataclass
class DecodedStep:
    hardware_action: np.ndarray
    arm_pose6: np.ndarray
    hand_q12: np.ndarray
    action_norm_18: np.ndarray
    anchor_pose6: np.ndarray


@dataclass
class DecodedChunk:
    hardware_action: np.ndarray
    arm_pose6: np.ndarray
    hand_q12: np.ndarray
    anchor_pose6: np.ndarray
    action_norm: np.ndarray
