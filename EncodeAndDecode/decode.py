"""pred_norm → hardware_action（委托 utils，不复制 decode 逻辑）。"""

from __future__ import annotations

import numpy as np

from deployv3.utils.action_decoder import VppActionDecoder
from deployv3.utils.state_codec import build_state_19


def _anchor_pose6_to_state19(anchor_pose6: np.ndarray) -> np.ndarray:
    pose6 = np.asarray(anchor_pose6, dtype=np.float64).reshape(6)
    hand_zeros = np.zeros(12, dtype=np.float64)
    return build_state_19(pose6.tolist(), hand_zeros.tolist())


def _squeeze_action_norm(action_norm: np.ndarray) -> np.ndarray:
    arr = np.asarray(action_norm, dtype=np.float64)
    if arr.ndim == 3:
        return arr[0, 0].reshape(-1)
    if arr.ndim == 2:
        return arr[0].reshape(-1)
    return arr.reshape(-1)


def decode_step_to_hardware(
    action_norm_18: np.ndarray,
    anchor_pose6: np.ndarray,
    decoder: VppActionDecoder,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (hardware_action_18, arm_pose6_6, hand_q12_12)。"""
    action_norm = _squeeze_action_norm(action_norm_18)
    if action_norm.shape[0] != 18:
        raise ValueError(f"action_norm 需要 18 维，得到 {action_norm.shape[0]}")

    anchor_state = _anchor_pose6_to_state19(anchor_pose6)
    cmd19 = decoder.decode_step(action_norm, anchor_state)
    arm_pose6 = np.asarray(decoder.to_arm_pose6(cmd19), dtype=np.float64)
    hand_q12 = np.asarray(decoder.to_hand_q12(cmd19), dtype=np.float64)
    hardware_action = np.concatenate([arm_pose6, hand_q12], axis=0)
    return hardware_action, arm_pose6, hand_q12


def decode_chunk_to_hardware(
    pred_norm: np.ndarray,
    anchor_pose6: np.ndarray,
    decoder: VppActionDecoder,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (hardware_action_T18, arm_pose6_T6, hand_q12_T12)。"""
    arr = np.asarray(pred_norm, dtype=np.float64)
    if arr.ndim == 3:
        chunk = arr[0]
    elif arr.ndim == 2:
        chunk = arr
    else:
        raise ValueError(f"pred_norm 需要 (T,18) 或 (1,T,18)，得到 shape {arr.shape}")

    if chunk.shape[1] != 18:
        raise ValueError(f"pred_norm 末维需要 18，得到 {chunk.shape}")

    hardware_rows = []
    arm_rows = []
    hand_rows = []
    for k in range(chunk.shape[0]):
        hw, arm, hand = decode_step_to_hardware(chunk[k], anchor_pose6, decoder)
        hardware_rows.append(hw)
        arm_rows.append(arm)
        hand_rows.append(hand)

    return (
        np.stack(hardware_rows, axis=0),
        np.stack(arm_rows, axis=0),
        np.stack(hand_rows, axis=0),
    )
