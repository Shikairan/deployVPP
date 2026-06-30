"""state_19 组装与 action_v2 解码。"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
from scipy.spatial.transform import Rotation as R

from deployv3.utils.bounds import NormalizationBounds, denormalize_bound


def pose6_to_xyz_quat7(pose6_m_rad: Sequence[float]) -> np.ndarray:
    p = [float(x) for x in pose6_m_rad]
    if len(p) != 6:
        raise ValueError(f"pose6 需要 6 维，得到 {len(p)}")
    quat = R.from_euler("xyz", p[3:6]).as_quat()  # xyzw
    return np.asarray([p[0], p[1], p[2], quat[0], quat[1], quat[2], quat[3]], dtype=np.float64)


def xyz_quat7_to_pose6_m_rad(xyz_quat7: Sequence[float]) -> List[float]:
    v = np.asarray(xyz_quat7, dtype=np.float64).reshape(7)
    rpy = R.from_quat(v[3:7]).as_euler("xyz")
    return [float(v[0]), float(v[1]), float(v[2]), float(rpy[0]), float(rpy[1]), float(rpy[2])]


def build_state_19(pose6_m_rad: Sequence[float], hand_q12_rad: Sequence[float]) -> np.ndarray:
    arm7 = pose6_to_xyz_quat7(pose6_m_rad)
    hand = np.asarray(hand_q12_rad, dtype=np.float64).reshape(12)
    return canonicalize_quat(np.concatenate([arm7, hand]))


def canonicalize_quat(state_19: np.ndarray) -> np.ndarray:
    out = np.asarray(state_19, dtype=np.float64).reshape(-1).copy()
    if out.shape[0] != 19:
        raise ValueError(f"expected state dim 19, got {out.shape[0]}")
    if out[3] < 0:
        out[3:7] *= -1
    return out


def decode_action_v2_step(
    action_norm_18: np.ndarray,
    anchor_state_19: np.ndarray,
    bounds: NormalizationBounds,
) -> np.ndarray:
    anchor = canonicalize_quat(anchor_state_19)
    a = bounds.denormalize_action(np.asarray(action_norm_18, dtype=np.float64).reshape(-1))
    target_xyz = anchor[:3] + a[:3]
    current_R = R.from_quat(anchor[3:7])
    rel_R = R.from_euler("xyz", a[3:6])
    target_quat = R.from_matrix(current_R.as_matrix() @ rel_R.as_matrix()).as_quat()
    return np.concatenate([target_xyz, target_quat, a[6:18]])


def decode_action_chunk(
    pred_norm: np.ndarray,
    anchor_state_19: np.ndarray,
    bounds: NormalizationBounds,
) -> np.ndarray:
    arr = np.asarray(pred_norm, dtype=np.float64)
    if arr.ndim == 3:
        chunk = arr[0]
    else:
        chunk = arr
    out = []
    for k in range(chunk.shape[0]):
        out.append(decode_action_v2_step(chunk[k], anchor_state_19, bounds))
    return np.stack(out, axis=0)


def clip_delta_cmd19(
    prev_cmd19: np.ndarray,
    next_cmd19: np.ndarray,
    *,
    min_z_m: float | None = 0.1,
) -> np.ndarray:
    """安全裁剪：仅限制末端 z 不低于 min_z_m（米），不限制位移步长与关节角度。"""
    _ = prev_cmd19
    nxt = np.asarray(next_cmd19, dtype=np.float64).reshape(19).copy()
    if min_z_m is not None and min_z_m > 0 and nxt[2] < min_z_m:
        nxt[2] = min_z_m
    return nxt


def cmd19_to_arm_pose6_m_rad(cmd19: Sequence[float]) -> List[float]:
    return xyz_quat7_to_pose6_m_rad(cmd19[:7])
