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
    max_xyz_delta_m: float = 0.005,
    max_hand_delta_rad: float = 0.15,
) -> np.ndarray:
    prev = np.asarray(prev_cmd19, dtype=np.float64).reshape(19)
    nxt = np.asarray(next_cmd19, dtype=np.float64).reshape(19).copy()
    delta = nxt[:3] - prev[:3]
    norm = np.linalg.norm(delta)
    if norm > max_xyz_delta_m and norm > 0:
        nxt[:3] = prev[:3] + delta * (max_xyz_delta_m / norm)
    hand_d = nxt[7:19] - prev[7:19]
    hand_d = np.clip(hand_d, -max_hand_delta_rad, max_hand_delta_rad)
    nxt[7:19] = prev[7:19] + hand_d
    return nxt


def cmd19_to_arm_pose6_m_rad(cmd19: Sequence[float]) -> List[float]:
    return xyz_quat7_to_pose6_m_rad(cmd19[:7])
