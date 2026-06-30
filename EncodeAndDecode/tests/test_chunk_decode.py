"""8 帧 action_v2 往返：encode 公式 ↔ decode_chunk_to_hardware。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

CONF_ROOT = Path(__file__).resolve().parents[2] / "conf"


@pytest.fixture
def deploy_config():
    from deployv3.conf.loader import clear_config_cache, load_config

    clear_config_cache()
    return load_config(CONF_ROOT)


def _zero_relative_pred_norm(bounds, frames: int = 8) -> np.ndarray:
    """物理零相对 action_v2 → 归一化（pred_norm=0 不等于零相对位移）。"""
    from deployv3.utils.bounds import normalize_bound

    row = normalize_bound(np.zeros(18), bounds.action_min, bounds.action_max)
    return np.tile(row, (frames, 1))


def _encode_action_v2_chunk(
    anchor_pose6: np.ndarray,
    target_pose6_list: list[np.ndarray],
    target_hand_list: list[np.ndarray],
    bounds,
) -> np.ndarray:
    """与 process_action_xhand_v2 对称的正向编码（物理 → 归一化）。"""
    anchor_state = _pose6_hand_to_state19(anchor_pose6, np.zeros(12))
    if anchor_state[3] < 0:
        anchor_state = anchor_state.copy()
        anchor_state[3:7] *= -1

    anchor_xyz = anchor_state[:3]
    anchor_rotm = R.from_quat(anchor_state[3:7]).as_matrix()

    rows = []
    for pose6, hand in zip(target_pose6_list, target_hand_list):
        st = _pose6_hand_to_state19(pose6, hand)
        delta_xyz = st[:3] - anchor_xyz
        rel_rotm = anchor_rotm.T @ R.from_quat(st[3:7]).as_matrix()
        rel_rpy = R.from_matrix(rel_rotm).as_euler("xyz", degrees=False)
        rows.append(np.concatenate([delta_xyz, rel_rpy, hand], axis=0))

    action_phys = np.stack(rows, axis=0)
    from deployv3.utils.bounds import normalize_bound

    return normalize_bound(action_phys, bounds.action_min, bounds.action_max)


def _pose6_hand_to_state19(pose6: np.ndarray, hand: np.ndarray) -> np.ndarray:
    from deployv3.utils.state_codec import build_state_19

    return build_state_19(pose6.tolist(), hand.tolist())


def test_chunk_roundtrip_eight_frames(deploy_config):
    from deployv3.EncodeAndDecode.decode import decode_chunk_to_hardware
    from deployv3.utils.action_decoder import VppActionDecoder
    from deployv3.utils.bounds import load_bounds

    bounds = load_bounds(deploy_config.bounds_path)
    decoder = VppActionDecoder(config=deploy_config)

    anchor_pose6 = np.array([0.2, 0.3, 0.25, 0.05, -0.1, 0.02], dtype=np.float64)
    target_pose6 = []
    target_hand = []
    hand_mid = (bounds.action_min[6:18] + bounds.action_max[6:18]) / 2.0
    for k in range(8):
        target_pose6.append(
            anchor_pose6
            + np.array([0.01 * k, 0.005 * k, 0.002 * k, 0.01 * k, 0.0, 0.0])
        )
        target_hand.append(hand_mid + 0.001 * k)

    pred_norm = _encode_action_v2_chunk(anchor_pose6, target_pose6, target_hand, bounds)
    assert pred_norm.shape == (8, 18)

    hw, arm, hand = decode_chunk_to_hardware(pred_norm, anchor_pose6, decoder)
    assert hw.shape == (8, 18)
    assert arm.shape == (8, 6)
    assert hand.shape == (8, 12)

    for k in range(8):
        np.testing.assert_allclose(hand[k], target_hand[k], rtol=1e-2, atol=0.02)
        np.testing.assert_allclose(arm[k, :3], target_pose6[k][:3], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(arm[k, 3:6], target_pose6[k][3:6], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(hw[k], np.concatenate([arm[k], hand[k]]))


def test_zero_relative_action_arm_equals_anchor(deploy_config):
    from deployv3.EncodeAndDecode.decode import decode_chunk_to_hardware
    from deployv3.utils.action_decoder import VppActionDecoder
    from deployv3.utils.bounds import load_bounds

    bounds = load_bounds(deploy_config.bounds_path)
    decoder = VppActionDecoder(config=deploy_config)
    anchor_pose6 = np.array([0.2, 0.3, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
    pred_norm = _zero_relative_pred_norm(bounds, frames=8)

    _hw, arm, _hand = decode_chunk_to_hardware(pred_norm, anchor_pose6, decoder)
    for k in range(8):
        np.testing.assert_allclose(arm[k], anchor_pose6, rtol=1e-5, atol=1e-5)


def test_pred_norm_3d_shape(deploy_config):
    from deployv3.EncodeAndDecode.decode import decode_chunk_to_hardware
    from deployv3.utils.action_decoder import VppActionDecoder

    decoder = VppActionDecoder(config=deploy_config)
    anchor_pose6 = np.array([0.2, 0.3, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
    pred = np.zeros((1, 8, 18), dtype=np.float64)
    hw, arm, hand = decode_chunk_to_hardware(pred, anchor_pose6, decoder)
    assert hw.shape == (8, 18)
    assert arm.shape == (8, 6)
    assert hand.shape == (8, 12)
