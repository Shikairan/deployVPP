"""VppEncodeDecode 编排与 anchor 生命周期。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

CONF_ROOT = Path(__file__).resolve().parents[2] / "conf"


@pytest.fixture
def deploy_config():
    from deployv3.conf.loader import clear_config_cache, load_config

    clear_config_cache()
    return load_config(CONF_ROOT)


def _mock_snapshot():
    from deployv3.EncodeAndDecode.types import HardwareSnapshot
    from deployv3.xarm.types import XArmState
    from deployv3.xhand.types import XHandState

    d435 = np.zeros((480, 640, 3), dtype=np.uint8)
    d405 = np.zeros((480, 640, 3), dtype=np.uint8)
    arm = XArmState(arm_end_pose_6=[0.2, 0.3, 0.25, 0.1, -0.2, 0.05])
    hand = XHandState(hand_qpos_12=[0.1] * 12)
    return HardwareSnapshot(d435_rgb=d435, d405_rgb=d405, arm=arm, hand=hand)


def test_begin_replan_cycle_anchor_matches_snapshot(deploy_config, monkeypatch):
    from deployv3.EncodeAndDecode.codec import VppEncodeDecode

    enc = VppEncodeDecode(config=deploy_config)
    snap = _mock_snapshot()

    mock_vin = MagicMock()
    mock_vin.rgb_static = torch.zeros(1, 1, 4, 32, 32)
    mock_vin.rgb_gripper = torch.zeros(1, 1, 4, 32, 32)
    mock_vin.state_norm = torch.zeros(1, 1, 19)
    mock_vin.lang_text = "test"

    enc.read_snapshot = MagicMock(return_value=snap)
    enc.encode = MagicMock(return_value=mock_vin)

    ctx = enc.begin_replan_cycle("test")
    np.testing.assert_allclose(
        ctx.anchor_pose6,
        np.asarray(snap.arm.arm_end_pose_6, dtype=np.float64),
    )
    enc.encode.assert_called_once_with(snap, "test")
    assert ctx.vpp_input is mock_vin


def test_decode_chunk_requires_anchor(deploy_config):
    from deployv3.EncodeAndDecode.codec import VppEncodeDecode

    enc = VppEncodeDecode(config=deploy_config)
    pred = np.zeros((8, 18), dtype=np.float64)
    with pytest.raises(ValueError, match="anchor_pose6"):
        enc.decode_chunk(pred, anchor_pose6=None)  # type: ignore[arg-type]


def test_decode_chunk_shapes(deploy_config):
    from deployv3.EncodeAndDecode.codec import VppEncodeDecode

    enc = VppEncodeDecode(config=deploy_config)
    anchor = np.array([0.2, 0.3, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
    pred = np.zeros((1, 8, 18), dtype=np.float64)  # shape only
    chunk = enc.decode_chunk(pred, anchor_pose6=anchor)

    assert chunk.hardware_action.shape == (8, 18)
    assert chunk.arm_pose6.shape == (8, 6)
    assert chunk.hand_q12.shape == (8, 12)
    assert chunk.anchor_pose6.shape == (6,)
    assert chunk.action_norm.shape == (8, 18)


def test_decode_step_replanned_updates_anchor(deploy_config):
    from deployv3.EncodeAndDecode.codec import VppEncodeDecode
    from deployv3.utils.bounds import load_bounds, normalize_bound

    enc = VppEncodeDecode(config=deploy_config)
    anchor = np.array([0.2, 0.3, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
    bounds = load_bounds(deploy_config.bounds_path)
    action_norm = normalize_bound(np.zeros(18), bounds.action_min, bounds.action_max)
    step = enc.decode_step(action_norm, anchor_pose6=anchor, replanned=True)
    np.testing.assert_allclose(step.arm_pose6, anchor, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(enc.anchor_pose6, anchor)


def test_execute_chunk_calls_hardware(deploy_config, monkeypatch):
    from deployv3.EncodeAndDecode.codec import VppEncodeDecode

    enc = VppEncodeDecode(config=deploy_config)
    enc._camera = MagicMock()
    enc._xarm = MagicMock()
    enc._xhand = MagicMock()
    enc._xarm.execute_pose6 = MagicMock(return_value=True)
    enc._xhand.execute_q12_rad = MagicMock()

    anchor = np.array([0.2, 0.3, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
    pred = np.zeros((8, 18), dtype=np.float64)
    chunk = enc.decode_chunk(pred, anchor_pose6=anchor)

    monkeypatch.setattr("deployv3.EncodeAndDecode.codec.time.sleep", lambda _: None)

    enc.execute_chunk(chunk, hz=100.0, max_frames=3)
    assert enc._xarm.execute_pose6.call_count == 3
    assert enc._xhand.execute_q12_rad.call_count == 3
