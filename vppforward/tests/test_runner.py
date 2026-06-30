"""VppForward 编排与 anchor 传递。"""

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


def _make_replan_context(lang_text: str = "test"):
    from deployv3.EncodeAndDecode.types import HardwareSnapshot, ReplanContext
    from deployv3.utils.input_builder import VppModelInput
    from deployv3.xarm.types import XArmState
    from deployv3.xhand.types import XHandState

    anchor_pose6 = np.array([0.2, 0.3, 0.25, 0.1, -0.2, 0.05], dtype=np.float64)
    snap = HardwareSnapshot(
        d435_rgb=np.zeros((480, 640, 3), dtype=np.uint8),
        d405_rgb=np.zeros((480, 640, 3), dtype=np.uint8),
        arm=XArmState(arm_end_pose_6=anchor_pose6.tolist()),
        hand=XHandState(hand_qpos_12=[0.1] * 12),
    )
    vpp_input = VppModelInput(
        rgb_static=torch.zeros(1, 1, 4, 32, 32),
        rgb_gripper=torch.zeros(1, 1, 4, 32, 32),
        state_norm=torch.zeros(1, 1, 19),
        lang_text=lang_text,
    )
    return ReplanContext(snapshot=snap, anchor_pose6=anchor_pose6, vpp_input=vpp_input)


def test_forward_replan_call_order_and_anchor(deploy_config):
    from deployv3.vppforward.runner import VppForward
    from deployv3.vppforward.types import ForwardConfig

    ctx = _make_replan_context("pick")
    pred = np.zeros((1, 8, 18), dtype=np.float64)

    mock_codec = MagicMock()
    mock_codec.begin_replan_cycle.return_value = ctx
    mock_codec.decode_chunk.return_value = MagicMock(
        hardware_action=np.zeros((8, 18)),
        arm_pose6=np.zeros((8, 6)),
        hand_q12=np.zeros((8, 12)),
        anchor_pose6=ctx.anchor_pose6,
        action_norm=np.zeros((8, 18)),
    )

    mock_policy = MagicMock()
    mock_policy.forward_chunk.return_value = pred

    fwd = VppForward(
        config=deploy_config,
        policy=mock_policy,
        codec=mock_codec,
    )
    result = fwd.forward_replan("pick")

    mock_codec.begin_replan_cycle.assert_called_once_with("pick")
    mock_policy.forward_chunk.assert_called_once_with(
        ctx.vpp_input.rgb_static,
        ctx.vpp_input.rgb_gripper,
        ctx.vpp_input.state_norm,
        ctx.vpp_input.lang_text,
    )
    decode_kwargs = mock_codec.decode_chunk.call_args
    assert decode_kwargs[0][0] is pred
    assert decode_kwargs[1]["anchor_pose6"] is ctx.anchor_pose6
    assert result.pred_norm is pred
    assert result.replan is ctx


def test_forward_replan_and_execute(deploy_config):
    from deployv3.vppforward.runner import VppForward
    from deployv3.vppforward.types import ForwardConfig

    ctx = _make_replan_context()
    chunk = MagicMock()

    mock_codec = MagicMock()
    mock_codec.begin_replan_cycle.return_value = ctx
    mock_codec.decode_chunk.return_value = chunk

    mock_policy = MagicMock()
    mock_policy.forward_chunk.return_value = np.zeros((1, 8, 18))

    fwd_cfg = ForwardConfig(control_hz=10.0, max_execute_frames=5)
    fwd = VppForward(
        config=deploy_config,
        forward_cfg=fwd_cfg,
        policy=mock_policy,
        codec=mock_codec,
    )
    fwd.forward_replan_and_execute("move")

    mock_codec.execute_chunk.assert_called_once_with(
        chunk,
        hz=10.0,
        max_frames=5,
    )


def test_forward_replan_integration_decode(deploy_config):
    """mock policy + 真实 decode_chunk（无 GPU）。"""
    from deployv3.EncodeAndDecode.codec import VppEncodeDecode
    from deployv3.utils.bounds import load_bounds, normalize_bound
    from deployv3.vppforward.runner import VppForward

    ctx = _make_replan_context()
    bounds = load_bounds(deploy_config.bounds_path)
    row = normalize_bound(np.zeros(18), bounds.action_min, bounds.action_max)
    pred = np.tile(row, (1, 8, 1))

    mock_policy = MagicMock()
    mock_policy.forward_chunk.return_value = pred

    codec = VppEncodeDecode(config=deploy_config)
    codec.begin_replan_cycle = MagicMock(return_value=ctx)

    fwd = VppForward(config=deploy_config, policy=mock_policy, codec=codec)
    result = fwd.forward_replan("test")

    assert result.chunk.hardware_action.shape == (8, 18)
    assert result.chunk.arm_pose6.shape == (8, 6)
    np.testing.assert_allclose(
        result.chunk.arm_pose6[0],
        ctx.anchor_pose6,
        rtol=1e-5,
        atol=1e-6,
    )
