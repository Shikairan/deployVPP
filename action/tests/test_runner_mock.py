#!/usr/bin/env python3
"""RealtimeActionRunner mock 单测（无硬件/GPU）。

cd deployv3/action/tests && python3 test_runner_mock.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

import _bootstrap  # noqa: F401

from deployv3.action.config import ActionConfig
from deployv3.action.runner import RealtimeActionRunner
from deployv3.EncodeAndDecode.types import DecodedStep, HardwareSnapshot
from deployv3.conf.loader import clear_config_cache, load_config
from deployv3.utils.input_builder import VppModelInput
from deployv3.xarm.types import XArmState
from deployv3.xhand.types import XHandState

CONF_ROOT = Path(__file__).resolve().parents[2] / "conf"
logger = logging.getLogger(__name__)


def _make_snap():
    pose6 = [0.2, 0.3, 0.25, 0.1, -0.2, 0.05]
    return HardwareSnapshot(
        d435_rgb=np.zeros((720, 1280, 3), dtype=np.uint8),
        d405_rgb=np.zeros((720, 1280, 3), dtype=np.uint8),
        arm=XArmState(arm_end_pose_6=pose6),
        hand=XHandState(hand_qpos_12=[0.1] * 12),
    )


def _make_vpp_input(lang: str = "test"):
    return VppModelInput(
        rgb_static=torch.zeros(1, 1, 4, 32, 32),
        rgb_gripper=torch.zeros(1, 1, 4, 32, 32),
        state_norm=torch.zeros(1, 1, 19),
        lang_text=lang,
    )


def _make_decoded_step(anchor_pose6):
    arm = np.asarray(anchor_pose6, dtype=np.float64)
    hand = np.ones(12, dtype=np.float64) * 0.1
    hw = np.concatenate([arm, hand])
    return DecodedStep(
        hardware_action=hw,
        arm_pose6=arm,
        hand_q12=hand,
        action_norm_18=np.zeros(18),
        anchor_pose6=arm,
    )


def test_step_once_call_order_dry_run():
    clear_config_cache()
    cfg = load_config(CONF_ROOT)
    snap = _make_snap()
    decoded = _make_decoded_step(snap.arm.arm_end_pose_6)

    mock_codec = MagicMock()
    mock_codec.read_snapshot.return_value = snap
    mock_codec.encode.return_value = _make_vpp_input()
    mock_codec.decode_step.return_value = decoded

    mock_policy = MagicMock()
    mock_policy.forward.return_value = (np.zeros(18), True)

    mock_fwd = MagicMock()
    mock_fwd.codec = mock_codec
    mock_fwd.policy = mock_policy

    runner = RealtimeActionRunner(
        config=cfg,
        action_cfg=ActionConfig(dry_run=True, lang_text="pick"),
        forward=mock_fwd,
    )

    result = runner.step_once()

    mock_codec.read_snapshot.assert_called_once()
    mock_codec.encode.assert_called_once()
    mock_policy.forward.assert_called_once()
    mock_codec.reset_anchor.assert_called_once()
    mock_codec.decode_step.assert_called_once()
    mock_codec.execute_step.assert_not_called()
    assert result.replanned is True


def test_step_once_executes_when_not_dry_run():
    clear_config_cache()
    cfg = load_config(CONF_ROOT)
    snap = _make_snap()
    decoded = _make_decoded_step(snap.arm.arm_end_pose_6)

    mock_codec = MagicMock()
    mock_codec.read_snapshot.return_value = snap
    mock_codec.encode.return_value = _make_vpp_input()
    mock_codec.decode_step.return_value = decoded

    mock_policy = MagicMock()
    mock_policy.forward.return_value = (np.zeros(18), False)

    mock_fwd = MagicMock()
    mock_fwd.codec = mock_codec
    mock_fwd.policy = mock_policy

    runner = RealtimeActionRunner(
        config=cfg,
        action_cfg=ActionConfig(dry_run=False),
        forward=mock_fwd,
    )
    runner.step_once()

    mock_codec.reset_anchor.assert_not_called()
    mock_codec.execute_step.assert_called_once_with(decoded)


def test_run_respects_max_steps():
    clear_config_cache()
    cfg = load_config(CONF_ROOT)

    mock_policy = MagicMock()

    mock_fwd = MagicMock()
    mock_fwd.policy = mock_policy

    runner = RealtimeActionRunner(
        config=cfg,
        action_cfg=ActionConfig(dry_run=True, max_steps=3, control_hz=100.0),
        forward=mock_fwd,
    )

    call_count = {"n": 0}

    def fake_step():
        call_count["n"] += 1
        return MagicMock(replanned=False)

    runner.step_once = fake_step  # type: ignore[method-assign]
    runner.run(max_steps=3)
    assert call_count["n"] == 3
    mock_policy.reset_rollout.assert_called_once()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    tests = [
        test_step_once_call_order_dry_run,
        test_step_once_executes_when_not_dry_run,
        test_run_respects_max_steps,
    ]
    for fn in tests:
        logger.info("RUN %s", fn.__name__)
        fn()
        logger.info("PASS %s", fn.__name__)
    logger.info("OK: %d tests passed", len(tests))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
