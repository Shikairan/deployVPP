"""vppforward CLI 探针。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

_DEPLOY_ROOT = Path(__file__).resolve().parents[2]
if str(_DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEPLOY_ROOT))


def _build_mock_forward(lang_text: str):
    from deployv3.EncodeAndDecode.types import HardwareSnapshot, ReplanContext
    from deployv3.utils.input_builder import VppModelInput
    from deployv3.vppforward.runner import VppForward
    from deployv3.xarm.types import XArmState
    from deployv3.xhand.types import XHandState

    anchor_pose6 = np.array([0.2, 0.3, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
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
    ctx = ReplanContext(snapshot=snap, anchor_pose6=anchor_pose6, vpp_input=vpp_input)

    from deployv3.conf.loader import load_config
    from deployv3.utils.bounds import load_bounds, normalize_bound

    cfg = load_config()
    bounds = load_bounds(cfg.bounds_path)
    row = normalize_bound(np.zeros(18), bounds.action_min, bounds.action_max)
    pred = np.tile(row, (1, 8, 1))

    mock_policy = MagicMock()
    mock_policy.forward_chunk.return_value = pred
    fwd = VppForward(config=cfg, policy=mock_policy)
    return fwd, ctx, mock_policy


def main() -> int:
    p = argparse.ArgumentParser(description="deployv3 vppforward probe")
    p.add_argument("--conf-root", default=None)
    p.add_argument("--lang-text", default="pick the object")
    p.add_argument("--mock", action="store_true", help="mock VppPolicy，仅验证编排骨架")
    p.add_argument(
        "--forward-once",
        action="store_true",
        help="一次 forward_replan（需 GPU + 权重，不执行）",
    )
    p.add_argument(
        "--forward-execute",
        action="store_true",
        help="forward_replan_and_execute（需硬件 + GPU + 权重）",
    )
    args = p.parse_args()

    if args.mock:
        fwd, ctx, mock_policy = _build_mock_forward(args.lang_text)
        fwd.codec.begin_replan_cycle = MagicMock(return_value=ctx)
        result = fwd.forward_replan(args.lang_text)
        mock_policy.forward_chunk.assert_called_once()
        fwd.codec.begin_replan_cycle.assert_called_once_with(args.lang_text)
        print("pred_norm shape:", result.pred_norm.shape)
        print("hardware_action shape:", result.chunk.hardware_action.shape)
        print("arm_pose6[0]:", [round(x, 4) for x in result.chunk.arm_pose6[0]])
        print("anchor pose6:", [round(x, 4) for x in result.replan.anchor_pose6])
        return 0

    from deployv3.conf.loader import load_config
    from deployv3.vppforward.runner import VppForward

    cfg = load_config(args.conf_root) if args.conf_root else load_config()
    fwd = VppForward(config=cfg)

    if args.forward_once or args.forward_execute:
        fwd.connect()
        try:
            if args.forward_execute:
                result = fwd.forward_replan_and_execute(args.lang_text)
            else:
                result = fwd.forward_replan(args.lang_text)
            print("pred_norm shape:", result.pred_norm.shape)
            print("hardware_action shape:", result.chunk.hardware_action.shape)
            print("anchor pose6:", [round(x, 4) for x in result.replan.anchor_pose6])
        finally:
            fwd.disconnect()
        return 0

    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
