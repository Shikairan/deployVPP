#!/usr/bin/env python3
"""复现 timeline.jsonl 中的 arm_target_pose，经 set_position 非阻塞下发。"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# 允许在 tests/ 目录下直接: python replay_arm_timeline.py
_DEPLOY_ROOT = Path(__file__).resolve().parents[3]
if str(_DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEPLOY_ROOT))

from deployv3.conf.loader import load_config
from deployv3.xarm.client import XArmClient
from timeline_loader import DEFAULT_TIMELINE, iter_replay_intervals, load_timeline_frames

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="复现 xArm arm_target_pose 动作序列（set_position）")
    p.add_argument(
        "--timeline",
        type=Path,
        default=DEFAULT_TIMELINE,
        help="timeline.jsonl 路径（默认 tests/timeline.jsonl）",
    )
    p.add_argument("--conf-root", default=None, help="deployv3 conf 根目录")
    p.add_argument("--dry-run", action="store_true", help="仅打印位姿，不连接真机")
    p.add_argument("--max-steps", type=int, default=None, help="最多下发步数")
    p.add_argument(
        "--skip-duplicate-targets",
        action="store_true",
        help="跳过连续相同的 arm_target_pose",
    )
    p.add_argument(
        "--no-sleep",
        action="store_true",
        help="不按原始时间戳间隔等待（尽快下发）",
    )
    p.add_argument(
        "--speed-scale",
        type=float,
        default=1.0,
        help="时间缩放：>1 放慢，<1 加快",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)

    frames = load_timeline_frames(
        args.timeline,
        skip_duplicate_targets=args.skip_duplicate_targets,
    )
    if args.max_steps is not None:
        frames = frames[: max(0, args.max_steps)]

    logger.info(
        "加载 %d 帧 from %s（session 示教 arm_target_pose，单位 mm+deg）",
        len(frames),
        args.timeline,
    )

    if args.dry_run:
        for i, (dt, frame) in enumerate(iter_replay_intervals(frames)):
            pose_vpp = frame.arm_target_pose_vpp
            logger.info(
                "step=%d seq=%d dt=%.4fs sdk_mm_deg=%s vpp_m_rad=%s",
                i,
                frame.seq,
                dt,
                [round(x, 3) for x in frame.arm_target_pose_sdk],
                [round(x, 4) for x in pose_vpp],
            )
        return 0

    cfg = load_config(args.conf_root) if args.conf_root else load_config()
    client = XArmClient(config=cfg)
    client.control_mode = "position"

    sent = 0
    failed = 0
    try:
        if not client.connect():
            logger.error("xArm 连接失败")
            return 1
        logger.info(
            "已连接 %s，control_mode=position（set_position wait=False）",
            client.robot_ip,
        )

        for i, (dt, frame) in enumerate(iter_replay_intervals(frames)):
            if not args.no_sleep and dt > 0:
                time.sleep(dt / max(args.speed_scale, 1e-6))

            pose_vpp = frame.arm_target_pose_vpp
            ok = client.execute_pose6(pose_vpp)
            sent += 1
            if not ok:
                failed += 1
                logger.warning("step=%d seq=%d set_position 失败", i, frame.seq)
            elif i == 0 or (i + 1) % 50 == 0 or i + 1 == len(frames):
                logger.info(
                    "step=%d/%d seq=%d z_mm=%.2f",
                    i + 1,
                    len(frames),
                    frame.seq,
                    frame.arm_target_pose_sdk[2],
                )
    finally:
        client.disconnect()

    logger.info("完成：下发 %d 帧，失败 %d 帧", sent, failed)
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
