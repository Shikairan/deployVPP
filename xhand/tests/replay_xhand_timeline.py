#!/usr/bin/env python3
"""复现 action/timeline.jsonl 中的 XHand 关节序列。

约定：所有 12 维关节（弧度）必须先 ``prepare_transform_data`` 打成
``transform_data`` 字典，再 ``send_transform_data`` 下发，不得直传 float 列表。
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# 允许在 tests/ 目录下直接: python replay_xhand_timeline.py
_DEPLOY_ROOT = Path(__file__).resolve().parents[3]
if str(_DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEPLOY_ROOT))

from deployv3.conf.loader import load_config
from deployv3.xhand.client import XHandClient
from timeline_loader import (
    DEFAULT_TIMELINE,
    HandSide,
    iter_replay_intervals,
    load_timeline_frames,
)

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="复现 XHand action 动作序列")
    p.add_argument(
        "--timeline",
        type=Path,
        default=DEFAULT_TIMELINE,
        help="action/timeline.jsonl 路径（默认 tests/timeline.jsonl）",
    )
    p.add_argument("--conf-root", default=None, help="deployv3 conf 根目录")
    p.add_argument(
        "--side",
        choices=("left", "right"),
        default=None,
        help="使用 payload.left/right（默认读 conf/xhand.yaml side）",
    )
    p.add_argument("--dry-run", action="store_true", help="仅打印关节角，不连接真机")
    p.add_argument("--max-steps", type=int, default=None, help="最多下发步数")
    p.add_argument(
        "--skip-duplicate-targets",
        action="store_true",
        help="跳过连续相同的关节指令",
    )
    p.add_argument("--no-sleep", action="store_true", help="不按原始时间戳间隔等待")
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

    cfg = load_config(args.conf_root) if args.conf_root else load_config()
    side: HandSide = args.side or str(cfg.xhand.get("side", "right"))  # type: ignore[assignment]

    frames = load_timeline_frames(
        args.timeline,
        side=side,
        skip_duplicate_targets=args.skip_duplicate_targets,
    )
    if args.max_steps is not None:
        frames = frames[: max(0, args.max_steps)]

    logger.info(
        "加载 %d 帧 from %s（payload.%s，单位 rad → transform_data → send）",
        len(frames),
        args.timeline,
        side,
    )

    if args.dry_run:
        client = XHandClient(config=cfg)
        for i, (dt, frame) in enumerate(iter_replay_intervals(frames)):
            transform_data = client.prepare_transform_data(frame.hand_q12_rad)
            logger.info(
                "step=%d seq=%d dt=%.4fs transform_data[%s]=%s",
                i,
                frame.seq,
                dt,
                side,
                [round(x, 4) for x in transform_data[side]],
            )
        return 0

    client = XHandClient(config=cfg)
    sent = 0
    try:
        client.connect()
        logger.info("已连接 XHand hand_id=%s side=%s", client.hand_id, client.side)

        for i, (dt, frame) in enumerate(iter_replay_intervals(frames)):
            if not args.no_sleep and dt > 0:
                time.sleep(dt / max(args.speed_scale, 1e-6))

            transform_data = client.prepare_transform_data(frame.hand_q12_rad)
            client.send_transform_data(transform_data)
            sent += 1
            if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(frames):
                logger.info(
                    "step=%d/%d seq=%d transform_data[%s][0]=%.4f",
                    i + 1,
                    len(frames),
                    frame.seq,
                    side,
                    transform_data[side][0],
                )
    finally:
        client.disconnect()

    logger.info("完成：下发 %d 帧", sent)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
