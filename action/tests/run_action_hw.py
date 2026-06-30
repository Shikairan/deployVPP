#!/usr/bin/env python3
"""真机 step 闭环入口（tests/ 下直接 python3）。

cd deployv3/action/tests
python3 run_action_hw.py --task "pick the cup" --max-steps 3
python3 run_action_hw.py --no-dry-run --max-steps 8 --hz 5
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

import _bootstrap  # noqa: F401
from _bootstrap import CONF_ROOT

from deployv3.action.config import ActionConfig
from deployv3.action.runner import RealtimeActionRunner
from deployv3.conf.loader import clear_config_cache, load_config

logger = logging.getLogger(__name__)


def _check_hardware(cfg) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA（VAE + VPP 推理）")
    if not cfg.checkpoint_path.is_file():
        raise RuntimeError(f"checkpoint 不存在: {cfg.checkpoint_path}")
    for key in ("d435_serial", "d405_serial"):
        serial = str(cfg.realsense.get(key, ""))
        if not serial or "<" in serial:
            raise RuntimeError(f"请在 conf/realsense.yaml 配置 {key}")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="deployv3 action 真机 step 闭环")
    p.add_argument("--conf-root", default=None)
    p.add_argument("--task", "--lang-text", dest="lang_text", default="pick the object")
    p.add_argument("--hz", type=float, default=5.0)
    p.add_argument("--max-steps", type=int, default=5)
    p.add_argument("--dry-run", action="store_true", default=True)
    p.add_argument("--no-dry-run", action="store_false", dest="dry_run")
    p.add_argument("--save-d405", default=None, metavar="DIR")
    p.add_argument(
        "--print-hw",
        action="store_true",
        help="每步打印 18 维 hardware_action（绝对可执行）",
    )
    return p


def _print_hw(step_result) -> None:
    hw = step_result.step.hardware_action
    print(
        f"  hardware_action(18): {[round(float(x), 6) for x in hw]}",
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)

    clear_config_cache()
    conf_root = args.conf_root or str(CONF_ROOT)
    cfg = load_config(conf_root)

    try:
        _check_hardware(cfg)
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1

    action_cfg = ActionConfig(
        lang_text=args.lang_text,
        control_hz=args.hz,
        max_steps=args.max_steps,
        dry_run=args.dry_run,
        save_d405_dir=args.save_d405,
    )

    if not action_cfg.dry_run:
        logger.warning("dry_run=False：将下发 xArm/XHand")

    runner = RealtimeActionRunner(config=cfg, action_cfg=action_cfg)
    runner.connect()
    try:
        if args.max_steps is not None and args.max_steps <= 0:
            return 0

        runner.policy.reset_rollout()
        n = 0
        period = 1.0 / max(float(action_cfg.control_hz), 1e-3)

        while True:
            t0 = time.perf_counter()
            result = runner.step_once()
            if args.print_hw:
                print(f"step={n} replanned={result.replanned}")
                _print_hw(result)
            n += 1
            if action_cfg.max_steps is not None and n >= action_cfg.max_steps:
                break
            elapsed = time.perf_counter() - t0
            time.sleep(max(0.0, period - elapsed))
    except KeyboardInterrupt:
        logger.info("用户中断")
    finally:
        runner.disconnect()

    logger.info("完成 %d 步", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
