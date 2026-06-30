"""deployv3 action 真机闭环 CLI。"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_DEPLOY_ROOT = Path(__file__).resolve().parents[2]
if str(_DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEPLOY_ROOT))

from deployv3.action.config import ActionConfig
from deployv3.action.runner import RealtimeActionRunner
from deployv3.conf.loader import clear_config_cache, load_config


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="deployv3 真机 step 闭环：采集 → 推理 → 执行")
    p.add_argument("--conf-root", default=None, help="deployv3 conf 根目录")
    p.add_argument("--task", "--lang-text", dest="lang_text", default="pick the object")
    p.add_argument("--hz", type=float, default=5.0, help="控制频率")
    p.add_argument("--max-steps", type=int, default=None, help="最多步数；默认直到 Ctrl+C")
    p.add_argument("--dry-run", action="store_true", default=True, help="仅打印不下发（默认）")
    p.add_argument("--no-dry-run", action="store_false", dest="dry_run", help="真机下发")
    p.add_argument("--save-d405", default=None, metavar="DIR", help="保存 D405 RGB 帧目录")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)

    clear_config_cache()
    cfg = load_config(args.conf_root) if args.conf_root else load_config()

    action_cfg = ActionConfig(
        lang_text=args.lang_text,
        control_hz=args.hz,
        max_steps=args.max_steps,
        dry_run=args.dry_run,
        save_d405_dir=args.save_d405,
    )

    runner = RealtimeActionRunner(config=cfg, action_cfg=action_cfg)
    runner.connect()
    try:
        runner.run()
    finally:
        runner.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
