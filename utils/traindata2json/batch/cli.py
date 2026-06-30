"""CLI for batch episode processing."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from traindata2json._paths import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_VAE_PATH,
    DEFAULT_WORK_ROOT,
)
from traindata2json.batch.run import BatchConfig, discover_episodes, run_all, run_episode

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def cmd_run_one(args: argparse.Namespace) -> None:
    config = BatchConfig(
        dataset_root=args.dataset_root,
        work_root=args.work_root,
        vae_path=args.vae_path,
        vae_device=args.device,
        vae_batch_size=args.batch_size,
        keep_work_dir=args.keep_work,
    )
    summary = run_episode(
        args.episode_dir,
        episode_id=args.episode_id,
        config=config,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def cmd_run_all(args: argparse.Namespace) -> None:
    scan_roots = args.scan_root if args.scan_root else None
    config = BatchConfig(
        scan_roots=scan_roots or BatchConfig().scan_roots,
        dataset_root=args.dataset_root,
        work_root=args.work_root,
        vae_path=args.vae_path,
        val_modulo=args.val_modulo,
        val_remainder=args.val_remainder,
        clear_output_dir=not args.no_clear_output,
        vae_device=args.device,
        vae_batch_size=args.batch_size,
        keep_work_dir=args.keep_work,
        failure_log=args.failure_log,
    )
    results = run_all(config)
    print(f"completed {len(results)} episodes -> {args.dataset_root}")


def cmd_list(args: argparse.Namespace) -> None:
    roots = args.scan_root or BatchConfig().scan_roots
    eps = discover_episodes(roots)
    for ep in eps:
        print(ep)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch process rsxarm episodes to xhandtraindata.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(DEFAULT_DATASET_ROOT),
    )
    parser.add_argument("--work-root", type=Path, default=Path(DEFAULT_WORK_ROOT))
    parser.add_argument(
        "--vae-path",
        type=Path,
        default=Path(DEFAULT_VAE_PATH),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-modulo", type=int, default=50)
    parser.add_argument("--val-remainder", type=int, default=4)
    parser.add_argument(
        "--no-clear-output",
        action="store_true",
        help="Keep existing output_dir contents (default: clear before run-all)",
    )
    parser.add_argument("--keep-work", action="store_true")
    parser.add_argument("--failure-log", type=Path, default=None)
    parser.add_argument(
        "--scan-root",
        action="append",
        default=None,
        help="Repeatable; default task1+task2",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_one = sub.add_parser("run-one", help="Process single episode")
    p_one.add_argument("--episode-dir", type=Path, required=True)
    p_one.add_argument("--episode-id", type=int, default=None)
    p_one.set_defaults(func=cmd_run_one)

    p_all = sub.add_parser("run-all", help="Process all discovered episodes")
    p_all.set_defaults(func=cmd_run_all)

    p_list = sub.add_parser("list", help="List discoverable episodes")
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
