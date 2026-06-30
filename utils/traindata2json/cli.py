"""
一键将 ZMQ 落盘任务目录转为 VPP 训练数据集。

用法::

    cd video-prediction-policy-main
    python -m traindata2json <原始数据目录> <输出目录>

示例::

    /root/miniconda3/envs/rsl/bin/python -m traindata2json \\
        ../rsxarm/task2 \\
        xhandtraindata

原始目录结构（与 ``rsxarm/task2`` 相同）::

    task2/
      task.txt              # 任务描述 → annotation texts
      ep_YYYYMMDD_HHMMSS/
        d435_rgb/timeline.jsonl + images/
        d405_rgb/ ...
        arm_right/ ...
        hand_qpos/ ...
        action/ ...

输出目录结构（与 ``xhandtraindata`` 相同）::

    xhandtraindata/
      annotation/{train|val}/{id}.json
      latent_videos/{train|val}/{id}/0.pt, 1.pt
      episode_registry.jsonl
      batch_summary.json
      batch_failures.log

每次运行默认**清空**输出目录；``episode_id`` 从 0 起按扫描顺序编号。
train/val：``index % 50 == 4`` → val，否则 train（同 ``step1_prepare_latent.py``）。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from traindata2json._paths import DEFAULT_VAE_PATH
from traindata2json.batch.run import BatchConfig, discover_episodes, run_all

logger = logging.getLogger(__name__)


def validate_source_dir(source_dir: Path) -> list[Path]:
    """Check source layout and return discoverable episodes."""
    source_dir = source_dir.resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source directory not found: {source_dir}")

    task_txt = source_dir / "task.txt"
    if not task_txt.is_file():
        logger.warning("missing task.txt at %s (pack will fail without it)", task_txt)

    episodes = discover_episodes([source_dir])
    if not episodes:
        raise ValueError(
            f"no episodes under {source_dir} "
            "(expected ep_*/d435_rgb/timeline.jsonl)"
        )
    return episodes


def build_config(args: argparse.Namespace) -> BatchConfig:
    return BatchConfig(
        scan_roots=[args.source_dir],
        dataset_root=args.output_dir,
        work_root=args.work_root,
        vae_path=args.vae_path,
        python=args.python,
        val_modulo=args.val_modulo,
        val_remainder=args.val_remainder,
        clear_output_dir=not args.no_clear_output,
        vae_device=args.device,
        vae_batch_size=args.batch_size,
        keep_work_dir=args.keep_work,
        failure_log=args.failure_log,
        align_frame_stride=args.frame_stride,
        align_frame_offset=args.frame_offset,
        hand_state_degrees_to_rad=not args.no_hand_state_degrees_to_rad,
        hand_action_degrees_to_rad=args.hand_action_degrees_to_rad,
    )


def cmd_convert(args: argparse.Namespace) -> int:
    episodes = validate_source_dir(args.source_dir)

    logger.info("source: %s (%d episodes)", args.source_dir.resolve(), len(episodes))
    logger.info("output: %s", args.output_dir.resolve())
    val_count = sum(1 for i in range(len(episodes)) if i % args.val_modulo == args.val_remainder)
    logger.info(
        "split rule: val if index %% %d == %d (~%d val, ~%d train)",
        args.val_modulo,
        args.val_remainder,
        val_count,
        len(episodes) - val_count,
    )
    if args.dry_run:
        for i, ep in enumerate(episodes):
            split = "val" if i % args.val_modulo == args.val_remainder else "train"
            print(f"{i}\t{split}\t{ep}")
        return 0

    config = build_config(args)
    results = run_all(config)

    summary_path = Path(args.output_dir) / "batch_summary.json"
    print(
        json.dumps(
            {
                "source_dir": str(args.source_dir.resolve()),
                "output_dir": str(args.output_dir.resolve()),
                "episodes_discovered": len(episodes),
                "episodes_processed": len(results),
                "summary_file": str(summary_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="traindata2json",
        description=(
            "Convert ZMQ episode directory (rsxarm/task2 layout) "
            "to VPP training dataset (xhandtraindata layout)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "source_dir",
        type=Path,
        help="Raw data root containing task.txt and ep_*/ subdirs",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Dataset output root (annotation/, latent_videos/, …)",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter for subprocess steps (use rsl env if VAE needs CUDA)",
    )
    parser.add_argument(
        "--vae-path",
        type=Path,
        default=Path(DEFAULT_VAE_PATH),
        help="SVD VAE model directory",
    )
    parser.add_argument("--device", default="cuda", help="VAE device (cuda/cpu)")
    parser.add_argument("--batch-size", type=int, default=64, help="VAE encode batch size")
    parser.add_argument(
        "--val-modulo",
        type=int,
        default=50,
        help="val when episode_index %% val_modulo == val_remainder (default 50)",
    )
    parser.add_argument(
        "--val-remainder",
        type=int,
        default=4,
        help="val remainder (default 4, same as step1_prepare_latent.py)",
    )
    parser.add_argument(
        "--no-clear-output",
        action="store_true",
        help="Do not wipe output_dir before conversion (default: clear and restart ids at 0)",
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=Path("/tmp/traindata2json"),
        help="Per-episode temp dir for align/stitch intermediates",
    )
    parser.add_argument(
        "--failure-log",
        type=Path,
        default=None,
        help="Failure log path (default: <output_dir>/batch_failures.log)",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=2,
        help="After D435 align, keep every Nth frame (default 2)",
    )
    parser.add_argument(
        "--frame-offset",
        type=int,
        default=1,
        help="Decimation start index; 1 = odd 0-based indices 1,3,5,…",
    )
    parser.add_argument(
        "--no-hand-state-degrees-to-rad",
        action="store_true",
        help="Do not convert hand_qpos state from degrees to radians",
    )
    parser.add_argument(
        "--hand-action-degrees-to-rad",
        action="store_true",
        help="Also convert action hand dims from degrees (default: off)",
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="Keep per-episode temp files under --work-root",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only list episodes that would be processed",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Debug logging",
    )
    parser.set_defaults(func=cmd_convert)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
