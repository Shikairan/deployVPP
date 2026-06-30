"""CLI for packing proprio into annotation JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from traindata2json.pack.pack import (
    PackConfig,
    annotation_path,
    load_proprio,
    pack_annotation,
    read_task_text,
    validate_packed,
    write_annotation,
)


def cmd_from_proprio(args: argparse.Namespace) -> None:
    proprio = load_proprio(args.proprio)
    texts = [args.text] if args.text else None
    config = PackConfig(
        dataset_root=args.dataset_root,
        episode_id=args.episode_id,
        split=args.split,
        texts=texts,
        include_videos=not args.no_videos,
    )
    ann = pack_annotation(
        proprio,
        config,
        episode_dir=args.episode_dir,
    )
    out = annotation_path(args.dataset_root, args.split, args.episode_id)
    write_annotation(ann, out)
    report = validate_packed(ann, args.dataset_root)
    print(f"wrote {out}")
    print(json.dumps(report, indent=2))


def cmd_validate(args: argparse.Namespace) -> None:
    with Path(args.annotation).open(encoding="utf-8") as f:
        ann = json.load(f)
    report = validate_packed(ann, args.dataset_root)
    print(json.dumps(report, indent=2))


def cmd_read_task(args: argparse.Namespace) -> None:
    print(read_task_text(args.episode_dir))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack proprio + latents into annotation JSON.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("from-proprio", help="Build annotation/{split}/{id}.json")
    p_pack.add_argument("--proprio", type=Path, required=True)
    p_pack.add_argument("--episode-dir", type=Path, required=True, help="For task.txt lookup")
    p_pack.add_argument("--dataset-root", type=Path, required=True)
    p_pack.add_argument("--episode-id", type=int, required=True)
    p_pack.add_argument("--split", choices=["train", "val"], required=True)
    p_pack.add_argument("--text", default=None, help="Override task.txt")
    p_pack.add_argument("--no-videos", action="store_true")
    p_pack.set_defaults(func=cmd_from_proprio)

    p_val = sub.add_parser("validate", help="Validate annotation + latent files")
    p_val.add_argument("--annotation", type=Path, required=True)
    p_val.add_argument("--dataset-root", type=Path, required=True)
    p_val.set_defaults(func=cmd_validate)

    p_task = sub.add_parser("read-task", help="Print task.txt for episode")
    p_task.add_argument("--episode-dir", type=Path, required=True)
    p_task.set_defaults(func=cmd_read_task)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
