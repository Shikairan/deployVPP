"""CLI for euler (6D) -> quaternion (7D) conversion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from traindata2json.euler2quat.convert import (
    ConvertConfig,
    arm7d_from_manifest,
    convert_pose6_file,
    pose6_to_pose7,
    write_arm7d_jsonl,
)


def cmd_from_manifest(args: argparse.Namespace) -> None:
    config = ConvertConfig(
        mm_to_m=not args.no_mm_to_m,
        euler_order=args.euler_order,
        enforce_positive_w=not args.no_enforce_positive_w,
    )
    state_rows, action_rows = arm7d_from_manifest(
        args.manifest,
        args.episode_dir,
        config=config,
        arm_channel=args.arm_channel,
    )
    write_arm7d_jsonl(state_rows, args.out_state)
    write_arm7d_jsonl(action_rows, args.out_action)
    print(f"wrote {len(state_rows)} rows -> {args.out_state}")
    print(f"wrote {len(action_rows)} rows -> {args.out_action}")


def cmd_convert_file(args: argparse.Namespace) -> None:
    config = ConvertConfig(
        mm_to_m=not args.no_mm_to_m,
        euler_order=args.euler_order,
        enforce_positive_w=not args.no_enforce_positive_w,
    )
    convert_pose6_file(
        args.input,
        args.output,
        config=config,
        input_key=args.input_key,
        output_key=args.output_key,
    )
    print(f"converted -> {args.output}")


def cmd_single(args: argparse.Namespace) -> None:
    pose6 = json.loads(args.pose6)
    pose7 = pose6_to_pose7(
        pose6,
        mm_to_m=not args.no_mm_to_m,
        euler_order=args.euler_order,
        enforce_positive_w=not args.no_enforce_positive_w,
    )
    print(json.dumps(pose7))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert arm 6D (mm+deg) to 7D (m+quat).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("from-manifest", help="Build arm7d jsonl from align manifest")
    p_manifest.add_argument("--manifest", type=Path, required=True)
    p_manifest.add_argument("--episode-dir", type=Path, required=True)
    p_manifest.add_argument("--out-state", type=Path, required=True)
    p_manifest.add_argument("--out-action", type=Path, required=True)
    p_manifest.add_argument("--arm-channel", default="arm_right")
    p_manifest.add_argument("--no-mm-to-m", action="store_true")
    p_manifest.add_argument("--euler-order", default="xyz")
    p_manifest.add_argument("--no-enforce-positive-w", action="store_true")
    p_manifest.set_defaults(func=cmd_from_manifest)

    p_file = sub.add_parser("convert-file", help="Convert pose6 json/jsonl file to pose7")
    p_file.add_argument("--input", type=Path, required=True)
    p_file.add_argument("--output", type=Path, required=True)
    p_file.add_argument("--input-key", default="pose6")
    p_file.add_argument("--output-key", default="pose7")
    p_file.add_argument("--no-mm-to-m", action="store_true")
    p_file.add_argument("--euler-order", default="xyz")
    p_file.add_argument("--no-enforce-positive-w", action="store_true")
    p_file.set_defaults(func=cmd_convert_file)

    p_one = sub.add_parser("single", help="Convert one pose6 JSON array from CLI")
    p_one.add_argument("--pose6", required=True, help='JSON array e.g. "[208,-246,178,-178,-10,-45]"')
    p_one.add_argument("--no-mm-to-m", action="store_true")
    p_one.add_argument("--euler-order", default="xyz")
    p_one.add_argument("--no-enforce-positive-w", action="store_true")
    p_one.set_defaults(func=cmd_single)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
