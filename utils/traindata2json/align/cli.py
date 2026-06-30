"""CLI for D435-master episode alignment."""

from __future__ import annotations

import argparse
from pathlib import Path

from traindata2json.align.align import (
    MASTER_CHANNEL_DEFAULT,
    SLAVE_CHANNELS_DEFAULT,
    AlignConfig,
    align_episode,
    write_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Align episode timelines to D435 camera timestamps (nearest-neighbor slaves)."
    )
    parser.add_argument("--episode-dir", type=Path, required=True, help="Episode root with */timeline.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="Output align_manifest.jsonl")
    parser.add_argument("--meta-output", type=Path, default=None, help="Optional align_meta.json path")
    parser.add_argument(
        "--master-channel",
        default=MASTER_CHANNEL_DEFAULT,
        help=f"Master clock channel (default {MASTER_CHANNEL_DEFAULT})",
    )
    parser.add_argument(
        "--slave-channels",
        nargs="+",
        default=list(SLAVE_CHANNELS_DEFAULT),
        help="Slave channels matched by nearest timestamp to each master frame",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=2,
        help="After align, keep every Nth frame (default 2 ≈ half D435 rate)",
    )
    parser.add_argument(
        "--frame-offset",
        type=int,
        default=1,
        help="Start index for decimation (default 1 = 0-based odd indices 1,3,5,…)",
    )
    args = parser.parse_args()

    config = AlignConfig(
        master_channel=args.master_channel,
        slave_channels=args.slave_channels,
        frame_stride=args.frame_stride,
        frame_offset=args.frame_offset,
    )
    rows, meta = align_episode(args.episode_dir, config)
    meta_path = args.meta_output
    if meta_path is None and args.output.parent != Path("."):
        meta_path = args.output.parent / "align_meta.json"
    write_manifest(rows, args.output, meta=meta, meta_path=meta_path)

    if meta.get("T_full", meta["T"]) != meta["T"]:
        print(
            f"aligned T={meta['T']} frames "
            f"(from T_full={meta['T_full']}, stride={meta['frame_stride']}, "
            f"offset={meta['frame_offset']}, master={config.master_channel}) -> {args.output}"
        )
    else:
        print(f"aligned T={meta['T']} frames (master={config.master_channel}) -> {args.output}")
    print(
        f"d435 median_dt={meta['d435_median_dt']:.4f}s max_dt={meta['d435_max_dt']:.4f}s"
    )
    if meta_path:
        print(f"meta -> {meta_path}")


if __name__ == "__main__":
    main()
