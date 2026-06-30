"""CLI for stitching proprio (states/actions)."""

from __future__ import annotations

import argparse
from pathlib import Path

from traindata2json.stitch.stitch import StitchConfig, stitch_proprio, write_proprio


def main() -> None:
    parser = argparse.ArgumentParser(description="Stitch arm7d + hand into proprio.json (T x 19).")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument("--arm7d-state", type=Path, required=True)
    parser.add_argument("--arm7d-action", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hand-state-channel", default="hand_qpos")
    parser.add_argument("--hand-action-channel", default="action")
    parser.add_argument("--hand-key", default="right")
    parser.add_argument(
        "--hand-state-degrees-to-rad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Convert hand_qpos 12-d state from degrees to radians (default: on)",
    )
    parser.add_argument(
        "--hand-action-degrees-to-rad",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Convert action 12-d hand command from degrees (default: off; ZMQ is radians)",
    )
    args = parser.parse_args()

    stitch_cfg = StitchConfig(
        hand_state_degrees_to_rad=args.hand_state_degrees_to_rad,
        hand_action_degrees_to_rad=args.hand_action_degrees_to_rad,
    )
    proprio = stitch_proprio(
        args.manifest,
        args.episode_dir,
        args.arm7d_state,
        args.arm7d_action,
        hand_state_channel=args.hand_state_channel,
        hand_action_channel=args.hand_action_channel,
        hand_key=args.hand_key,
        config=stitch_cfg,
    )
    write_proprio(proprio, args.output)
    print(f"stitched T={proprio['video_length']} -> {args.output}")


if __name__ == "__main__":
    main()
