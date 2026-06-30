"""EncodeAndDecode CLI 探针。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_DEPLOY_ROOT = Path(__file__).resolve().parents[2]
if str(_DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEPLOY_ROOT))


def main() -> int:
    p = argparse.ArgumentParser(description="deployv3 EncodeAndDecode probe")
    p.add_argument("--conf-root", default=None)
    p.add_argument("--dry-run", action="store_true", help="连接硬件并 encode（需相机+真机）")
    p.add_argument("--decode-zero", action="store_true", help="单步零 action decode")
    p.add_argument("--decode-chunk", action="store_true", help="零 (8,18) chunk decode")
    p.add_argument("--execute", action="store_true", help="配合 --decode-chunk 真机下发（慎用）")
    p.add_argument(
        "--anchor-pose6",
        nargs=6,
        type=float,
        default=None,
        metavar=("X", "Y", "Z", "R", "P", "YAW"),
        help="decode 用 anchor pose6（默认 0.2,0.3,0.25,0,0,0）",
    )
    args = p.parse_args()

    from deployv3.conf.loader import load_config
    from deployv3.EncodeAndDecode import VppEncodeDecode
    from deployv3.EncodeAndDecode.decode import decode_chunk_to_hardware, decode_step_to_hardware
    from deployv3.utils.action_decoder import VppActionDecoder

    cfg = load_config(args.conf_root) if args.conf_root else load_config()
    default_anchor = [0.2, 0.3, 0.25, 0.0, 0.0, 0.0]
    anchor_pose6 = np.asarray(
        args.anchor_pose6 if args.anchor_pose6 is not None else default_anchor,
        dtype=np.float64,
    )

    if args.decode_zero or args.decode_chunk:
        from deployv3.utils.bounds import load_bounds

        decoder = VppActionDecoder(config=cfg)
        bounds = load_bounds(cfg.bounds_path)
        if args.decode_zero:
            from deployv3.utils.bounds import normalize_bound

            action_norm = normalize_bound(
                np.zeros(18), bounds.action_min, bounds.action_max
            )
            hw, arm, hand = decode_step_to_hardware(action_norm, anchor_pose6, decoder)
            print("anchor pose6:", [round(x, 4) for x in anchor_pose6])
            print("hardware_action[:6]:", [round(x, 4) for x in hw[:6]])
            print("hand_q12[:3]:", [round(x, 4) for x in hand[:3]])
            return 0

        from deployv3.utils.bounds import normalize_bound

        row = normalize_bound(np.zeros(18), bounds.action_min, bounds.action_max)
        pred = np.tile(row, (8, 1))
        hw, arm, _hand = decode_chunk_to_hardware(pred, anchor_pose6, decoder)
        print("anchor pose6:", [round(x, 4) for x in anchor_pose6])
        for k in range(8):
            print(
                f"frame {k} arm_pose6:",
                [round(x, 4) for x in arm[k]],
            )
        if args.execute:
            enc = VppEncodeDecode(config=cfg)
            enc.connect()
            try:
                chunk = enc.decode_chunk(pred, anchor_pose6=anchor_pose6)
                enc.execute_chunk(chunk, hz=5.0)
            finally:
                enc.disconnect()
        return 0

    if args.dry_run:
        enc = VppEncodeDecode(config=cfg)
        enc.connect()
        try:
            snap = enc.read_snapshot()
            vin = enc.encode(snap, "probe task")
            print("d435 shape:", snap.d435_rgb.shape)
            print("d405 shape:", snap.d405_rgb.shape)
            print("rgb_static:", tuple(vin.rgb_static.shape))
            print("rgb_gripper:", tuple(vin.rgb_gripper.shape))
            print("state_norm:", tuple(vin.state_norm.shape))
            print("anchor pose6:", [round(x, 4) for x in snap.arm.arm_end_pose_6])
        finally:
            enc.disconnect()
        return 0

    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
