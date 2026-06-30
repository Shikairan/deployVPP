"""xArm 探针：connect + read_state。"""
from __future__ import annotations

import argparse
import logging

from deployv3.conf.loader import load_config
from deployv3.xarm.client import XArmClient


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description="deployv3 xArm probe")
    p.add_argument("--conf-root", default=None)
    args = p.parse_args()
    cfg = load_config(args.conf_root) if args.conf_root else load_config()
    client = XArmClient(config=cfg)
    try:
        if not client.connect():
            return 1
        state = client.read_state()
        print("pose6(m+rad):", [round(x, 4) for x in state.arm_end_pose_6])
        if state.arm_qpos_7:
            print("qpos7(rad)[:3]:", [round(x, 4) for x in state.arm_qpos_7[:3]])
        return 0
    finally:
        client.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
