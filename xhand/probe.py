from __future__ import annotations

import argparse
import logging

from deployv3.conf.loader import load_config
from deployv3.xhand.client import XHandClient


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description="deployv3 XHand probe")
    p.add_argument("--conf-root", default=None)
    args = p.parse_args()
    cfg = load_config(args.conf_root) if args.conf_root else load_config()
    client = XHandClient(config=cfg)
    try:
        client.connect()
        state = client.read_state()
        print("q12(rad):", [round(x, 4) for x in state.hand_qpos_12])
        return 0
    finally:
        client.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
