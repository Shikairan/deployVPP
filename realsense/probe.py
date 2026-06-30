from __future__ import annotations

import argparse
import sys

from deployv3.conf.loader import load_config
from deployv3.realsense.camera import RealSenseDualCamera


def main() -> int:
    p = argparse.ArgumentParser(description="deployv3 RealSense probe")
    p.add_argument("--conf-root", default=None)
    p.add_argument("--out-d435", default="/tmp/d435_probe.jpg")
    p.add_argument("--out-d405", default="/tmp/d405_probe.jpg")
    args = p.parse_args()
    cfg = load_config(args.conf_root) if args.conf_root else load_config()
    if "<" in str(cfg.realsense.get("d435_serial", "")):
        print("请在 conf/realsense.yaml 中配置 d435_serial / d405_serial", file=sys.stderr)
        return 2
    cam = RealSenseDualCamera(config=cfg)
    try:
        cam.start()
        frame = cam.grab()
        from PIL import Image

        Image.fromarray(frame.d435_rgb).save(args.out_d435)
        Image.fromarray(frame.d405_rgb).save(args.out_d405)
        print(f"saved {args.out_d435} {args.out_d405} shape={frame.d435_rgb.shape}")
        return 0
    finally:
        cam.stop()


if __name__ == "__main__":
    raise SystemExit(main())
