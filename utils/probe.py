from __future__ import annotations

import argparse

import numpy as np

from deployv3.conf.loader import load_config
from deployv3.utils.action_decoder import VppActionDecoder
from deployv3.utils.bounds import load_bounds
from deployv3.utils.state_codec import build_state_19


def main() -> int:
    p = argparse.ArgumentParser(description="deployv3 utils probe")
    p.add_argument("--conf-root", default=None)
    args = p.parse_args()
    cfg = load_config(args.conf_root) if args.conf_root else load_config()
    bounds = load_bounds(cfg.bounds_path)
    decoder = VppActionDecoder(config=cfg)

    pose6 = [0.2, 0.3, 0.25, 0.1, -0.2, 0.05]
    q12 = [0.1] * 12
    anchor = build_state_19(pose6, q12)
    norm_state = bounds.normalize_state(anchor)
    print("state_norm shape:", norm_state.shape, "sample:", norm_state[:3].round(4).tolist())

    action_norm = np.zeros(18, dtype=np.float64)
    cmd = decoder.decode_step(action_norm, anchor)
    pose_out = decoder.to_arm_pose6(cmd)
    print("decode cmd19 xyz:", cmd[:3].round(4).tolist())
    print("pose6:", [round(x, 4) for x in pose_out])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
