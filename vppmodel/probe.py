from __future__ import annotations

import argparse

import numpy as np
import torch

from deployv3.conf.loader import load_config


def main() -> int:
    p = argparse.ArgumentParser(description="deployv3 vppmodel probe (mock tensors)")
    p.add_argument("--conf-root", default=None)
    p.add_argument("--load-model", action="store_true", help="实际加载 GPU 模型（需权重）")
    args = p.parse_args()
    cfg = load_config(args.conf_root) if args.conf_root else load_config()
    print("checkpoint:", cfg.checkpoint_path)
    print("vae:", cfg.vae_path)
    print("clip:", cfg.clip_path)
    if not args.load_model:
        print("dry probe ok (pass --load-model to instantiate VppPolicy)")
        return 0
    from deployv3.vppmodel.policy import VppPolicy

    policy = VppPolicy(config=cfg)
    d435 = torch.randn(1, 1, 4, 32, 32)
    d405 = torch.randn(1, 1, 4, 32, 32)
    state = torch.zeros(1, 1, 19)
    pred, replanned = policy.forward(d435, d405, state, "grasp the object", fresh=True)
    print("pred shape:", pred.shape, "replanned:", replanned)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
