"""真机集成测试前置检查（pytest 与直接 python3 共用）。"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config


def lang_text_from_env(default: str = "pick the object") -> str:
    return os.environ.get("VPPFORWARD_LANG_TEXT", default)


def check_hardware(cfg: "DeployV3Config") -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA（VAE + VPP 推理）")
    if not cfg.checkpoint_path.is_file():
        raise RuntimeError(f"checkpoint 不存在: {cfg.checkpoint_path}")
    for key in ("d435_serial", "d405_serial"):
        serial = str(cfg.realsense.get(key, ""))
        if not serial or "<" in serial:
            raise RuntimeError(f"请在 conf/realsense.yaml 配置 {key}")
