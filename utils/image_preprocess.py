"""相机空间预处理（与训练 preprocess.py 一致）。"""

from __future__ import annotations

import torch
import torch.nn.functional as F

PAD_VALUE_NORM = -1.0
D435_RGB = "d435_rgb"
D405_RGB = "d405_rgb"
EXPECTED_HEIGHT = 720
EXPECTED_WIDTH = 1280
OUTPUT_SIZE = 256
D405_PAD_TOP_BOTTOM = 280


def uint8_to_norm_tensor(rgb) -> torch.Tensor:
    import numpy as np

    t = torch.from_numpy(np.asarray(rgb, dtype=np.uint8)).permute(2, 0, 1).unsqueeze(0).float()
    return t / 255.0 * 2.0 - 1.0


def preprocess_d435(x: torch.Tensor, *, output_size: int = OUTPUT_SIZE) -> torch.Tensor:
    x = x[:, :, 0:720, 0:720]
    return F.interpolate(x, size=(output_size, output_size), mode="bilinear", align_corners=False)


def preprocess_d405(
    x: torch.Tensor,
    *,
    pad_top_bottom: int = D405_PAD_TOP_BOTTOM,
    output_size: int = OUTPUT_SIZE,
) -> torch.Tensor:
    x = F.pad(x, (0, 0, pad_top_bottom, pad_top_bottom), value=PAD_VALUE_NORM)
    return F.interpolate(x, size=(output_size, output_size), mode="bilinear", align_corners=False)


def preprocess_by_camera(
    x: torch.Tensor,
    camera: str,
    *,
    output_size: int = OUTPUT_SIZE,
    d405_pad_top_bottom: int = D405_PAD_TOP_BOTTOM,
) -> torch.Tensor:
    if camera == D435_RGB:
        return preprocess_d435(x, output_size=output_size)
    if camera == D405_RGB:
        return preprocess_d405(x, pad_top_bottom=d405_pad_top_bottom, output_size=output_size)
    raise ValueError(f"unknown camera {camera!r}")
