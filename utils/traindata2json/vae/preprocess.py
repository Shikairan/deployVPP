"""Camera-specific spatial preprocessing: 1280x720 -> 1:1 -> 256x256."""

from __future__ import annotations

import torch
import torch.nn.functional as F

# uint8 black -> normalized [-1, 1]
PAD_VALUE_NORM = -1.0

D435_RGB = "d435_rgb"
D405_RGB = "d405_rgb"

EXPECTED_HEIGHT = 720
EXPECTED_WIDTH = 1280
OUTPUT_SIZE = 256
D405_PAD_TOP_BOTTOM = 280


def assert_input_shape(x: torch.Tensor) -> None:
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"expected (B, 3, H, W), got {tuple(x.shape)}")
    _, _, h, w = x.shape
    if h != EXPECTED_HEIGHT or w != EXPECTED_WIDTH:
        raise ValueError(
            f"expected {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}, got {w}x{h}"
        )


def preprocess_d435(x: torch.Tensor, *, output_size: int = OUTPUT_SIZE) -> torch.Tensor:
    """Crop top-left 720x720, then resize to output_size square."""
    assert_input_shape(x)
    x = x[:, :, 0:720, 0:720]
    return F.interpolate(
        x, size=(output_size, output_size), mode="bilinear", align_corners=False
    )


def preprocess_d405(
    x: torch.Tensor,
    *,
    pad_top_bottom: int = D405_PAD_TOP_BOTTOM,
    output_size: int = OUTPUT_SIZE,
) -> torch.Tensor:
    """Pad top/bottom to 1280x1280, then resize to output_size square."""
    assert_input_shape(x)
    x = F.pad(x, (0, 0, pad_top_bottom, pad_top_bottom), value=PAD_VALUE_NORM)
    return F.interpolate(
        x, size=(output_size, output_size), mode="bilinear", align_corners=False
    )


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
        return preprocess_d405(
            x, pad_top_bottom=d405_pad_top_bottom, output_size=output_size
        )
    raise ValueError(f"unknown camera {camera!r}; expected {D435_RGB!r} or {D405_RGB!r}")
