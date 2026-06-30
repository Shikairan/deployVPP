from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CameraFrame:
    d435_rgb: np.ndarray
    d405_rgb: np.ndarray
    timestamp: float
