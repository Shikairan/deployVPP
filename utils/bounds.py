"""从 conf JSON 加载 state/action 归一化 bounds。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class NormalizationBounds:
    state_min: np.ndarray
    state_max: np.ndarray
    action_min: np.ndarray
    action_max: np.ndarray

    def normalize_state(self, state_19: np.ndarray) -> np.ndarray:
        return normalize_bound(state_19, self.state_min, self.state_max)

    def denormalize_action(self, action_18: np.ndarray) -> np.ndarray:
        return denormalize_bound(action_18, self.action_min, self.action_max)


def normalize_bound(
    data: np.ndarray,
    data_min: np.ndarray,
    data_max: np.ndarray,
    clip_min: float = -1,
    clip_max: float = 1,
    eps: float = 1e-8,
) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)
    data_min = np.asarray(data_min, dtype=np.float64).reshape(-1)
    data_max = np.asarray(data_max, dtype=np.float64).reshape(-1)
    ndata = 2 * (data - data_min) / (data_max - data_min + eps) - 1
    return np.clip(ndata, clip_min, clip_max)


def denormalize_bound(
    data: np.ndarray,
    data_min: np.ndarray,
    data_max: np.ndarray,
    clip_min: float = -1,
    clip_max: float = 1,
    eps: float = 1e-8,
) -> np.ndarray:
    data = np.asarray(data, dtype=np.float64)
    data_min = np.asarray(data_min, dtype=np.float64).reshape(-1)
    data_max = np.asarray(data_max, dtype=np.float64).reshape(-1)
    clip_range = clip_max - clip_min
    return (data - clip_min) / clip_range * (data_max - data_min) + data_min


def load_bounds(path: str | Path) -> NormalizationBounds:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"bounds 文件不存在: {path}")
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    s_min = np.asarray(data["state_01"], dtype=np.float64).reshape(19)
    s_max = np.asarray(data["state_99"], dtype=np.float64).reshape(19)
    a_min = np.asarray(data["action_01"], dtype=np.float64).reshape(18)
    a_max = np.asarray(data["action_99"], dtype=np.float64).reshape(18)
    return NormalizationBounds(
        state_min=s_min,
        state_max=s_max,
        action_min=a_min,
        action_max=a_max,
    )
