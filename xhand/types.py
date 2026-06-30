from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class XHandState:
    hand_qpos_12: List[float]  # rad
