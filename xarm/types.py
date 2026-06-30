from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class XArmState:
    arm_end_pose_6: List[float]  # x,y,z m + rx,ry,rz rad
    arm_qpos_7: Optional[List[float]] = None  # rad
