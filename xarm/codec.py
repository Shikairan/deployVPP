"""xArm SDK mm+deg 与 VPP m+rad 互转。"""

from __future__ import annotations

import math
from typing import List, Sequence


def sdk_pose_to_vpp_rpy6(pose_sdk_mm_deg: Sequence[float]) -> List[float]:
    p = [float(x) for x in pose_sdk_mm_deg]
    if len(p) != 6:
        raise ValueError(f"pose_sdk 需要 6 维，得到 {len(p)}")
    return [
        p[0] / 1000.0,
        p[1] / 1000.0,
        p[2] / 1000.0,
        math.radians(p[3]),
        math.radians(p[4]),
        math.radians(p[5]),
    ]


def vpp_rpy6_to_sdk_pose(pose6_m_rad: Sequence[float]) -> List[float]:
    p = [float(x) for x in pose6_m_rad]
    if len(p) != 6:
        raise ValueError(f"pose6 需要 6 维，得到 {len(p)}")
    return [
        p[0] * 1000.0,
        p[1] * 1000.0,
        p[2] * 1000.0,
        math.degrees(p[3]),
        math.degrees(p[4]),
        math.degrees(p[5]),
    ]


def clamp_pose6_min_z_m(
    pose6_m_rad: Sequence[float],
    min_z_m: float | None,
) -> tuple[List[float], bool]:
    p = [float(x) for x in pose6_m_rad]
    if len(p) != 6:
        raise ValueError(f"pose6 需要 6 维，得到 {len(p)}")
    if min_z_m is None or min_z_m <= 0:
        return p, False
    if p[2] < min_z_m:
        p[2] = min_z_m
        return p, True
    return p, False
