"""12 维关节目标 → xhand_tele_ops 所需的 transform_data 字典（与示教 ZMQ 同构）。"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence


def build_transform_data(q12: Sequence[float], *, side: str) -> Dict[str, Any]:
    """
    将 12 维关节填入 ``{"left": None, "right": None}`` 结构的一侧。

    ``q12`` 单位须与示教 ZMQ ``action.right`` / ``send_data_xhand`` 一致：**弧度**。
    """
    if side not in ("left", "right"):
        raise ValueError(f"side 应为 left/right，得到 {side!r}")
    q: List[float] = [float(x) for x in q12]
    if len(q) != 12:
        raise ValueError(f"hand 需要 12 维，得到 {len(q)}")
    data: Dict[str, Any] = {"left": None, "right": None}
    data[side] = q
    return data


def joints_rad_to_hw_units(
    q12_rad: Sequence[float],
    *,
    degrees: bool = False,
) -> List[float]:
    """策略/状态常用弧度 → transform_data 内关节值（默认保持弧度）。"""
    q = [float(x) for x in q12_rad]
    if len(q) != 12:
        raise ValueError(f"hand 需要 12 维，得到 {len(q)}")
    if degrees:
        return [math.degrees(x) for x in q]
    return q


def joints_to_transform_data(
    q12_rad: Sequence[float],
    *,
    side: str,
    degrees: bool = False,
) -> Dict[str, Any]:
    """弧度关节 → transform_data（deploy 闭环主入口；默认不转度）。"""
    return build_transform_data(
        joints_rad_to_hw_units(q12_rad, degrees=degrees),
        side=side,
    )
