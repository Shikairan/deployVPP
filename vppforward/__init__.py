"""VPP 完整 forward 闭环：硬件采集 → 推理 → 可执行 action。"""

from deployv3.vppforward.runner import VppForward
from deployv3.vppforward.types import ForwardConfig, ForwardResult

__all__ = ["VppForward", "ForwardConfig", "ForwardResult"]
