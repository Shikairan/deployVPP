"""XHandClient：readandact 读写（配置来自 conf）。

下发约定：任意 12 维关节（弧度）必须先 ``prepare_transform_data`` 得到
``transform_data``，再 ``send_transform_data``。``transform_data`` 内关节值为**弧度**
（与 ZMQ action.right 一致）；读回 ``read_state`` 时硬件为度，由 ``state_degrees`` 转弧度。
"""

from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from deployv3.xhand.config_util import materialize_xhand_config
from deployv3.xhand.transform import build_transform_data, joints_to_transform_data
from deployv3.xhand.types import XHandState

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config

# 兼容旧 import：from deployv3.xhand.client import build_transform_data
__all__ = [
    "XHandClient",
    "build_transform_data",
    "joints_to_transform_data",
]


def _ensure_readandact(root) -> None:
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)


class XHandClient:
    def __init__(self, config: Optional["DeployV3Config"] = None) -> None:
        if config is None:
            from deployv3.conf.loader import load_config

            config = load_config()
        self._cfg = config
        hc = config.xhand
        self.hand_id = str(hc["hand_id"])
        self.side = str(hc["side"])
        self.state_degrees = bool(hc.get("state_degrees", True))
        self.cmd_degrees = bool(hc.get("cmd_degrees", True))
        self._readandact_root = config.xhand_readandact_root
        self._config_yaml = config.conf_root / "xhand.yaml"
        self._node: Any = None
        self._materialized_yaml: Optional[str] = None

    def connect(self) -> object:
        if self._node is not None:
            return self._node
        _ensure_readandact(self._readandact_root)
        from hand_control import connect_xhand  # noqa: WPS433

        self._materialized_yaml = materialize_xhand_config(
            self._config_yaml,
            search_roots=[self._readandact_root.parent],
        )
        self._node = connect_xhand(self._materialized_yaml)
        return self._node

    def read_state(self, *, force_update: bool = True) -> XHandState:
        if self._node is None:
            raise RuntimeError("XHand 未连接")
        _ensure_readandact(self._readandact_root)
        from hand_control import read_hand_state  # noqa: WPS433

        raw = read_hand_state(self._node, self.hand_id, force_update=force_update)
        if raw is None:
            raise RuntimeError(f"读取 {self.hand_id} 失败")
        q = [float(x) for x in raw]
        if self.state_degrees:
            q = [math.radians(x) for x in q]
        return XHandState(hand_qpos_12=q)

    def prepare_transform_data(self, q12_rad: Sequence[float]) -> Dict[str, Any]:
        """12 维关节（弧度）→ 示教同构 transform_data，供 send_transform_data 使用。"""
        return joints_to_transform_data(
            q12_rad,
            side=self.side,
            degrees=self.cmd_degrees,
        )

    def send_transform_data(
        self,
        transform_data: Dict[str, Any],
        *,
        control_paras: Optional[dict] = None,
    ) -> None:
        """下发已构建的 transform_data（不可直接传 12 维 float 列表）。"""
        if self._node is None:
            raise RuntimeError("XHand 未连接")
        _ensure_readandact(self._readandact_root)
        from hand_control import send_hand_command  # noqa: WPS433

        send_hand_command(
            self._node,
            transform_data,
            control_paras=control_paras,
        )

    def execute_q12_rad(self, q12_rad: Sequence[float]) -> None:
        """便捷封装：prepare_transform_data → send_transform_data。"""
        self.send_transform_data(self.prepare_transform_data(q12_rad))

    def disconnect(self) -> None:
        if self._node is not None:
            try:
                if hasattr(self._node, "shutdown"):
                    self._node.shutdown()
                elif hasattr(self._node, "close"):
                    self._node.close()
            except Exception:
                pass
        self._node = None
