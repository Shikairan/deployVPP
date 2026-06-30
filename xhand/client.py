"""XHandClient：readandact 读写（配置来自 conf）。"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from deployv3.xhand.config_util import materialize_xhand_config
from deployv3.xhand.types import XHandState

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config


def _ensure_readandact(root) -> None:
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)


def build_transform_data(q12_rad: Sequence[float], *, side: str) -> Dict[str, Any]:
    if side not in ("left", "right"):
        raise ValueError(f"side 应为 left/right，得到 {side!r}")
    q = [float(x) for x in q12_rad]
    if len(q) != 12:
        raise ValueError(f"hand 需要 12 维，得到 {len(q)}")
    data: Dict[str, Any] = {"left": None, "right": None}
    data[side] = q
    return data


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

    def execute_q12_rad(self, q12_rad: Sequence[float]) -> None:
        if self._node is None:
            raise RuntimeError("XHand 未连接")
        _ensure_readandact(self._readandact_root)
        from hand_control import send_hand_command  # noqa: WPS433

        q = [float(x) for x in q12_rad]
        if self.cmd_degrees:
            q = [math.degrees(x) for x in q]
        transform_data = build_transform_data(q, side=self.side)
        send_hand_command(self._node, transform_data, control_paras=None)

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
