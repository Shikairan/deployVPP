"""XArmClient：单连接读 state + servo 下发。"""

from __future__ import annotations

import logging
import math
import sys
from typing import TYPE_CHECKING, List, Optional, Sequence

from deployv3.xarm.codec import clamp_pose6_min_z_m, sdk_pose_to_vpp_rpy6, vpp_rpy6_to_sdk_pose
from deployv3.xarm.types import XArmState

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config

logger = logging.getLogger(__name__)


def _ret_code(ret) -> int:
    if isinstance(ret, int):
        return ret
    if isinstance(ret, (tuple, list)) and len(ret) > 0 and isinstance(ret[0], int):
        return ret[0]
    return -1


def _ret_data(ret, default=None):
    if isinstance(ret, (tuple, list)) and len(ret) > 1:
        return ret[1]
    return default


def _ensure_xarm_sdk(sdk_root) -> None:
    s = str(sdk_root)
    if s not in sys.path:
        sys.path.insert(0, s)


class XArmClient:
    def __init__(self, config: Optional["DeployV3Config"] = None) -> None:
        if config is None:
            from deployv3.conf.loader import load_config

            config = load_config()
        self._cfg = config
        xc = config.xarm
        self.robot_ip = str(xc["robot_ip"])
        self.servo_mode = int(xc.get("servo_mode", 1))
        self.min_arm_z_m = float(xc.get("min_arm_z_m", 0.12))
        self._sdk_root = config.xarm_sdk_root
        self._arm = None
        self._connected = False

    def connect(self) -> bool:
        _ensure_xarm_sdk(self._sdk_root)
        from xarm.wrapper import XArmAPI  # noqa: WPS433

        self._arm = XArmAPI(self.robot_ip)
        if _ret_code(self._arm.motion_enable(enable=True)) != 0:
            raise RuntimeError("xArm motion_enable 失败")
        if _ret_code(self._arm.set_mode(self.servo_mode)) != 0:
            raise RuntimeError(f"xArm set_mode({self.servo_mode}) 失败")
        if _ret_code(self._arm.set_state(state=0)) != 0:
            raise RuntimeError("xArm set_state 失败")
        self._connected = True
        return True

    def disconnect(self) -> None:
        if self._arm is not None and self._connected:
            try:
                self._arm.disconnect()
            except Exception as exc:
                logger.warning("xArm disconnect: %s", exc)
        self._connected = False
        self._arm = None

    def read_state(self) -> XArmState:
        if not self._connected or self._arm is None:
            raise RuntimeError("xArm 未连接，请先 connect()")
        ret = self._arm.get_position()
        if _ret_code(ret) != 0:
            raise RuntimeError(f"xArm get_position 失败: {ret}")
        pose_sdk = list(_ret_data(ret, []))
        pose6 = sdk_pose_to_vpp_rpy6(pose_sdk)

        arm_q: Optional[List[float]] = None
        ret_a = self._arm.get_servo_angle()
        if _ret_code(ret_a) == 0:
            deg = list(_ret_data(ret_a, []))
            arm_q = [math.radians(float(x)) for x in deg]

        return XArmState(arm_end_pose_6=pose6, arm_qpos_7=arm_q)

    def execute_pose6(self, pose6_m_rad: Sequence[float]) -> bool:
        if not self._connected or self._arm is None:
            raise RuntimeError("xArm 未连接")
        pose6, clamped = clamp_pose6_min_z_m(pose6_m_rad, self.min_arm_z_m)
        if clamped:
            logger.warning("xArm z 已限制到 min_arm_z_m=%.4f", self.min_arm_z_m)
        pose_sdk = vpp_rpy6_to_sdk_pose(pose6)
        ret = self._arm.set_servo_cartesian(pose_sdk)
        ok = _ret_code(ret) == 0
        if not ok:
            logger.warning("xArm set_servo_cartesian 失败: %s", ret)
        return ok

    @property
    def is_connected(self) -> bool:
        return self._connected and self._arm is not None
