"""RealtimeActionRunner：step 模式采集 → 推理 → 执行闭环。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

from deployv3.action.config import ActionConfig
from deployv3.EncodeAndDecode.types import DecodedStep, HardwareSnapshot
from deployv3.vppforward.runner import VppForward

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config

logger = logging.getLogger(__name__)


@dataclass
class StepResult:
    replanned: bool
    pred_norm: np.ndarray
    step: DecodedStep
    snapshot: HardwareSnapshot
    elapsed_s: float


def _save_d405_rgb(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path, quality=95)


class RealtimeActionRunner:
    def __init__(
        self,
        config: Optional["DeployV3Config"] = None,
        action_cfg: Optional[ActionConfig] = None,
        *,
        forward: Optional[VppForward] = None,
    ) -> None:
        self._fwd = forward or VppForward(config=config)
        self.action_cfg = action_cfg or ActionConfig()
        self._running = False
        self._step_index = 0
        self._d405_save_index = 0

    @property
    def forward(self) -> VppForward:
        return self._fwd

    @property
    def codec(self):
        return self._fwd.codec

    @property
    def policy(self):
        return self._fwd.policy

    def connect(self) -> None:
        self._fwd.connect()

    def disconnect(self) -> None:
        self._fwd.disconnect()

    def _maybe_save_d405(self, rgb: np.ndarray) -> None:
        out_dir = self.action_cfg.save_d405_dir
        if not out_dir:
            return
        path = Path(out_dir) / f"{self._d405_save_index:06d}.jpg"
        _save_d405_rgb(path, rgb)
        self._d405_save_index += 1

    def step_once(self) -> StepResult:
        cfg = self.action_cfg
        codec = self.codec
        policy = self.policy

        t0 = time.perf_counter()
        snap = codec.read_snapshot()
        self._maybe_save_d405(snap.d405_rgb)
        vpp_in = codec.encode(snap, cfg.lang_text)

        pred, replanned = policy.forward(
            vpp_in.rgb_static,
            vpp_in.rgb_gripper,
            vpp_in.state_norm,
            vpp_in.lang_text,
            fresh=False,
        )

        if replanned:
            anchor = np.asarray(snap.arm.arm_end_pose_6, dtype=np.float64).reshape(6)
            codec.reset_anchor(anchor)

        pred_arr = np.asarray(pred, dtype=np.float64)
        step = codec.decode_step(pred_arr, replanned=replanned)
        elapsed = time.perf_counter() - t0

        if cfg.dry_run:
            logger.info(
                "dry-run step=%d replanned=%s arm_xyz=%s hand_q0=%.4f elapsed=%.3fs",
                self._step_index,
                replanned,
                [round(x, 4) for x in step.arm_pose6[:3]],
                float(step.hand_q12[0]),
                elapsed,
            )
        else:
            codec.execute_step(step)
            logger.info(
                "execute step=%d replanned=%s arm_xyz=%s hand_q0=%.4f elapsed=%.3fs",
                self._step_index,
                replanned,
                [round(x, 4) for x in step.arm_pose6[:3]],
                float(step.hand_q12[0]),
                elapsed,
            )

        self._step_index += 1
        return StepResult(
            replanned=replanned,
            pred_norm=pred_arr,
            step=step,
            snapshot=snap,
            elapsed_s=elapsed,
        )

    def run(self, *, max_steps: Optional[int] = None) -> None:
        cfg = self.action_cfg
        limit = max_steps if max_steps is not None else cfg.max_steps
        period = 1.0 / max(float(cfg.control_hz), 1e-3)

        self._running = True
        self._step_index = 0
        self._d405_save_index = 0
        self.policy.reset_rollout()

        if cfg.save_d405_dir:
            Path(cfg.save_d405_dir).mkdir(parents=True, exist_ok=True)
            logger.info("D405 存图目录: %s", cfg.save_d405_dir)

        if cfg.dry_run:
            logger.info("dry_run=True，不下发 xArm/XHand")
        else:
            logger.warning("dry_run=False，将下发真机动作")

        n = 0
        try:
            while self._running:
                loop_t0 = time.perf_counter()
                self.step_once()
                n += 1
                if limit is not None and n >= limit:
                    break
                elapsed = time.perf_counter() - loop_t0
                time.sleep(max(0.0, period - elapsed))
        except KeyboardInterrupt:
            logger.info("用户中断")
        finally:
            self._running = False

    def stop(self) -> None:
        self._running = False
