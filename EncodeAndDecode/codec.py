"""VppEncodeDecode：硬件采集、VPP 输入编码、action 解码与可选下发。"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional

import numpy as np

from deployv3.EncodeAndDecode.decode import decode_chunk_to_hardware, decode_step_to_hardware
from deployv3.EncodeAndDecode.types import (
    DecodedChunk,
    DecodedStep,
    HardwareSnapshot,
    ReplanContext,
)
from deployv3.realsense.camera import RealSenseDualCamera
from deployv3.utils.action_decoder import VppActionDecoder
from deployv3.utils.input_builder import VppInputBuilder
from deployv3.xarm.client import XArmClient
from deployv3.xhand.client import XHandClient

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config


class VppEncodeDecode:
    def __init__(self, config: Optional["DeployV3Config"] = None) -> None:
        if config is None:
            from deployv3.conf.loader import load_config

            config = load_config()
        self._cfg = config
        self._camera: Optional[RealSenseDualCamera] = None
        self._xarm: Optional[XArmClient] = None
        self._xhand: Optional[XHandClient] = None
        self._input_builder = VppInputBuilder(config=config)
        self._decoder = VppActionDecoder(config=config)
        self._anchor_pose6: Optional[np.ndarray] = None
        self._last_cmd19: Optional[np.ndarray] = None

    def _ensure_hardware(self) -> None:
        if self._camera is None:
            self._camera = RealSenseDualCamera(config=self._cfg)
        if self._xarm is None:
            self._xarm = XArmClient(config=self._cfg)
        if self._xhand is None:
            self._xhand = XHandClient(config=self._cfg)

    def connect(self) -> None:
        self._ensure_hardware()
        self._camera.start()
        self._xarm.connect()
        self._xhand.connect()

    def disconnect(self) -> None:
        if self._camera is not None:
            self._camera.stop()
        if self._xhand is not None:
            self._xhand.disconnect()
        if self._xarm is not None:
            self._xarm.disconnect()

    @property
    def anchor_pose6(self) -> Optional[np.ndarray]:
        if self._anchor_pose6 is None:
            return None
        return self._anchor_pose6.copy()

    def reset_anchor(self, pose6: np.ndarray) -> None:
        self._anchor_pose6 = np.asarray(pose6, dtype=np.float64).reshape(6).copy()

    def read_snapshot(self) -> HardwareSnapshot:
        self._ensure_hardware()
        frame = self._camera.grab()
        arm = self._xarm.read_state()
        hand = self._xhand.read_state()
        return HardwareSnapshot(
            d435_rgb=frame.d435_rgb,
            d405_rgb=frame.d405_rgb,
            arm=arm,
            hand=hand,
        )

    def encode(self, snap: HardwareSnapshot, lang_text: str):
        return self._input_builder.build(
            snap.d435_rgb,
            snap.d405_rgb,
            snap.arm,
            snap.hand,
            lang_text,
        )

    def encode_live(self, lang_text: str) -> tuple[HardwareSnapshot, object]:
        snap = self.read_snapshot()
        return snap, self.encode(snap, lang_text)

    def begin_replan_cycle(self, lang_text: str) -> ReplanContext:
        snap = self.read_snapshot()
        anchor = np.asarray(snap.arm.arm_end_pose_6, dtype=np.float64).reshape(6).copy()
        self._anchor_pose6 = anchor.copy()
        vpp_input = self.encode(snap, lang_text)
        return ReplanContext(snapshot=snap, anchor_pose6=anchor, vpp_input=vpp_input)

    def decode_step(
        self,
        action_norm_18: np.ndarray,
        *,
        anchor_pose6: np.ndarray | None = None,
        replanned: bool = False,
    ) -> DecodedStep:
        if replanned:
            if anchor_pose6 is None:
                if self._anchor_pose6 is None:
                    raise ValueError("decode_step replanned=True 需要 anchor_pose6 或先 begin_replan_cycle")
            else:
                self.reset_anchor(anchor_pose6)
        elif anchor_pose6 is not None:
            self.reset_anchor(anchor_pose6)

        if self._anchor_pose6 is None:
            raise ValueError("decode_step 需要 anchor_pose6（先 begin_replan_cycle 或传入 anchor_pose6）")

        anchor = self._anchor_pose6.copy()
        action_norm = np.asarray(action_norm_18, dtype=np.float64)
        hw, arm, hand = decode_step_to_hardware(action_norm, anchor, self._decoder)
        return DecodedStep(
            hardware_action=hw,
            arm_pose6=arm,
            hand_q12=hand,
            action_norm_18=action_norm.reshape(-1)[:18].copy(),
            anchor_pose6=anchor,
        )

    def decode_chunk(
        self,
        pred_norm: np.ndarray,
        *,
        anchor_pose6: np.ndarray,
    ) -> DecodedChunk:
        if anchor_pose6 is None:
            raise ValueError("decode_chunk 必须显式传入 anchor_pose6（来自 ReplanContext）")
        anchor = np.asarray(anchor_pose6, dtype=np.float64).reshape(6).copy()
        self._anchor_pose6 = anchor.copy()

        arr = np.asarray(pred_norm, dtype=np.float64)
        if arr.ndim == 3:
            action_norm = arr[0].copy()
        elif arr.ndim == 2:
            action_norm = arr.copy()
        else:
            raise ValueError(f"pred_norm 需要 (T,18) 或 (1,T,18)，得到 {arr.shape}")

        hw, arm, hand = decode_chunk_to_hardware(pred_norm, anchor, self._decoder)
        return DecodedChunk(
            hardware_action=hw,
            arm_pose6=arm,
            hand_q12=hand,
            anchor_pose6=anchor,
            action_norm=action_norm,
        )

    def _clip_pose6_with_decoder(self, pose6: np.ndarray) -> np.ndarray:
        from deployv3.utils.state_codec import build_state_19

        pose6 = np.asarray(pose6, dtype=np.float64).reshape(6)
        if self._last_cmd19 is None:
            self._last_cmd19 = build_state_19(pose6.tolist(), np.zeros(12).tolist())
            return pose6

        next_cmd = build_state_19(pose6.tolist(), np.zeros(12).tolist())
        clipped = self._decoder.clip_delta(self._last_cmd19, next_cmd)
        self._last_cmd19 = clipped.copy()
        clipped_pose = self._decoder.to_arm_pose6(clipped)
        return np.asarray(clipped_pose, dtype=np.float64)

    def execute_step(self, step: DecodedStep) -> None:
        self._ensure_hardware()
        pose6 = self._clip_pose6_with_decoder(step.arm_pose6)
        self._xarm.execute_pose6(pose6.tolist())
        self._xhand.execute_q12_rad(step.hand_q12.tolist())

    def execute_chunk_frame(self, chunk: DecodedChunk, frame_idx: int) -> None:
        idx = int(frame_idx)
        step = DecodedStep(
            hardware_action=chunk.hardware_action[idx],
            arm_pose6=chunk.arm_pose6[idx],
            hand_q12=chunk.hand_q12[idx],
            action_norm_18=chunk.action_norm[idx],
            anchor_pose6=chunk.anchor_pose6,
        )
        self.execute_step(step)

    def execute_chunk(
        self,
        chunk: DecodedChunk,
        *,
        hz: float = 5.0,
        max_frames: int | None = None,
    ) -> None:
        n = chunk.hardware_action.shape[0]
        if max_frames is not None:
            n = min(n, int(max_frames))
        period = 1.0 / max(float(hz), 1e-3)
        self._last_cmd19 = None
        for t in range(n):
            t0 = time.perf_counter()
            self.execute_chunk_frame(chunk, t)
            elapsed = time.perf_counter() - t0
            time.sleep(max(0.0, period - elapsed))
