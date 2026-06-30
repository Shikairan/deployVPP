"""硬件观测 → VPP 模型输入。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from deployv3.utils.bounds import load_bounds
from deployv3.utils.image_preprocess import D405_RGB, D435_RGB, preprocess_by_camera, uint8_to_norm_tensor
from deployv3.utils.state_codec import build_state_19, canonicalize_quat
from deployv3.utils.vae_encode import encode_to_latent
from deployv3.xarm.types import XArmState
from deployv3.xhand.types import XHandState

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config


@dataclass
class VppModelInput:
    rgb_static: torch.Tensor
    rgb_gripper: torch.Tensor
    state_norm: torch.Tensor
    lang_text: str


class VppInputBuilder:
    def __init__(self, config: Optional["DeployV3Config"] = None) -> None:
        if config is None:
            from deployv3.conf.loader import load_config

            config = load_config()
        self._cfg = config
        uc = config.utils
        self.image_mode = str(uc.get("image_mode", "latent"))
        self.d405_flip_180 = bool(uc.get("d405_flip_180", True))
        self.d405_pad = int(uc.get("d405_pad_top_bottom", 280))
        self.output_size = int(uc.get("output_size", 256))
        self.device = str(config.vppmodel.get("device", "cuda:0"))
        self._bounds = load_bounds(config.bounds_path)

    def build(
        self,
        d435_rgb: np.ndarray,
        d405_rgb: np.ndarray,
        arm_state: XArmState,
        hand_state: XHandState,
        lang_text: str,
    ) -> VppModelInput:
        state_19 = build_state_19(arm_state.arm_end_pose_6, hand_state.hand_qpos_12)
        state_19 = canonicalize_quat(state_19)
        state_norm_np = self._bounds.normalize_state(state_19).reshape(1, 1, -1)
        state_norm = torch.from_numpy(state_norm_np).float()

        d435 = np.asarray(d435_rgb, dtype=np.uint8)
        d405 = np.asarray(d405_rgb, dtype=np.uint8)
        if self.d405_flip_180:
            d405 = np.rot90(d405, k=2).copy()

        t435 = preprocess_by_camera(
            uint8_to_norm_tensor(d435),
            D435_RGB,
            output_size=self.output_size,
        ).unsqueeze(0)
        t405 = preprocess_by_camera(
            uint8_to_norm_tensor(d405),
            D405_RGB,
            output_size=self.output_size,
            d405_pad_top_bottom=self.d405_pad,
        ).unsqueeze(0)

        if self.image_mode == "latent":
            t435 = encode_to_latent(t435, self._cfg, device=self.device)
            t405 = encode_to_latent(t405, self._cfg, device=self.device)

        return VppModelInput(
            rgb_static=t435,
            rgb_gripper=t405,
            state_norm=state_norm,
            lang_text=lang_text,
        )
