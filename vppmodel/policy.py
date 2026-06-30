"""VppPolicy：加载 checkpoint 并 forward（配置来自 conf）。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
import torch

from deployv3.vppmodel.loader import load_vpp_policy

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config


class VppPolicy:
    def __init__(self, config: Optional["DeployV3Config"] = None) -> None:
        if config is None:
            from deployv3.conf.loader import load_config

            config = load_config()
        self._cfg = config
        config.ensure_sys_paths()
        vm = config.vppmodel
        self.device = str(vm.get("device", "cuda:0"))
        self.model, self.act_window = load_vpp_policy(config)

    def reset_rollout(self) -> None:
        self.model.rollout_step_counter = 0
        self.model.pred_action_seq = None

    def _build_obs(self, rgb_static: torch.Tensor, rgb_gripper: torch.Tensor, state_norm: torch.Tensor) -> dict:
        return {
            "rgb_obs": {
                "rgb_static": rgb_static.to(self.device),
                "rgb_gripper": rgb_gripper.to(self.device),
            },
            "state_obs": state_norm.float().to(self.device),
        }

    def forward(
        self,
        rgb_static: torch.Tensor,
        rgb_gripper: torch.Tensor,
        state_norm: torch.Tensor,
        lang_text: str,
        *,
        fresh: bool = False,
    ) -> Tuple[np.ndarray, bool]:
        if fresh:
            self.reset_rollout()
        replanned = self.model.rollout_step_counter % self.model.multistep == 0
        obs = self._build_obs(rgb_static, rgb_gripper, state_norm)
        goal = {"lang_text": lang_text}
        with torch.no_grad():
            pred = self.model.step(obs, goal)
        return pred.detach().cpu().numpy(), replanned

    def forward_chunk(
        self,
        rgb_static: torch.Tensor,
        rgb_gripper: torch.Tensor,
        state_norm: torch.Tensor,
        lang_text: str,
    ) -> np.ndarray:
        obs = self._build_obs(rgb_static, rgb_gripper, state_norm)
        goal = {"lang_text": lang_text}
        with torch.no_grad():
            pred = self.model.step_real(obs, goal)
        return pred.detach().cpu().numpy()
