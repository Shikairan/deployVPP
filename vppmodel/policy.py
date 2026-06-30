"""VppPolicy：加载 checkpoint 并 forward（配置来自 conf）。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
import torch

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
        self.config_name = config.hydra_config_name
        ckpt_path = Path(vm["checkpoint"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

        import hydra
        from hydra import compose, initialize_config_dir

        config_dir = Path(vm["hydra_config_dir"]).resolve()
        with initialize_config_dir(config_dir=str(config_dir)):
            hydra_cfg = compose(config_name=self.config_name)

        hydra_cfg.model.text_encoder_path = str(vm["clip_path"])
        hydra_cfg.model.pretrained_model_path = str(vm["vae_path"])
        hydra_cfg.model.device = self.device

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload

        self.model = hydra.utils.instantiate(hydra_cfg.model)
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()
        self.act_window = int(hydra_cfg.act_seq_len)
        self.model.multistep = self.act_window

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
