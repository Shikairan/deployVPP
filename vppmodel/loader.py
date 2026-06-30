"""直接加载 VPP_Policy（无 Hydra，对齐 step3_deploy_real_xbot 流程）。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from omegaconf import OmegaConf

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config


_VPPMODEL_DIR = Path(__file__).resolve().parent


def _ensure_policy_models() -> None:
    root = str(_VPPMODEL_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)


def _optimizer_cfg() -> Any:
    return OmegaConf.create(
        {
            "transformer_weight_decay": 0.05,
            "obs_encoder_weight_decay": 0.05,
            "learning_rate": 1e-4,
            "betas": [0.9, 0.9],
        }
    )


def _lr_scheduler_cfg() -> Any:
    return OmegaConf.create(
        {
            "lr_scheduler": {
                "init_lr": 1e-4,
                "init_lr_scale": 0.1,
                "final_lr_scale": 1e-6,
                "total_steps": 1,
                "phase_ratio": "(0.02, 0.08, 0.9)",
                "lr": 1e-4,
            }
        }
    )


def load_vpp_policy(config: "DeployV3Config"):
    """加载 checkpoint 并返回 eval 模式的 VPP_Policy 与 act_seq_len。"""
    _ensure_policy_models()
    from policy_models.VPP_policy_xbot import VPP_Policy

    vm = config.vppmodel
    device = str(vm.get("device", "cuda:0"))
    ckpt_path = config.checkpoint_path
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    act_seq_len = int(vm.get("act_seq_len", 8))
    obs_seq_len = int(vm.get("obs_seq_len", 1))
    m = vm.get("model") or {}

    model = VPP_Policy(
        optimizer=_optimizer_cfg(),
        lr_scheduler=_lr_scheduler_cfg(),
        latent_dim=int(m.get("latent_dim", 384)),
        multistep=act_seq_len,
        sampler_type=str(m.get("sampler_type", "ddim")),
        num_sampling_steps=int(m.get("num_sampling_steps", 10)),
        sigma_data=float(m.get("sigma_data", 0.5)),
        sigma_min=float(m.get("sigma_min", 0.001)),
        sigma_max=float(m.get("sigma_max", 80)),
        noise_scheduler=str(m.get("noise_scheduler", "exponential")),
        sigma_sample_density_type=str(m.get("sigma_sample_density_type", "loglogistic")),
        use_lr_scheduler=bool(vm.get("use_lr_scheduler", False)),
        act_window_size=act_seq_len,
        use_text_not_embedding=bool(m.get("use_text_not_embedding", True)),
        seed=int(m.get("seed", 242)),
        pretrained_model_path=config.vae_path,
        text_encoder_path=config.clip_path,
        Former_depth=int(m.get("Former_depth", 6)),
        Former_heads=int(m.get("Former_heads", 8)),
        Former_dim_head=int(m.get("Former_dim_head", 64)),
        Former_num_time_embeds=int(m.get("Former_num_time_embeds", 16)),
        num_latents=int(m.get("num_latents", 224)),
        use_3d_Former=bool(m.get("use_3d_Former", True)),
        timestep=int(m.get("timestep", 20)),
        extract_layer_idx=int(m.get("extract_layer_idx", 1)),
        use_all_layer=bool(m.get("use_all_layer", False)),
        obs_seq_len=obs_seq_len,
        action_dim=int(m.get("action_dim", 18)),
        action_seq_len=act_seq_len,
        proprio_dim=int(m.get("proprio_dim", 19)),
        device=device.split(":")[0] if ":" in device else device,
    )

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    model.multistep = act_seq_len
    return model, act_seq_len
