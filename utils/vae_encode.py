"""VAE encode（使用 deployv3/utils/traindata2json）。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Tuple

import torch

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config

_vae_cache: dict = {}
_UTILS_ROOT = Path(__file__).resolve().parent


def _ensure_traindata2json() -> None:
    s = str(_UTILS_ROOT)
    if s not in sys.path:
        sys.path.insert(0, s)


def load_vae(config: "DeployV3Config", device: str = "cuda:0"):
    key = (config.vae_path, device)
    if key in _vae_cache:
        return _vae_cache[key]
    _ensure_traindata2json()
    from traindata2json.vae.encode import EncodeConfig, load_vae as _load  # noqa: WPS433

    enc_cfg = EncodeConfig(vae_path=config.vae_path, device=device.split(":")[0])
    vae, dev = _load(enc_cfg)
    _vae_cache[key] = (vae, dev)
    return vae, dev


def encode_to_latent(tensor: torch.Tensor, config: "DeployV3Config", device: str = "cuda:0") -> torch.Tensor:
    _ensure_traindata2json()
    from traindata2json.vae.encode import encode_tensor  # noqa: WPS433

    vae, vae_device = load_vae(config, device=device)
    flat = tensor.reshape(-1, *tensor.shape[2:]).to(vae_device)
    lat = encode_tensor(flat, vae, use_sample=False)
    return lat.reshape(tensor.shape[0], tensor.shape[1], *lat.shape[1:])
