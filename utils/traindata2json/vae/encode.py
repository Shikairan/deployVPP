"""VAE encode JPG sequences to latent tensors (T, 4, 32, 32)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image

from traindata2json._paths import DEFAULT_VAE_PATH
from traindata2json.vae.preprocess import (
    D405_RGB,
    D435_RGB,
    preprocess_by_camera,
)

CAMERA_TO_PT_INDEX = {D435_RGB: "0.pt", D405_RGB: "1.pt"}


@dataclass
class EncodeConfig:
    vae_path: str = DEFAULT_VAE_PATH
    vae_subfolder: str = "vae"
    device: str = "cuda"
    batch_size: int = 64
    output_size: int = 256
    d405_pad_top_bottom: int = 280
    use_sample: bool = True
    dtype: torch.dtype = torch.float32


def load_rgb(path: Union[str, Path]) -> torch.Tensor:
    """Load JPG as (1, 3, H, W) float in [-1, 1]."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return x / 255.0 * 2.0 - 1.0


def load_rgb_batch(paths: Sequence[Union[str, Path]]) -> torch.Tensor:
    tensors = [load_rgb(p) for p in paths]
    return torch.cat(tensors, dim=0)


def preprocess_batch(x: torch.Tensor, camera: str, config: EncodeConfig) -> torch.Tensor:
    return preprocess_by_camera(
        x,
        camera,
        output_size=config.output_size,
        d405_pad_top_bottom=config.d405_pad_top_bottom,
    )


def load_vae(config: EncodeConfig):
    from diffusers.models import AutoencoderKLTemporalDecoder

    vae = AutoencoderKLTemporalDecoder.from_pretrained(
        config.vae_path, subfolder=config.vae_subfolder
    )
    device = config.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    vae = vae.to(device=device, dtype=config.dtype).eval()
    return vae, device


def encode_tensor(
    x: torch.Tensor,
    vae,
    *,
    use_sample: bool = True,
) -> torch.Tensor:
    """Encode (B, 3, 256, 256) -> (B, 4, 32, 32) with scaling."""
    with torch.no_grad():
        dist = vae.encode(x).latent_dist
        z = dist.sample() if use_sample else dist.mode()
        z = z * vae.config.scaling_factor
    return z


def encode_batch(
    x: torch.Tensor,
    vae,
    config: EncodeConfig,
) -> torch.Tensor:
    return encode_tensor(x, vae, use_sample=config.use_sample)


def encode_jpg(
    path: Union[str, Path],
    camera: str,
    *,
    config: Optional[EncodeConfig] = None,
    vae=None,
) -> torch.Tensor:
    """Encode single JPG -> (1, 4, 32, 32) on CPU."""
    config = config or EncodeConfig()
    own_vae = vae is None
    if own_vae:
        vae, device = load_vae(config)
    else:
        device = next(vae.parameters()).device

    x = load_rgb(path)
    x = preprocess_batch(x, camera, config).to(device=device, dtype=config.dtype)
    z = encode_batch(x, vae, config).cpu()
    return z


def _load_manifest_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _image_path(episode_dir: Path, cam_name: str, seq: int) -> Path:
    return episode_dir / cam_name / "images" / f"{int(seq):06d}.jpg"


def latent_from_manifest(
    manifest_path: Union[str, Path],
    episode_dir: Union[str, Path],
    cam_name: str,
    *,
    config: Optional[EncodeConfig] = None,
    vae=None,
) -> torch.Tensor:
    """
    Encode all manifest frames for one camera.

    Returns (T, 4, 32, 32) float tensor on CPU.
    """
    if cam_name not in CAMERA_TO_PT_INDEX:
        raise ValueError(f"unsupported camera {cam_name!r}")

    config = config or EncodeConfig()
    manifest_path = Path(manifest_path)
    episode_dir = Path(episode_dir)
    rows = _load_manifest_rows(manifest_path)

    own_vae = vae is None
    if own_vae:
        vae, device = load_vae(config)
    else:
        device = next(vae.parameters()).device

    seq_key = f"{cam_name}_seq"
    paths = []
    for row in rows:
        seq = int(row[seq_key])
        p = _image_path(episode_dir, cam_name, seq)
        if not p.is_file():
            raise FileNotFoundError(
                f"frame_k={row.get('frame_k')}: missing {p}"
            )
        paths.append(p)

    latents: List[torch.Tensor] = []
    for i in range(0, len(paths), config.batch_size):
        batch_paths = paths[i : i + config.batch_size]
        x = load_rgb_batch(batch_paths)
        x = preprocess_batch(x, cam_name, config).to(device=device, dtype=config.dtype)
        latents.append(encode_batch(x, vae, config).cpu())

    return torch.cat(latents, dim=0)


def latent_pair_from_manifest(
    manifest_path: Union[str, Path],
    episode_dir: Union[str, Path],
    *,
    config: Optional[EncodeConfig] = None,
) -> Dict[str, torch.Tensor]:
    """Encode d435_rgb and d405_rgb; returns {d435_rgb: Tensor, d405_rgb: Tensor}."""
    config = config or EncodeConfig()
    vae, _ = load_vae(config)
    out: Dict[str, torch.Tensor] = {}
    for cam in (D435_RGB, D405_RGB):
        out[cam] = latent_from_manifest(
            manifest_path, episode_dir, cam, config=config, vae=vae
        )
    return out


def write_latent_pt(tensor: torch.Tensor, path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, path)


def write_latent_pair(
    latents: Dict[str, torch.Tensor],
    out_dir: Union[str, Path],
) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    written: Dict[str, Path] = {}
    for cam, fname in CAMERA_TO_PT_INDEX.items():
        p = out_dir / fname
        write_latent_pt(latents[cam], p)
        written[cam] = p
    return written


def validate_latent_alignment(
    manifest_path: Union[str, Path],
    latent_paths: Dict[str, Union[str, Path]],
    *,
    proprio_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Check T dimension consistency across manifest, latents, optional proprio."""
    manifest_path = Path(manifest_path)
    rows = _load_manifest_rows(manifest_path)
    t_manifest = len(rows)

    report: Dict[str, Any] = {"manifest_T": t_manifest, "cameras": {}}
    for cam, pt_path in latent_paths.items():
        pt_path = Path(pt_path)
        t = torch.load(pt_path, map_location="cpu", weights_only=True).shape[0]
        report["cameras"][cam] = {"path": str(pt_path), "T": t}
        if t != t_manifest:
            raise ValueError(
                f"{cam}: latent T={t} != manifest T={t_manifest}"
            )

    if proprio_path is not None:
        proprio_path = Path(proprio_path)
        with proprio_path.open(encoding="utf-8") as f:
            proprio = json.load(f)
        t_proprio = int(proprio["video_length"])
        report["proprio_T"] = t_proprio
        if t_proprio != t_manifest:
            raise ValueError(
                f"proprio video_length={t_proprio} != manifest T={t_manifest}"
            )

    report["ok"] = True
    return report
