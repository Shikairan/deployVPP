import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from traindata2json._paths import data_path, vpp_path
from traindata2json.vae.encode import (
    EncodeConfig,
    encode_jpg,
    latent_from_manifest,
    load_rgb,
    validate_latent_alignment,
    write_latent_pt,
)
from traindata2json.vae.preprocess import D405_RGB, D435_RGB

D435_SAMPLE = data_path("rsxarm", "task2", "ep_20260602_165514", "d435_rgb", "images", "000000.jpg")
D405_SAMPLE = data_path("rsxarm", "task1", "ep_20260602_153734", "d405_rgb", "images", "000000.jpg")
EPISODE = vpp_path("deploy", "deployv2", "bundle", "smoke_data", "ep_20260602_103614")
MANIFEST = vpp_path("deploy", "deployv2", "bundle", "smoke_data", "align_manifest.jsonl")


def _mock_vae(device: str = "cpu"):
    vae = MagicMock()
    vae.config.scaling_factor = 0.18215

    def encode(x):
        b = x.shape[0]
        latent = torch.randn(b, 4, 32, 32, device=x.device, dtype=x.dtype)
        dist = SimpleNamespace(
            sample=lambda: latent,
            mode=lambda: latent,
        )
        return SimpleNamespace(latent_dist=dist)

    vae.encode = encode
    vae.parameters = lambda: iter([torch.zeros(1, device=device)])
    return vae


@pytest.mark.skipif(not D435_SAMPLE.is_file(), reason="sample jpg missing")
def test_load_rgb_shape_and_range():
    x = load_rgb(D435_SAMPLE)
    assert x.shape == (1, 3, 720, 1280)
    assert x.min() >= -1.0 and x.max() <= 1.0


@pytest.mark.skipif(
    not D435_SAMPLE.is_file() or not D405_SAMPLE.is_file(),
    reason="sample jpgs missing",
)
def test_encode_jpg_mock_vae():
    vae = _mock_vae()
    config = EncodeConfig(device="cpu")

    z435 = encode_jpg(D435_SAMPLE, D435_RGB, config=config, vae=vae)
    z405 = encode_jpg(D405_SAMPLE, D405_RGB, config=config, vae=vae)

    assert z435.shape == (1, 4, 32, 32)
    assert z405.shape == (1, 4, 32, 32)
    assert z435.dtype == torch.float32


def test_latent_from_manifest_mock(tmp_path: Path):
    manifest = [
        {"frame_k": 0, "d435_rgb_seq": 0, "d405_rgb_seq": 0},
        {"frame_k": 1, "d435_rgb_seq": 1, "d405_rgb_seq": 1},
    ]
    man_path = tmp_path / "align_manifest.jsonl"
    with man_path.open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row) + "\n")

    ep = tmp_path / "ep"
    for cam, seq in [(D435_RGB, 0), (D435_RGB, 1), (D405_RGB, 0), (D405_RGB, 1)]:
        img_dir = ep / cam / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        # 1280x720 RGB black jpg via tensor save would need PIL; use solid array
        from PIL import Image
        import numpy as np

        arr = np.zeros((720, 1280, 3), dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{seq:06d}.jpg")

    vae = _mock_vae()
    config = EncodeConfig(device="cpu", batch_size=8)

    z = latent_from_manifest(man_path, ep, D435_RGB, config=config, vae=vae)
    assert z.shape == (2, 4, 32, 32)


def test_validate_latent_alignment(tmp_path: Path):
    manifest = [{"frame_k": 0}, {"frame_k": 1}]
    man_path = tmp_path / "m.jsonl"
    man_path.write_text(
        "\n".join(json.dumps(r) for r in manifest) + "\n", encoding="utf-8"
    )

    d435 = tmp_path / "0.pt"
    d405 = tmp_path / "1.pt"
    torch.save(torch.zeros(2, 4, 32, 32), d435)
    torch.save(torch.zeros(2, 4, 32, 32), d405)

    proprio = tmp_path / "proprio.json"
    proprio.write_text(
        json.dumps({"video_length": 2, "states": [[0] * 19] * 2}),
        encoding="utf-8",
    )

    report = validate_latent_alignment(
        man_path,
        {D435_RGB: d435, D405_RGB: d405},
        proprio_path=proprio,
    )
    assert report["ok"] is True
    assert report["manifest_T"] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real VAE")
@pytest.mark.skipif(not D435_SAMPLE.is_file(), reason="sample jpg missing")
def test_encode_jpg_real_vae():
    config = EncodeConfig(device="cuda", use_sample=False)
    z = encode_jpg(D435_SAMPLE, D435_RGB, config=config)
    assert z.shape == (1, 4, 32, 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not MANIFEST.is_file() or not EPISODE.is_dir(), reason="data missing")
def test_integration_manifest_encode_and_validate(tmp_path: Path):
    config = EncodeConfig(device="cuda", batch_size=32, use_sample=False)
    from traindata2json.vae.encode import latent_pair_from_manifest, write_latent_pair

    latents = latent_pair_from_manifest(MANIFEST, EPISODE, config=config)
    written = write_latent_pair(latents, tmp_path)

    report = validate_latent_alignment(
        MANIFEST,
        {D435_RGB: written[D435_RGB], D405_RGB: written[D405_RGB]},
    )
    assert report["ok"]
    assert latents[D435_RGB].shape[1:] == (4, 32, 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dataset_policy_smoke(tmp_path: Path):
    """Encode latents, build minimal annotation + val_all.json, load one sample."""
    from PIL import Image
    import numpy as np

    from traindata2json.vae.encode import latent_pair_from_manifest, write_latent_pair

    ep = tmp_path / "dataset"
    ann_dir = ep / "annotation" / "val"
    latent_dir = ep / "latent_videos" / "val" / "0"
    ann_dir.mkdir(parents=True)
    latent_dir.mkdir(parents=True)

    manifest = [{"frame_k": 0, "d435_rgb_seq": 0, "d405_rgb_seq": 0}]
    man_path = tmp_path / "m.jsonl"
    man_path.write_text(json.dumps(manifest[0]) + "\n", encoding="utf-8")

    for cam in (D435_RGB, D405_RGB):
        d = ep / "ep" / cam / "images"
        d.mkdir(parents=True)
        Image.fromarray(np.zeros((720, 1280, 3), dtype=np.uint8)).save(
            d / "000000.jpg"
        )

    config = EncodeConfig(device="cuda", use_sample=False)
    latents = latent_pair_from_manifest(man_path, ep / "ep", config=config)
    write_latent_pair(latents, latent_dir)

    ann = {
        "task": "robot_trajectory_prediction",
        "texts": ["test"],
        "videos": [
            {"video_path": "videos/val/0/0.mp4"},
            {"video_path": "videos/val/0/1.mp4"},
        ],
        "episode_id": 0,
        "video_length": 1,
        "latent_videos": [
            {"latent_video_path": "latent_videos/val/0/0.pt"},
            {"latent_video_path": "latent_videos/val/0/1.pt"},
        ],
        "states": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * 12],
        "actions": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] + [0.0] * 12],
    }
    ann_path = ann_dir / "0.json"
    ann_path.write_text(json.dumps(ann), encoding="utf-8")

    val_all = ep / "annotation_all" / "val_all.json"
    val_all.parent.mkdir(parents=True)
    val_all.write_text(
        json.dumps(
            [
                {
                    "ann_file": "annotation/val/0.json",
                    "frame_ids": [0],
                    "dataset_name": ".",
                }
            ]
        ),
        encoding="utf-8",
    )

    from policy_models.datasets.real_dataset import Dataset_policy

    args = SimpleNamespace(
        action_v2=True,
        relative=True,
        learn_command=True,
        norm_input=False,
        num_frames=1,
        action_01=[0.0] * 18,
        action_99=[1.0] * 18,
        state_01=[0.0] * 19,
        state_99=[1.0] * 19,
        rel_rot_scale=1.0,
        rel_xyz_scale=1.0,
        rel_hand_scale=1.0,
        pre_encode=True,
    )

    ds = Dataset_policy(
        args,
        mode="val",
        data_json_path=str(ep / "annotation_all"),
        data_root_path=str(ep),
    )
    sample = ds[0]
    assert sample["rgb_obs"]["rgb_static"].shape[-3:] == (4, 32, 32)
    assert sample["rgb_obs"]["rgb_gripper"].shape[-3:] == (4, 32, 32)
