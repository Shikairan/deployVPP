import json
from pathlib import Path

import pytest
import torch

from traindata2json.pack.pack import (
    HandStateAllZeroError,
    PackConfig,
    allocate_episode_id,
    pack_annotation,
    read_task_text,
    remove_episode_artifacts,
    validate_hand_state,
    validate_packed,
    write_annotation,
)


def test_read_task_text(tmp_path: Path):
    task_dir = tmp_path / "task2"
    ep = task_dir / "ep_test"
    ep.mkdir(parents=True)
    (task_dir / "task.txt").write_text("move the apple\n", encoding="utf-8")
    assert read_task_text(ep) == "move the apple"


def test_pack_annotation_schema(tmp_path: Path):
    proprio = {
        "video_length": 2,
        "states": [[0.0] * 19, [1.0] * 19],
        "actions": [[0.5] * 19, [1.5] * 19],
        "frame_k": [0, 1],
    }
    root = tmp_path / "data"
    cfg = PackConfig(
        dataset_root=root,
        episode_id=3,
        split="val",
        texts=["test task"],
    )
    ann = pack_annotation(proprio, cfg)
    assert ann["task"] == "robot_trajectory_prediction"
    assert ann["texts"] == ["test task"]
    assert ann["episode_id"] == 3
    assert ann["video_length"] == 2
    assert "frame_k" not in ann
    assert ann["latent_videos"][0]["latent_video_path"] == "latent_videos/val/3/0.pt"

    latent_dir = root / "latent_videos" / "val" / "3"
    latent_dir.mkdir(parents=True)
    torch.save(torch.zeros(2, 4, 32, 32), latent_dir / "0.pt")
    torch.save(torch.zeros(2, 4, 32, 32), latent_dir / "1.pt")

    write_annotation(ann, root / "annotation" / "val" / "3.json")
    report = validate_packed(ann, root)
    assert report["ok"]


def test_allocate_episode_id(tmp_path: Path):
    assert allocate_episode_id(tmp_path) == 0
    ann = tmp_path / "annotation" / "val"
    ann.mkdir(parents=True)
    (ann / "0.json").write_text("{}", encoding="utf-8")
    (ann / "5.json").write_text("{}", encoding="utf-8")
    assert allocate_episode_id(tmp_path) == 6


def test_pack_wrong_dim_raises():
    proprio = {"video_length": 1, "states": [[0.0] * 18], "actions": [[0.0] * 19]}
    cfg = PackConfig(dataset_root="/tmp", episode_id=0, split="val", texts=["t"])
    with pytest.raises(ValueError):
        pack_annotation(proprio, cfg)


def test_validate_hand_state_all_zero_raises():
    ann = {
        "episode_id": 0,
        "video_length": 2,
        "states": [[0.0] * 7 + [0.0] * 12, [1.0] * 7 + [0.0] * 12],
        "actions": [[0.0] * 19, [0.0] * 19],
    }
    with pytest.raises(HandStateAllZeroError):
        validate_hand_state(ann)


def test_validate_hand_state_ok_with_nonzero_hand():
    ann = {
        "episode_id": 0,
        "video_length": 2,
        "states": [[0.0] * 7 + [0.0] * 12, [0.0] * 7 + [0.1] + [0.0] * 11],
        "actions": [[0.0] * 19, [0.0] * 19],
    }
    validate_hand_state(ann)


def test_remove_episode_artifacts(tmp_path: Path):
    root = tmp_path / "data"
    (root / "annotation" / "val").mkdir(parents=True)
    (root / "latent_videos" / "val" / "3").mkdir(parents=True)
    (root / "annotation" / "val" / "3.json").write_text("{}", encoding="utf-8")
    torch.save(torch.zeros(1), root / "latent_videos" / "val" / "3" / "0.pt")

    remove_episode_artifacts(root, "val", 3)

    assert not (root / "annotation" / "val" / "3.json").exists()
    assert not (root / "latent_videos" / "val" / "3").exists()
