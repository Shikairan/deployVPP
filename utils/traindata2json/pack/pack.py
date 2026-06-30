"""Pack proprio + latent paths into VPP annotation JSON schema."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch

TASK_NAME_DEFAULT = "robot_trajectory_prediction"
HAND_STATE_SLICE = slice(7, 19)
HAND_ZERO_EPS = 1e-9


class HandStateAllZeroError(ValueError):
    """Raised when hand_qpos state (dims 7-18) are all zero for every frame."""


@dataclass
class PackConfig:
    dataset_root: Union[str, Path]
    episode_id: int
    split: str  # train | val
    texts: Optional[List[str]] = None
    include_videos: bool = True
    task: str = TASK_NAME_DEFAULT


def read_task_text(episode_dir: Union[str, Path]) -> str:
    """Read task description from parent directory task.txt."""
    episode_dir = Path(episode_dir)
    task_txt = episode_dir.parent / "task.txt"
    if not task_txt.is_file():
        raise FileNotFoundError(
            f"task.txt not found at {task_txt} (expected parent of {episode_dir})"
        )
    text = task_txt.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"empty task.txt: {task_txt}")
    return text


def _latent_rel_paths(split: str, episode_id: int) -> List[Dict[str, str]]:
    base = f"latent_videos/{split}/{episode_id}"
    return [
        {"latent_video_path": f"{base}/0.pt"},
        {"latent_video_path": f"{base}/1.pt"},
    ]


def _video_rel_paths(split: str, episode_id: int) -> List[Dict[str, str]]:
    base = f"videos/{split}/{episode_id}"
    return [
        {"video_path": f"{base}/0.mp4"},
        {"video_path": f"{base}/1.mp4"},
    ]


def pack_annotation(
    proprio: Dict[str, Any],
    config: PackConfig,
    *,
    episode_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Build annotation dict matching video_dataset_instance/xhand schema.

    proprio: stitch output with video_length, states, actions (frame_k ignored).
    """
    if config.texts is None:
        if episode_dir is None:
            raise ValueError("texts or episode_dir required")
        config.texts = [read_task_text(episode_dir)]

    states = proprio["states"]
    actions = proprio["actions"]
    video_length = int(proprio["video_length"])

    if len(states) != video_length or len(actions) != video_length:
        raise ValueError(
            f"length mismatch: video_length={video_length}, "
            f"states={len(states)}, actions={len(actions)}"
        )
    for i, (s, a) in enumerate(zip(states, actions)):
        if len(s) != 19 or len(a) != 19:
            raise ValueError(f"frame {i}: expected dim 19, got {len(s)}/{len(a)}")

    split = config.split
    eid = int(config.episode_id)

    ann: Dict[str, Any] = {
        "task": config.task,
        "texts": list(config.texts),
        "episode_id": eid,
        "video_length": video_length,
        "latent_videos": _latent_rel_paths(split, eid),
        "states": states,
        "actions": actions,
    }
    if config.include_videos:
        ann["videos"] = _video_rel_paths(split, eid)

    return ann


def hand_state_all_zero(states: List[List[float]]) -> bool:
    """True if every frame has 12-d hand state (indices 7-18) all ~0."""
    if not states:
        return True
    for s in states:
        hand = s[HAND_STATE_SLICE]
        if len(hand) != 12:
            raise ValueError(f"expected 12-d hand state, got {len(hand)}")
        if not all(abs(float(x)) < HAND_ZERO_EPS for x in hand):
            return False
    return True


def validate_hand_state(ann: Dict[str, Any]) -> None:
    """Reject episodes whose proprio hand state is identically zero on all frames."""
    if hand_state_all_zero(ann["states"]):
        n = int(ann["video_length"])
        raise HandStateAllZeroError(
            f"hand state dims 7-18 are all zero for all {n} frames "
            f"(episode_id={ann['episode_id']})"
        )


def remove_episode_artifacts(
    dataset_root: Union[str, Path],
    split: str,
    episode_id: int,
) -> None:
    """Delete annotation json and latent dir for one episode (train or val)."""
    root = Path(dataset_root)
    ann = annotation_path(root, split, episode_id)
    if ann.is_file():
        ann.unlink()
    lat = latent_dir(root, split, episode_id)
    if lat.is_dir():
        shutil.rmtree(lat, ignore_errors=True)


def validate_packed(
    ann: Dict[str, Any],
    dataset_root: Union[str, Path],
) -> Dict[str, Any]:
    """Validate annotation json and on-disk latent tensors."""
    dataset_root = Path(dataset_root)
    video_length = int(ann["video_length"])
    states = ann["states"]
    actions = ann["actions"]

    if len(states) != video_length or len(actions) != video_length:
        raise ValueError("states/actions length != video_length")

    report: Dict[str, Any] = {
        "episode_id": ann["episode_id"],
        "video_length": video_length,
        "latents": {},
    }

    for i, lv in enumerate(ann["latent_videos"]):
        rel = lv["latent_video_path"]
        path = dataset_root / rel
        if not path.is_file():
            raise FileNotFoundError(path)
        t = torch.load(path, map_location="cpu", weights_only=True).shape[0]
        report["latents"][rel] = t
        if t != video_length:
            raise ValueError(f"{rel}: T={t} != video_length={video_length}")

    report["ok"] = True
    return report


def write_annotation(ann: Dict[str, Any], path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(ann, f, indent=2, ensure_ascii=False)
    return path


def annotation_path(
    dataset_root: Union[str, Path],
    split: str,
    episode_id: int,
) -> Path:
    return Path(dataset_root) / "annotation" / split / f"{episode_id}.json"


def latent_dir(
    dataset_root: Union[str, Path],
    split: str,
    episode_id: int,
) -> Path:
    return Path(dataset_root) / "latent_videos" / split / str(episode_id)


def load_proprio(path: Union[str, Path]) -> Dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def allocate_episode_id(dataset_root: Union[str, Path]) -> int:
    """Next episode_id = max(existing ids across train/val) + 1, or 0 if empty."""
    dataset_root = Path(dataset_root)
    max_id = -1
    for split in ("train", "val"):
        ann_dir = dataset_root / "annotation" / split
        if not ann_dir.is_dir():
            continue
        for p in ann_dir.glob("*.json"):
            try:
                max_id = max(max_id, int(p.stem))
            except ValueError:
                continue
    return max_id + 1
