"""Batch orchestration: align → euler2quat → stitch → vae → pack per episode."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Union

from traindata2json._paths import (
    DEFAULT_DATASET_ROOT,
    DEFAULT_SCAN_ROOTS,
    DEFAULT_VAE_PATH,
    DEFAULT_WORK_ROOT,
)
from traindata2json.pack.pack import (
    PackConfig,
    allocate_episode_id,
    annotation_path,
    latent_dir,
    load_proprio,
    pack_annotation,
    remove_episode_artifacts,
    validate_hand_state,
    write_annotation,
)

logger = logging.getLogger(__name__)


@dataclass
class BatchConfig:
    scan_roots: Sequence[Union[str, Path]] = field(
        default_factory=lambda: list(DEFAULT_SCAN_ROOTS)
    )
    dataset_root: Union[str, Path] = DEFAULT_DATASET_ROOT
    work_root: Union[str, Path] = DEFAULT_WORK_ROOT
    vae_path: Union[str, Path] = DEFAULT_VAE_PATH
    python: str = sys.executable
    project_root: Union[str, Path] = field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
    )
    # train/val split: val when anno_ind_all % val_modulo == val_remainder (see step1_prepare_latent.py)
    val_modulo: int = 50
    val_remainder: int = 4
    clear_output_dir: bool = False
    vae_device: str = "cuda"
    vae_batch_size: int = 64
    vae_use_mode: bool = True
    keep_work_dir: bool = False
    failure_log: Optional[Union[str, Path]] = None
    align_frame_stride: int = 2
    align_frame_offset: int = 1
    hand_state_degrees_to_rad: bool = True
    hand_action_degrees_to_rad: bool = False


def discover_episodes(scan_roots: Sequence[Union[str, Path]]) -> List[Path]:
    """Find episode dirs containing d435_rgb/timeline.jsonl."""
    episodes: List[Path] = []
    seen: set[str] = set()
    for root in scan_roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for tl in sorted(root.glob("ep_*/d435_rgb/timeline.jsonl")):
            ep = tl.parent.parent
            key = str(ep.resolve())
            if key not in seen:
                seen.add(key)
                episodes.append(ep)
    return sorted(episodes, key=lambda p: str(p))


def _run(cmd: List[str], *, cwd: Path) -> None:
    logger.info("run: %s", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def split_for_index(anno_ind_all: int, config: BatchConfig) -> str:
    """Match step1_prepare_latent: val if index % val_modulo == val_remainder."""
    if config.val_modulo > 0 and anno_ind_all % config.val_modulo == config.val_remainder:
        return "val"
    return "train"


def clear_dataset_root(dataset_root: Union[str, Path]) -> None:
    """Remove prior dataset artifacts so a new run starts from episode_id=0."""
    root = Path(dataset_root)
    for sub in ("annotation", "latent_videos"):
        path = root / sub
        if path.is_dir():
            shutil.rmtree(path)
    for name in (
        "episode_registry.jsonl",
        "batch_summary.json",
        "batch_failures.log",
        "batch_run.log",
    ):
        path = root / name
        if path.is_file():
            path.unlink()
    ensure_dataset_layout(root)


def ensure_dataset_layout(dataset_root: Union[str, Path]) -> None:
    root = Path(dataset_root)
    root.mkdir(parents=True, exist_ok=True)
    for sub in (
        "annotation/train",
        "annotation/val",
        "latent_videos/train",
        "latent_videos/val",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)


def run_episode(
    episode_dir: Union[str, Path],
    *,
    episode_id: Optional[int] = None,
    split: Optional[str] = None,
    config: Optional[BatchConfig] = None,
) -> dict:
    """
    Process one episode through the full pipeline.

    Returns summary dict with episode_id, split, video_length, paths.
    """
    config = config or BatchConfig()
    episode_dir = Path(episode_dir)
    dataset_root = Path(config.dataset_root)
    project_root = Path(config.project_root)
    work = Path(config.work_root) / episode_dir.name
    work.mkdir(parents=True, exist_ok=True)

    if episode_id is None:
        episode_id = allocate_episode_id(dataset_root)
    if split is None:
        split = split_for_index(episode_id, config)

    manifest = work / "align_manifest.jsonl"
    arm_state = work / "arm7d_state.jsonl"
    arm_action = work / "arm7d_action.jsonl"
    proprio_path = work / "proprio.json"
    latent_out = latent_dir(dataset_root, split, episode_id)

    py = config.python

    _run(
        [
            py,
            "-m",
            "traindata2json.align.cli",
            "--episode-dir",
            str(episode_dir),
            "--output",
            str(manifest),
            "--meta-output",
            str(work / "align_meta.json"),
            "--frame-stride",
            str(config.align_frame_stride),
            "--frame-offset",
            str(config.align_frame_offset),
        ],
        cwd=project_root,
    )

    _run(
        [
            py,
            "-m",
            "traindata2json.euler2quat.cli",
            "from-manifest",
            "--manifest",
            str(manifest),
            "--episode-dir",
            str(episode_dir),
            "--out-state",
            str(arm_state),
            "--out-action",
            str(arm_action),
        ],
        cwd=project_root,
    )

    _run(
        [
            py,
            "-m",
            "traindata2json.stitch.cli",
            "--manifest",
            str(manifest),
            "--episode-dir",
            str(episode_dir),
            "--arm7d-state",
            str(arm_state),
            "--arm7d-action",
            str(arm_action),
            "--output",
            str(proprio_path),
        ]
        + (
            ["--hand-state-degrees-to-rad"]
            if config.hand_state_degrees_to_rad
            else ["--no-hand-state-degrees-to-rad"]
        )
        + (
            ["--hand-action-degrees-to-rad"]
            if config.hand_action_degrees_to_rad
            else ["--no-hand-action-degrees-to-rad"]
        ),
        cwd=project_root,
    )

    vae_cmd = [
        py,
        "-m",
        "traindata2json.vae.cli",
        "--device",
        config.vae_device,
        "--batch-size",
        str(config.vae_batch_size),
        "--vae-path",
        str(config.vae_path),
    ]
    if config.vae_use_mode:
        vae_cmd.append("--use-mode")
    vae_cmd.extend(
        [
            "from-manifest",
            "--manifest",
            str(manifest),
            "--episode-dir",
            str(episode_dir),
            "--out-dir",
            str(latent_out),
            "--proprio",
            str(proprio_path),
        ]
    )
    try:
        _run(vae_cmd, cwd=project_root)

        proprio = load_proprio(proprio_path)
        pack_cfg = PackConfig(
            dataset_root=dataset_root,
            episode_id=episode_id,
            split=split,
        )
        ann = pack_annotation(proprio, pack_cfg, episode_dir=episode_dir)
        ann_path = annotation_path(dataset_root, split, episode_id)

        validate_hand_state(ann)

        from traindata2json.pack.pack import validate_packed

        validate_packed(ann, dataset_root)
        write_annotation(ann, ann_path)
    except Exception:
        remove_episode_artifacts(dataset_root, split, episode_id)
        # Also clear the other split if a partial write ever landed there.
        other = "train" if split == "val" else "val"
        remove_episode_artifacts(dataset_root, other, episode_id)
        raise

    if not config.keep_work_dir:
        shutil.rmtree(work, ignore_errors=True)

    return {
        "episode_dir": str(episode_dir),
        "episode_id": episode_id,
        "split": split,
        "video_length": ann["video_length"],
        "annotation": str(ann_path),
        "latent_dir": str(latent_out),
        "texts": ann["texts"],
    }


def registry_path(dataset_root: Union[str, Path]) -> Path:
    return Path(dataset_root) / "episode_registry.jsonl"


def load_processed_episode_dirs(dataset_root: Union[str, Path]) -> set[str]:
    path = registry_path(dataset_root)
    done: set[str] = set()
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        done.add(row["episode_dir"])
    return done


def append_failure_log(
    log_path: Union[str, Path],
    entry: dict,
) -> None:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def append_registry(dataset_root: Union[str, Path], summary: dict) -> None:
    path = registry_path(dataset_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")


def run_all(config: Optional[BatchConfig] = None) -> List[dict]:
    config = config or BatchConfig()
    dataset_root = Path(config.dataset_root)

    if config.clear_output_dir:
        logger.info("clearing output dir: %s", dataset_root)
        clear_dataset_root(dataset_root)
    else:
        ensure_dataset_layout(dataset_root)

    episodes = discover_episodes(config.scan_roots)
    log_path = Path(config.failure_log or dataset_root / "batch_failures.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if config.clear_output_dir and log_path.is_file():
        log_path.unlink()

    results: List[dict] = []
    failures: List[dict] = []
    skipped = 0

    for anno_ind_all, ep in enumerate(episodes):
        eid = anno_ind_all
        split = split_for_index(anno_ind_all, config)
        try:
            summary = run_episode(
                ep,
                episode_id=eid,
                split=split,
                config=config,
            )
            append_registry(config.dataset_root, summary)
            results.append(summary)
            logger.info(
                "OK %s -> id=%s split=%s T=%s",
                ep.name,
                summary["episode_id"],
                summary["split"],
                summary["video_length"],
            )
        except Exception as exc:
            entry = {
                "time": datetime.now().isoformat(),
                "episode_dir": str(ep),
                "episode_id": eid,
                "anno_ind_all": anno_ind_all,
                "split": split,
                "error_type": type(exc).__name__,
                "error": repr(exc),
            }
            failures.append(entry)
            logger.exception("FAILED %s: %s", ep, exc)
            append_failure_log(log_path, entry)

    train_n = sum(1 for r in results if r["split"] == "train")
    val_n = sum(1 for r in results if r["split"] == "val")
    summary_path = Path(config.dataset_root) / "batch_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "ok": len(results),
                "failed": len(failures),
                "skipped": skipped,
                "train_episodes": train_n,
                "val_episodes": val_n,
                "val_rule": f"index % {config.val_modulo} == {config.val_remainder}",
                "episodes": results,
                "failures": failures,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    return results
