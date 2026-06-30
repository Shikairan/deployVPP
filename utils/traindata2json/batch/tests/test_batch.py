from pathlib import Path

from traindata2json._paths import DEFAULT_SCAN_ROOTS
from traindata2json.batch.run import (
    BatchConfig,
    clear_dataset_root,
    discover_episodes,
    split_for_index,
)


def test_discover_episodes_finds_task_episodes():
    cfg = BatchConfig(scan_roots=list(DEFAULT_SCAN_ROOTS))
    eps = discover_episodes(cfg.scan_roots)
    assert len(eps) >= 1
    assert all((ep / "d435_rgb" / "timeline.jsonl").is_file() for ep in eps)


def test_split_for_index_step1_rule():
    cfg = BatchConfig(val_modulo=50, val_remainder=4)
    assert split_for_index(4, cfg) == "val"
    assert split_for_index(54, cfg) == "val"
    assert split_for_index(0, cfg) == "train"
    assert split_for_index(3, cfg) == "train"


def test_clear_dataset_root(tmp_path: Path):
    root = tmp_path / "out"
    (root / "annotation" / "val").mkdir(parents=True)
    (root / "annotation" / "val" / "99.json").write_text("{}", encoding="utf-8")
    (root / "latent_videos" / "val" / "0").mkdir(parents=True)
    (root / "episode_registry.jsonl").write_text("{}\n", encoding="utf-8")

    clear_dataset_root(root)

    assert not (root / "annotation" / "val" / "99.json").exists()
    assert (root / "annotation" / "train").is_dir()
    assert (root / "annotation" / "val").is_dir()
    assert not (root / "episode_registry.jsonl").exists()
