from pathlib import Path

import pytest

from traindata2json.cli import build_config, build_parser, validate_source_dir


def test_build_parser_requires_two_positionals():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_build_config_from_args(tmp_path: Path):
    source = tmp_path / "task"
    source.mkdir()
    (source / "task.txt").write_text("pick apple", encoding="utf-8")
    ep = source / "ep_test"
    (ep / "d435_rgb").mkdir(parents=True)
    (ep / "d435_rgb" / "timeline.jsonl").write_text(
        '{"seq":0,"timestamp":0.0,"payload":{}}\n', encoding="utf-8"
    )
    out = tmp_path / "out"

    parser = build_parser()
    args = parser.parse_args([str(source), str(out)])
    cfg = build_config(args)
    assert cfg.scan_roots == [source]
    assert Path(cfg.dataset_root) == out
    assert cfg.align_frame_stride == 2
    assert cfg.hand_state_degrees_to_rad is True
    assert cfg.val_modulo == 50
    assert cfg.val_remainder == 4
    assert cfg.clear_output_dir is True


def test_validate_source_dir(tmp_path: Path):
    source = tmp_path / "task2"
    source.mkdir()
    (source / "task.txt").write_text("move the apple", encoding="utf-8")
    ep = source / "ep_20260602_165514"
    (ep / "d435_rgb").mkdir(parents=True)
    (ep / "d435_rgb" / "timeline.jsonl").write_text(
        '{"seq":0,"timestamp":1.0,"payload":{}}\n', encoding="utf-8"
    )

    eps = validate_source_dir(source)
    assert len(eps) == 1
    assert eps[0].name == "ep_20260602_165514"


def test_validate_source_dir_no_episodes(tmp_path: Path):
    source = tmp_path / "empty"
    source.mkdir()
    with pytest.raises(ValueError, match="no episodes"):
        validate_source_dir(source)
