"""XHand action timeline 复现与单位换算单测。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

from deployv3.xhand.client import XHandClient, build_transform_data
from deployv3.xhand.tests.timeline_loader import DEFAULT_TIMELINE, load_timeline_frames


def test_timeline_file_exists():
    assert DEFAULT_TIMELINE.is_file()


def test_load_timeline_frame_count():
    frames = load_timeline_frames(DEFAULT_TIMELINE, side="right")
    assert len(frames) == 765
    assert frames[0].seq == 0
    assert len(frames[0].hand_q12_rad) == 12


def test_first_frame_matches_jsonl_values():
    frame = load_timeline_frames(DEFAULT_TIMELINE, side="right")[0]
    assert frame.hand_q12_rad[0] == pytest.approx(0.7196517750978784)
    assert frame.hand_q12_rad[1] == pytest.approx(1.2181205959808024)
    assert frame.hand_q12_rad[3] == pytest.approx(-0.09233070897320302)


def test_action_timeline_is_radians_not_degrees():
    """action.right 为弧度：典型值 < 2π，而非 0–360 度。"""
    frame = load_timeline_frames(DEFAULT_TIMELINE, side="right")[0]
    assert all(abs(x) <= math.pi * 2 for x in frame.hand_q12_rad)


def test_skip_duplicate_targets(tmp_path):
    tl = tmp_path / "timeline.jsonl"
    q1 = [0.1] * 12
    q2 = [0.2] * 12
    rows = [
        {"seq": 0, "timestamp": 1.0, "payload": {"right": q1}},
        {"seq": 1, "timestamp": 1.02, "payload": {"right": q1}},
        {"seq": 2, "timestamp": 1.04, "payload": {"right": q2}},
    ]
    import json

    tl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    all_frames = load_timeline_frames(tl, side="right")
    dedup = load_timeline_frames(tl, side="right", skip_duplicate_targets=True)
    assert len(all_frames) == 3
    assert len(dedup) == 2
    assert dedup[0].hand_q12_rad == q1
    assert dedup[1].hand_q12_rad == q2


def test_build_transform_data_right_side():
    frame = load_timeline_frames(DEFAULT_TIMELINE, side="right")[0]
    data = build_transform_data(frame.hand_q12_rad, side="right")
    assert data["left"] is None
    assert data["right"] == frame.hand_q12_rad


def test_replay_uses_transform_data_path(deploy_config, monkeypatch):
    """与 replay_xhand_timeline 一致：rad → prepare_transform_data → send_transform_data。"""
    calls = []

    def fake_send(node, transform_data, control_paras=None):
        calls.append((node, transform_data, control_paras))

    fake_mod = type(sys)("hand_control")
    fake_mod.send_hand_command = fake_send
    monkeypatch.setitem(sys.modules, "hand_control", fake_mod)

    client = XHandClient(config=deploy_config)
    client._node = object()

    frame = load_timeline_frames(DEFAULT_TIMELINE, side="right")[0]
    transform_data = client.prepare_transform_data(frame.hand_q12_rad)
    client.send_transform_data(transform_data)

    assert len(calls) == 1
    sent_td = calls[0][1]
    assert sent_td["left"] is None
    assert len(sent_td["right"]) == 12
    # 默认 cmd_degrees=false：transform_data 保持弧度
    for sent, raw in zip(sent_td["right"], frame.hand_q12_rad):
        assert sent == pytest.approx(raw)


@pytest.fixture
def deploy_config():
    from deployv3.conf.loader import clear_config_cache, load_config

    conf_root = Path(__file__).resolve().parents[2] / "conf"
    clear_config_cache()
    return load_config(conf_root)
