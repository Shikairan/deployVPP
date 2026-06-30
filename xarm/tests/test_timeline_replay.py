"""timeline 复现与单位换算单测。"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from deployv3.xarm.codec import vpp_rpy6_to_sdk_pose
from deployv3.xarm.tests.timeline_loader import (
    DEFAULT_TIMELINE,
    load_timeline_frames,
    teleop_target_pose_to_vpp_m_rad,
)


def test_timeline_file_exists():
    assert DEFAULT_TIMELINE.is_file()


def test_load_timeline_frame_count():
    frames = load_timeline_frames(DEFAULT_TIMELINE)
    assert len(frames) == 924
    assert frames[0].seq == 0
    assert len(frames[0].arm_target_pose_sdk) == 6


def test_arm_target_pose_unit_conversion_roundtrip():
    frames = load_timeline_frames(DEFAULT_TIMELINE)
    pose_sdk = frames[0].arm_target_pose_sdk
    vpp = teleop_target_pose_to_vpp_m_rad(pose_sdk)
    assert vpp[0] == pytest.approx(pose_sdk[0] / 1000.0)
    assert vpp[1] == pytest.approx(pose_sdk[1] / 1000.0)
    assert vpp[2] == pytest.approx(pose_sdk[2] / 1000.0)
    assert vpp[3] == pytest.approx(math.radians(pose_sdk[3]))
    assert vpp[4] == pytest.approx(math.radians(pose_sdk[4]))
    assert vpp[5] == pytest.approx(math.radians(pose_sdk[5]))
    back = vpp_rpy6_to_sdk_pose(vpp)
    for a, b in zip(pose_sdk, back):
        assert a == pytest.approx(b, abs=1e-3)


def test_first_frame_matches_jsonl_values():
    frame = load_timeline_frames(DEFAULT_TIMELINE)[0]
    assert frame.arm_target_pose_sdk[0] == pytest.approx(267.07499780628206)
    assert frame.arm_target_pose_sdk[2] == pytest.approx(291.1381057461777)
    assert frame.arm_target_pose_sdk[3] == pytest.approx(180.2933686553276)


def test_skip_duplicate_targets():
    all_frames = load_timeline_frames(DEFAULT_TIMELINE)
    dedup = load_timeline_frames(DEFAULT_TIMELINE, skip_duplicate_targets=True)
    assert len(dedup) < len(all_frames)


def test_replay_uses_position_mode(deploy_config, monkeypatch):
    from deployv3.xarm.client import XArmClient

    calls = []

    class FakeArm:
        def set_position(self, **kwargs):
            calls.append(kwargs)
            return 0

        def set_servo_cartesian(self, pose):
            raise AssertionError("replay 应使用 set_position，不应调用 set_servo_cartesian")

    client = XArmClient(config=deploy_config)
    client.control_mode = "position"
    client._connected = True
    client._arm = FakeArm()

    frame = load_timeline_frames(DEFAULT_TIMELINE)[0]
    pose_vpp = frame.arm_target_pose_vpp
    assert client.execute_pose6(pose_vpp) is True
    assert len(calls) == 1
    kw = calls[0]
    assert kw["wait"] is False
    assert kw["is_radian"] is False
    sdk = frame.arm_target_pose_sdk
    assert kw["x"] == pytest.approx(sdk[0], abs=0.01)
    assert kw["y"] == pytest.approx(sdk[1], abs=0.01)
    assert kw["z"] == pytest.approx(sdk[2], abs=0.01)
    assert kw["roll"] == pytest.approx(sdk[3], abs=0.01)
    assert kw["pitch"] == pytest.approx(sdk[4], abs=0.01)
    assert kw["yaw"] == pytest.approx(sdk[5], abs=0.01)


@pytest.fixture
def deploy_config():
    from deployv3.conf.loader import clear_config_cache, load_config

    conf_root = Path(__file__).resolve().parents[2] / "conf"
    clear_config_cache()
    return load_config(conf_root)
