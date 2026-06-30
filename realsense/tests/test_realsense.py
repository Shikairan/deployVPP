"""deployv3 RealSense 单元测试（默认不依赖真机）。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple
from unittest.mock import MagicMock

import numpy as np
import pytest

from deployv3.realsense.camera import (
    RealSenseDualCamera,
    list_device_color_profiles,
    ordered_color_profiles,
)

CONF_ROOT = Path(__file__).resolve().parents[2] / "conf"
Profile = Tuple[int, int, int]


class _FakeVideoProfile:
    def __init__(self, w: int, h: int, fps: int) -> None:
        self._w, self._h, self._fps = w, h, fps

    def width(self) -> int:
        return self._w

    def height(self) -> int:
        return self._h

    def fps(self) -> int:
        return self._fps

    def format(self):
        return "bgr8"


class _FakeStreamProfile:
    def __init__(self, w: int, h: int, fps: int, *, is_color: bool = True) -> None:
        self._is_color = is_color
        self._vp = _FakeVideoProfile(w, h, fps)

    def stream_type(self):
        return "color" if self._is_color else "depth"

    def as_video_stream_profile(self):
        return self._vp


class _FakeSensor:
    def __init__(self, profiles: List[_FakeStreamProfile]) -> None:
        self._profiles = profiles

    def get_stream_profiles(self):
        return self._profiles


class _FakeDevice:
    def __init__(self, serial: str, profiles: List[Profile]) -> None:
        self._serial = serial
        self.sensors = [
            _FakeSensor([_FakeStreamProfile(w, h, fps) for w, h, fps in profiles])
        ]

    def get_info(self, key):
        if key == "serial_number":
            return self._serial
        return ""


def _make_fake_rs(*, serial: str, profiles: List[Profile]):
    rs = SimpleNamespace()
    rs.stream = SimpleNamespace(color="color")
    rs.format = SimpleNamespace(bgr8="bgr8")
    rs.camera_info = SimpleNamespace(serial_number="serial_number")
    dev = _FakeDevice(serial, profiles)
    rs.context = lambda: SimpleNamespace(query_devices=lambda: [dev])
    return rs


@pytest.fixture
def deploy_config():
    from deployv3.conf.loader import clear_config_cache, load_config

    clear_config_cache()
    return load_config(CONF_ROOT)


def test_realsense_yaml_has_serials(deploy_config):
    rs = deploy_config.realsense
    assert rs.get("d435_serial")
    assert rs.get("d405_serial")
    assert int(rs.get("width", 1280)) == 1280
    assert int(rs.get("height", 720)) == 720


def test_list_device_color_profiles_dedup_and_sort():
    rs = _make_fake_rs(
        serial="111",
        profiles=[(640, 480, 30), (1280, 720, 30), (1280, 720, 15)],
    )
    out = list_device_color_profiles(rs, "111")
    assert (1280, 720, 30) in out
    assert (640, 480, 30) in out
    assert out[0][0] * out[0][1] >= out[-1][0] * out[-1][1]


def test_ordered_color_profiles_prefers_target():
    rs = _make_fake_rs(
        serial="111",
        profiles=[(640, 480, 30), (1280, 720, 30), (848, 480, 30)],
    )
    ordered = ordered_color_profiles(
        rs,
        "111",
        target_w=1280,
        target_h=720,
        target_fps=30,
        role="d435",
    )
    assert ordered[0] == (1280, 720, 30)


def test_ordered_color_profiles_includes_role_fallbacks():
    rs = _make_fake_rs(
        serial="111",
        profiles=[(848, 480, 30)],
    )
    ordered = ordered_color_profiles(
        rs,
        "111",
        target_w=1280,
        target_h=720,
        target_fps=30,
        role="d405",
    )
    assert ordered[0] == (848, 480, 30)
    assert len(ordered) == 1


def test_dual_grab_returns_configured_shapes(deploy_config, monkeypatch):
    def _fake_open(self, serial, role):
        pipe = MagicMock()
        bgr = np.full((480, 640, 3), 128, dtype=np.uint8)
        color = MagicMock()
        color.get_data.return_value = bgr
        pipe.wait_for_frames.return_value.get_color_frame.return_value = color
        return pipe, (640, 480, 30)

    monkeypatch.setattr(
        "deployv3.realsense.camera._release_stale_realsense",
        lambda _serials: None,
    )
    monkeypatch.setattr(RealSenseDualCamera, "_warmup_pipes", lambda self: None)
    monkeypatch.setattr(RealSenseDualCamera, "_open_device", _fake_open)

    cam = RealSenseDualCamera(config=deploy_config)
    cam.start()
    try:
        frame = cam.grab()
        assert frame.d435_rgb.shape == (cam.height, cam.width, 3)
        assert frame.d405_rgb.shape == (cam.height, cam.width, 3)
        assert frame.d435_rgb.dtype == np.uint8
        assert frame.timestamp > 0
    finally:
        cam.stop()


def test_grab_resizes_to_target_resolution(deploy_config, monkeypatch):
    def _fake_open(self, serial, role):
        pipe = MagicMock()
        bgr = np.zeros((480, 848, 3), dtype=np.uint8)
        color = MagicMock()
        color.get_data.return_value = bgr
        pipe.wait_for_frames.return_value.get_color_frame.return_value = color
        return pipe, (848, 480, 30)

    monkeypatch.setattr(
        "deployv3.realsense.camera._release_stale_realsense",
        lambda _serials: None,
    )
    monkeypatch.setattr(RealSenseDualCamera, "_warmup_pipes", lambda self: None)
    monkeypatch.setattr(RealSenseDualCamera, "_open_device", _fake_open)

    cam = RealSenseDualCamera(config=deploy_config)
    cam.start()
    try:
        frame = cam.grab()
        assert frame.d435_rgb.shape[:2] == (cam.height, cam.width)
    finally:
        cam.stop()


def test_grab_without_start_raises(deploy_config, monkeypatch):
    monkeypatch.setattr(
        "deployv3.realsense.camera._release_stale_realsense",
        lambda _serials: None,
    )
    monkeypatch.setattr(RealSenseDualCamera, "_warmup_pipes", lambda self: None)
    monkeypatch.setattr(
        RealSenseDualCamera,
        "_open_device",
        lambda self, serial, role: (MagicMock(), (1280, 720, 30)),
    )

    cam = RealSenseDualCamera(config=deploy_config)
    cam.start()
    cam.stop()
    with pytest.raises(RuntimeError, match="未 start"):
        cam.grab()


def test_preprocess_pipeline_shapes(deploy_config):
    from deployv3.utils.image_preprocess import (
        D405_RGB,
        D435_RGB,
        preprocess_by_camera,
        uint8_to_norm_tensor,
    )

    rgb = np.zeros((deploy_config.realsense["height"], deploy_config.realsense["width"], 3), dtype=np.uint8)
    t = uint8_to_norm_tensor(rgb)
    assert tuple(preprocess_by_camera(t, D435_RGB).shape) == (1, 3, 256, 256)
    assert tuple(preprocess_by_camera(t, D405_RGB).shape) == (1, 3, 256, 256)
