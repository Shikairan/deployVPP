"""双 RealSense 采集（配置来自 conf）。"""

from __future__ import annotations

import subprocess
import time
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np

from deployv3.realsense.types import CameraFrame

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config

Profile = Tuple[int, int, int]

_ROLE_FALLBACKS: dict[str, List[Profile]] = {
    "d435": [(1280, 720, 30), (640, 480, 30), (848, 480, 30)],
    "d405": [(1280, 720, 30), (848, 480, 30), (640, 480, 30)],
}


def _release_stale_realsense(serials: list[str | None]) -> None:
    for serial in serials:
        if not serial:
            continue
        try:
            subprocess.run(
                ["fuser", "-k", f"/dev/video*"],
                capture_output=True,
                timeout=2,
            )
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass


def _find_device(rs, serial: str):
    for dev in rs.context().query_devices():
        if dev.get_info(rs.camera_info.serial_number) == serial:
            return dev
    raise RuntimeError(f"未找到 RealSense 序列号: {serial}")


def list_device_color_profiles(rs, serial: str) -> List[Profile]:
    dev = _find_device(rs, serial)
    seen: set[Profile] = set()
    for sensor in dev.sensors:
        for profile in sensor.get_stream_profiles():
            if profile.stream_type() != rs.stream.color:
                continue
            vp = profile.as_video_stream_profile()
            if vp.format() != rs.format.bgr8:
                continue
            seen.add((vp.width(), vp.height(), vp.fps()))
    return sorted(seen, key=lambda t: (-t[0] * t[1], -t[2], t[0], t[1]))


def ordered_color_profiles(
    rs,
    serial: str,
    *,
    target_w: int,
    target_h: int,
    target_fps: int,
    role: str,
) -> List[Profile]:
    profiles = list_device_color_profiles(rs, serial)
    if not profiles:
        return []
    available = set(profiles)
    ordered: List[Profile] = []
    seen: set[Profile] = set()

    def add(p: Profile) -> None:
        if p in available and p not in seen:
            ordered.append(p)
            seen.add(p)

    add((target_w, target_h, target_fps))
    for p in _ROLE_FALLBACKS.get(role, []):
        add(p)
    target_pixels = target_w * target_h

    def sort_key(t: Profile) -> tuple:
        w, h, fps = t
        same_res = w == target_w and h == target_h
        return (0 if same_res else 1, abs(w * h - target_pixels), abs(fps - target_fps), -w * h)

    for p in sorted(profiles, key=sort_key):
        add(p)
    return ordered


class RealSenseDualCamera:
    def __init__(self, config: Optional["DeployV3Config"] = None) -> None:
        if config is None:
            from deployv3.conf.loader import load_config

            config = load_config()
        self._cfg = config
        rc = config.realsense
        self.d435_serial = rc.get("d435_serial")
        self.d405_serial = rc.get("d405_serial")
        self.width = int(rc.get("width", 1280))
        self.height = int(rc.get("height", 720))
        self.fps = int(rc.get("fps", 30))
        try:
            import pyrealsense2 as rs  # noqa: WPS433
        except ImportError as exc:
            raise ImportError("缺少 pyrealsense2") from exc
        self._rs = rs
        self._pipes: list = []
        self._opened_profiles: List[Profile] = []

    def _frame_timeout_ms(self) -> int:
        if not self._opened_profiles:
            return 5000
        min_fps = min(p[2] for p in self._opened_profiles)
        return max(5000, int(10_000 / max(min_fps, 1)))

    def _wait_color_frame(self, pipe, *, timeout_ms: int, retries: int = 2):
        last_err: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                f = pipe.wait_for_frames(timeout_ms=timeout_ms)
                color = f.get_color_frame()
                if color:
                    return color
                last_err = RuntimeError("RealSense 无 color frame")
            except RuntimeError as exc:
                last_err = exc
            if attempt < retries:
                time.sleep(0.05 * (attempt + 1))
        raise RuntimeError(f"RealSense 取帧失败: {last_err}") from last_err

    def _warmup_pipes(self) -> None:
        timeout_ms = self._frame_timeout_ms()
        for pipe, (_, _, pfps) in zip(self._pipes, self._opened_profiles):
            n = max(10, min(pfps, 30))
            for _ in range(n):
                self._wait_color_frame(pipe, timeout_ms=timeout_ms, retries=1)
        time.sleep(0.1)

    def _open_device(self, serial: Optional[str], role: str):
        rs = self._rs
        profiles = ordered_color_profiles(
            rs,
            serial or "",
            target_w=self.width,
            target_h=self.height,
            target_fps=self.fps,
            role=role,
        )
        if not profiles:
            raise RuntimeError(f"{role} serial={serial}: 无可用 RGB profile")
        last_err: Optional[Exception] = None
        for w, h, pfps in profiles:
            cfg = rs.config()
            if serial:
                cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, pfps)
            pipe = rs.pipeline()
            try:
                pipe.start(cfg)
                return pipe, (w, h, pfps)
            except RuntimeError as exc:
                last_err = exc
                try:
                    pipe.stop()
                except Exception:
                    pass
        raise RuntimeError(f"无法打开 {role} serial={serial}") from last_err

    def start(self) -> None:
        _release_stale_realsense([self.d435_serial, self.d405_serial])
        self._pipes = []
        self._opened_profiles = []
        for serial, role in ((self.d435_serial, "d435"), (self.d405_serial, "d405")):
            pipe, opened = self._open_device(serial, role)
            self._pipes.append(pipe)
            self._opened_profiles.append(opened)
        self._warmup_pipes()

    def stop(self) -> None:
        for p in self._pipes:
            try:
                p.stop()
            except Exception:
                pass
        self._pipes = []

    def grab(self) -> CameraFrame:
        if len(self._pipes) != 2:
            raise RuntimeError("相机未 start()")
        frames = []
        ts = time.time()
        timeout_ms = self._frame_timeout_ms()
        for pipe in self._pipes:
            color = self._wait_color_frame(pipe, timeout_ms=timeout_ms)
            img = np.asanyarray(color.get_data())
            rgb = img[:, :, ::-1].copy()
            if rgb.shape[1] != self.width or rgb.shape[0] != self.height:
                import cv2

                rgb = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            frames.append(rgb)
        return CameraFrame(d435_rgb=frames[0], d405_rgb=frames[1], timestamp=ts)
