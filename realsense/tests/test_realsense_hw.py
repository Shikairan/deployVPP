#!/usr/bin/env python3
"""RealSense 独立硬件测试：枚举设备、采图、保存预览、校验分辨率。

参考 deployv1/devicetest/test_realsense.py，使用 deployv3 conf 与 RealSenseDualCamera。
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np

_DEPLOY_ROOT = Path(__file__).resolve().parents[3]
if str(_DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEPLOY_ROOT))

from deployv3.conf.loader import load_config  # noqa: E402
from deployv3.realsense.camera import (  # noqa: E402
    RealSenseDualCamera,
    list_device_color_profiles,
    ordered_color_profiles,
)
from deployv3.utils.image_preprocess import (  # noqa: E402
    D405_RGB,
    D435_RGB,
    preprocess_by_camera,
    uint8_to_norm_tensor,
)

DEFAULT_OUTPUT_DIR = _DEPLOY_ROOT / "devicetest" / "output" / "realsense"


def list_realsense_devices() -> List[dict]:
    import pyrealsense2 as rs  # noqa: WPS433

    ctx = rs.context()
    out = []
    for dev in ctx.query_devices():
        out.append(
            {
                "name": dev.get_info(rs.camera_info.name),
                "serial": dev.get_info(rs.camera_info.serial_number),
                "usb": dev.get_info(rs.camera_info.usb_type_descriptor),
                "firmware": dev.get_info(rs.camera_info.firmware_version),
            }
        )
    return out


def _save_rgb(path: Path, rgb: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(path, quality=95)


def _check_shape(name: str, rgb: np.ndarray, width: int, height: int) -> bool:
    h, w = rgb.shape[:2]
    ok = w == width and h == height
    print(f"  {name}: shape={w}x{h}  expected={width}x{height}  {'OK' if ok else 'MISMATCH'}")
    return ok


def test_single(
    serial: Optional[str],
    *,
    role: str,
    samples: int,
    out_dir: Path,
    width: int,
    height: int,
    fps: int,
    preprocess: bool,
) -> int:
    import pyrealsense2 as rs  # noqa: WPS433

    if not serial:
        print(f"单相机模式需要 --serial 或 --{role}-serial")
        return 1

    profiles = ordered_color_profiles(
        rs,
        serial,
        target_w=width,
        target_h=height,
        target_fps=fps,
        role=role,
    )
    pipe = None
    opened: Optional[tuple] = None
    for w, h, pfps in profiles:
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, pfps)
        pipe = rs.pipeline()
        try:
            pipe.start(cfg)
            opened = (w, h, pfps)
            break
        except RuntimeError:
            try:
                pipe.stop()
            except Exception:
                pass
            pipe = None
    if pipe is None or opened is None:
        avail = ", ".join(f"{a}x{b}@{c}" for a, b, c in profiles[:12])
        print(f"无法打开 {role} serial={serial}。可用 profile: {avail}")
        return 1
    w, h, pfps = opened
    print(f"打开 {role} serial={serial} -> {w}x{h}@{pfps}fps")
    ok_all = True
    try:
        for _ in range(max(samples, 3)):
            _ = pipe.wait_for_frames()
        for i in range(samples):
            frames = pipe.wait_for_frames()
            color = frames.get_color_frame()
            if not color:
                print("无 color frame")
                return 1
            bgr = np.asanyarray(color.get_data())
            rgb = bgr[:, :, ::-1].copy()
            if rgb.shape[1] != width or rgb.shape[0] != height:
                import cv2

                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
            ok_all &= _check_shape(role, rgb, width, height)
            ts = datetime.now().strftime("%H%M%S")
            out_path = out_dir / f"{role}_{ts}_{i:02d}.jpg"
            _save_rgb(out_path, rgb)
            if preprocess:
                cam = D435_RGB if role == "d435" else D405_RGB
                proc = preprocess_by_camera(uint8_to_norm_tensor(rgb), cam)
                print(f"         preprocess -> {tuple(proc.shape)}")
            print(f"  已保存 {out_path}")
    finally:
        pipe.stop()
    return 0 if ok_all else 1


def test_dual(
    d435_serial: Optional[str],
    d405_serial: Optional[str],
    *,
    samples: int,
    out_dir: Path,
    preprocess: bool,
    conf_root: Optional[str],
) -> int:
    cfg = load_config(conf_root)
    if d435_serial:
        cfg.realsense["d435_serial"] = d435_serial
    if d405_serial:
        cfg.realsense["d405_serial"] = d405_serial

    cam = RealSenseDualCamera(config=cfg)
    ok_all = True
    cam.start()
    try:
        for i in range(samples):
            frame = cam.grab()
            ok_all &= _check_shape("d435", frame.d435_rgb, cam.width, cam.height)
            ok_all &= _check_shape("d405", frame.d405_rgb, cam.width, cam.height)
            ts = datetime.now().strftime("%H%M%S")
            p435 = out_dir / f"d435_{ts}_{i:02d}.jpg"
            p405 = out_dir / f"d405_{ts}_{i:02d}.jpg"
            _save_rgb(p435, frame.d435_rgb)
            _save_rgb(p405, frame.d405_rgb)
            if preprocess:
                t435 = preprocess_by_camera(uint8_to_norm_tensor(frame.d435_rgb), D435_RGB)
                t405 = preprocess_by_camera(uint8_to_norm_tensor(frame.d405_rgb), D405_RGB)
                print(f"  preprocess d435 {tuple(t435.shape)} d405 {tuple(t405.shape)}")
            print(f"  [{i + 1}/{samples}] saved {p435.name} {p405.name}")
            time.sleep(0.05)
    finally:
        cam.stop()
    return 0 if ok_all else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="deployv3 RealSense 硬件独立测试")
    p.add_argument("--conf-root", default=None, help="deployv3 conf 根目录")
    p.add_argument("--list", action="store_true", help="枚举已连接 RealSense")
    p.add_argument(
        "--list-profiles",
        metavar="SERIAL",
        default=None,
        help="列出指定序列号的 RGB 可用分辨率",
    )
    p.add_argument("--dual", action="store_true", help="双相机 D435+D405（默认读 conf/realsense.yaml）")
    p.add_argument("--serial", default=None, help="单相机模式序列号")
    p.add_argument("--role", choices=["d435", "d405"], default="d435")
    p.add_argument("--d435-serial", default=None)
    p.add_argument("--d405-serial", default=None)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument(
        "--preprocess",
        action="store_true",
        help="打印训练对齐 preprocess 后 tensor shape",
    )
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = p.parse_args(argv)

    if args.list:
        devs = list_realsense_devices()
        if not devs:
            print("未发现 RealSense 设备")
            return 1
        for d in devs:
            print(f"{d['serial']}  {d['name']}  USB{d['usb']}  fw={d['firmware']}")
        return 0

    if args.list_profiles:
        import pyrealsense2 as rs  # noqa: WPS433

        try:
            profiles = list_device_color_profiles(rs, args.list_profiles)
        except RuntimeError as exc:
            print(exc)
            return 1
        if not profiles:
            print(f"{args.list_profiles}: 无 RGB profile")
            return 1
        for w, h, pfps in profiles:
            print(f"  {w}x{h} @ {pfps}fps")
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.conf_root)
    d435 = args.d435_serial or cfg.realsense.get("d435_serial")
    d405 = args.d405_serial or cfg.realsense.get("d405_serial")

    if args.dual or (d435 and d405):
        return test_dual(
            d435,
            d405,
            samples=args.samples,
            out_dir=out_dir,
            preprocess=args.preprocess,
            conf_root=args.conf_root,
        )

    serial = args.serial or d435 or d405
    if serial:
        return test_single(
            serial,
            role=args.role,
            samples=args.samples,
            out_dir=out_dir,
            width=args.width,
            height=args.height,
            fps=args.fps,
            preprocess=args.preprocess,
        )

    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
