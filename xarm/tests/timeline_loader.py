"""从 arm_right timeline.jsonl 解析 arm_target_pose 序列。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Sequence

from deployv3.xarm.codec import sdk_pose_to_vpp_rpy6

DEFAULT_TIMELINE = Path(__file__).resolve().parent / "timeline.jsonl"


@dataclass(frozen=True)
class TimelineFrame:
    seq: int
    timestamp: float
    arm_target_pose_sdk: List[float]

    @property
    def arm_target_pose_vpp(self) -> List[float]:
        """示教 mm+deg → VPP m+rad（xyz 米，rpy 弧度）。"""
        return teleop_target_pose_to_vpp_m_rad(self.arm_target_pose_sdk)


def teleop_target_pose_to_vpp_m_rad(pose_sdk_mm_deg: Sequence[float]) -> List[float]:
    """
    timeline 中 arm_target_pose 与 xArm SDK 一致：xyz 毫米，roll/pitch/yaw 度。
    """
    return sdk_pose_to_vpp_rpy6(pose_sdk_mm_deg)


def load_timeline_frames(
    path: Path | str = DEFAULT_TIMELINE,
    *,
    skip_duplicate_targets: bool = False,
) -> List[TimelineFrame]:
    timeline = Path(path)
    frames: List[TimelineFrame] = []
    last_pose: List[float] | None = None

    with timeline.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            payload = row.get("payload") or {}
            pose = payload.get("arm_target_pose")
            if pose is None:
                raise ValueError(f"{timeline}:{line_no} 缺少 payload.arm_target_pose")
            pose_sdk = [float(x) for x in pose]
            if len(pose_sdk) != 6:
                raise ValueError(
                    f"{timeline}:{line_no} arm_target_pose 需要 6 维，得到 {len(pose_sdk)}"
                )
            if skip_duplicate_targets and last_pose is not None:
                if all(abs(a - b) < 1e-6 for a, b in zip(pose_sdk, last_pose)):
                    continue
            last_pose = pose_sdk
            frames.append(
                TimelineFrame(
                    seq=int(row.get("seq", len(frames))),
                    timestamp=float(row["timestamp"]),
                    arm_target_pose_sdk=pose_sdk,
                )
            )
    if not frames:
        raise ValueError(f"{timeline} 未解析到任何帧")
    return frames


def iter_replay_intervals(frames: Sequence[TimelineFrame]) -> Iterator[tuple[float, TimelineFrame]]:
    """按原始 timestamp 差值生成 (sleep_sec, frame)。"""
    if not frames:
        return
    prev_ts = frames[0].timestamp
    yield 0.0, frames[0]
    for frame in frames[1:]:
        dt = max(0.0, frame.timestamp - prev_ts)
        prev_ts = frame.timestamp
        yield dt, frame
