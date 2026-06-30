"""从 action timeline.jsonl 解析 XHand 关节指令序列。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Literal, Sequence

DEFAULT_TIMELINE = Path(__file__).resolve().parent / "timeline.jsonl"
HandSide = Literal["left", "right"]


@dataclass(frozen=True)
class TimelineFrame:
    seq: int
    timestamp: float
    hand_q12_rad: List[float]


def load_timeline_frames(
    path: Path | str = DEFAULT_TIMELINE,
    *,
    side: HandSide = "right",
    skip_duplicate_targets: bool = False,
) -> List[TimelineFrame]:
    """
    解析 action/timeline.jsonl。

    payload.{left|right} 为 12 维关节角，示教 ZMQ 中 action 通道已是弧度（rad）。
    """
    timeline = Path(path)
    frames: List[TimelineFrame] = []
    last_q: List[float] | None = None

    with timeline.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            payload = row.get("payload") or {}
            raw = payload.get(side)
            if raw is None:
                raise ValueError(f"{timeline}:{line_no} payload.{side} 为空或缺失")
            q12 = [float(x) for x in raw]
            if len(q12) != 12:
                raise ValueError(
                    f"{timeline}:{line_no} payload.{side} 需要 12 维，得到 {len(q12)}"
                )
            if skip_duplicate_targets and last_q is not None:
                if all(abs(a - b) < 1e-6 for a, b in zip(q12, last_q)):
                    continue
            last_q = q12
            frames.append(
                TimelineFrame(
                    seq=int(row.get("seq", len(frames))),
                    timestamp=float(row["timestamp"]),
                    hand_q12_rad=q12,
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
