"""D435-master nearest-neighbor alignment across episode timelines."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MASTER_CHANNEL_DEFAULT = "d435_rgb"
SLAVE_CHANNELS_DEFAULT = (
    "d405_rgb",
    "arm_right",
    "hand_qpos",
    "action",
)


@dataclass
class AlignConfig:
    """Alignment uses master camera timestamps; slaves are nearest-neighbor matched."""

    master_channel: str = MASTER_CHANNEL_DEFAULT
    slave_channels: Sequence[str] = field(default_factory=lambda: list(SLAVE_CHANNELS_DEFAULT))
    # After full D435 alignment, keep rows[offset::stride] (default: odd 0-based indices 1,3,5…).
    frame_stride: int = 2
    frame_offset: int = 1


def subsample_manifest_rows(
    rows: List[Dict[str, Any]],
    *,
    stride: int = 1,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """Decimate aligned rows and renumber frame_k; refresh dt_d435_prev from kept timestamps."""
    if stride < 1:
        raise ValueError(f"frame_stride must be >= 1, got {stride}")
    if offset < 0:
        raise ValueError(f"frame_offset must be >= 0, got {offset}")
    if stride == 1 and offset == 0:
        return rows

    picked = rows[offset::stride]
    if not picked:
        raise ValueError(
            f"subsample empty: len(rows)={len(rows)}, offset={offset}, stride={stride}"
        )

    out: List[Dict[str, Any]] = []
    for new_k, row in enumerate(picked):
        r = dict(row)
        r["frame_k"] = new_k
        if new_k == 0:
            r["dt_d435_prev"] = 0.0
        else:
            r["dt_d435_prev"] = float(row["t"] - picked[new_k - 1]["t"])
        out.append(r)
    return out


def load_timeline(path: Path) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Load timeline.jsonl; return (timestamps[seq], rows sorted by seq)."""
    rows_by_seq: Dict[int, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        seq = int(row["seq"])
        rows_by_seq[seq] = row

    if not rows_by_seq:
        raise ValueError(f"empty timeline: {path}")

    max_seq = max(rows_by_seq.keys())
    timestamps = np.zeros(max_seq + 1, dtype=np.float64)
    for seq, row in rows_by_seq.items():
        timestamps[seq] = float(row["timestamp"])

    for i in range(len(timestamps)):
        if i not in rows_by_seq:
            timestamps[i] = np.nan

    valid_rows = [rows_by_seq[s] for s in sorted(rows_by_seq.keys())]
    return timestamps, valid_rows


def nearest_seq(
    timestamps: np.ndarray,
    t_query: float,
) -> Tuple[int, float]:
    """Return (seq, abs_dt) for nearest valid timestamp."""
    valid = np.isfinite(timestamps)
    if not np.any(valid):
        raise ValueError("no valid timestamps")

    ts = timestamps[valid]
    seqs = np.nonzero(valid)[0]
    idx = int(np.argmin(np.abs(ts - t_query)))
    seq = int(seqs[idx])
    dt = float(abs(timestamps[seq] - t_query))
    return seq, dt


def iter_master_frames(
    master_ts: np.ndarray,
) -> List[Tuple[int, float]]:
    """Return (d435_seq, t) sorted by timestamp ascending."""
    valid = np.isfinite(master_ts)
    seqs = np.nonzero(valid)[0]
    pairs = [(int(s), float(master_ts[s])) for s in seqs]
    pairs.sort(key=lambda x: x[1])
    return pairs


def align_episode(
    episode_dir: str | Path,
    config: Optional[AlignConfig] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Align slaves to each D435 sample (master clock).

    One manifest row per D435 frame; ``t`` is the D435 timestamp.
  Slaves use nearest-neighbor ``seq`` at ``t``; rows are never dropped.
    """
    episode_dir = Path(episode_dir)
    config = config or AlignConfig()

    master_tl = episode_dir / config.master_channel / "timeline.jsonl"
    if not master_tl.is_file():
        raise FileNotFoundError(f"missing master timeline: {master_tl}")

    master_ts, _ = load_timeline(master_tl)
    master_frames = iter_master_frames(master_ts)
    if not master_frames:
        raise ValueError(f"no valid frames in master channel: {config.master_channel}")

    slave_ts: Dict[str, np.ndarray] = {}
    session_id: Optional[str] = None

    for ch in config.slave_channels:
        tl_path = episode_dir / ch / "timeline.jsonl"
        if not tl_path.is_file():
            raise FileNotFoundError(f"missing slave timeline: {tl_path}")
        ts, _ = load_timeline(tl_path)
        slave_ts[ch] = ts

    with master_tl.open(encoding="utf-8") as f:
        first = json.loads(f.readline())
        session_id = first.get("session_id")

    rows: List[Dict[str, Any]] = []
    d435_dts: List[float] = []
    max_dt_abs: Dict[str, float] = {ch: 0.0 for ch in config.slave_channels}
    prev_t: Optional[float] = None

    for frame_k, (d435_seq, t_ref) in enumerate(master_frames):
        dt_abs: Dict[str, float] = {}
        row: Dict[str, Any] = {
            "frame_k": frame_k,
            "t": t_ref,
            f"{config.master_channel}_seq": d435_seq,
            "dt_abs": dt_abs,
        }

        if prev_t is not None:
            row["dt_d435_prev"] = t_ref - prev_t
            d435_dts.append(t_ref - prev_t)
        else:
            row["dt_d435_prev"] = 0.0

        for ch in config.slave_channels:
            seq, dt = nearest_seq(slave_ts[ch], t_ref)
            row[f"{ch}_seq"] = seq
            dt_abs[ch] = dt
            max_dt_abs[ch] = max(max_dt_abs[ch], dt)

        rows.append(row)
        prev_t = t_ref

    full_T = len(rows)
    rows = subsample_manifest_rows(
        rows,
        stride=config.frame_stride,
        offset=config.frame_offset,
    )

    d435_dts = [rows[i]["dt_d435_prev"] for i in range(1, len(rows))]
    d435_dts_arr = np.array(d435_dts, dtype=np.float64) if d435_dts else np.array([0.0])

    meta = {
        "T": len(rows),
        "T_full": full_T,
        "frame_stride": config.frame_stride,
        "frame_offset": config.frame_offset,
        "master_channel": config.master_channel,
        "slave_channels": list(config.slave_channels),
        "d435_median_dt": float(np.median(d435_dts_arr)) if len(d435_dts_arr) else 0.0,
        "d435_max_dt": float(np.max(d435_dts_arr)) if len(d435_dts_arr) else 0.0,
        "d435_mean_dt": float(np.mean(d435_dts_arr)) if len(d435_dts_arr) else 0.0,
        "max_dt_abs": max_dt_abs,
        "t_min": master_frames[0][1],
        "t_max": master_frames[-1][1],
        "session_id": session_id,
        "episode_dir": str(episode_dir.resolve()),
    }
    return rows, meta


def write_manifest(
    rows: List[Dict[str, Any]],
    manifest_path: str | Path,
    meta: Optional[Dict[str, Any]] = None,
    meta_path: Optional[str | Path] = None,
) -> None:
    """Write align_manifest.jsonl and optional align_meta.json."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if meta is not None and meta_path is not None:
        meta_path = Path(meta_path)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)


def load_manifest(path: str | Path) -> List[Dict[str, Any]]:
    """Load align_manifest.jsonl."""
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
