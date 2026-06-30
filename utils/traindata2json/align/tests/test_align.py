import json
from pathlib import Path

import numpy as np
import pytest

from traindata2json._paths import vpp_path
from traindata2json.align.align import (
    AlignConfig,
    align_episode,
    nearest_seq,
    subsample_manifest_rows,
)


def _write_tl(path: Path, timestamps: list, start_seq: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, t in enumerate(timestamps):
            seq = start_seq + i
            row = {
                "seq": seq,
                "timestamp": t,
                "session_id": "test_ep",
                "payload": {},
            }
            f.write(json.dumps(row) + "\n")


def test_nearest_seq():
    ts = np.array([0.0, 0.1, 0.2, np.nan, 0.4])
    seq, dt = nearest_seq(ts, 0.21)
    assert seq == 2
    assert dt == pytest.approx(0.01)


def test_align_d435_master(tmp_path: Path):
    ep = tmp_path / "ep"
    d435_ts = [0.0, 0.05, 0.10, 0.15]
    d405_ts = [0.0, 0.12]
    _write_tl(ep / "d435_rgb" / "timeline.jsonl", d435_ts)
    _write_tl(ep / "d405_rgb" / "timeline.jsonl", d405_ts)
    _write_tl(ep / "arm_right" / "timeline.jsonl", d435_ts)
    _write_tl(ep / "hand_qpos" / "timeline.jsonl", d435_ts)
    _write_tl(ep / "action" / "timeline.jsonl", d435_ts)

    rows, meta = align_episode(ep, AlignConfig(frame_stride=1, frame_offset=0))
    assert meta["T"] == 4
    assert len(rows) == 4
    assert [r["t"] for r in rows] == d435_ts
    assert rows[0]["frame_k"] == 0
    assert rows[0]["d435_rgb_seq"] == 0
    assert rows[1]["t"] - rows[0]["t"] == pytest.approx(0.05)
    assert rows[1]["dt_d435_prev"] == pytest.approx(0.05)
    # t=0.10 nearest on sparse d405 is seq=1 (t=0.12) -> dt 0.02
    assert rows[2]["d405_rgb_seq"] == 1
    assert rows[2]["dt_abs"]["d405_rgb"] == pytest.approx(0.02)


def test_subsample_manifest_odd_indices():
    rows = [
        {"frame_k": 0, "t": 0.0, "dt_d435_prev": 0.0},
        {"frame_k": 1, "t": 0.05, "dt_d435_prev": 0.05},
        {"frame_k": 2, "t": 0.10, "dt_d435_prev": 0.05},
        {"frame_k": 3, "t": 0.15, "dt_d435_prev": 0.05},
    ]
    out = subsample_manifest_rows(rows, stride=2, offset=1)
    assert len(out) == 2
    assert [r["frame_k"] for r in out] == [0, 1]
    assert [r["t"] for r in out] == [0.05, 0.15]
    assert out[1]["dt_d435_prev"] == pytest.approx(0.10)


def test_align_default_subsample_odd(tmp_path: Path):
    ep = tmp_path / "ep"
    d435_ts = [0.0, 0.05, 0.10, 0.15]
    _write_tl(ep / "d435_rgb" / "timeline.jsonl", d435_ts)
    _write_tl(ep / "d405_rgb" / "timeline.jsonl", d435_ts)
    _write_tl(ep / "arm_right" / "timeline.jsonl", d435_ts)
    _write_tl(ep / "hand_qpos" / "timeline.jsonl", d435_ts)
    _write_tl(ep / "action" / "timeline.jsonl", d435_ts)

    rows, meta = align_episode(ep, AlignConfig())
    assert meta["T_full"] == 4
    assert meta["T"] == 2
    assert [r["t"] for r in rows] == [0.05, 0.15]


def test_align_real_episode_frame_count():
    ep = vpp_path("deploy", "deployv2", "bundle", "smoke_data", "ep_20260602_103614")
    if not ep.is_dir():
        pytest.skip("episode not present")

    rows, meta = align_episode(ep, AlignConfig(frame_stride=1, frame_offset=0))
    d435_lines = sum(
        1
        for ln in (ep / "d435_rgb" / "timeline.jsonl").read_text().splitlines()
        if ln.strip()
    )
    assert meta["T"] == d435_lines == len(rows)
    assert meta.get("T_full", meta["T"]) == d435_lines
    assert meta["d435_median_dt"] > 0.03
    assert meta["d435_median_dt"] < 0.08
    assert meta["d435_max_dt"] < 0.15
    dts = [rows[i]["t"] - rows[i - 1]["t"] for i in range(1, len(rows))]
    assert max(dts) < 0.15
