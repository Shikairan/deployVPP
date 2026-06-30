import json
import math
from pathlib import Path

import pytest

from traindata2json.stitch.stitch import (
    StitchConfig,
    load_hand_qpos_by_seq,
    resolve_hand_state_vector,
    stitch_proprio,
)


def test_stitch_proprio(tmp_path: Path):
    manifest = [
        {
            "frame_k": 0,
            "hand_qpos_seq": 0,
            "action_seq": 0,
        },
        {
            "frame_k": 1,
            "hand_qpos_seq": 1,
            "action_seq": 1,
        },
    ]
    man_path = tmp_path / "align_manifest.jsonl"
    with man_path.open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row) + "\n")

    def write_arm7d(path: Path, frame_k: int, offset: float) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "frame_k": frame_k,
                        "arm_right_seq": frame_k,
                        "pose7": [offset] * 7,
                    }
                )
                + "\n"
            )

    st_path = tmp_path / "arm7d_state.jsonl"
    ac_path = tmp_path / "arm7d_action.jsonl"
    st_path.write_text("", encoding="utf-8")
    ac_path.write_text("", encoding="utf-8")
    for k in range(2):
        write_arm7d(st_path, k, float(k))
        write_arm7d(ac_path, k, float(k) + 0.5)

    ep = tmp_path / "ep"

    def write_hand_tl(ch: str, seq: int, val: float) -> None:
        p = ep / ch / "timeline.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "seq": seq,
                        "timestamp": seq * 0.1,
                        "payload": {
                            "left": [0.0] * 12,
                            "right": [val] * 12,
                        },
                    }
                )
                + "\n"
            )

    (ep / "hand_qpos" / "timeline.jsonl").parent.mkdir(parents=True, exist_ok=True)
    (ep / "action" / "timeline.jsonl").parent.mkdir(parents=True, exist_ok=True)
    for seq in range(2):
        write_hand_tl("hand_qpos", seq, float(seq))
        write_hand_tl("action", seq, float(seq) + 0.1)

    proprio = stitch_proprio(
        man_path,
        ep,
        st_path,
        ac_path,
        config=StitchConfig(hand_state_degrees_to_rad=False),
    )
    assert proprio["video_length"] == 2
    assert len(proprio["states"][0]) == 19
    assert proprio["states"][0][:7] == [0.0] * 7
    assert proprio["states"][0][7:] == [0.0] * 12
    assert proprio["actions"][1][0] == pytest.approx(1.5)


def test_stitch_hand_state_degrees_to_rad(tmp_path: Path):
    manifest = [{"frame_k": 0, "hand_qpos_seq": 0, "action_seq": 0}]
    man_path = tmp_path / "align_manifest.jsonl"
    man_path.write_text(json.dumps(manifest[0]) + "\n", encoding="utf-8")

    st_path = tmp_path / "arm7d_state.jsonl"
    ac_path = tmp_path / "arm7d_action.jsonl"
    st_path.write_text(
        json.dumps({"frame_k": 0, "arm_right_seq": 0, "pose7": [0.0] * 7}) + "\n",
        encoding="utf-8",
    )
    ac_path.write_text(
        json.dumps({"frame_k": 0, "arm_right_seq": 0, "pose7": [1.0] * 7}) + "\n",
        encoding="utf-8",
    )

    ep = tmp_path / "ep"
    (ep / "hand_qpos" / "timeline.jsonl").parent.mkdir(parents=True)
    (ep / "action" / "timeline.jsonl").parent.mkdir(parents=True)
    (ep / "hand_qpos" / "timeline.jsonl").write_text(
        json.dumps(
            {
                "seq": 0,
                "timestamp": 0.0,
                "payload": {"right": [180.0] + [0.0] * 11},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (ep / "action" / "timeline.jsonl").write_text(
        json.dumps(
            {
                "seq": 0,
                "timestamp": 0.0,
                "payload": {"right": [0.5] * 12},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    proprio = stitch_proprio(man_path, ep, st_path, ac_path)
    assert proprio["states"][0][7] == pytest.approx(3.14159265, rel=1e-5)
    assert proprio["actions"][0][7] == pytest.approx(0.5)


def test_resolve_hand_state_fallback_to_left():
    payload = {
        "right": [0.0] * 12,
        "left": [180.0] + [0.0] * 11,
    }
    vec = resolve_hand_state_vector(payload)
    assert vec[0] == pytest.approx(180.0)


def test_stitch_hand_qpos_left_fallback_degrees_to_rad(tmp_path: Path):
    manifest = [{"frame_k": 0, "hand_qpos_seq": 0, "action_seq": 0}]
    man_path = tmp_path / "align_manifest.jsonl"
    man_path.write_text(json.dumps(manifest[0]) + "\n", encoding="utf-8")

    st_path = tmp_path / "arm7d_state.jsonl"
    ac_path = tmp_path / "arm7d_action.jsonl"
    st_path.write_text(
        json.dumps({"frame_k": 0, "arm_right_seq": 0, "pose7": [0.0] * 7}) + "\n",
        encoding="utf-8",
    )
    ac_path.write_text(
        json.dumps({"frame_k": 0, "arm_right_seq": 0, "pose7": [1.0] * 7}) + "\n",
        encoding="utf-8",
    )

    ep = tmp_path / "ep"
    (ep / "hand_qpos" / "timeline.jsonl").parent.mkdir(parents=True)
    (ep / "action" / "timeline.jsonl").parent.mkdir(parents=True)
    (ep / "hand_qpos" / "timeline.jsonl").write_text(
        json.dumps(
            {
                "seq": 0,
                "timestamp": 0.0,
                "payload": {
                    "right": [0.0] * 12,
                    "left": [90.0] + [0.0] * 11,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (ep / "action" / "timeline.jsonl").write_text(
        json.dumps(
            {
                "seq": 0,
                "timestamp": 0.0,
                "payload": {"right": [0.5] * 12},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    by_seq = load_hand_qpos_by_seq(ep / "hand_qpos" / "timeline.jsonl")
    assert by_seq[0][0] == pytest.approx(90.0)

    proprio = stitch_proprio(man_path, ep, st_path, ac_path)
    assert proprio["states"][0][7] == pytest.approx(math.pi / 2, rel=1e-5)
