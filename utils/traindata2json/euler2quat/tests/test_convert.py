import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from traindata2json.euler2quat.convert import arm7d_from_manifest, pose6_to_pose7


def test_pose6_to_pose7_mm_and_quat():
    rpy = [10.0, 20.0, 30.0]
    pose6 = [1000.0, 2000.0, 3000.0] + rpy
    pose7 = pose6_to_pose7(pose6, mm_to_m=True, enforce_positive_w=True)
    assert pose7[:3] == pytest.approx([1.0, 2.0, 3.0])
    expected_q = R.from_euler("xyz", rpy, degrees=True).as_quat()
    if expected_q[3] < 0:
        expected_q = -expected_q
    assert pose7[3:] == pytest.approx(expected_q.tolist())


def test_arm7d_from_manifest(tmp_path: Path):
    ep = tmp_path / "ep"
    manifest = [
        {"frame_k": 0, "t": 0.0, "arm_right_seq": 0},
        {"frame_k": 1, "t": 0.1, "arm_right_seq": 1},
    ]
    man_path = tmp_path / "align_manifest.jsonl"
    with man_path.open("w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row) + "\n")

    arm_tl = ep / "arm_right" / "timeline.jsonl"
    arm_tl.parent.mkdir(parents=True)
    with arm_tl.open("w", encoding="utf-8") as f:
        for seq in range(2):
            payload = {
                "arm_end_pose": [100.0, 200.0, 300.0, 0.0, 0.0, 0.0],
                "arm_target_pose": [110.0, 210.0, 310.0, 5.0, 0.0, 0.0],
            }
            f.write(
                json.dumps(
                    {"seq": seq, "timestamp": seq * 0.1, "payload": payload}
                )
                + "\n"
            )

    state_rows, action_rows = arm7d_from_manifest(man_path, ep)
    assert len(state_rows) == 2
    assert len(action_rows) == 2
    assert len(state_rows[0]["pose7"]) == 7
    assert state_rows[0]["pose7"][0] == pytest.approx(0.1)
