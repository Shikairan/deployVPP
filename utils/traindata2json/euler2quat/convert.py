"""6D end-effector pose (mm + RPY deg) -> 7D (m + quat xyzw)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from scipy.spatial.transform import Rotation as R


@dataclass
class ConvertConfig:
    mm_to_m: bool = True
    euler_order: str = "xyz"
    enforce_positive_w: bool = True


def pose6_to_pose7(
    xyz_mm_rpy_deg: Sequence[float],
    *,
    mm_to_m: bool = True,
    euler_order: str = "xyz",
    enforce_positive_w: bool = True,
) -> List[float]:
    """
  Convert xArm-style 6D pose to 7D training vector.

  Parameters
  ----------
  xyz_mm_rpy_deg : sequence of length 6
      [x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]

  Returns
  -------
  list of 7 floats : [x, y, z, qx, qy, qz, qw] (scalar-last)
  """
    if len(xyz_mm_rpy_deg) != 6:
        raise ValueError(f"expected 6 values, got {len(xyz_mm_rpy_deg)}")

    xyz = np.asarray(xyz_mm_rpy_deg[:3], dtype=np.float64)
    rpy = np.asarray(xyz_mm_rpy_deg[3:6], dtype=np.float64)

    if mm_to_m:
        xyz = xyz / 1000.0

    quat = R.from_euler(euler_order, rpy, degrees=True).as_quat()
    if enforce_positive_w and quat[3] < 0:
        quat = -quat

    return (xyz.tolist() + quat.tolist())


def _load_manifest_rows(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_arm_row_by_seq(arm_timeline_path: Path) -> Dict[int, Dict[str, Any]]:
    """Index arm_right timeline rows by seq -> full json line dict."""
    by_seq: Dict[int, Dict[str, Any]] = {}
    with arm_timeline_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_seq[int(row["seq"])] = row
    return by_seq


def _pose6_from_payload(payload: Dict[str, Any], key: str) -> List[float]:
    if key not in payload:
        raise KeyError(f"payload missing {key}")
    pose = payload[key]
    if not isinstance(pose, (list, tuple)) or len(pose) != 6:
        raise ValueError(f"{key} must be length-6 list, got {pose!r}")
    return [float(x) for x in pose]


def arm7d_from_manifest(
    manifest_path: Union[str, Path],
    episode_dir: Union[str, Path],
    *,
    config: Optional[ConvertConfig] = None,
    arm_channel: str = "arm_right",
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Build arm7d state/action row lists from align manifest + arm_right timeline.

    Returns (state_rows, action_rows) ready for write_arm7d_jsonl.
    """
    config = config or ConvertConfig()
    manifest_path = Path(manifest_path)
    episode_dir = Path(episode_dir)
    arm_tl = episode_dir / arm_channel / "timeline.jsonl"
    if not arm_tl.is_file():
        raise FileNotFoundError(arm_tl)

    manifest = _load_manifest_rows(manifest_path)
    arm_by_seq = load_arm_row_by_seq(arm_tl)

    state_rows: List[Dict[str, Any]] = []
    action_rows: List[Dict[str, Any]] = []

    kw = dict(
        mm_to_m=config.mm_to_m,
        euler_order=config.euler_order,
        enforce_positive_w=config.enforce_positive_w,
    )

    for mrow in manifest:
        frame_k = int(mrow["frame_k"])
        arm_seq = int(mrow[f"{arm_channel}_seq"])
        if arm_seq not in arm_by_seq:
            raise KeyError(f"arm_right seq {arm_seq} missing for frame_k={frame_k}")

        payload = arm_by_seq[arm_seq]["payload"]
        end6 = _pose6_from_payload(payload, "arm_end_pose")
        pose7_state = pose6_to_pose7(end6, **kw)

        if "arm_target_pose" in payload:
            tgt6 = _pose6_from_payload(payload, "arm_target_pose")
        else:
            tgt6 = end6
        pose7_action = pose6_to_pose7(tgt6, **kw)

        state_rows.append(
            {"frame_k": frame_k, "arm_right_seq": arm_seq, "pose7": pose7_state}
        )
        action_rows.append(
            {"frame_k": frame_k, "arm_right_seq": arm_seq, "pose7": pose7_action}
        )

    return state_rows, action_rows


def write_arm7d_jsonl(rows: List[Dict[str, Any]], path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def convert_pose6_file(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    config: Optional[ConvertConfig] = None,
    input_key: str = "pose6",
    output_key: str = "pose7",
) -> None:
    """Convert JSON/JSONL file of pose6 records to pose7."""
    config = config or ConvertConfig()
    input_path = Path(input_path)
    output_path = Path(output_path)
    kw = dict(
        mm_to_m=config.mm_to_m,
        euler_order=config.euler_order,
        enforce_positive_w=config.enforce_positive_w,
    )

    out_rows = []
    text = input_path.read_text(encoding="utf-8").strip()
    if input_path.suffix == ".json":
        data = json.loads(text)
        if isinstance(data, list):
            items = data
        else:
            items = [data]
    else:
        items = [json.loads(ln) for ln in text.splitlines() if ln.strip()]

    for item in items:
        pose6 = item[input_key] if isinstance(item, dict) else item
        pose7 = pose6_to_pose7(pose6, **kw)
        if isinstance(item, dict):
            out = dict(item)
            out[output_key] = pose7
        else:
            out = {output_key: pose7}
        out_rows.append(out)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix == ".json":
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(out_rows if len(out_rows) > 1 else out_rows[0], f, indent=2)
    else:
        write_arm7d_jsonl(out_rows, output_path)
