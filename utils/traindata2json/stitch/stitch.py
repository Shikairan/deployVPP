"""Stitch arm7d (external) + hand/action from episode timelines."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


ARM_DIM = 7
HAND_DIM = 12
PROPRIO_DIM = ARM_DIM + HAND_DIM
HAND_ZERO_EPS = 1e-9


@dataclass
class StitchConfig:
    """hand_qpos right/left are degrees; action.right is already radians in ZMQ."""

    hand_state_degrees_to_rad: bool = True
    hand_action_degrees_to_rad: bool = False
    hand_state_primary_key: str = "right"
    hand_state_fallback_key: str = "left"


def hand_vector_is_empty(hand: List[float], *, eps: float = HAND_ZERO_EPS) -> bool:
    return all(abs(float(x)) < eps for x in hand)


def hand_vector_to_rad(hand: List[float], *, from_degrees: bool) -> List[float]:
    if not from_degrees:
        return hand
    return [math.radians(x) for x in hand]


def resolve_hand_state_vector(
    payload: Dict[str, Any],
    *,
    primary_key: str = "right",
    fallback_key: str = "left",
) -> List[float]:
    """
    Pick 12-d hand_qpos state: use primary if non-empty, else fallback (both degrees).
    """
    primary = payload.get(primary_key)
    fallback = payload.get(fallback_key)

    def _as_vec(key: str, val: Any) -> List[float]:
        if val is None:
            raise ValueError(f"payload missing {key!r}")
        if not isinstance(val, list) or len(val) != HAND_DIM:
            raise ValueError(f"expected 12-d {key}, got {val!r}")
        return [float(x) for x in val]

    if primary is not None and not hand_vector_is_empty(primary):
        return _as_vec(primary_key, primary)
    if fallback is not None and not hand_vector_is_empty(fallback):
        return _as_vec(fallback_key, fallback)
    if primary is not None:
        return _as_vec(primary_key, primary)
    if fallback is not None:
        return _as_vec(fallback_key, fallback)
    raise ValueError(f"payload has no {primary_key!r} or {fallback_key!r} hand state")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_arm7d_by_frame_k(path: Union[str, Path]) -> Dict[int, Dict[str, Any]]:
    by_k: Dict[int, Dict[str, Any]] = {}
    for row in _load_jsonl(Path(path)):
        by_k[int(row["frame_k"])] = row
    return by_k


def load_hand_by_seq(
    timeline_path: Union[str, Path],
    hand_key: str = "right",
) -> Dict[int, List[float]]:
    """seq -> 12-d hand vector from payload[hand_key]."""
    by_seq: Dict[int, List[float]] = {}
    path = Path(timeline_path)
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            seq = int(row["seq"])
            payload = row["payload"]
            if hand_key not in payload:
                raise KeyError(f"seq={seq}: payload missing {hand_key!r}")
            hand = payload[hand_key]
            if hand is None:
                raise ValueError(f"seq={seq}: {hand_key} is null")
            if not isinstance(hand, list) or len(hand) != 12:
                raise ValueError(f"seq={seq}: expected 12-d {hand_key}, got {hand!r}")
            by_seq[seq] = [float(x) for x in hand]
    return by_seq


def load_hand_qpos_by_seq(
    timeline_path: Union[str, Path],
    *,
    primary_key: str = "right",
    fallback_key: str = "left",
) -> Dict[int, List[float]]:
    """seq -> 12-d hand_qpos (degrees); right if non-empty else left."""
    by_seq: Dict[int, List[float]] = {}
    path = Path(timeline_path)
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            seq = int(row["seq"])
            by_seq[seq] = resolve_hand_state_vector(
                row["payload"],
                primary_key=primary_key,
                fallback_key=fallback_key,
            )
    return by_seq


def stitch_proprio(
    manifest_path: Union[str, Path],
    episode_dir: Union[str, Path],
    arm7d_state_path: Union[str, Path],
    arm7d_action_path: Union[str, Path],
    *,
    hand_state_channel: str = "hand_qpos",
    hand_action_channel: str = "action",
    hand_key: str = "right",
    config: Optional[StitchConfig] = None,
) -> Dict[str, Any]:
    """
    Merge per-frame arm7d with hand state/action into proprio dict.

    Returns dict with video_length, states, actions, frame_k (each states/actions length T, dim 19).
    """
    config = config or StitchConfig()
    manifest_path = Path(manifest_path)
    episode_dir = Path(episode_dir)
    manifest = _load_jsonl(manifest_path)

    arm_state = load_arm7d_by_frame_k(arm7d_state_path)
    arm_action = load_arm7d_by_frame_k(arm7d_action_path)

    hand_state_tl = episode_dir / hand_state_channel / "timeline.jsonl"
    hand_action_tl = episode_dir / hand_action_channel / "timeline.jsonl"
    if hand_state_channel == "hand_qpos":
        hand_state_by_seq = load_hand_qpos_by_seq(
            hand_state_tl,
            primary_key=config.hand_state_primary_key,
            fallback_key=config.hand_state_fallback_key,
        )
    else:
        hand_state_by_seq = load_hand_by_seq(hand_state_tl, hand_key=hand_key)
    hand_action_by_seq = load_hand_by_seq(hand_action_tl, hand_key=hand_key)

    states: List[List[float]] = []
    actions: List[List[float]] = []
    frame_ks: List[int] = []

    expected_k = 0
    for mrow in manifest:
        k = int(mrow["frame_k"])
        if k != expected_k:
            raise ValueError(f"non-contiguous frame_k: expected {expected_k}, got {k}")
        expected_k += 1

        if k not in arm_state:
            raise KeyError(f"arm7d_state missing frame_k={k}")
        if k not in arm_action:
            raise KeyError(f"arm7d_action missing frame_k={k}")

        pose7_s = arm_state[k]["pose7"]
        pose7_a = arm_action[k]["pose7"]
        if len(pose7_s) != 7 or len(pose7_a) != 7:
            raise ValueError(f"frame_k={k}: pose7 must be length 7")

        hq_seq = int(mrow[f"{hand_state_channel}_seq"])
        ac_seq = int(mrow[f"{hand_action_channel}_seq"])
        if hq_seq not in hand_state_by_seq:
            raise KeyError(f"hand state seq {hq_seq} missing for frame_k={k}")
        if ac_seq not in hand_action_by_seq:
            raise KeyError(f"hand action seq {ac_seq} missing for frame_k={k}")

        hand_s = hand_vector_to_rad(
            hand_state_by_seq[hq_seq],
            from_degrees=config.hand_state_degrees_to_rad,
        )
        hand_a = hand_vector_to_rad(
            hand_action_by_seq[ac_seq],
            from_degrees=config.hand_action_degrees_to_rad,
        )

        states.append(pose7_s + hand_s)
        actions.append(pose7_a + hand_a)
        frame_ks.append(k)

    if len(states) != len(manifest):
        raise ValueError("manifest / stitch length mismatch")

    return {
        "video_length": len(states),
        "states": states,
        "actions": actions,
        "frame_k": frame_ks,
    }


def write_proprio(proprio: Dict[str, Any], output_path: Union[str, Path]) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(proprio, f, indent=2, ensure_ascii=False)
