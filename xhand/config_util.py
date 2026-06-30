"""XHand yaml 授权路径物化。"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict

_AUTH_KEYS = ("auth_info_file_path", "key_file_path")
# deployv3 专用键，传给 readandact 前剥离
_DEPLOY_ONLY_KEYS = frozenset({"hand_id", "side", "state_degrees", "cmd_degrees", "config_yaml"})


def _resolve_auth_path(raw: str, *, config_path: Path, search_roots: list[Path]) -> str:
    p = Path(raw)
    if p.is_absolute() and p.is_file():
        return str(p.resolve())
    candidates = [config_path.parent / p] + [root / p.name for root in search_roots] + [root / p for root in search_roots]
    for c in candidates:
        if c.is_file():
            return str(c.resolve())
    return str((config_path.parent / p).resolve())


def _inject_teleops_compat(data: Dict[str, Any]) -> None:
    """xhand_tele_ops 校验遥操作段；deployv3 直控不启外设，连接时注入关闭状态的占位。"""
    data.setdefault("teleops_type", "vision_pro")
    vision_pro = data.setdefault("vision_pro", {})
    if isinstance(vision_pro, dict):
        vision_pro.setdefault("connect_vision_pro", False)
        vision_pro.setdefault("rate_hz", 50)
        vision_pro.setdefault("log_enabled", False)
    meta_quest = data.setdefault("meta_quest", {})
    if isinstance(meta_quest, dict):
        meta_quest.setdefault("start_web", False)
        meta_quest.setdefault("publisher", "dummy")


def materialize_xhand_config(config_path: Path, *, search_roots: list[Path] | None = None) -> str:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("需要 PyYAML") from exc

    config_path = Path(config_path).resolve()
    roots = search_roots or []
    with config_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    for key in _DEPLOY_ONLY_KEYS:
        data.pop(key, None)

    hands = data.get("hands_count")
    if isinstance(hands, dict):
        for hand_key in ("hand_a", "hand_b"):
            hand = hands.get(hand_key)
            if not isinstance(hand, dict):
                continue
            for ak in _AUTH_KEYS:
                val = hand.get(ak)
                if val:
                    hand[ak] = _resolve_auth_path(str(val), config_path=config_path, search_roots=roots)

    _inject_teleops_compat(data)

    fd, tmp = tempfile.mkstemp(suffix=".yaml", prefix="xhand_deployv3_")
    with open(fd, "w", encoding="utf-8") as out:
        yaml.safe_dump(data, out, allow_unicode=True, sort_keys=False)
    return tmp
