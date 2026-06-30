"""XHand yaml 授权路径物化。"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict

_AUTH_KEYS = ("auth_info_file_path", "key_file_path")


def _resolve_auth_path(raw: str, *, config_path: Path, search_roots: list[Path]) -> str:
    p = Path(raw)
    if p.is_absolute() and p.is_file():
        return str(p.resolve())
    candidates = [config_path.parent / p] + [root / p.name for root in search_roots] + [root / p for root in search_roots]
    for c in candidates:
        if c.is_file():
            return str(c.resolve())
    return str((config_path.parent / p).resolve())


def materialize_xhand_config(config_path: Path, *, search_roots: list[Path] | None = None) -> str:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("需要 PyYAML") from exc

    config_path = Path(config_path).resolve()
    roots = search_roots or []
    with config_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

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

    fd, tmp = tempfile.mkstemp(suffix=".yaml", prefix="xhand_deployv3_")
    with open(fd, "w", encoding="utf-8") as out:
        yaml.safe_dump(data, out, allow_unicode=True, sort_keys=False)
    return tmp
