"""action 真机闭环运行参数。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ActionConfig:
    lang_text: str = "pick the object"
    control_hz: float = 5.0
    max_steps: Optional[int] = None
    dry_run: bool = True
    save_d405_dir: Optional[str] = None
