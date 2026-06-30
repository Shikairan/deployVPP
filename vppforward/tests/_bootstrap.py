"""tests/ 目录下直接 ``python3 xxx.py`` 时的路径与配置。"""

from __future__ import annotations

import sys
from pathlib import Path

# tests → vppforward → deployv3 → 含 deployv3 包的父目录
_DEPLOY_ROOT = Path(__file__).resolve().parents[3]
if str(_DEPLOY_ROOT) not in sys.path:
    sys.path.insert(0, str(_DEPLOY_ROOT))

CONF_ROOT = Path(__file__).resolve().parents[2] / "conf"
