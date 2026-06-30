"""vppforward pytest 配置（可选；直接运行请用 python3 test_*.py）。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

import pytest

import _bootstrap  # noqa: E402
from _hw_checks import check_hardware, lang_text_from_env  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "hardware: 需要真机 xArm/XHand、RealSense 与 GPU 权重",
    )


@pytest.fixture(scope="session")
def deploy_config():
    from deployv3.conf.loader import clear_config_cache, load_config

    clear_config_cache()
    return load_config(_bootstrap.CONF_ROOT)


@pytest.fixture
def lang_text() -> str:
    return lang_text_from_env()


@pytest.fixture
def require_hardware(deploy_config):
    if os.environ.get("RUN_VPPFORWARD_HW", "").strip() not in ("1", "true", "yes"):
        pytest.skip("设置 RUN_VPPFORWARD_HW=1，或在 tests/ 下: python3 test_integration_hw.py")
    check_hardware(deploy_config)
    return deploy_config


@pytest.fixture
def allow_execute():
    if os.environ.get("RUN_VPPFORWARD_EXECUTE", "").strip() not in ("1", "true", "yes"):
        pytest.skip("设置 RUN_VPPFORWARD_EXECUTE=1，或在 tests/ 下: python3 test_integration_hw.py --execute")
