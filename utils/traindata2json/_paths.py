"""仓库内路径：相对 vpp 根目录解析，避免硬编码绝对路径。"""

from __future__ import annotations

from pathlib import Path

# .../deploy/deployv3/utils/traindata2json/_paths.py
_HERE = Path(__file__).resolve()
_PACKAGE_ROOT = _HERE.parent
UTILS_ROOT = _PACKAGE_ROOT.parent
VPP_ROOT = _HERE.parents[4]
DATA_ROOT = _HERE.parents[5]


def vpp_path(*parts: str) -> Path:
    return VPP_ROOT.joinpath(*parts)


def data_path(*parts: str) -> Path:
    return DATA_ROOT.joinpath(*parts)


def resolve_repo_path(value: str | Path) -> Path:
    """绝对路径原样返回；否则相对 vpp 根目录。"""
    p = Path(value)
    if p.is_absolute():
        return p.resolve()
    return vpp_path(*p.parts)


DEFAULT_VAE_PATH = str(vpp_path("model_huggingface", "svd-checkpoint-26000"))
DEFAULT_DATASET_ROOT = str(vpp_path("xhandtraindata"))
DEFAULT_WORK_ROOT = "/tmp/traindata2json"
DEFAULT_SCAN_ROOTS = (
    str(data_path("rsxarm", "task1")),
    str(data_path("rsxarm", "task2")),
)
