"""deployv3 统一配置加载。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("deployv3 conf 需要 PyYAML: pip install pyyaml") from exc

_DEFAULT_CONF_ROOT = Path(__file__).resolve().parent


def _conf_root_from_env() -> Path:
    raw = os.environ.get("DEPLOYV3_CONF_ROOT")
    if raw:
        return Path(raw).resolve()
    return _DEFAULT_CONF_ROOT


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


@dataclass
class DeployV3Config:
    conf_root: Path
    paths: dict[str, Any]
    xarm: dict[str, Any]
    xhand: dict[str, Any]
    realsense: dict[str, Any]
    vppmodel: dict[str, Any]
    utils: dict[str, Any]
    _merged: dict[str, Any] = field(default_factory=dict, repr=False)

    def resolve(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p.resolve()
        return (self.conf_root / p).resolve()

    @property
    def deployv3_root(self) -> Path:
        return self.conf_root.parent

    def resolve_deployv3(self, rel_or_abs: str | Path) -> Path:
        """相对 deployv3/ 根目录解析路径。"""
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p.resolve()
        return (self.deployv3_root / p).resolve()

    @property
    def bounds_path(self) -> Path:
        rel = self.utils.get("bounds_file", "normalization_bounds.json")
        return self.resolve(rel)

    @property
    def xarm_sdk_root(self) -> Path:
        return self.resolve_deployv3(self.paths["external_libs"]["xarm_sdk_root"])

    @property
    def xhand_readandact_root(self) -> Path:
        return self.resolve_deployv3(self.paths["external_libs"]["xhand_readandact_root"])

    @property
    def checkpoint_path(self) -> Path:
        ckpt = self.vppmodel["checkpoint"]
        return self.resolve_deployv3(ckpt) if not Path(ckpt).is_absolute() else Path(ckpt).resolve()

    @property
    def vae_path(self) -> str:
        raw = self.vppmodel["vae_path"]
        if Path(raw).is_absolute():
            return str(Path(raw).resolve())
        return str(self.resolve_deployv3(raw))

    @property
    def clip_path(self) -> str:
        raw = self.vppmodel["clip_path"]
        if Path(raw).is_absolute():
            return str(Path(raw).resolve())
        return str(self.resolve_deployv3(raw))

    def ensure_bounds_file(self) -> Path:
        bp = self.bounds_path
        if not bp.is_file():
            raise FileNotFoundError(f"normalization bounds 不存在: {bp}")
        with bp.open(encoding="utf-8") as f:
            data = json.load(f)
        for key in ("state_01", "state_99", "action_01", "action_99"):
            if key not in data:
                raise ValueError(f"bounds 文件缺少键 {key!r}: {bp}")
        return bp

    def ensure_sys_paths(self) -> None:
        """将 conf 中的外部库根目录加入 sys.path（幂等）。"""
        import sys

        for root in (
            self.xarm_sdk_root,
            self.xhand_readandact_root,
        ):
            s = str(root)
            if root.is_dir() and s not in sys.path:
                sys.path.insert(0, s)


def _merge_module_config(
    module: dict[str, Any],
    paths: dict[str, Any],
    *,
    name: str,
    conf_root: Path | None = None,
) -> dict[str, Any]:
    out = dict(module)
    ext = paths.get("external_libs", {})
    if name == "xarm":
        out.setdefault("sdk_root", ext.get("xarm_sdk_root"))
        out.setdefault("robot_ip", out.get("robot_ip", "192.168.10.11"))
    elif name == "xhand":
        out.setdefault("readandact_root", ext.get("xhand_readandact_root"))
    return out


@lru_cache(maxsize=4)
def load_config(conf_root: str | Path | None = None) -> DeployV3Config:
    """加载 conf/ 下全部 yaml，并校验 normalization_bounds.json。"""
    root = Path(conf_root).resolve() if conf_root is not None else _conf_root_from_env()
    paths = _load_yaml(root / "paths.yaml")
    xarm = _merge_module_config(_load_yaml(root / "xarm.yaml"), paths, name="xarm")
    xhand = _merge_module_config(_load_yaml(root / "xhand.yaml"), paths, name="xhand")
    realsense = _load_yaml(root / "realsense.yaml")
    vppmodel = _load_yaml(root / "vppmodel.yaml")
    utils = _load_yaml(root / "utils.yaml")

    cfg = DeployV3Config(
        conf_root=root,
        paths=paths,
        xarm=xarm,
        xhand=xhand,
        realsense=realsense,
        vppmodel=vppmodel,
        utils=utils,
    )
    cfg.ensure_bounds_file()
    return cfg


def clear_config_cache() -> None:
    load_config.cache_clear()
