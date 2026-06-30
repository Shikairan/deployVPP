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
    def bounds_path(self) -> Path:
        rel = self.utils.get("bounds_file", "normalization_bounds.json")
        return self.resolve(rel)

    @property
    def xarm_sdk_root(self) -> Path:
        return Path(self.paths["external_libs"]["xarm_sdk_root"]).resolve()

    @property
    def xhand_readandact_root(self) -> Path:
        return Path(self.paths["external_libs"]["xhand_readandact_root"]).resolve()

    @property
    def traindata2json_root(self) -> Path:
        return Path(self.paths["external_libs"]["traindata2json_root"]).resolve()

    @property
    def policy_models_root(self) -> Path:
        return Path(self.paths["external_libs"]["policy_models_root"]).resolve()

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.paths["models"]["checkpoint"]).resolve()

    @property
    def hydra_config_dir(self) -> Path:
        return Path(self.paths["models"]["hydra_config_dir"]).resolve()

    @property
    def hydra_config_name(self) -> str:
        return str(
            self.vppmodel.get("config_name")
            or self.paths["models"].get("hydra_config_name")
            or "VPP_xhand_train"
        )

    @property
    def vae_path(self) -> str:
        return str(self.paths["models"]["vae_path"])

    @property
    def clip_path(self) -> str:
        return str(self.paths["models"]["clip_path"])

    @property
    def xhand_config_yaml(self) -> Path:
        return Path(self.paths["models"]["xhand_deploy_yaml"]).resolve()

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
            self.traindata2json_root,
            self.policy_models_root,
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
) -> dict[str, Any]:
    out = dict(module)
    ext = paths.get("external_libs", {})
    models = paths.get("models", {})
    if name == "xarm":
        out.setdefault("sdk_root", ext.get("xarm_sdk_root"))
        out.setdefault("robot_ip", out.get("robot_ip", "192.168.10.11"))
    elif name == "xhand":
        out.setdefault("readandact_root", ext.get("xhand_readandact_root"))
        out.setdefault("config_yaml", models.get("xhand_deploy_yaml"))
    elif name == "vppmodel":
        out.setdefault("checkpoint", models.get("checkpoint"))
        out.setdefault("hydra_config_dir", models.get("hydra_config_dir"))
        out.setdefault("config_name", out.get("config_name") or models.get("hydra_config_name"))
        out.setdefault("vae_path", models.get("vae_path"))
        out.setdefault("clip_path", models.get("clip_path"))
    elif name == "utils":
        out.setdefault("vae_path", models.get("vae_path"))
    return out


@lru_cache(maxsize=4)
def load_config(conf_root: str | Path | None = None) -> DeployV3Config:
    """加载 conf/ 下全部 yaml，并校验 normalization_bounds.json。"""
    root = Path(conf_root).resolve() if conf_root is not None else _conf_root_from_env()
    paths = _load_yaml(root / "paths.yaml")
    xarm = _merge_module_config(_load_yaml(root / "xarm.yaml"), paths, name="xarm")
    xhand = _merge_module_config(_load_yaml(root / "xhand.yaml"), paths, name="xhand")
    realsense = _load_yaml(root / "realsense.yaml")
    vppmodel = _merge_module_config(_load_yaml(root / "vppmodel.yaml"), paths, name="vppmodel")
    utils = _merge_module_config(_load_yaml(root / "utils.yaml"), paths, name="utils")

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
