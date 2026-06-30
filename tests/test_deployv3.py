"""deployv3 单元测试。"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

CONF_ROOT = Path(__file__).resolve().parents[1] / "conf"


@pytest.fixture
def deploy_config():
    from deployv3.conf.loader import clear_config_cache, load_config

    clear_config_cache()
    return load_config(CONF_ROOT)


def test_load_config(deploy_config):
    assert deploy_config.conf_root == CONF_ROOT.resolve()
    assert deploy_config.bounds_path.is_file()
    assert deploy_config.xarm["robot_ip"]
    assert deploy_config.checkpoint_path.suffix == ".pt"


def test_bounds_from_json(deploy_config):
    from deployv3.utils.bounds import load_bounds

    bounds = load_bounds(deploy_config.bounds_path)
    assert bounds.state_min.shape == (19,)
    assert bounds.action_min.shape == (18,)
    s = np.zeros(19)
    n = bounds.normalize_state(s)
    assert n.shape == (19,)
    assert np.all(n >= -1) and np.all(n <= 1)


def test_bounds_change_affects_output(deploy_config, tmp_path):
    from deployv3.utils.bounds import load_bounds

    data = json.loads(deploy_config.bounds_path.read_text(encoding="utf-8"))
    data["state_01"] = [0.0] * 19
    data["state_99"] = [1.0] * 19
    alt = tmp_path / "alt_bounds.json"
    alt.write_text(json.dumps(data), encoding="utf-8")
    b1 = load_bounds(deploy_config.bounds_path)
    b2 = load_bounds(alt)
    state = np.ones(19) * 0.5
    assert not np.allclose(b1.normalize_state(state), b2.normalize_state(state))


def test_decode_action_v2_anchor(deploy_config):
    from deployv3.utils.action_decoder import VppActionDecoder
    from deployv3.utils.state_codec import build_state_19

    decoder = VppActionDecoder(config=deploy_config)
    anchor = build_state_19(
        [0.2, 0.3, 0.25, 0.0, 0.0, 0.0],
        [0.1] * 12,
    )
    cmd = decoder.decode_step(np.zeros(18), anchor)
    assert cmd.shape == (19,)
    pose6 = decoder.to_arm_pose6(cmd)
    assert len(pose6) == 6
    assert len(decoder.to_hand_q12(cmd)) == 12


def test_clip_delta_only_min_z(deploy_config):
    from deployv3.utils.action_decoder import VppActionDecoder

    decoder = VppActionDecoder(config=deploy_config)
    prev = np.zeros(19)
    prev[2] = 0.2
    nxt = prev.copy()
    nxt[0] += 0.05
    nxt[2] = 0.05
    nxt[7] += 0.5
    out = decoder.clip_delta(prev, nxt)
    assert out[0] == pytest.approx(0.05)
    assert out[2] == pytest.approx(0.1)
    assert out[7] == pytest.approx(0.5)


def test_xarm_client_uses_conf_not_hardcoded(deploy_config):
    from deployv3.xarm.client import XArmClient

    client = XArmClient(config=deploy_config)
    assert client.robot_ip == deploy_config.xarm["robot_ip"]
    assert str(client._sdk_root) == str(deploy_config.xarm_sdk_root)
    assert client.control_mode in ("servo", "position")


def test_xarm_execute_pose6_servo_mode(deploy_config, monkeypatch):
    from deployv3.xarm.client import XArmClient

    calls = {"servo": 0, "position": 0}

    class FakeArm:
        def set_servo_cartesian(self, pose):
            calls["servo"] += 1
            self._pose = pose
            return 0

        def set_position(self, **kwargs):
            calls["position"] += 1
            return 0

    client = XArmClient(config=deploy_config)
    client.control_mode = "servo"
    client._connected = True
    client._arm = FakeArm()
    pose6 = [0.1, 0.2, 0.15, 0.0, 0.0, 0.0]
    assert client.execute_pose6(pose6) is True
    assert calls["servo"] == 1
    assert calls["position"] == 0


def test_xarm_execute_pose6_position_mode(deploy_config, monkeypatch):
    from deployv3.xarm.client import XArmClient

    calls = {}

    class FakeArm:
        def set_servo_cartesian(self, pose):
            calls["servo"] = pose
            return 0

        def set_position(self, **kwargs):
            calls["position"] = kwargs
            return 0

    client = XArmClient(config=deploy_config)
    client.control_mode = "position"
    client.position_radius = 20.0
    client._connected = True
    client._arm = FakeArm()
    pose6 = [0.1, 0.2, 0.15, 0.1, -0.2, 0.05]
    assert client.execute_pose6(pose6) is True
    assert "servo" not in calls
    kw = calls["position"]
    assert kw["wait"] is False
    assert kw["radius"] == 20.0
    assert kw["is_radian"] is False
    assert kw["x"] == 100.0
    assert abs(kw["roll"] - 5.7296) < 0.01  # ~0.1 rad in deg


def test_no_hardcoded_home_in_modules():
    root = Path(__file__).resolve().parents[1]
    skip = {root / "conf", root / "tests", root / "utils" / "traindata2json", root / "vppmodel" / "policy_models"}
    offenders = []
    for py in root.rglob("*.py"):
        if any(str(py).startswith(str(s)) for s in skip):
            continue
        if py.name == "probe.py":
            continue
        text = py.read_text(encoding="utf-8")
        if "/home/data/" in text:
            offenders.append(str(py.relative_to(root)))
    assert offenders == [], f"硬编码路径: {offenders}"


def test_xhand_yaml_has_teleops_compat_for_sdk():
    """xhand_tele_ops 需要 vision_pro.scaling_factor 等字段（见 conf/xhand.yaml）。"""
    import yaml

    data = yaml.safe_load((CONF_ROOT / "xhand.yaml").read_text(encoding="utf-8"))
    assert data.get("teleops_type") == "vision_pro"
    assert data["vision_pro"]["scaling_factor"] == 1.2
    assert data["vision_pro"]["connect_vision_pro"] is False


def test_prepare_transform_data_wraps_rad_to_dict(deploy_config):
    from deployv3.xhand.client import XHandClient

    client = XHandClient(config=deploy_config)
    q = [0.1] * 12
    td = client.prepare_transform_data(q)
    assert td["left"] is None
    assert len(td["right"]) == 12
    assert td["right"][0] == pytest.approx(0.1)


def test_prepare_transform_data_cmd_degrees_converts(deploy_config):
    deploy_config.xhand["cmd_degrees"] = True
    from deployv3.xhand.client import XHandClient

    client = XHandClient(config=deploy_config)
    td = client.prepare_transform_data([0.1] * 12)
    assert td["right"][0] == pytest.approx(math.degrees(0.1))


def test_materialize_xhand_injects_sdk_compat():
    import yaml

    from deployv3.xhand.config_util import materialize_xhand_config

    tmp = materialize_xhand_config(CONF_ROOT / "xhand.yaml")
    data = yaml.safe_load(Path(tmp).read_text(encoding="utf-8"))
    assert "hand_id" not in data
    assert data.get("teleops_type")
    assert data["vision_pro"]["connect_vision_pro"] is False
    assert data["meta_quest"]["start_web"] is False
