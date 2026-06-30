#!/usr/bin/env python3
"""真机 + GPU 完整 VPP forward 集成测试。

在 tests/ 目录下直接运行::

    cd deployv3/vppforward/tests
    python3 test_integration_hw.py
    python3 test_integration_hw.py --execute
    python3 test_integration_hw.py --lang-text "pick the cup"

亦可用 pytest（需 ``RUN_VPPFORWARD_HW=1``）::

    RUN_VPPFORWARD_HW=1 pytest test_integration_hw.py -v -s
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

import _bootstrap  # noqa: F401
from _hw_checks import check_hardware, lang_text_from_env

from deployv3.conf.loader import clear_config_cache, load_config
from deployv3.vppforward.runner import VppForward
from deployv3.vppforward.types import ForwardConfig

logger = logging.getLogger(__name__)

try:
    import pytest
except ImportError:  # pragma: no cover
    pytest = None  # type: ignore


HARDWARE_ACTION_LABELS = [
    "x_m",
    "y_m",
    "z_m",
    "rx_rad",
    "ry_rad",
    "rz_rad",
    "h0_rad",
    "h1_rad",
    "h2_rad",
    "h3_rad",
    "h4_rad",
    "h5_rad",
    "h6_rad",
    "h7_rad",
    "h8_rad",
    "h9_rad",
    "h10_rad",
    "h11_rad",
]


def print_hardware_action_chunk(result) -> None:
    """打印 decode 后的 (T,18) 绝对指令：前 6 维 xArm pose6，后 12 维 XHand 关节（弧度）。"""
    chunk = result.chunk
    hw = np.asarray(chunk.hardware_action, dtype=np.float64)
    arm = np.asarray(chunk.arm_pose6, dtype=np.float64)
    hand = np.asarray(chunk.hand_q12, dtype=np.float64)
    t, d = hw.shape
    assert d == 18, hw.shape

    print("\n" + "=" * 72)
    print(
        "hardware_action (absolute, directly executable)  shape=(%d, 18)" % (t,)
    )
    print("  cols [0:6]  = xArm execute_pose6: x,y,z (m) + rx,ry,rz (rad)")
    print("  cols [6:18] = XHand hand_q12 (rad) → prepare_transform_data → send")
    print("  anchor_pose6 (replan):", [round(x, 6) for x in result.replan.anchor_pose6])
    print("=" * 72)

    header = "frame  " + "  ".join(f"{lb:>10}" for lb in HARDWARE_ACTION_LABELS)
    print(header)
    print("-" * len(header))

    for i in range(t):
        row = hw[i]
        cells = "  ".join(f"{v:10.6f}" for v in row)
        print(f"{i:5d}  {cells}")

    print("\n# numpy 2d (8,18) — copy/paste:")
    print(repr(hw.tolist()))

    print("\n# per-frame dict (arm_pose6 + hand_q12_rad):")
    for i in range(t):
        print(
            f"  [{i}] arm_pose6={arm[i].round(6).tolist()}  "
            f"hand_q12_rad={hand[i].round(6).tolist()}"
        )
    print("=" * 72 + "\n")


def _assert_pred_shape(pred: np.ndarray, *, act_len: int = 8, action_dim: int = 18) -> None:
    arr = np.asarray(pred, dtype=np.float64)
    if arr.ndim == 3:
        assert arr.shape == (1, act_len, action_dim), arr.shape
    elif arr.ndim == 2:
        assert arr.shape == (act_len, action_dim), arr.shape
    else:
        raise AssertionError(f"unexpected pred_norm shape: {arr.shape}")
    assert np.all(np.isfinite(arr))


def _assert_chunk(result, *, act_len: int = 8, check_anchor_frame0: bool = False) -> None:
    chunk = result.chunk
    assert chunk.hardware_action.shape == (act_len, 18)
    assert chunk.arm_pose6.shape == (act_len, 6)
    assert chunk.hand_q12.shape == (act_len, 12)
    assert chunk.anchor_pose6.shape == (6,)
    assert np.all(np.isfinite(chunk.hardware_action))
    np.testing.assert_allclose(
        chunk.anchor_pose6,
        result.replan.anchor_pose6,
        rtol=1e-6,
        atol=1e-8,
    )
    if check_anchor_frame0:
        np.testing.assert_allclose(
            chunk.arm_pose6[0],
            result.replan.anchor_pose6,
            rtol=1e-4,
            atol=1e-5,
        )


def run_full_forward_replan(cfg, lang_text: str, *, save_npy: str | None = None) -> None:
    act_len = int(cfg.vppmodel.get("act_seq_len", 8))
    fwd = VppForward(config=cfg)
    fwd.connect()
    try:
        result = fwd.forward_replan(lang_text)
    finally:
        fwd.disconnect()

    snap = result.replan.snapshot
    vin = result.replan.vpp_input

    assert snap.d435_rgb.ndim == 3 and snap.d435_rgb.shape[2] == 3
    assert snap.d405_rgb.ndim == 3 and snap.d405_rgb.shape[2] == 3
    assert len(snap.arm.arm_end_pose_6) == 6
    assert len(snap.hand.hand_qpos_12) == 12
    assert vin.state_norm.shape[-1] == 19
    assert vin.lang_text == lang_text

    _assert_pred_shape(result.pred_norm, act_len=act_len)
    _assert_chunk(result, act_len=act_len)

    print_hardware_action_chunk(result)

    if save_npy:
        out = np.asarray(result.chunk.hardware_action, dtype=np.float64)
        np.save(save_npy, out)
        logger.info("saved hardware_action %s -> %s", out.shape, save_npy)

    logger.info("pred_norm shape: %s", np.asarray(result.pred_norm).shape)


def run_full_forward_execute_one_frame(
    cfg,
    lang_text: str,
    *,
    save_npy: str | None = None,
) -> None:
    fwd_cfg = ForwardConfig(control_hz=2.0, max_execute_frames=1)
    fwd = VppForward(config=cfg, forward_cfg=fwd_cfg)
    fwd.connect()
    try:
        result = fwd.forward_replan_and_execute(lang_text)
    finally:
        fwd.disconnect()

    _assert_pred_shape(result.pred_norm)
    assert result.chunk.hardware_action.shape[0] >= 1
    print_hardware_action_chunk(result)
    if save_npy:
        out = np.asarray(result.chunk.hardware_action, dtype=np.float64)
        np.save(save_npy, out)
        logger.info("saved hardware_action %s -> %s", out.shape, save_npy)
    logger.info("executed 1 frame")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="VPP forward 真机+GPU 完整推理测试")
    p.add_argument("--conf-root", default=None, help="deployv3 conf 根目录")
    p.add_argument("--lang-text", default=None, help="语言指令")
    p.add_argument(
        "--execute",
        action="store_true",
        help="推理后下发 chunk 第 1 帧（谨慎）",
    )
    p.add_argument(
        "--save-npy",
        type=str,
        default=None,
        metavar="PATH",
        help="将 hardware_action (T,18) 保存为 .npy",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_parser().parse_args(argv)

    clear_config_cache()
    conf_root = args.conf_root or str(_bootstrap.CONF_ROOT)
    cfg = load_config(conf_root)
    lang = args.lang_text or lang_text_from_env()

    try:
        check_hardware(cfg)
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1

    logger.info("lang_text=%r", lang)
    try:
        if args.execute:
            run_full_forward_execute_one_frame(cfg, lang, save_npy=args.save_npy)
            logger.info("OK: forward_replan_and_execute (1 frame)")
        else:
            run_full_forward_replan(cfg, lang, save_npy=args.save_npy)
            logger.info("OK: forward_replan (inference only)")
    except Exception:
        logger.exception("集成测试失败")
        return 1
    return 0


# --- pytest 入口（可选）---


if pytest is not None:
    pytestmark = pytest.mark.hardware

    @pytest.fixture
    def require_hardware(request):
        import os

        if os.environ.get("RUN_VPPFORWARD_HW", "").strip() not in ("1", "true", "yes"):
            pytest.skip("设置 RUN_VPPFORWARD_HW=1，或直接在 tests/ 下 python3 test_integration_hw.py")
        from _bootstrap import CONF_ROOT
        from deployv3.conf.loader import clear_config_cache, load_config

        clear_config_cache()
        cfg = load_config(CONF_ROOT)
        check_hardware(cfg)
        return cfg

    def test_full_forward_replan(require_hardware):
        run_full_forward_replan(require_hardware, lang_text_from_env())

    def test_full_forward_replan_and_execute_one_frame(require_hardware):
        import os

        if os.environ.get("RUN_VPPFORWARD_EXECUTE", "").strip() not in ("1", "true", "yes"):
            pytest.skip("设置 RUN_VPPFORWARD_EXECUTE=1，或 python3 test_integration_hw.py --execute")
        run_full_forward_execute_one_frame(require_hardware, lang_text_from_env())


if __name__ == "__main__":
    raise SystemExit(main())
