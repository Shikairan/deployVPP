# vppforward

硬件 → VPP 推理 → 可执行 `hardware_action` 的 **chunk 重规划**闭环。

## 数据流

```text
begin_replan_cycle → forward_chunk → decode_chunk → [execute_chunk]
```

一次 `forward_replan` = 采图读 state + encode + GPU 扩散 + decode；`anchor_pose6` 与 `state_norm` 同源。

## 用法

```python
from deployv3.vppforward import VppForward

fwd = VppForward()
fwd.connect()
try:
    result = fwd.forward_replan_and_execute("pick the cup")
    # result.chunk.arm_pose6 (8,6), result.chunk.hand_q12 (8,12)
finally:
    fwd.disconnect()
```

仅推理不执行：

```python
result = fwd.forward_replan("pick the cup")
```

## 探针

```bash
cd /home/data/vpp/deploy
PYTHONPATH=. python -m deployv3.vppforward.probe --mock --lang-text "pick"
PYTHONPATH=. python -m deployv3.vppforward.probe --forward-once --lang-text "pick"
PYTHONPATH=. python -m deployv3.vppforward.probe --forward-execute --lang-text "pick"
```

## 测试

在 **`vppforward/tests/`** 目录下可直接 `python3` 执行（无需 pytest）：

```bash
cd deployv3/vppforward/tests

# mock 编排单测（无硬件/GPU）
python3 test_runner.py

# 真机完整推理（相机 + xArm + XHand + VPP）
python3 test_integration_hw.py
python3 test_integration_hw.py --lang-text "pick the cup"

# 推理后下发 1 帧（谨慎）
python3 test_integration_hw.py --execute
```

亦可用 pytest：

```bash
cd <含 deployv3 包的父目录>
export PYTHONPATH=.
python3 -m pytest deployv3/vppforward/tests/test_runner.py -q
export RUN_VPPFORWARD_HW=1
python3 -m pytest deployv3/vppforward/tests/test_integration_hw.py -v -s
```

## 约束

实现仅位于 `deployv3/vppforward/`；依赖 `EncodeAndDecode` 与 `vppmodel`，不修改其源码。
