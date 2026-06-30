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

```bash
PYTHONPATH=. python -m pytest deployv3/vppforward/tests/ -q
```

## 约束

实现仅位于 `deployv3/vppforward/`；依赖 `EncodeAndDecode` 与 `vppmodel`，不修改其源码。
