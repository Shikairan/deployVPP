# EncodeAndDecode

硬件观测 → `VppModelInput` 编码；`pred_norm (8,18)` → `hardware_action (8,18)` 解码与可选真机下发。

## 数据流

```text
begin_replan_cycle → anchor_pose6 + VppModelInput
VppPolicy.forward_chunk → pred_norm (8,18)
decode_chunk(anchor=ctx.anchor_pose6) → hardware_action (8,18)
execute_chunk → xArm + XHand
```

## 用法

```python
from deployv3.EncodeAndDecode import VppEncodeDecode
from deployv3.vppmodel.policy import VppPolicy

enc = VppEncodeDecode()
policy = VppPolicy()
enc.connect()
try:
    ctx = enc.begin_replan_cycle("pick the cup")
    pred = policy.forward_chunk(
        ctx.vpp_input.rgb_static,
        ctx.vpp_input.rgb_gripper,
        ctx.vpp_input.state_norm,
        ctx.vpp_input.lang_text,
    )
    chunk = enc.decode_chunk(pred, anchor_pose6=ctx.anchor_pose6)
    enc.execute_chunk(chunk, hz=5.0)
finally:
    enc.disconnect()
```

## 探针

```bash
cd /home/data/vpp/deploy
PYTHONPATH=. python -m deployv3.EncodeAndDecode.probe --decode-chunk
PYTHONPATH=. python -m deployv3.EncodeAndDecode.probe --decode-zero
PYTHONPATH=. python -m deployv3.EncodeAndDecode.probe --dry-run   # 需硬件
```

## 测试

```bash
cd /home/data/vpp/deploy
PYTHONPATH=. python -m pytest deployv3/EncodeAndDecode/tests/ -q
```

## 约束

本模块实现仅位于 `deployv3/EncodeAndDecode/`；编解码原语委托 `deployv3/utils`，不修改 utils 业务逻辑。
