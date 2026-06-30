# vppforward — VPP chunk 闭环编排

`vppforward/` 是 [Video Prediction Policy (VPP)](https://github.com/roboterax/video-prediction-policy) **真机 deploy** 的推荐入口：串联 `EncodeAndDecode` 与 `VppPolicy.forward_chunk`，实现一次重规划周期的完整推理（可选执行）。

已在 **xArm + XHand + 双 RealSense** 真机上完成抓取验证。

---

## 流程图速览

### VppForward 一次调用做了什么

```mermaid
flowchart TD
    START([forward_replan lang]) --> BR[codec.begin_replan_cycle]
    BR --> SNAP[采图 + 读臂手 + 冻 anchor]
    SNAP --> FC[policy.forward_chunk GPU]
    FC --> DC[codec.decode_chunk anchor=ctx]
    DC --> RET([ForwardResult])

  subgraph EXEC[forward_replan_and_execute 额外]
    RET --> EX[codec.execute_chunk hz×8帧]
    EX --> HW[xArm + XHand]
  end
```

### 类关系（编排层很薄）

```mermaid
flowchart LR
    VF[VppForward] -->|拥有| CODEC[VppEncodeDecode]
    VF -->|懒加载| POL[VppPolicy]
    VF -->|读取| CFG[ForwardConfig hz·帧数]
    CODEC --> RS & ARM & HAND[硬件客户端]
    POL --> GPU[VPP_Policy 权重]
```

### 与上游 step3 对齐关系

```mermaid
flowchart LR
    S3[step3_deploy_real_xbot] -->|step_real| VF[vppforward.forward_chunk]
    S3 -->|手写采图decode| VF
    VF -->|封装为| API[connect / forward_replan / disconnect]
```

---

## 与上游的关系

上游 `step3_deploy_real_xbot.py` 使用 `model.step_real()` 做 **chunk 扩散**（`act_seq_len=8`）。`vppforward` 对齐该路径：

```text
begin_replan_cycle → forward_chunk → decode_chunk → [execute_chunk]
```

**不包含** `forward()` / `step()` 逐步 rollout（见 [action.md](./action.md)）。

---

## 核心类

### `ForwardConfig`

```python
@dataclass
class ForwardConfig:
    control_hz: float = 5.0
    max_execute_frames: int = 8
```

### `VppForward`

| 方法 | 说明 |
|------|------|
| `connect()` / `disconnect()` | 委托 `VppEncodeDecode` |
| `forward_replan(lang_text)` | 采图 → 推理 → decode，返回 `ForwardResult` |
| `forward_replan_and_execute(lang_text)` | 上式 + `execute_chunk` |
| `policy` / `codec` | 懒加载 `VppPolicy`；可测试注入 mock |

### `ForwardResult`

- `replan`：`ReplanContext`  
- `pred_norm`：`(1,8,18)` 或 `(8,18)`  
- `chunk`：`DecodedChunk`  

---

## 用法

```python
from deployv3.vppforward import VppForward

fwd = VppForward()
fwd.connect()
try:
    # 仅推理
    result = fwd.forward_replan("pick the cup")
    print(result.chunk.hardware_action.shape)  # (8, 18)

    # 推理 + 执行 8 帧
    result = fwd.forward_replan_and_execute("pick the cup")
finally:
    fwd.disconnect()
```

自定义控制频率：

```python
from deployv3.vppforward import VppForward, ForwardConfig

fwd = VppForward(forward_cfg=ForwardConfig(control_hz=5.0, max_execute_frames=4))
```

---

## 探针 CLI

```bash
export PYTHONPATH=<含 deployv3 的父目录>

# 无 GPU / 无真机：mock policy，验证编排 + 真实 decode
python -m deployv3.vppforward.probe --mock --lang-text "pick"

# 真机 + GPU：一次 forward_replan（不执行）
python -m deployv3.vppforward.probe --forward-once --lang-text "pick the cup"

# 真机 + GPU：推理并执行 8 帧（慎用）
python -m deployv3.vppforward.probe --forward-execute --lang-text "pick the cup"
```

---

## 真机集成测试（推荐）

```bash
cd deployv3/vppforward/tests

# 完整推理：相机 + xArm + XHand + VPP GPU
python3 test_integration_hw.py --lang-text "pick the cup"

# 推理后仅下发第 1 帧（谨慎）
python3 test_integration_hw.py --execute --lang-text "pick the cup"

# 保存 hardware_action 为 npy
python3 test_integration_hw.py --save-npy /tmp/hw_action.npy
```

pytest 方式（需环境变量）：

```bash
RUN_VPPFORWARD_HW=1 pytest deployv3/vppforward/tests/test_integration_hw.py -v -s
RUN_VPPFORWARD_HW=1 RUN_VPPFORWARD_EXECUTE=1 pytest ... -k execute
```

环境变量：

| 变量 | 默认 | 说明 |
|------|------|------|
| `VPPFORWARD_LANG_TEXT` | `pick the object` | 语言指令 |
| `RUN_VPPFORWARD_HW` | — | 设为 `1` 启用 pytest 真机用例 |
| `RUN_VPPFORWARD_EXECUTE` | — | 设为 `1` 启用真机下发用例 |

前置条件（`tests/_hw_checks.py`）：CUDA、checkpoint 存在、`realsense.yaml` serial 已填。

---

## 单元测试（无硬件）

```bash
PYTHONPATH=. python -m pytest deployv3/vppforward/tests/test_runner.py -q
```

验证：调用顺序、`decode_chunk` 的 `anchor_pose6 is ctx.anchor_pose6`、`execute_chunk` 参数。

---

## 实现约束

- 所有 Python 实现仅在 `deployv3/vppforward/`  
- 不修改 `vppmodel/`、`EncodeAndDecode/`、`utils/` 业务逻辑  
- `VppPolicy` 延迟导入，mock 测试无需 omegaconf  

---

## 相关文档

- [EncodeAndDecode.md](./EncodeAndDecode.md)  
- [vppmodel.md](./vppmodel.md)  
- [tests.md](./tests.md)  
- [README.md](./README.md)
