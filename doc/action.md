# action — VPP step 真机控制循环

`action/` 实现 [Video Prediction Policy (VPP)](https://github.com/roboterax/video-prediction-policy) 的 **逐步闭环**：每个控制周期重新采图读 state → `policy.forward()`（`step`）→ `decode_step` → `execute_step`。

与 `vppforward/` 的 **chunk 重规划**（`forward_chunk` / `step_real`）互补；对齐上游 `model.step()` 路径。

已在真机抓取场景验证；默认 **dry-run** 防止误动作。

---

## 流程图速览

### Step 控制循环（每 Hz 一圈）

```mermaid
flowchart TD
    START([run_loop 启动]) --> CONN[connect 相机+臂+手]
    CONN --> LOOP{未达 max_steps?}

    LOOP -->|是| SNAP[read_snapshot]
    SNAP --> ENC[encode]
    ENC --> FWD[policy.forward 单步]
    FWD --> REP{replanned?}
    REP -->|是| ANCH[codec.reset_anchor 新 anchor]
    REP -->|否| DEC
    ANCH --> DEC[decode_step]
    DEC --> DRY{dry_run?}
    DRY -->|否| EX[execute_step → xArm+XHand]
    DRY -->|是| SKIP[仅打印/记录]
    EX --> SLEEP[sleep 到 control_hz]
    SKIP --> SLEEP
    SLEEP --> LOOP

    LOOP -->|否| DISC[disconnect]
```

### Chunk vs Step 时序对比

```mermaid
sequenceDiagram
    participant C as vppforward chunk
    participant S as action step

    Note over C: 1 次采图
    C->>C: forward_chunk → 8 帧 pred
    C->>C: execute 8 步 anchor 不变

    Note over S: 每步采图
    loop 每步
        S->>S: forward → 1 帧 pred
        S->>S: execute 1 步
    end
```

### 安全默认

```mermaid
flowchart LR
    CLI[python -m deployv3.action] --> DRY[dry_run=True 默认]
    DRY --> SAFE[只推理不下发]
    FLAG[--no-dry-run] --> LIVE[真机运动]
```

---

## 与 vppforward 的选择

| 模式 | 模块 | 上游 API | 适用 |
|------|------|----------|------|
| Chunk | `vppforward` | `step_real` | 一次扩散 8 帧，执行后重规划 |
| Step | `action` | `step` | 每步重新观测，模型内部每 8 步重规划 |

官方 xbot 离线评测多用 chunk；在线高频控制可用 step 模式。

---

## 类 `RealtimeActionRunner`

```python
from deployv3.action.runner import RealtimeActionRunner
from deployv3.action.config import ActionConfig

runner = RealtimeActionRunner(
    action_cfg=ActionConfig(
        lang_text="pick the cup",
        control_hz=5.0,
        max_steps=20,
        dry_run=False,
    )
)
runner.connect()
try:
    runner.run_loop()
finally:
    runner.disconnect()
```

### `StepResult`

- `replanned`：本步是否触发模型内部重规划  
- `pred_norm`、`step`（`DecodedStep`）、`snapshot`、`elapsed_s`  

---

## 数据流

```text
loop:
  read_snapshot → encode → policy.forward()
    → [if replanned] reset_anchor
    → decode_step → execute_step (unless dry_run)
  sleep to control_hz
```

模型每 `act_seq_len`（默认 8）步内部重规划；**每步仍重新采图**（与 chunk 模式「8 帧共用 anchor」不同）。

---

## CLI

```bash
export PYTHONPATH=<含 deployv3 的父目录>

# 默认 dry-run，5 步
python -m deployv3.action --task "pick the cup" --max-steps 5

# 真机下发
python -m deployv3.action --task "pick the cup" --no-dry-run --max-steps 20 --hz 5

# 保存 D405 调试图
python -m deployv3.action --task "pick" --save-d405 /tmp/d405_frames
```

### 参数

| 参数 | 说明 |
|------|------|
| `--task` / `--lang-text` | 语言指令 |
| `--hz` | 控制频率（默认 5） |
| `--max-steps` | 步数上限；省略则 Ctrl+C |
| `--dry-run` / `--no-dry-run` | 默认不下发 |
| `--save-d405 DIR` | 保存腕部图像 |
| `--conf-root` | conf 目录 |

---

## 真机测试脚本

```bash
cd deployv3/action/tests

python3 test_runner_mock.py          # 无硬件 mock
python3 run_action_hw.py --task "pick the cup" --max-steps 3
python3 run_action_hw.py --no-dry-run --max-steps 8
```

---

## 安全

1. **默认 `dry_run=True`**；真机须 `--no-dry-run`  
2. 执行经 `EncodeAndDecode.execute_step`（z 裁剪 + XHand transform）  
3. `Ctrl+C` 触发 `disconnect()` 释放相机与臂/手  

---

## 实现约束

- 代码仅在 `deployv3/action/`  
- 通过 `VppForward` / `EncodeAndDecode` import，不修改其它模块  

---

## 相关文档

- [vppforward.md](./vppforward.md)  
- [vppmodel.md](./vppmodel.md) — `forward()` vs `forward_chunk()`  
- [EncodeAndDecode.md](./EncodeAndDecode.md)  
- [README.md](./README.md)
