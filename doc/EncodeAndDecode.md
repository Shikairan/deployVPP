# EncodeAndDecode — VPP 硬件编解码层

[Video Prediction Policy (VPP)](https://github.com/roboterax/video-prediction-policy) 真机 deploy 的**中间层**：连接 RealSense / xArm / XHand 与 `VppPolicy`，负责观测编码、action 解码与可选下发。

实现目录：`deployv3/EncodeAndDecode/`（仅在此目录新增编排逻辑；编解码原语委托 `utils/`）。

**后人必读**：[学习与排错：问答实录](#学习与排错问答实录)（论文没写清的 anchor / action_v2 / 零 pred 陷阱等）。

---

## 流程图速览

### Chunk 模式完整时序（真机一次重规划）

```mermaid
sequenceDiagram
    participant User as 调用方
    participant ENC as VppEncodeDecode
    participant RS as RealSense
    participant ARM as xArm
    participant HAND as XHand
    participant POL as VppPolicy
    participant DEC as utils 解码

    User->>ENC: connect()
    User->>ENC: begin_replan_cycle(lang)
    ENC->>RS: grab()
    ENC->>ARM: read_state → anchor_pose6 冻结
    ENC->>HAND: read_state
    ENC->>ENC: encode → VppModelInput

    User->>POL: forward_chunk(vpp_input)
    POL-->>User: pred_norm (1,8,18)

    User->>ENC: decode_chunk(pred, anchor=ctx.anchor)
    ENC->>DEC: denorm + 相对→绝对
    DEC-->>ENC: hardware_action (8,18)

    opt 执行
        loop t=0..7
            ENC->>ARM: execute_pose6
            ENC->>HAND: execute_q12_rad
        end
    end
    User->>ENC: disconnect()
```

### anchor 生命周期（论文未强调）

```mermaid
flowchart LR
    T0[重规划瞬间 t=0] -->|read_state| A[anchor_pose6 冻结]
    A --> I[state_norm 与 anchor 同源]
    A --> P[pred 8帧 arm 相对此 anchor]
    P --> D[decode 必须用同一 anchor]
    D --> E[执行 8 帧期间不 read_state 换 anchor]
    E --> T8[周期结束] --> T0
```

**禁止**：推理完成后再 `read_state()` 当作 decode 的 anchor（臂已动，anchor 错位）。

### decode_chunk 内部

```mermaid
flowchart TD
    IN[pred_norm 1×8×18 归一化] --> DEN[denormalize_bound]
    ANCHOR[anchor_pose6] --> REL[arm 0:6 相对增量]
    DEN --> REL
    DEN --> ABS_H[hand 6:18 已是绝对]
    REL --> ADD[anchor + Δarm → 绝对 pose6]
    ADD --> OUT[hardware_action 8×18]
    ABS_H --> OUT
```

---

## 职责

| 阶段 | 方法 | 输出 |
|------|------|------|
| 重规划采集 | `begin_replan_cycle(lang_text)` | `ReplanContext`（含 `anchor_pose6`、`VppModelInput`） |
| 解码 | `decode_chunk(pred_norm, anchor_pose6=...)` | `DecodedChunk`，`hardware_action (8,18)` |
| 单步解码 | `decode_step(pred, anchor_pose6=...)` | `DecodedStep` |
| 执行 | `execute_chunk` / `execute_step` | xArm pose6 + XHand q12 |

---

## 数据流（chunk 模式）

```text
connect()
  → begin_replan_cycle("pick the cup")
       ├─ read_snapshot()     # D435 + D405 + arm + hand
       ├─ anchor_pose6        # = 当前 arm_end_pose_6（冻结）
       └─ encode()            # → VppModelInput (latent + state_norm)
  → VppPolicy.forward_chunk(...)   # 外部调用
  → decode_chunk(pred, anchor_pose6=ctx.anchor_pose6)
  → execute_chunk(chunk, hz=5.0)   # 可选
disconnect()
```

---

## 核心类型（`types.py`）

### `ReplanContext`

- `snapshot`：`HardwareSnapshot`（原始 RGB + arm/hand state）  
- `anchor_pose6`：`(6,)` float64，与 `vpp_input.state_norm` 中 arm 部分同源  
- `vpp_input`：`VppModelInput`

### `DecodedChunk`

- `hardware_action`：`(8, 18)` 绝对指令  
- `arm_pose6`：`(8, 6)` 米 + 弧度  
- `hand_q12`：`(8, 12)` 弧度  
- `anchor_pose6`：本 chunk 使用的 anchor  
- `action_norm`：`(8, 18)` 模型原始归一化输出  

---

## 不变量（真机安全）

1. **anchor 冻结**：一次 `begin_replan_cycle` 到 `execute_chunk` 结束，anchor 不变  
2. **禁止推理后换 anchor**：`decode_chunk` 必须传入 `ctx.anchor_pose6`，不能 `read_state()` 后再 decode  
3. **零 action 语义**：`pred_norm=0` 不等于「零相对运动」；零相对需 `normalize_bound(zeros(18), ...)`  
4. **执行裁剪**：`execute_step` 经 `VppActionDecoder.clip_delta` 限制 z 与单步变化  

---

## 学习与排错：问答实录

> 本节整理自 deployv3 设计与真机联调中的讨论。**论文和上游 README 往往只写「policy 输出 action」**，不说明归一化空间、anchor、相对/绝对语义；真机一踩就偏。下面用大白话写清 EncodeAndDecode 在干什么、以及后人自检时该问什么。

### 先建立一张「三层空间」心智模型

```mermaid
flowchart TB
    subgraph L1[第 1 层：硬件真实值]
        H1[xArm pose6 米+弧度]
        H2[XHand q12 弧度]
        H3[RGB 图像]
    end

    subgraph L2[第 2 层：训练/模型空间]
        M1[state_norm 19维 有界归一化]
        M2[pred_norm 18维 有界归一化]
        M3[latent 图像]
    end

    subgraph L3[第 3 层：可下发硬件]
        O1[hardware_action 18维 绝对值]
    end

    H1 & H2 & H3 -->|encode VppInputBuilder| M1 & M3
    M1 & M3 -->|VppPolicy GPU| M2
    M2 -->|decode EncodeAndDecode| O1
    O1 -->|execute| H1 & H2
```

**EncodeAndDecode 的核心工作**：在第 2 层和第 3 层之间搭桥——模型吐出来的是 **归一化、含相对语义** 的 `pred_norm`；机械臂和手只吃 **绝对** 指令。

---

### Q1：为什么单独要有 EncodeAndDecode？utils 不够吗？

**答**：分工不同。

| 模块 | 干什么 | 不干什么 |
|------|--------|----------|
| `utils` | 数学：`build_state_19`、bounds 归一化、单步 decode 公式 | 不知道相机、不知道什么时候采图 |
| `xarm` / `xhand` / `realsense` | 硬件读写 | 不知道 VPP 的 anchor 生命周期 |
| **EncodeAndDecode** | **编排**：何时采图、何时冻 anchor、何时 decode、何时下发 | 不复制 decode 公式（委托 `utils`） |

一句话：**utils 是公式本，EncodeAndDecode 是实验步骤**——「先采图、再冻 anchor、再推理、再 decode、再执行」这条时序如果写错，公式再对也会把臂甩飞。

---

### Q2：`anchor_pose6` 到底是什么？

**答**：**重规划那一瞬间**，机械臂末端在真实世界里的位姿（6 个数：x,y,z 米 + rx,ry,rz 弧度）。

来源代码（`codec.py`）：

```python
snap = self.read_snapshot()
anchor = np.asarray(snap.arm.arm_end_pose_6, ...)  # 就是这一刻的 read_state
```

**anchor 不是什么**（常见误解）：

| 误解 | 为什么错 |
|------|----------|
| 「anchor = 模型输出的第 0 帧 `pred[0]`」 | pred 是**未来动作**，不是当前位姿 |
| 「执行到第 k 帧时，用第 k 帧的 read_state 当 anchor」 | 8 帧是一起 plan 出来的，必须共用**规划起点** |
| 「anchor 每执行一步更新一次」 | 那是 **step 模式**（`action/`）里的逻辑；**chunk 模式** 8 帧内冻结 |
| 「anchor 是 state_norm 反归一化出来的」 | 数值上 arm 部分同源，但 decode 接口要的是 **物理 pose6**，直接来自 `arm_end_pose_6` |

**通俗比喻**：anchor 是「你站在哪开始规划接下来 8 步走哪」；不是「你规划的第一步落脚点」（那是 decode 后的 `arm_pose6[0]`，零相对时才会等于 anchor）。

---

### Q3：`state_norm` 和 `anchor_pose6` 什么关系？

**答**：**同一次 `read_snapshot` 里来的，描述同一只手臂的当前状态**，只是表示形式不同。

- `anchor_pose6`：6 维 euler，给 decode 算「相对→绝对」用  
- `state_norm`：19 维（arm 7 维四元数表示 + hand 12 维）再经 bounds 压到 `[-1,1]`，给模型当 proprio  

```mermaid
flowchart LR
    SNAP[同一帧 read_snapshot] --> ARM[arm_end_pose_6]
  ARM --> ANCHOR[anchor_pose6 原样保存]
  ARM --> S19[build_state_19 + hand_qpos]
  S19 --> NORM[bounds.normalize → state_norm]
  NORM --> MODEL[送入 VppPolicy]
  ANCHOR --> DECODE[送入 decode_chunk]
```

**自检**：`begin_replan_cycle` 之后，`ctx.anchor_pose6` 应与 `ctx.snapshot.arm.arm_end_pose_6` 一致（单测 `test_begin_replan_cycle_anchor_matches_snapshot` 断言此事）。

---

### Q4：模型输出的 `pred_norm` 能直接发给 xArm 吗？

**答：不能。** 三层原因：

1. **还在归一化空间**：数值在约 `[-1,1]`，要先 `denormalize_bound` 才变成物理单位（米、弧度）。  
2. **arm 是相对量**：denorm 后 `[0:6]` 是相对 anchor 的 Δxyz + 相对旋转，要加上 anchor 才是绝对 pose6。  
3. **hand 虽是绝对量**：但仍在 bounds 归一化空间里，也要先 denorm。

论文写「predict action chunk」时通常不强调这些；真机必须把 decode 接上。

---

### Q5：18 维 action_v2 每一维什么意思？（论文最糊的地方）

**答**：xbot / deployv3 使用 **action_v2**（18 维），与训练侧 `process_action_xhand_v2` 对称。

| 维度 | 物理含义（denorm 之后） | decode 后 |
|------|-------------------------|-----------|
| `[0:3]` | 相对 anchor 的 Δx, Δy, Δz（米） | 绝对 xyz |
| `[3:6]` | 相对 anchor 的 Δrx, Δry, Δrz（弧度，左乘旋转） | 绝对 rx,ry,rz |
| `[6:18]` | **手的 12 个关节角（绝对，弧度）** | 原样下发（经 denorm） |

**关键对比**：

```text
arm：「从 anchor 出发走多远、转多少」  → 相对
hand：「每个关节直接到哪角度」        → 绝对（与 anchor 无关）
```

所以 decode 时 **arm 必须知道 anchor**；hand 不需要「加 anchor」，但仍要走 bounds denorm。

内部实现会先算出 19 维 `cmd19`（xyz+quat+hand），再拆成对外的 `hardware_action (18)` = `pose6 ‖ hand_q12`。**对外不暴露 cmd19**，因为 xArm / XHand SDK 只吃 6+12。

---

### Q6：为什么 `pred_norm = 全 0` 不等于「不动」？

**答**：0 在归一化空间里对应的是 **bounds 的中点或偏置点**，不是「物理零位移」。

要表达「手臂相对 anchor **完全不动**」，需要：

```python
from deployv3.utils.bounds import load_bounds, normalize_bound
bounds = load_bounds(cfg.bounds_path)
row = normalize_bound(np.zeros(18), bounds.action_min, bounds.action_max)
pred = np.tile(row, (8, 1))  # 或 (1, 8, 18)
```

单测 `test_zero_relative_action_arm_equals_anchor` 验证：用上述 pred decode 后，**每一帧** `arm_pose6[k] == anchor_pose6`。

探针 `probe --decode-chunk` 若直接 `np.zeros((8,18))`，decode 结果**不会**停在 anchor——这是新人最常踩的坑。

```mermaid
flowchart LR
    Z0[pred_norm = 0] -->|denorm| WRONG[非零物理 action]
    ZR[normalize_bound zeros 18] -->|denorm| RIGHT[物理全零相对]
    RIGHT --> SAME[arm_pose6 == anchor]
```

---

### Q7：decode 时为什么必须传 `ctx.anchor_pose6`，不能推理完再 `read_state()`？

**答**：GPU 推理要几百毫秒到几秒。**推理期间手臂可能已在动**（上一 chunk 还在执行、或人手扶了一下）。

若推理后再读 pose 当 anchor：

```text
规划时模型以为你在 A 点
decode 时你却用 B 点当原点
→ 绝对轨迹整体平移/旋转错误
```

正确做法：

```python
ctx = enc.begin_replan_cycle(lang)   # 时刻 T：冻 anchor + 采图
pred = policy.forward_chunk(...)     # T ~ T+Δ：GPU，臂可能已动
chunk = enc.decode_chunk(pred, anchor_pose6=ctx.anchor_pose6)  # 仍用 T 的 anchor
```

**不变量**：decode 用的 anchor = `begin_replan_cycle` 那一刻的 anchor，不是「现在」的。

---

### Q8：一次 chunk 8 帧，执行期间能再 `begin_replan_cycle` 吗？

**答**：**chunk 模式下不应中途重规划。**

推荐时序：

```text
周期 1: begin → forward_chunk → decode → execute 帧 0..7
周期 2: begin → forward_chunk → decode → execute 帧 0..7
...
```

`execute_chunk` 跑 8 帧期间若再 `begin_replan_cycle`，会出现两段计划打架。上层 `vppforward` 的语义就是：**执行完一个 chunk（或上层决定截断）再开下一周期**。

（`action/` step 模式不同：每步都重新采图，那是另一条链路。）

---

### Q9：chunk 模式 vs step 模式，EncodeAndDecode 分别怎么用？

| | Chunk（`vppforward`） | Step（`action`） |
|---|----------------------|------------------|
| 模型 API | `forward_chunk` / `step_real` | `forward` / `step` |
| 采图频率 | 每 **8 步**（或每周期）采一次 | **每控制步**采一次 |
| anchor | `begin_replan_cycle` 冻 8 帧 | `replanned=True` 时 `reset_anchor` |
| decode | `decode_chunk` | `decode_step` |
| 执行 | `execute_chunk` | `execute_step` |

上游 `step3_deploy_real_xbot.py` 真机评测走的是 **`step_real`（chunk）** 路径，不是逐步 `step()`；外层脚本按帧索引取 chunk 里的第 k 行——**不是**「推理一次只执行一步」那么简单。deployv3 用 `vppforward` 把「一次推理 → 8 帧 decode → 可选执行 8 步」封装清楚。

---

### Q10：`hardware_action (8,18)` 每一行怎么读？

**答**：第 k 行 = 第 k 个控制时刻要下发的**绝对**指令（可直接 `execute_pose6` + `execute_q12_rad`）。

```text
hardware_action[k, 0:6]  → xArm 目标 pose6（米 + 弧度）
hardware_action[k, 6:18] → XHand 12 关节（弧度）
```

真机集成测试 `test_integration_hw.py` 会按帧打印这 18 个数；验收时看：

- 第 0 帧 arm 是否在 anchor 附近合理（零相对时应重合）  
- z 是否低于 `min_z_m` / `min_arm_z_m`（执行层会裁剪）  
- hand 是否在关节限位内  

---

### Q11：内部的 `cmd19` 是什么？为什么不对外？

**答**：decode 中间产物，格式 `[xyz(3), quat(4), hand(12)]`，与训练数据 `state_19` 的 arm 部分表示一致，便于做旋转合成。

对外只给 `hardware_action (18)`，因为：

- xArm SDK 要 euler6  
- XHand 要 12 维关节  
- 减少集成方误把 quat 当 euler 的风险  

你在 EncodeAndDecode 层以上**只需关心 18 维**。

---

### Q12：decode chunk 时 anchor 的 hand 为什么用零？

**答**：看 `decode.py` 里 `_anchor_pose6_to_state19`：把 anchor 转成 19 维时 **hand 填 0**，只拿 arm 的位姿做相对旋转/平移基准。

因为 action_v2 里 **hand 是绝对关节角**，不相对 anchor 做差；anchor 的 hand 部分不参与 arm 的相对变换。当前手的真实关节角已在 `state_norm` 里给模型作观测，但不参与「arm 相对谁」的定义。

---

### Q13：`normalization_bounds.json` 配错会怎样？

**答**：模型输出仍在 `[-1,1]`，但 denorm 会映射到**错误的物理范围**——手臂可能一下伸出数米，或手关节拧到极限。

**必须与训练该 checkpoint 的 bounds 一致**（通常来自 `step2_prepare_json` / `traindata.json` 统计）。换 checkpoint 不换 bounds = 高危。

自检：

```bash
pytest deployv3/EncodeAndDecode/tests/test_chunk_decode.py -q
pytest deployv3/tests/test_deployv3.py -q
```

---

### Q14：执行时还有哪些安全裁剪？

**答**（讨论后确定的策略）：

| 层级 | 做什么 | 不做什么 |
|------|--------|----------|
| `clip_delta_cmd19` | 末端 **z 不低于** `min_z_mm`（默认 100mm） | 不限制 xy 步长、不限制手关节单步幅度 |
| `XArmClient.execute_pose6` | 下发前再次 `min_arm_z_m` 裁剪 | — |

曾讨论过限制每步 xyz/手关节变化，真机抓取场景下已**去掉**步长限制，仅保留 z 下限；若场景需要可自行加回。

---

### Q15：新人 5 分钟自检清单

```mermaid
flowchart TD
    A[begin_replan_cycle] --> B{ctx.anchor == snapshot.arm.pose6?}
    B -->|否| X1[BUG：anchor 来源错]
    B -->|C| C[forward_chunk]
    C --> D{pred shape 1×8×18 或 8×18?}
    D -->|否| X2[模型/config 不匹配]
    D --> E[decode_chunk anchor=ctx.anchor]
    E --> F{零相对测试 arm0≈anchor?}
    F -->|否| X3[bounds 或 pred 语义错]
    F --> G[execute_chunk]
    G --> H{8 帧内未再 begin?}
    H -->|否| X4[周期打架]
    H --> OK[通过]
```

命令级快速验证（无 GPU）：

```bash
# 1. anchor + decode 单测
pytest deployv3/EncodeAndDecode/tests/ -q

# 2. 零相对语义（看 arm 是否贴 anchor）
python -m deployv3.EncodeAndDecode.probe --decode-chunk
# 注意：probe 内部应用 normalize_bound(zeros)，不是裸零 pred
```

有 GPU + 真机：

```bash
cd deployv3/vppforward/tests
python3 test_integration_hw.py --lang-text "pick the cup"
```

---

### Q16：与上游 `step3_deploy_real_xbot.py` 逐步对照

| 你在 step3 里看到的模糊步骤 | deployv3 明确对应 |
|----------------------------|-------------------|
| 读相机、读 robot state | `read_snapshot()` |
| 拼 observation、normalize | `encode()` → `VppModelInput` |
| 记下当前 arm pose 作参考 | `begin_replan_cycle` → `anchor_pose6` |
| `step_real` / 扩散出 8 帧 | `VppPolicy.forward_chunk`（外部调） |
| denorm + 相对转绝对 | `decode_chunk` → `utils.decode_action_v2_step` |
| 发给 robot | `execute_chunk` / `execute_step` |

---

### Q17：我该怎么记「一条 chunk 重规划」？

背这四句即可：

1. **采图那一刻，冻结 anchor。**  
2. **模型输出的是归一化、arm 相对、hand 绝对的 8 帧计划。**  
3. **decode 必须用冻结的 anchor，不能用推理后的 pose。**  
4. **执行 8 帧期间别重规划，跑完再开下一周期。**

---

## API 示例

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
    enc.execute_chunk(chunk, hz=5.0, max_frames=8)
finally:
    enc.disconnect()
```

更高层封装见 [vppforward.md](./vppforward.md)。

---

## 探针

```bash
export PYTHONPATH=<含 deployv3 的父目录>

# 无硬件：零 chunk decode
python -m deployv3.EncodeAndDecode.probe --decode-chunk

# 无硬件：单步 decode
python -m deployv3.EncodeAndDecode.probe --decode-zero

# 需硬件：采图 + encode
python -m deployv3.EncodeAndDecode.probe --dry-run

# 需硬件：decode + 真机下发 8 帧（慎用）
python -m deployv3.EncodeAndDecode.probe --decode-chunk --execute
```

---

## 测试

```bash
PYTHONPATH=. python -m pytest deployv3/EncodeAndDecode/tests/ -q
```

覆盖：anchor 与 snapshot 一致、decode shape、execute 调用顺序、action_v2 往返。

---

## 与上游 step3 的对应

| 上游 `step3_deploy_real_xbot.py` | EncodeAndDecode |
|----------------------------------|-----------------|
| 采图 + 读 state | `read_snapshot` + `encode` |
| anchor / state 构建 | `begin_replan_cycle` |
| denorm + 相对→绝对 | `decode_chunk` → `utils.action_decoder` |
| 下发 arm/hand | `execute_chunk` |

---

## 相关文档

- [utils.md](./utils.md) — `VppInputBuilder`、`VppActionDecoder`  
- [vppforward.md](./vppforward.md) — 编排入口  
- [conf.md](./conf.md) — 硬件与 bounds 配置
