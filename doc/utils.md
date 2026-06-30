# utils — 输入构建、action 解码与数据工具

`utils/` 提供 VPP deploy 的**底层原语**：观测 → 模型输入、归一化 action → 硬件绝对指令、训练数据辅助工具。

被 `EncodeAndDecode/` 委托调用；业务编排不在此目录扩展。

上游 bounds / action_v2 语义与 [video-prediction-policy](https://github.com/roboterax/video-prediction-policy) `policy_models/datasets/xbot_dataset.py` 一致。

**后人必读**：[归一化 state / action 问答实录](#归一化-state--action-问答实录)（论文几乎不写清的 bounds、state_norm、pred_norm）。

---

## 流程图速览

### 编码管线（硬件 → VppModelInput）

```mermaid
flowchart TD
    IMG1[D435 RGB] --> PRE1[image_preprocess]
    IMG2[D405 RGB] --> PRE2[flip/pad/preprocess]
    ARM[arm pose6] --> S19[build_state_19]
    HAND[hand q12] --> S19
    S19 --> NORM[bounds.normalize_state]
    PRE1 --> VAE[vae_encode SVD]
    PRE2 --> VAE
    VAE --> OUT1[rgb_static latent]
    VAE --> OUT2[rgb_gripper latent]
    NORM --> OUT3[state_norm 1×1×19]
    TXT[lang_text] --> VIN[VppModelInput]
    OUT1 & OUT2 & OUT3 --> VIN
```

### 解码管线（pred_norm → 可执行指令）

```mermaid
flowchart TD
    P[pred_norm 归一化 18维] --> DEN[denormalize_bound]
    A[anchor state/pose6] --> REL
    DEN --> REL[arm Δ 相对]
    DEN --> HABS[hand 绝对]
    REL --> ABS[anchor + Δ → pose6]
    ABS --> CMD[cmd19 或 hardware 18维]
    HABS --> CMD
    CMD --> CLIP[clip_delta z下限]
    CLIP --> HW[绝对 pose6 + hand_q12]
```

### state_19 与 action_18 维度（物理空间，归一化前）

```mermaid
flowchart LR
    subgraph S19[state_19 观测 19维]
        S1["0:3 xyz 米"]
        S2["3:7 quat xyzw"]
        S3["7:19 hand q12 弧度"]
    end
    subgraph A18[action_18 动作 18维]
        A1["0:3 Δxyz 相对 anchor"]
        A2["3:6 Δrpy 相对 anchor"]
        A3["6:18 hand 绝对弧度"]
    end
```

归一化后分别叫 **`state_norm`**（19 维）和 **`pred_norm` / action_norm**（18 维），数值压到约 `[-1, 1]`。

---

## 核心模块

### `input_builder.py` — `VppInputBuilder`

```python
from deployv3.utils.input_builder import VppInputBuilder

builder = VppInputBuilder()
vin = builder.build(d435_rgb, d405_rgb, arm_state, hand_state, lang_text="pick")
# vin.rgb_static, vin.rgb_gripper — latent tensor
# vin.state_norm — (1,1,19)
```

流程：图像预处理 → VAE latent（`vae_encode.py`）→ `build_state_19` → bounds 归一化。

### `action_decoder.py` — `VppActionDecoder`

```python
from deployv3.utils.action_decoder import VppActionDecoder

dec = VppActionDecoder()
cmd19 = dec.decode_step(action_norm_18, anchor_state_19)
pose6 = dec.to_arm_pose6(cmd19)
hand = dec.to_hand_q12(cmd19)
```

- `decode_step` / `decode_chunk`：denorm + arm 相对→绝对  
- `clip_delta`：执行前 **z 下限**裁剪（`min_z_m` 来自 conf；不限制 xy/手关节步长）

### `state_codec.py`

- `build_state_19`：pose6 + hand_q12 → 19 维 proprio  
- `decode_action_v2_step` / `decode_action_chunk`：action_v2 数学核心  

### `bounds.py`

```python
from deployv3.utils.bounds import load_bounds, normalize_bound, denormalize_bound

bounds = load_bounds(cfg.bounds_path)
norm = bounds.normalize_state(state_19)
phys = bounds.denormalize_action(action_norm_18)
```

### `image_preprocess.py`

D435/D405 不同裁剪与归一化；`uint8_to_norm_tensor`。

### `vae_encode.py`

调用 conf 中 `vae_path` 的 SVD 编码器，输出 latent。

---

## action_v2 解码语义

对单步 18 维归一化 action：

| 维度 | 语义 | decode 后 |
|------|------|-----------|
| `[0:6]` | 相对 anchor 的 arm 增量 | 绝对 pose6（米+弧度） |
| `[6:18]` | hand 绝对关节（bounds 空间） | 绝对 hand_q12 弧度 |

chunk `(8,18)`：8 帧共用**同一 anchor_pose6**（由 `EncodeAndDecode` 保证）。

---

## 归一化 state / action 问答实录

> 论文常说「proprioceptive state」和「predicted action」，**几乎不解释**：用什么单位、是否归一化、arm 相对还是绝对。真机 deploy 时 **utils** 负责把这些问题答清楚。下面结合训练代码 `process_action_xhand_v2` 与 deploy 实现整理。

### 先回答：「归一化」在这里指什么？

**不是** ImageNet 那种 `(x-mean)/std`。

deployv3 用的是 **按维 min-max 线性映射到 `[-1, 1]`**（与上游 `normalize_bound` 一致）：

```text
norm = 2 * (x - x_min) / (x_max - x_min) - 1
norm = clip(norm, -1, 1)
```

反归一化：

```text
x = (norm + 1) / 2 * (x_max - x_min) + x_min
```

`x_min` / `x_max` 来自 `conf/normalization_bounds.json` 的四个数组：

| JSON 键 | 维度 | 含义 |
|---------|------|------|
| `state_01` / `state_99` | 19 | 训练集 state 的 1%/99% 分位（作 min/max） |
| `action_01` / `action_99` | 18 | 训练集 action 的 1%/99% 分位 |

**数据源唯一**：`utils.yaml` → `bounds_file`；代码里**禁止硬编码** min/max 数组。换 checkpoint 必须换匹配的 bounds。

```mermaid
flowchart LR
    JSON[normalization_bounds.json] --> LB[load_bounds]
    LB --> NS[normalize_state]
    LB --> NA[normalize / denormalize action]
    HW[硬件物理值] --> NS --> SN[state_norm 给模型]
    PN[pred_norm 模型输出] --> NA --> PHY[物理 action_v2]
```

---

### Q1：`state` 和 `state_norm` 是一回事吗？

**不是。**

| 名称 | 空间 | 形状 | 谁用 |
|------|------|------|------|
| `state_19` | **物理**（米、四元数、弧度） | `(19,)` | 内部组装、与训练标注同构 |
| `state_norm` | **归一化** `[-1,1]` | `(1,1,19)` | **仅模型输入** `VppPolicy` |

流程（`VppInputBuilder.build`）：

```text
arm pose6 + hand q12
  → build_state_19（pose6 转 xyz+quat7，拼 hand12）
  → canonicalize_quat（quat 第 4 分量 >0）
  → bounds.normalize_state
  → torch state_norm
```

**通俗理解**：`state_19` 是「机器人现在什么样」；`state_norm` 是「把同样信息按训练时的尺子压缩成模型习惯的数字」。

---

### Q2：`state_19` 的 19 个数分别是什么？

与训练 `label['states']` 一致：

| 下标 | 含义 | 单位 |
|------|------|------|
| 0–2 | 末端 xyz | 米 |
| 3–6 | 末端姿态四元数 xyzw | 无（单位四元数） |
| 7–18 | 12 个手指关节角 | 弧度 |

**注意**：state 里 arm 用 **四元数 7 维**（xyz+quat），不是 euler6。xArm 读回的是 pose6，`build_state_19` 里会 `pose6_to_xyz_quat7` 转换。

```mermaid
flowchart LR
    POSE6[xArm pose6] --> Q7[xyz + quat 7维]
    HAND[hand q12] --> S19[state_19]
    Q7 --> S19
    S19 --> NORM[state_norm]
```

---

### Q3：`action` 和 `pred_norm` 是一回事吗？

**几乎是一回事，方向相反。**

| 名称 | 方向 | 形状 |
|------|------|------|
| `action_18` / action_v2 | 物理语义（见 Q4） | `(18,)` 或 chunk `(8,18)` |
| `pred_norm` | 模型输出的 **归一化** action | `(1,8,18)` 或 `(8,18)` |

模型 **只输出** `pred_norm`。你要下发真机，必须：

```text
pred_norm → denormalize_bound → 物理 action_v2 → decode（arm 加 anchor）→ hardware_action
```

**绝不能**把 `pred_norm` 直接当米或弧度发给 SDK。

---

### Q4：物理 `action_18`（action_v2）每一维是什么？

与训练 `process_action_xhand_v2` 对称（`real_dataset.py`）：

| 下标 | 物理含义 | 相对/绝对 |
|------|----------|-----------|
| 0–2 | Δx, Δy, Δz | **相对 anchor** 的位移（米） |
| 3–5 | Δrx, Δry, Δrz | **相对 anchor** 的旋转（欧拉，左乘） |
| 6–17 | 12 关节角 | **绝对**（弧度），不相对 anchor |

训练时构造方式（与 deploy decode 互逆）：

```text
anchor = 当前帧 state（第一帧）
delta_xyz = target_xyz - anchor_xyz
rel_rot = anchor_rot^T @ target_rot  → 转成 rel_rpy
hand    = target 的 hand（直接取）
action  = concat(delta_xyz, rel_rpy, hand)   # 18 维
action_scaled = normalize_bound(action, action_01, action_99)
```

**论文模糊点**：不说 arm 相对、hand 绝对；deploy 写错这一点，手会对、臂会飞。

---

### Q5：归一化的是「相对 action」还是「绝对 pose」？

**归一化的是 action_v2 向量本身**（18 维），其中：

- 前 6 维在物理上是 **相对量**（Δ）  
- 后 12 维在物理上是 **绝对关节角**  

归一化 **不改变** 相对/绝对语义，只是把每维线性缩放到 `[-1,1]`。

decode 时（`decode_action_v2_step`）：

```text
a = denormalize(pred_norm)           # 回到物理 action_v2
target_xyz = anchor_xyz + a[0:3]     # 相对 → 绝对平移
target_rot = anchor_rot @ rel_rot(a[3:6])
hand       = a[6:18]                 # 已是绝对
```

---

### Q6：`state_norm` 和 `anchor_pose6` 什么关系？

**同一次读数、两种用途：**

- `state_norm`：整段 19 维（含 hand）归一化后给 **模型作观测**  
- `anchor_pose6`：仅 arm 当前 euler6，给 **decode 作相对基准**（在 EncodeAndDecode 层保存）

它们来自同一 `read_snapshot`，arm 部分描述同一位姿，只是 state 用 quat 表示、anchor 用 euler6。

详见 [EncodeAndDecode.md](./EncodeAndDecode.md#q3state_norm-和-anchor_pose6-什么关系)。

---

### Q7：为什么 `normalize_bound(zeros(18))` 和 `pred_norm=0` 不一样？

归一化是 **按维** 用 `action_01[k]`、`action_99[k]` 做线性映射。

- `pred_norm = 0` → denorm 后得到 **每维的中点**：`(action_01[k] + action_99[k]) / 2`，一般 **不是** 物理零相对  
- `normalize_bound(zeros(18))` → 只有当 `0` 落在该维训练范围内时，才表示「物理上 Δ=0 或关节在 0」

**零相对 arm（不动）** 应对 **物理** `action_18 = zeros(18)` 做 normalize，再送给 decode：

```python
row = normalize_bound(np.zeros(18), bounds.action_min, bounds.action_max)
```

单测：`EncodeAndDecode/tests/test_chunk_decode.py::test_zero_relative_action_arm_equals_anchor`。

```mermaid
flowchart TB
    P0[pred_norm 全 0] --> D0[denorm] --> M0[各维训练中点 非零相对]
    Z18[物理 action 全 0] --> N0[normalize_bound] --> PZ[pred_norm 特殊值]
    PZ --> DZ[denorm] --> Z0[物理全 0 相对]
```

---

### Q8：bounds 文件从哪来？能随便改吗？

来自训练数据统计（如 `step2_prepare_json` → `traindata.json` 的 `state_01/99`、`action_01/99`），拷贝到 `conf/normalization_bounds.json`。

| 情况 | 后果 |
|------|------|
| bounds 与 checkpoint **匹配** | denorm 后物理量在训练分布内，行为正常 |
| bounds **配错** / 用别的任务的 json | 同样 `pred_norm=0.5`，denorm 出离谱米/弧度，**真机危险** |
| 改了 bounds 没重训模型 | 模型仍按旧分布学，新 bounds 只扭曲 decode |

**自检**：`pytest deployv3/tests/test_deployv3.py::test_load_config` 确认文件存在；chunk 往返 `test_chunk_roundtrip_eight_frames`。

---

### Q9：模型看到的 `state_norm` 里 hand 是实时的吗？

**是。** `build_state_19` 用当前 `hand_qpos_12`（弧度）拼进 state，再归一化。

模型据此知道「当前手型」；预测的 `pred_norm[:, 6:18]` 则是「目标手型」的**绝对**关节（归一化空间），不是相对当前手的 Δ。

---

### Q10：归一化后为什么要 `clip` 到 `[-1, 1]`？

训练时超出 1%/99% 分位的值会被截断，避免极端标注拉爆网络。推理时模型输出通常也在 `[-1,1]` 附近；若长期饱和在 ±1，说明分布外或 bounds 不匹配。

---

### Q11：chunk `(8, 18)` 的归一化怎么理解？

8 行 **各自** 是 18 维归一化 action_v2，**共用同一 anchor** 做 arm 相对 decode。

```text
pred_norm[k, :]  → 第 k 个未来控制步的归一化 action
denorm 后        → 第 k 步相对同一 anchor 的 Δarm + 绝对 hand
decode 后        → 第 k 步绝对 pose6 + hand_q12
```

不是「8 帧 state 堆在一起」；**state 只有当前一帧** `state_norm (1,1,19)`。

---

### Q12：utils 里谁负责 encode、谁负责 decode？

| 阶段 | 模块 | 输入 → 输出 |
|------|------|-------------|
| encode state | `bounds.normalize_state` | `state_19` → `state_norm` |
| decode action | `bounds.denormalize_action` + `decode_action_v2_step` | `pred_norm` + anchor → `cmd19` |
| 对外格式 | `action_decoder` / `EncodeAndDecode` | `cmd19` → `pose6` + `hand_q12` → `hardware_action` |

`vppmodel` **不读** bounds 文件；它假定 `state_norm` 已归一化、`pred_norm` 仍在归一化空间。

---

### Q13：和论文/图里的符号怎么对应？

| 论文里模糊的说法 | deployv3 具体名 |
|------------------|-----------------|
| proprio / state | `state_19` → `state_norm` |
| action / predicted action chunk | `pred_norm`（归一化 action_v2） |
| —（通常不写） | `normalization_bounds.json` |
| —（通常不写） | arm 相对 anchor、hand 绝对 |
| visual representation | `rgb_static` / `rgb_gripper` latent（另一路，见 `vae_encode`） |

---

### Q14：一分钟自检口诀

1. **state**：19 维物理 → normalize → `state_norm` 给模型。  
2. **action**：模型吐 `pred_norm` → denorm → 物理 action_v2 → 再加 anchor（仅 arm）→ 绝对指令。  
3. **bounds**：与 checkpoint 同套，勿混用。  
4. **零**：要对物理零做 normalize，不是对 pred 填 0。

命令：

```bash
pytest deployv3/tests/test_deployv3.py::test_bounds_from_json -q
pytest deployv3/EncodeAndDecode/tests/test_chunk_decode.py -q
python -m deployv3.utils.probe
```

---

## traindata2json/

训练数据管线工具（与 deploy 解耦，但同仓库维护）：

| 子目录 | 功能 |
|--------|------|
| `align/` | 多模态帧对齐 |
| `vae/` | 离线 VAE 编码测试 |
| `batch/` | 批处理 CLI |

deploy 真机不依赖此目录运行时可跳过。

---

## 探针

```bash
export PYTHONPATH=<含 deployv3 的父目录>
python -m deployv3.utils.probe
```

---

## 测试

```bash
PYTHONPATH=. python -m pytest deployv3/tests/test_deployv3.py -q
```

含 bounds、decode_action_v2、state 构建等单元测试。

---

## 相关文档

- [EncodeAndDecode.md](./EncodeAndDecode.md) — anchor 与 decode 编排  
- [conf.md](./conf.md) — `normalization_bounds.json`  
- [vppmodel.md](./vppmodel.md)
