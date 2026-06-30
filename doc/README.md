# deployv3 — Video Prediction Policy (VPP) 真机部署文档

> **上游项目**：[roboterax/video-prediction-policy](https://github.com/roboterax/video-prediction-policy)  
> **论文 / 主页**：[Video Prediction Policy: A Generalist Robot Policy with Predictive Visual Representations](https://video-prediction-policy.github.io)  
> **本目录**：`deployv3` 是上述 VPP 仓库在 **xArm + XHand + 双 RealSense** 上的模块化真机 deploy 工具链，已在真实硬件上完成抓取验证。

在 GitHub 上搜索关键词：`video-prediction-policy`、`VPP`、`deployv3`、`step3_deploy_real_xbot`、`xbot deploy`、`xArm XHand RealSense`。

---

## 流程图速览

> 论文把「观测→预测→动作」讲成黑盒；deployv3 把每一步拆成可运行模块。下图是读懂全栈的最短路径。

### 真机总栈（模块依赖）

```mermaid
flowchart TB
    subgraph HW[物理层]
        RS[RealSense D435+D405]
        ARM[xArm]
        HAND[XHand]
    end

    subgraph CONF[conf/]
        YAML[yaml + bounds.json]
    end

    subgraph UTILS[utils/]
        ENC_IN[VppInputBuilder]
        DEC_OUT[VppActionDecoder]
    end

    subgraph CODEC[EncodeAndDecode/]
        E2E[采图·编码·解码·下发]
    end

    subgraph MODEL[vppmodel/]
        VPP[VppPolicy GPU]
    end

    subgraph ORCH[编排入口]
        FWD[vppforward chunk]
        ACT[action step]
    end

    YAML --> ENC_IN & DEC_OUT & VPP & RS & ARM & HAND
    RS & ARM & HAND --> E2E
    E2E --> ENC_IN
    ENC_IN -->|latent+state_norm| VPP
    VPP -->|pred_norm| DEC_OUT
    DEC_OUT --> E2E
    E2E --> ARM & HAND
    FWD --> E2E & VPP
    ACT --> FWD
```

### 两种闭环怎么选（论文最容易混）

```mermaid
flowchart LR
    subgraph CHUNK[Chunk 重规划 — vppforward 推荐]
        C1[采图一次] --> C2[forward_chunk 扩散 8 帧]
        C2 --> C3[decode 共用同一 anchor]
        C3 --> C4[execute 8 步]
        C4 --> C5[下一周期再采图]
    end

    subgraph STEP[Step 逐步 — action/]
        S1[每步采图] --> S2[forward 单步]
        S2 --> S3[decode_step + execute]
        S3 --> S1
    end
```

| | Chunk | Step |
|---|-------|------|
| 上游 API | `step_real` | `step` |
| anchor | 8 帧冻结 | 每步可更新 |
| 入口 | `VppForward.forward_replan` | `RealtimeActionRunner` |

### action_v2 张量语义（论文未写清的部分）

```mermaid
flowchart LR
    subgraph IN[模型输入]
        IMG[D435+D405 → VAE latent]
        ST[state_norm 19维]
        TXT[lang_text]
    end

    subgraph OUT[模型输出 pred_norm]
        ARM_REL["[0:6] arm 相对 anchor"]
        HAND_ABS["[6:18] hand 绝对"]
    end

    subgraph DEC[decode 后 hardware_action]
        POSE6["[:,:6] 绝对 pose6 米+弧度"]
        Q12["[:,6:] 绝对 hand_q12 弧度"]
    end

    ANCHOR[anchor_pose6 重规划瞬间冻结] --> ARM_REL
    IMG & ST & TXT --> VPP[VppPolicy]
    VPP --> OUT
    OUT --> DEC
```

### 真机部署顺序（建议按此排查）

```mermaid
flowchart TD
    A[1. 配 conf/ 权重·IP·serial] --> B[2. realsense.probe]
    B --> C[3. xarm.probe + xhand.probe]
    C --> D[4. vppmodel.probe --load-model]
    D --> E[5. test_integration_hw 完整推理]
    E --> F{要持续抓取?}
    F -->|chunk 执行| G[vppforward --forward-execute]
    F -->|step 循环| H[action --no-dry-run]
```

---

## 与上游仓库的关系

| 上游（video-prediction-policy） | deployv3 对应 |
|--------------------------------|---------------|
| `step3_deploy_real_xbot.py` | `vppforward/` + `action/`（chunk / step 两种闭环） |
| `policy_models/VPP_policy_xbot.py` | `vppmodel/policy_models/`（内嵌，无 Hydra） |
| `policy_conf/VPP_xbot_train.yaml` | `conf/vppmodel.yaml` |
| 训练数据归一化 bounds | `conf/normalization_bounds.json` |
| xArm + XHand + RealSense 硬件栈 | `xarm/`、`xhand/`、`realsense/` |

`deployv3` 不修改上游训练脚本；权重由 `step2_train_action_xbot.py` 训练产出后，放入 `conf/vppmodel.yaml` 所指向的 checkpoint 路径即可推理。

---

## 目录结构

```
deployv3/
├── doc/              ← 本文档集（一目录一 md）
├── conf/             → doc/conf.md
├── EncodeAndDecode/  → doc/EncodeAndDecode.md
├── vppforward/       → doc/vppforward.md
├── vppmodel/         → doc/vppmodel.md
├── action/           → doc/action.md
├── xarm/             → doc/xarm.md
├── xhand/            → doc/xhand.md
├── realsense/        → doc/realsense.md
├── utils/            → doc/utils.md
└── tests/            → doc/tests.md
```

---

## 数据流总览

### Chunk 重规划（推荐，对齐 `step_real`）

```mermaid
flowchart LR
    HW[RealSense + xArm + XHand]
    ENC[VppEncodeDecode]
    POL[VppPolicy.forward_chunk]
    DEC[decode_chunk]
    EX[execute_chunk]

    HW -->|begin_replan_cycle| ENC
    ENC -->|VppModelInput + anchor_pose6| POL
    POL -->|pred_norm 1x8x18| DEC
    DEC -->|hardware_action 8x18| EX
    EX --> HW
```

入口：`VppForward.forward_replan()` / `forward_replan_and_execute()`  
详见 [vppforward.md](./vppforward.md)。

### Step 逐步闭环（对齐 `step`）

```mermaid
sequenceDiagram
    participant Loop as action 控制循环
    participant RS as RealSense
    participant ARM as xArm
    participant HAND as XHand
    participant POL as VppPolicy.forward
    participant DEC as decode_step

    loop 每 control_hz
        Loop->>RS: grab D435+D405
        Loop->>ARM: read_state
        Loop->>POL: encode + forward
        POL-->>Loop: pred_norm + replanned?
        Loop->>DEC: decode_step
        Loop->>ARM: execute_pose6
        Loop->>HAND: execute_q12_rad
    end
```

每控制周期重新采图 → `policy.forward()` → `decode_step` → `execute_step`。  
详见 [action.md](./action.md)。

---

## 快速开始（真机抓取）

### 1. 环境

```bash
cd <含 deployv3 的父目录>   # 例如 vpp/deploy
export PYTHONPATH=.

# Python 依赖（示例）
pip install torch numpy pyyaml omegaconf pillow pyrealsense2
```

- **GPU**：VAE latent 编码 + VPP 扩散推理需要 CUDA  
- **外部 SDK**：`conf/paths.yaml` 配置 xArm-Python-SDK 与 readandact 路径  
- **权重**：checkpoint、SVD VAE、CLIP 路径写在 `conf/vppmodel.yaml`

### 2. 配置硬件

按顺序检查各模块文档：

1. [conf.md](./conf.md) — IP、串口、相机 serial、权重路径  
2. [realsense.md](./realsense.md) — D435 + D405  
3. [xarm.md](./xarm.md) — 机械臂连接与控制模式  
4. [xhand.md](./xhand.md) — RS485 与授权文件  

### 3. 单模块探针

```bash
python -m deployv3.realsense.probe
python -m deployv3.xarm.probe
python -m deployv3.xhand.probe
python -m deployv3.vppmodel.probe --load-model
```

### 4. 一次完整 chunk 推理（真机 + GPU）

```bash
cd deployv3/vppforward/tests
python3 test_integration_hw.py --lang-text "pick the cup"
# 谨慎：仅下发第 1 帧
python3 test_integration_hw.py --execute --lang-text "pick the cup"
```

或使用 Python API：

```python
from deployv3.vppforward import VppForward

fwd = VppForward()
fwd.connect()
try:
    result = fwd.forward_replan_and_execute("pick the cup")
finally:
    fwd.disconnect()
```

### 5. 持续 step 闭环抓取

```bash
python -m deployv3.action --task "pick the cup" --no-dry-run --max-steps 20 --hz 5
```

默认 `dry_run=True`，真机运动须显式 `--no-dry-run`。

---

## action_v2 约定（全链路统一）

| 张量 | 形状 | 含义 |
|------|------|------|
| `state_norm` | `(1,1,19)` | 归一化 proprio；含 arm pose6 + hand q12 |
| `pred_norm` | `(1,8,18)` 或 `(8,18)` | 归一化 action_v2 chunk |
| `anchor_pose6` | `(6,)` | 重规划瞬间 arm 末端 pose6（米+弧度） |
| `hardware_action` | `(8,18)` | **绝对**可执行指令：`[:,:6]` pose6，`[:,6:]` hand_q12 弧度 |

- arm 维度为 **相对 anchor** 的增量（经 bounds denorm 后叠加）  
- hand 维度为 **绝对** 关节角（弧度）  
- decode 必须使用 `begin_replan_cycle` 返回的 `anchor_pose6`，禁止推理后再 `read_state()` 换 anchor  

---

## 文档索引

| 文档 | 模块 |
|------|------|
| [conf.md](./conf.md) | 统一配置加载、yaml 说明 |
| [EncodeAndDecode.md](./EncodeAndDecode.md) | 硬件编解码、anchor 生命周期 |
| [vppmodel.md](./vppmodel.md) | VPP 策略加载与 `forward_chunk` |
| [vppforward.md](./vppforward.md) | chunk 闭环编排 |
| [action.md](./action.md) | step 真机控制循环 |
| [xarm.md](./xarm.md) | xArm 客户端 |
| [xhand.md](./xhand.md) | XHand 客户端 |
| [realsense.md](./realsense.md) | 双相机采集 |
| [utils.md](./utils.md) | 输入构建、action 解码、数据工具 |
| [tests.md](./tests.md) | 单元测试与真机集成测试 |

---

## 许可证与引用

deployv3 随 [video-prediction-policy](https://github.com/roboterax/video-prediction-policy) 生态使用。若在研究中引用 VPP，请参考上游 README 中的 BibTeX。
