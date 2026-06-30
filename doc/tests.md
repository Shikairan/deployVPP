# tests — deployv3 测试与真机验收

本文档汇总 `deployv3` 各目录测试及 **Video Prediction Policy (VPP)** 真机集成验收流程。

上游：[roboterax/video-prediction-policy](https://github.com/roboterax/video-prediction-policy)

---

## 流程图速览

### 测试金字塔（从易到难）

```mermaid
flowchart BT
    L1[单元测试 tests/ EncodeAndDecode/ mock] --> L2[单设备 probe 相机·臂·手]
    L2 --> L3[vppmodel --load-model GPU]
    L3 --> L4[test_integration_hw 完整推理]
    L4 --> L5[--execute 或 action --no-dry-run 真机抓取]

    style L4 fill:#e8f5e9
    style L5 fill:#fff3e0
```

### 推荐验收路径（已在真机抓取验证）

```mermaid
flowchart TD
    A[pytest 无硬件全绿] --> B[realsense.probe]
    B --> C[xarm.probe + xhand.probe]
    C --> D[vppmodel.probe --load-model]
    D --> E[test_integration_hw.py 推理 only]
    E --> F{确认轨迹安全?}
    F -->|是| G[--execute 1帧 或 action 真机]
    F -->|否| H[调 bounds/anchor/指令 再测]
```

### 命令与层级对照

```mermaid
flowchart LR
    subgraph NO_HW[无需硬件]
        T1[test_runner.py mock]
        T2[probe --mock]
    end
    subgraph HW[需真机+GPU]
        T3[test_integration_hw]
        T4[run_action_hw]
    end
    NO_HW --> HW
```

---

## 运行约定

```bash
cd <含 deployv3 包的父目录>   # 例如 vpp/deploy
export PYTHONPATH=.
```

---

## 测试分层

| 层级 | 目录 | 硬件 | GPU | 说明 |
|------|------|------|-----|------|
| 配置 / utils | `tests/` | 否 | 否 | bounds、decode、config |
| 编解码 | `EncodeAndDecode/tests/` | 否 | 否 | anchor、chunk decode |
| 编排 | `vppforward/tests/` | 否* | 否* | mock 调用顺序 |
| 相机 | `realsense/tests/` | 可选 | 否 | mock + `test_realsense_hw` |
| xArm / xHand | 各模块 `probe` | 是 | 否 | 单设备连通 |
| **完整 VPP 推理** | `vppforward/tests/test_integration_hw.py` | **是** | **是** | 相机+臂+手+模型 |
| step 闭环 | `action/tests/` | 可选 | 是 | mock + `run_action_hw` |

\* `test_runner.py` 无硬件；`test_integration_hw.py` 需真机。

---

## 单元测试（CI / 日常）

```bash
# 核心
pytest deployv3/tests/ -q

# 编解码
pytest deployv3/EncodeAndDecode/tests/ -q

# vppforward mock
pytest deployv3/vppforward/tests/test_runner.py -q

# action mock
cd deployv3/action/tests && python3 test_runner_mock.py

# 一次性全跑（无真机）
pytest deployv3/tests/ deployv3/EncodeAndDecode/tests/ deployv3/vppforward/tests/test_runner.py -q
```

---

## 单设备硬件探针

按依赖顺序执行：

```bash
python -m deployv3.realsense.probe
python -m deployv3.xarm.probe
python -m deployv3.xhand.probe
python -m deployv3.vppmodel.probe --load-model
python -m deployv3.EncodeAndDecode.probe --dry-run
```

---

## 完整 chunk 推理（真机验收，推荐）

**已在 xArm + XHand 真机完成抓取验证的推荐路径。**

```bash
cd deployv3/vppforward/tests

# 推理 only：采图 → VPP forward_chunk → decode → 打印 hardware_action (8,18)
python3 test_integration_hw.py --lang-text "pick the cup"

# 推理 + 下发第 1 帧（谨慎）
python3 test_integration_hw.py --execute --lang-text "pick the cup"

# 保存结果
python3 test_integration_hw.py --save-npy /tmp/hw_action.npy
```

### pytest 方式

```bash
RUN_VPPFORWARD_HW=1 pytest deployv3/vppforward/tests/test_integration_hw.py -v -s

# 含真机下发
RUN_VPPFORWARD_HW=1 RUN_VPPFORWARD_EXECUTE=1 \
  pytest deployv3/vppforward/tests/test_integration_hw.py -v -s -k execute
```

### 环境变量

| 变量 | 说明 |
|------|------|
| `VPPFORWARD_LANG_TEXT` | 语言指令（默认 `pick the object`） |
| `RUN_VPPFORWARD_HW` | pytest 启用真机用例 |
| `RUN_VPPFORWARD_EXECUTE` | pytest 启用 `--execute` 用例 |

### 前置检查（自动）

- CUDA 可用  
- `cfg.checkpoint_path` 存在  
- `realsense.yaml` 中 D435/D405 serial 已配置  

### 通过标准

- `pred_norm` shape `(1, 8, 18)`，数值 finite  
- `chunk.hardware_action` shape `(8, 18)`  
- `chunk.anchor_pose6` 与 `replan.anchor_pose6` 一致  
- 打印 8 帧绝对 pose6 + hand_q12  

---

## step 闭环真机测试

```bash
cd deployv3/action/tests
python3 run_action_hw.py --task "pick the cup" --max-steps 3
python3 run_action_hw.py --no-dry-run --max-steps 8 --hz 5
```

或 CLI：

```bash
python -m deployv3.action --task "pick the cup" --max-steps 5          # dry-run
python -m deployv3.action --no-dry-run --max-steps 20 --hz 5           # 真机
```

---

## RealSense 硬件脚本

```bash
cd deployv3/realsense/tests
python3 test_realsense_hw.py --list
python3 test_realsense_hw.py --dual
```

---

## mock 探针（无 GPU）

```bash
python -m deployv3.vppforward.probe --mock --lang-text "pick"
```

验证编排与真实 `decode_chunk`，不加载 VPP 权重。

---

## 故障排查

| 失败点 | 检查 |
|--------|------|
| `No module named 'omegaconf'` | 仅真机/GPU 路径需要；mock 测试不需要 |
| checkpoint 不存在 | `conf/vppmodel.yaml` 路径、权重是否拷贝到 deployv3 |
| CUDA | `nvidia-smi`、torch.cuda.is_available() |
| 相机 | serial、USB、`realsense.probe` |
| xArm | IP、急停、模式 |
| XHand | 串口权限、`auth_info.json` |
| decode 异常 | `normalization_bounds.json` 是否与 checkpoint 匹配 |

---

## 相关文档

- [vppforward.md](./vppforward.md)  
- [action.md](./action.md)  
- [README.md](./README.md)
