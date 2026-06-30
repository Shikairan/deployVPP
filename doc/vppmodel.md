# vppmodel — Video Prediction Policy 推理模块

`vppmodel/` 加载 [roboterax/video-prediction-policy](https://github.com/roboterax/video-prediction-policy) 的 **VPP_Policy**（xbot 变体：`VPP_policy_xbot.py`），提供无 Hydra 的真机推理 API。

策略网络代码内置于 `vppmodel/policy_models/`，与上游 `policy_models/` 对齐。

---

## 流程图速览

### VppPolicy 在 deploy 里的位置（黑盒拆开）

```mermaid
flowchart TB
    subgraph OBS[观测 dict 送入 GPU]
        L1[rgb_static latent 1×1×4×32×32]
        L2[rgb_gripper latent]
        L3[state_norm 1×1×19]
        L4[lang_text → CLIP]
    end

    subgraph NET[VPP_Policy_xbot]
        VF[Video Former + 扩散]
        VF -->|DDIM 采样| ACT[pred action chunk]
    end

    OBS --> NET
    ACT --> OUT[pred_norm 1×8×18 仍在 bounds 空间]
```

latent 由 `utils.VppInputBuilder` 在 CPU/GPU 侧预先算好；**vppmodel 不负责采图**。

### forward_chunk vs forward（两种 API）

```mermaid
flowchart TB
    subgraph CHUNK[forward_chunk — vppforward 用]
        C1[每次全量扩散] --> C2[step_real]
        C2 --> C3[输出 8 帧 pred_norm]
        C3 --> C4[不推进 rollout 计数器]
    end

    subgraph STEP[forward — action 用]
        S1[单步 step] --> S2[输出 1 帧 pred]
        S2 --> S3[rollout 计数 +1]
        S3 --> S4{计数 % 8 == 0?}
        S4 -->|是| S5[replanned=True 内部重规划]
        S4 -->|否| S6[复用缓存 chunk 下一帧]
    end
```

论文里的「multistep」在真机上就对应这两条路径；deployv3 把它们分到不同入口，避免混用。

### 权重加载链

```mermaid
flowchart LR
    YAML[conf/vppmodel.yaml] --> LOAD[loader.load_vpp_policy]
    CKPT[checkpoint .pt] --> LOAD
    LOAD --> POL[VppPolicy 实例]
    POL --> CUDA[cuda:0 推理]
```

---

## 与上游的对应

| 上游 | deployv3 |
|------|----------|
| `step3_deploy_real_xbot.py` + Hydra | `VppPolicy` + `conf/vppmodel.yaml` |
| `VPP_policy_xbot.py` | `policy_models/VPP_policy_xbot.py` |
| `model.step(obs, goal)` | `VppPolicy.forward()` |
| `model.step_real(obs, goal)` | `VppPolicy.forward_chunk()` |
| `policy_conf/VPP_xbot_train.yaml` | `conf/vppmodel.yaml` |

---

## 加载

```python
from deployv3.conf.loader import load_config
from deployv3.vppmodel.policy import VppPolicy

cfg = load_config()
policy = VppPolicy(config=cfg)  # 初始化即加载 GPU 权重
```

`loader.py` 使用 `OmegaConf` 构造与训练一致的 model config，从 `cfg.checkpoint_path` 加载权重。

**依赖**：`torch`、`omegaconf`、有效 checkpoint / VAE / CLIP 路径。

---

## API

### `forward_chunk`（deploy 主路径）

```python
pred = policy.forward_chunk(
    rgb_static,    # (1,1,4,32,32) latent
    rgb_gripper,   # (1,1,4,32,32) latent
    state_norm,    # (1,1,19)
    lang_text,     # str
)
# pred: np.ndarray, shape (1, 8, 18), bounds 归一化 action_v2
```

内部调用 `model.step_real()`，每次全量 chunk 扩散，不更新 `rollout_step_counter`（与 chunk 重规划语义一致）。

### `forward`（step 模式，见 action/）

```python
pred, replanned = policy.forward(
    rgb_static, rgb_gripper, state_norm, lang_text,
    fresh=False,
)
# pred: (18,) 或 (1,18)；replanned: 是否在本步触发内部重规划
```

### `reset_rollout`

```python
policy.reset_rollout()  # rollout_step_counter = 0
```

---

## 观测格式

与训练 / 上游 deploy 一致：

| 键 | 形状 | 说明 |
|----|------|------|
| `rgb_obs.rgb_static` | latent `(1,1,4,32,32)` | D435 经 VAE |
| `rgb_obs.rgb_gripper` | latent `(1,1,4,32,32)` | D405 经 VAE |
| `state_obs` | `(1,1,19)` | 归一化 proprio |
| `goal.lang_text` | `str` | 语言指令 |

latent 编码由 `utils.VppInputBuilder` 完成，不在 `vppmodel` 内。

---

## 超参（conf/vppmodel.yaml）

| 字段 | 典型值 | 说明 |
|------|--------|------|
| `act_seq_len` | 8 | chunk 长度 |
| `obs_seq_len` | 1 | 观测历史 |
| `model.action_dim` | 18 | action_v2 |
| `model.proprio_dim` | 19 | state |
| `device` | `cuda:0` | 推理设备 |

---

## 探针

```bash
export PYTHONPATH=<含 deployv3 的父目录>

# 仅打印路径
python -m deployv3.vppmodel.probe

# 加载模型 + mock tensor forward
python -m deployv3.vppmodel.probe --load-model
```

---

## 已知限制

1. `VppPolicy.__init__` 即占用 GPU 显存加载权重  
2. 底层 `eval_forward` 可能含 `print` 调试输出（上游代码）  
3. checkpoint 必须与 `normalization_bounds.json`、VAE、CLIP 版本匹配  

---

## 相关文档

- [conf.md](./conf.md) — `vppmodel.yaml`  
- [utils.md](./utils.md) — 输入 latent 构建  
- [vppforward.md](./vppforward.md) — chunk 闭环  
- [action.md](./action.md) — step 闭环
