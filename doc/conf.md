# conf — deployv3 统一配置

`conf/` 是 **Video Prediction Policy (VPP)** 真机 deploy 的唯一配置入口。所有模块通过 `deployv3.conf.loader.load_config()` 读取，无需 Hydra。

上游仓库：[roboterax/video-prediction-policy](https://github.com/roboterax/video-prediction-policy)

---

## 流程图速览

### 配置如何流入各模块

```mermaid
flowchart TD
    ROOT[conf/ 目录] --> LOAD[load_config]
    LOAD --> CFG[DeployV3Config]

    CFG --> P1[paths.yaml → sys.path SDK]
    CFG --> P2[vppmodel.yaml → checkpoint/VAE/CLIP]
    CFG --> P3[xarm.yaml → robot_ip 控制模式]
    CFG --> P4[xhand.yaml → RS485 授权]
    CFG --> P5[realsense.yaml → serial 分辨率]
    CFG --> P6[utils.yaml → 图像·bounds·z裁剪]
    CFG --> P7[normalization_bounds.json]

    P2 --> vppmodel[vppmodel/]
    P6 & P7 --> utils[utils/]
    P3 --> xarm[xarm/]
    P4 --> xhand[xhand/]
    P5 --> realsense[realsense/]
    utils & xarm & xhand & realsense --> codec[EncodeAndDecode/]
    vppmodel & codec --> forward[vppforward/ action/]
```

### 首次部署检查流

```mermaid
flowchart LR
    A[paths.yaml 外部 SDK] --> B[vppmodel.yaml 三份权重存在]
    B --> C[bounds 与 checkpoint 同 run]
    C --> D[realsense serial]
    D --> E[xarm IP 可达]
    E --> F[xhand 串口+授权]
    F --> G[单模块 probe 全绿]
```

---

## 加载方式

```python
from deployv3.conf.loader import load_config, clear_config_cache

cfg = load_config()                          # 默认 conf/
cfg = load_config("/path/to/custom/conf")    # 自定义目录
```

环境变量：

| 变量 | 作用 |
|------|------|
| `DEPLOYV3_CONF_ROOT` | 指向备用 `conf/` 根目录 |

```bash
export DEPLOYV3_CONF_ROOT=/path/to/my/conf
```

`load_config()` 会校验 `normalization_bounds.json` 存在且键完整。

---

## 文件一览

| 文件 | 说明 |
|------|------|
| `paths.yaml` | xArm SDK、readandact 外部路径 |
| `vppmodel.yaml` | VPP checkpoint、VAE、CLIP、扩散超参 |
| `normalization_bounds.json` | state/action 归一化上下界（与训练一致） |
| `xarm.yaml` | 机械臂 IP、控制模式、z 下限 |
| `xhand.yaml` | 灵巧手 RS485、授权、角度单位 |
| `realsense.yaml` | D435/D405 序列号与分辨率 |
| `utils.yaml` | 图像预处理、bounds 路径、z 裁剪 |
| `auth_info.json` / `key.dat` | XHand 授权（与 `xhand.yaml` 同级） |

---

## paths.yaml

```yaml
external_libs:
  xarm_sdk_root: ../xarm-hand-3.26/xArm-Python-SDK-master
  xhand_readandact_root: ../xarm-hand-3.26/readandact
```

- 支持**绝对路径**或**相对 deployv3 根目录**的路径  
- `xarm-hand-3.26` 不打包进 deployv3，需在本机单独安装  
- `ensure_sys_paths()` 会将上述目录加入 `sys.path`

---

## vppmodel.yaml

与上游 `policy_conf/VPP_xbot_train.yaml` 推理相关字段对齐：

```yaml
device: cuda:0
checkpoint: ../checkpoints/0008284_0.057337.pt
vae_path: ../model_huggingface/svdxhand3
clip_path: ../model_huggingface/clip-32
act_seq_len: 8
obs_seq_len: 1
model:
  action_dim: 18
  proprio_dim: 19
  # ... 扩散 / Former 超参
```

`DeployV3Config` 属性：

| 属性 | 解析规则 |
|------|----------|
| `checkpoint_path` | 相对路径 → `deployv3/` 根 |
| `vae_path` / `clip_path` | 同上 |
| `bounds_path` | 来自 `utils.yaml` → `bounds_file` |

**部署前检查**：三个权重路径在磁盘上均存在，且 checkpoint 与训练时 `action_dim=18`、`act_seq_len=8` 一致。

---

## normalization_bounds.json

训练阶段由 `step2_prepare_json.py` / 数据集统计产出；deploy 必须与**同一 checkpoint 训练 run** 的 bounds 配对。

```json
{
  "state_01": [...],   // 19 维
  "state_99": [...],
  "action_01": [...],  // 18 维
  "action_99": [...]
}
```

错误 bounds 会导致 decode 后 arm/hand 指令严重偏离，真机危险。

---

## xarm.yaml

```yaml
robot_ip: "192.168.1.198"
control_mode: position   # servo | position
servo_mode: 1
position_mode: 0
min_arm_z_m: 0.1
position_radius: 10
position_speed: 100
position_mvacc: 2000
```

| `control_mode` | SDK | 适用场景 |
|----------------|-----|----------|
| `servo` | `set_servo_cartesian` | 高频流式，chunk 连续执行 |
| `position` | `set_position(wait=False)` | 点位非阻塞 |

详见 [xarm.md](./xarm.md)。

---

## xhand.yaml

- `hand_id` / `side`：与 readandact 一致（如 `hand_a`、`right`）  
- `state_degrees: true`：读回硬件为度，client 内转弧度  
- `cmd_degrees: false`：下发经 `transform_data`，关节为弧度  
- `hands_count.hand_a`：RS485 串口、`auth_info.json`、`key.dat` 路径  

详见 [xhand.md](./xhand.md)。

---

## realsense.yaml

```yaml
d435_serial: "244222070184"   # 第三人称 / static
d405_serial: "409122273503"   # 腕部 / gripper
width: 1280
height: 720
fps: 30
```

用 `python -m deployv3.realsense.probe` 或 `realsense/tests/test_realsense_hw.py` 枚举本机 serial。

---

## utils.yaml

```yaml
bounds_file: normalization_bounds.json
image_mode: latent          # VAE latent 输入（与训练一致）
d405_flip_180: false
d405_pad_top_bottom: 280
output_size: 256
min_z_mm: 100.0             # decode 后 z 裁剪下限
```

---

## 探针

```bash
cd <PYTHONPATH 含 deployv3 的目录>
python -m deployv3.conf.loader
python -m pytest deployv3/tests/test_deployv3.py -q
```

---

## 相关文档

- [vppmodel.md](./vppmodel.md) — 权重加载  
- [utils.md](./utils.md) — bounds 与图像预处理  
- [README.md](./README.md) — 总览
