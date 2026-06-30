# deployv3 模块化真机 deploy

## 结构

```
deployv3/
├── conf/          # 统一配置中心（路径、bounds、硬件、模型）
├── xarm/          # XArmClient
├── xhand/         # XHandClient
├── realsense/     # RealSenseDualCamera
├── vppmodel/      # VppPolicy
└── utils/         # VppInputBuilder + VppActionDecoder
```

## 配置加载

所有功能模块通过 `deployv3.conf.loader.load_config()` 读取配置：

```python
from deployv3.conf.loader import load_config
from deployv3.xarm.client import XArmClient

cfg = load_config()
client = XArmClient(config=cfg)
```

环境变量 `DEPLOYV3_CONF_ROOT` 可指向备用 conf 目录。

### conf 文件

| 文件 | 说明 |
|------|------|
| `paths.yaml` | 外部库根目录（SDK、policy_models、traindata2json） |
| `vppmodel.yaml` | 策略 checkpoint、Hydra 配置、VAE/CLIP 路径 |
| `normalization_bounds.json` | state/action 归一化（`sync_bounds.sh` 从 traindata.json 同步） |
| `xarm.yaml` / `xhand.yaml` / `realsense.yaml` / `vppmodel.yaml` / `utils.yaml` | 各模块参数 |

同步 bounds：

```bash
bash deploy/deployv3/conf/sync_bounds.sh
```

## action_v2 语义

- chunk 内 arm xyz/旋转：相对**锚点 state_19**（重规划时刻冻结）
- hand 12 维：每帧**绝对**关节角
- 解码：`VppActionDecoder.decode_step(action_norm, anchor_state_19)`

## xArm 控制模式

`conf/xarm.yaml` 中 `control_mode`：

| 值 | SDK 调用 | 说明 |
|----|----------|------|
| `servo` | `set_servo_cartesian` | 伺服流式，配合 `servo_mode: 1` |
| `position` | `set_position(..., wait=False)` | 非阻塞点位，配合 `position_mode: 0`；可设 `position_radius` |

输入均为 **euler6**：`[x,y,z]` 米 + `[rx,ry,rz]` 弧度（`execute_pose6`）。

## 探针

```bash
cd /home/data/vpp/deploy
export PYTHONPATH=.

python -m deployv3.conf.loader  # 见 tests
python -m deployv3.utils.probe
python -m deployv3.vppmodel.probe
python -m deployv3.xarm.probe      # 需真机
python -m deployv3.xhand.probe     # 需真机
python -m deployv3.realsense.probe  # 需相机 serial
```

## 测试

```bash
cd /home/data/vpp/deploy
PYTHONPATH=. python -m pytest deployv3/tests/ -q
```
