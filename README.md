# deployv3 模块化真机 deploy

## 结构

```
deployv3/
├── conf/          # 配置（paths.yaml、vppmodel.yaml、xhand.yaml 等）
├── models/        # checkpoint、VAE、CLIP 权重
├── xarm/          # XArmClient
├── xhand/         # XHandClient
├── realsense/     # RealSenseDualCamera
├── vppmodel/      # VppPolicy（直接加载 VPP_Policy，无 Hydra）
└── utils/         # VppInputBuilder + VppActionDecoder + traindata2json
```

**xarm-hand-3.26**（xArm SDK、readandact）不打包进 deployv3，在 `conf/paths.yaml` 中配置本机安装路径。XHand 授权文件 `auth_info.json` / `key.dat` 放在 `conf/`（与 `xhand.yaml` 同级）。策略网络代码已内置于 `vppmodel/policy_models/`。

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
| `paths.yaml` | 外部库路径：`xarm_sdk_root` / `xhand_readandact_root` 指向本机 xarm-hand 安装目录 |
| `utils/traindata2json/` | VAE 编码等数据工具（已内置于 deployv3） |
| `vppmodel.yaml` | 策略 checkpoint、VAE/CLIP 路径、模型超参 |
| `normalization_bounds.json` | state/action 归一化上下界（`utils.yaml` → `bounds_file`） |
| `xarm.yaml` / `xhand.yaml` / `realsense.yaml` / `utils.yaml` | 各模块参数（`xhand.yaml` 含 RS485/授权与客户端 side/角度单位） |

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
