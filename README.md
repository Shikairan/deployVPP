# deployv3 — Video Prediction Policy (VPP) 真机部署

> 上游项目：[roboterax/video-prediction-policy](https://github.com/roboterax/video-prediction-policy)  
> **完整文档**：[doc/README.md](doc/README.md)（按目录分篇，含真机抓取快速开始）

## 结构

```
deployv3/
├── doc/           # VPP 真机 deploy 完整文档（GitHub 可搜 video-prediction-policy deployv3）
├── conf/          # 配置（paths.yaml、vppmodel.yaml、xhand.yaml 等）
├── models/        # checkpoint、VAE、CLIP 权重
├── EncodeAndDecode/  # 硬件编解码 + pred_norm→hardware_action（见该目录 README）
├── vppforward/    # VPP 闭环编排：采集→推理→decode→execute（见 doc/vppforward.md）
├── action/        # step 逐步真机闭环（见 doc/action.md）
├── xarm/          # XArmClient
├── xhand/         # XHandClient
├── realsense/     # RealSenseDualCamera
├── vppmodel/      # VppPolicy（直接加载 VPP_Policy，无 Hydra）
└── utils/         # VppInputBuilder + VppActionDecoder + traindata2json
```

**xarm-hand-3.26**（xArm SDK、readandact）不打包进 deployv3，在 `conf/paths.yaml` 中配置本机安装路径。XHand 授权文件 `auth_info.json` / `key.dat` 放在 `conf/`（与 `xhand.yaml` 同级）。策略网络代码已内置于 `vppmodel/policy_models/`。

## 文档

| 文档 | 内容 |
|------|------|
| [doc/README.md](doc/README.md) | 总览、与上游 VPP 关系、真机快速开始（含流程图） |
| [doc/vppforward.md](doc/vppforward.md) | chunk 闭环（推荐） |
| [doc/action.md](doc/action.md) | step 闭环 |
| [doc/tests.md](doc/tests.md) | 单元测试与真机集成验收 |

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

## action_v2 与 EncodeAndDecode

- 模型输出 `pred_norm (8,18)`：bounds 归一化 action_v2（arm 相对 anchor，hand 绝对）
- **重规划周期**：`begin_replan_cycle` 冻结 `anchor_pose6`，与 `state_norm` 同源；执行 8 步期间 anchor 不变
- 解码输出 `hardware_action (8,18)`：`[:,:6]` 绝对 pose6，`[:,6:]` 绝对 hand_q12
- 入口：`from deployv3.EncodeAndDecode import VppEncodeDecode`

底层原语仍在 `utils`：`VppInputBuilder`、`VppActionDecoder.decode_step`（编排见 `EncodeAndDecode/`）

## vppforward 闭环

```python
from deployv3.vppforward import VppForward

fwd = VppForward()
fwd.connect()
try:
    result = fwd.forward_replan_and_execute("pick the cup")
    # result.chunk.arm_pose6, result.chunk.hand_q12
finally:
    fwd.disconnect()
```

一次 `forward_replan`：`begin_replan_cycle` → `forward_chunk` → `decode_chunk`（anchor 来自 ctx，禁止推理后再 read_state）。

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
python -m deployv3.EncodeAndDecode.probe --decode-chunk
python -m deployv3.vppforward.probe --mock --lang-text "pick"
```

## 测试

```bash
cd /home/data/vpp/deploy
PYTHONPATH=. python -m pytest deployv3/tests/ deployv3/EncodeAndDecode/tests/ deployv3/vppforward/tests/ -q
```
