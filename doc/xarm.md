# xarm — xArm 真机客户端

`xarm/` 为 [Video Prediction Policy (VPP)](https://github.com/roboterax/video-prediction-policy) deployv3 的 **UFACTORY xArm** 封装：读末端 pose、非阻塞运动下发。

配置：`conf/xarm.yaml`、`conf/paths.yaml`（SDK 路径）。

**后人必读**：[伺服 vs 点位控制问答实录](#伺服-vs-点位控制问答实录)（论文完全不写的 xArm 下发层大坑）。

---

## 流程图速览

### 读状态 vs 下发指令

```mermaid
flowchart LR
    subgraph READ[read_state 观测]
        SDK1[XArmAPI.get_position] --> CV1[SDK→VPP euler6 米+弧度]
        CV1 --> ST[XArmState.arm_end_pose_6]
        ST --> ANCH[作 anchor_pose6 来源]
    end

    subgraph WRITE[execute_pose6 执行]
        POSE[decode 后 pose6] --> CLIP[min_z 裁剪]
        CLIP --> CV2[VPP→SDK 格式]
        CV2 --> MODE{control_mode}
        MODE -->|servo| SVC[set_servo_cartesian]
        MODE -->|position| POS[set_position wait=False]
    end
```

### 控制模式选择

```mermaid
flowchart TD
    CFG[xarm.yaml control_mode] --> Q{模式?}
    Q -->|servo| A[高频流式 chunk 连续执行]
    Q -->|position| B[点位非阻塞 抓取常用]
    A --> SDK1[servo_mode: 1]
    B --> SDK2[position_mode: 0 + speed/radius]
```

### 在 VPP 闭环中的位置

```mermaid
flowchart TB
    ENC[EncodeAndDecode] -->|read_snapshot| XR[XArmClient.read_state]
    ENC -->|execute_step| XE[XArmClient.execute_pose6]
    XR -->|arm_end_pose_6| STATE[state_norm + anchor]
    XE -->|非阻塞| ROBOT[真实 xArm]
```

---

## 类 `XArmClient`

```python
from deployv3.xarm.client import XArmClient

client = XArmClient()
client.connect()
state = client.read_state()
print(state.arm_end_pose_6)  # [x,y,z,rx,ry,rz] 米 + 弧度
client.execute_pose6([...])  # 非阻塞下发
client.disconnect()
```

### `XArmState`

- `arm_end_pose_6`：`List[float]`，6 维 euler（VPP 约定：米 + 弧度）  
- `arm_qpos_7`：可选关节角（弧度）

---

## 控制模式

由 `conf/xarm.yaml` → `control_mode` 决定：

| 模式 | SDK | 说明 |
|------|-----|------|
| `servo` | `set_servo_cartesian` | 伺服流式；`servo_mode: 1` |
| `position` | `set_position(..., wait=False)` | 点位非阻塞；`position_mode: 0` |

真机抓取常用 `position` 或 `servo`，按现场调 `position_speed`、`position_radius` 等。

- `min_arm_z_m`：下发前裁剪（与 `utils.min_z_mm` 配合）  
- `codec.execute_step` 另经 `clip_delta` 做 **z 下限**保护  

---

## 伺服 vs 点位控制问答实录

> VPP 论文只谈「预测 action / trajectory」，**从不写** 真机上该用 `set_servo_cartesian` 还是 `set_position`、该多少 Hz、会不会堵车。  
> 这是 deploy 层最大硬件坑之一：模型输出对了，臂也可能抖、卡、追不上、或越跑越偏。  
> deployv3 在 `XArmClient.execute_pose6` 里封装两种模式，由 `conf/xarm.yaml` 切换。

### 先建立心智模型：两种完全不同的「下发哲学」

```mermaid
flowchart TB
    subgraph SERVO[servo 伺服流式]
        S1[高频小步 典型 20~125Hz]
        S2[set_servo_cartesian]
        S3[控制器跟踪笛卡尔目标]
        S1 --> S2 --> S3
    end

    subgraph POS[position 点位运动]
        P1[较低频路点 典型 5~20Hz]
        P2[set_position wait=False]
        P3[控制器内部规划一段轨迹]
        P1 --> P2 --> P3
    end

    POL[VPP decode 出 pose6 路点] --> CHOOSE{control_mode}
    CHOOSE -->|servo| SERVO
    CHOOSE -->|position| POS
```

| | **servo** | **position** |
|---|-----------|--------------|
| SDK API | `set_servo_cartesian` | `set_position(..., wait=False)` |
| `connect()` 时 `set_mode` | `servo_mode`（通常 **1**） | `position_mode`（通常 **0**） |
| 本质 | 「下一瞬间目标位姿」，靠**高频率**连成轨迹 | 「去这个点」，臂自己**规划**一段运动 |
| 典型控制频率 | **≥20 Hz**，常用 50~125 Hz | **5~20 Hz** 可工作 |
| deployv3 默认 chunk `hz` | 5 Hz → **往往太慢** | 5 Hz → **真机抓取常用** |
| 额外参数 | 几乎无 | `speed` `mvacc` `radius` |

**一句话**：servo 像「每帧把手腕推到哪」；position 像「每隔一会儿命令去下一个站点」。

---

### Q1：论文不说，那我到底该选哪个？

**答：看你怎么执行 VPP 的 8 帧 chunk。**

```mermaid
flowchart TD
    Q[你的 execute_chunk / action 控制频率?]
    Q -->|约 5~10 Hz| P[position 推荐]
    Q -->|≥20 Hz 且稳定定时| S[servo 可考虑]
    Q -->|只有 5 Hz 却开 servo| BAD[常见翻车：抖、停、追不上]
```

deployv3 现状：

- `EncodeAndDecode.execute_chunk` 默认 **`hz=5.0`**（每 200ms 一帧）  
- `conf/xarm.yaml` 当前示例为 **`control_mode: position`**  

这与「低频路点 + 控制器内插」匹配，也是我们在 **xArm + XHand 真机抓取** 上验证过的组合。

若坚持用 servo，通常要把执行频率提高到 **≥20 Hz**，或在上层做插值密集刷 `set_servo_cartesian`（见 Q8）。

---

### Q2：`connect()` 时发生了什么？为什么模式不能乱切？

**答**：`connect()` 顺序（`client.py`）：

```text
XArmAPI(ip) → motion_enable(True) → set_mode(servo_mode 或 position_mode) → set_state(0)
```

- **模式在连接时设一次**；运行中改 yaml 不生效，除非 `disconnect()` 后重连。  
- `set_state(0)` 进入 ready 运动态；漏做常见报错：指令不接受。  
- `execute_pose6` **不会**每次调用再 `set_mode`。

**坑**：手动用示教器或别的脚本把臂切成 mode 7/其他，再跑 deploy，可能和 `set_servo_cartesian` / `set_position` 不匹配 → 静默失败或偶发急停。

---

### Q3：`set_servo_cartesian` 详细是什么？

**答**：

- 输入：SDK 格式 **mm + 度** 的 6D 位姿（deploy 内由 `vpp_rpy6_to_sdk_pose` 从米+弧度转换）。  
- 语义：**下一个伺服周期的笛卡尔目标**，不是「慢慢规划走过去」。  
- 期望调用方以 **固定高频率** 连续调用，相邻目标间距要小、时间要匀。  

**在 5 Hz 下用 servo 会怎样？**

```text
t=0   下发目标 A
t=200ms  下发目标 B（臂可能还在抖向 A）
t=400ms  下发目标 C
...
```

低频 + 大步长 → 跟踪误差大、运动不连贯、有时像「一卡一卡」。这不是 VPP 预测错了，是**执行层频率与 API 语义不匹配**。

---

### Q4：`set_position(wait=False)` 详细是什么？

**答**：

```python
set_position(x, y, z, roll, pitch, yaw,
             radius=..., speed=..., mvacc=...,
             wait=False, is_radian=False)
```

| 参数 | 含义 | 调参提示 |
|------|------|----------|
| `wait=False` | **非阻塞**；立刻返回，不等到位 | deploy **必须** False，否则 `execute_chunk` 8 帧会堵死 |
| `radius` | 交融半径（mm），路径拐角平滑 | 太小：顿挫；太大：偏离预测轨迹 |
| `speed` | 运动速度（mm/s 量级，依固件） | 太快：冲；太慢：跟不上任务节奏 |
| `mvacc` | 加速度 | 与 speed 一起调顺滑度 |
| `is_radian=False` | SDK 用**度** | deploy 已在 codec 里 `math.degrees` |

**position 模式下的直觉**：每次 `execute_pose6` 触发控制器**重新规划一小段**到目标点；`hz=5` 表示每 200ms 换一个目标，由固件在两点间插值。

**坑**：

1. **`wait=True`**：第 1 帧堵到到位才发第 2 帧 → chunk 语义全毁。  
2. **上一条还没走完又发下一条**：指令队列叠加，轨迹与 `hardware_action` 时间轴对不上。  
3. **`radius/speed` 与训练示教差异大**：同样 `pred_norm`，看起来「风格」不像训练分布。

---

### Q5：deployv3 内部单位到底是什么？

**答**：分层约定（论文从不写）：

| 层 | 单位 |
|----|------|
| VPP / `hardware_action` / `anchor_pose6` | xyz **米**，rpy **弧度** |
| `XArmClient` 边界 `codec` | SDK **毫米 + 度** |
| `read_state` | 读 SDK → 转成米+弧度再给上层 |

**坑**：自己直接调 `XArmAPI.set_position` 时忘了换算，或 `is_radian` 传错，臂会飞到离谱位姿。

---

### Q6：和 VPP chunk 8 帧、`hz=5` 怎么配合？

```mermaid
sequenceDiagram
    participant DEC as decode_chunk
    participant EX as execute_chunk
    participant ARM as XArmClient

    Note over DEC: 一次得到 8 个绝对 pose6
    loop t=0..7 每 200ms
        EX->>ARM: execute_pose6(pose6[t])
        alt position 模式
            ARM->>ARM: set_position 非阻塞 内部插值
        else servo 模式
            ARM->>ARM: set_servo_cartesian 应用 200ms 才一次 易翻车
        end
    end
```

- **8 帧 = 8 个路点**，不是 8 次重新推理。  
- 默认 8×200ms ≈ **1.6 s** 执行完一个 chunk。  
- position：通常可接受。  
- servo：除非你把 `ForwardConfig.control_hz` / `execute_chunk(hz=...)` 提到 **20+**，否则不推荐。

---

### Q7：`servo_mode` / `position_mode` 数字是什么？

**答**：传给 `XArmAPI.set_mode()` 的固件模式号，**不是** deploy 自己的枚举。

| yaml 键 | 典型值 | 何时用 |
|---------|--------|--------|
| `servo_mode` | `1` | `control_mode: servo` 时 |
| `position_mode` | `0` | `control_mode: position` 时 |

不同 xArm 固件版本文档可能略有差异；以 UFACTORY SDK 文档为准。改错 mode → `set_servo_cartesian` 或 `set_position` 返回非 0。

---

### Q8：我想用 servo，deployv3 要改什么？

**答** checklist：

1. `conf/xarm.yaml` → `control_mode: servo`  
2. `execute_chunk(hz=50)` 或 `action` 循环 `control_hz≥20`（视臂型与负载）  
3. 确认相邻帧 `pose6` 间距不要过大（decode 已有限 z；无 xy 步长限制）  
4. `disconnect` 后重连，确保 `set_mode(1)` 生效  
5. 先空载慢速，再抓取  

**未做**：deployv3 **没有**内置「5Hz 路点 → 50Hz servo 插值器」；需要自己在 `action/` 或外层加插值。

---

### Q9：常见现象 → 可能原因

| 现象 | 优先怀疑 |
|------|----------|
| 臂几乎不动 / 偶发跳一下 | 5Hz + **servo**；或 `wait=True` 堵死 |
| 轨迹抖、嗡嗡响 | servo 频率低或目标跳变大 |
| 越跑越偏、与预测不符 | position 叠加指令；或 **anchor/decode** 错了（先查 EncodeAndDecode） |
| `set_position` 返回 warning | 奇异位姿、超速、急停、碰撞保护 |
| 只有 z 被「顶住」 | `min_arm_z_m` / `clip_delta` z 下限（故意安全） |
| 改了 yaml 没效果 | 未重连；进程仍用旧 `XArmClient` |

---

### Q10：训练数据采集用什么模式？deploy 必须一致吗？

**答**：论文/数据集 **一般不标注** 采集时是 servo 还是 position、多少 Hz。

实践建议：

- deploy 的 **路点间距 + 时间间隔** 尽量接近示教时人类/脚本的操作节奏。  
- 若训练是「慢速点位示教」，deploy 用 **position + 5~10Hz** 往往更稳。  
- 若训练是高频遥操作流，deploy 应 **servo + 高频**，否则分布偏移。

这不是 VPP 网络能自动弥补的——属于 **embodiment / control interface** 问题。

---

### Q11：能不能同一程序里两种模式混用？

**答**：`XArmClient` **一次连接一种** `control_mode`。混用需要：

```text
disconnect → 改 control_mode → connect（重新 set_mode）
```

不要在未 `set_mode` 的情况下对同一次连接交替调两个 API。

---

### Q12：和 `read_state` / anchor 的关系

**答**：控制模式 **不改变** 读位姿方式；`get_position` 始终用于 `anchor_pose6` 与 `state_norm`。

但要注意：

- **position** 模式下，`read_snapshot` 时刻的臂位置与几帧后执行完的目标之间，有控制器滞后。  
- **servo** 低频时，`read_state` 与「你以为的发送目标」偏差更大。  

所以 chunk 模式强调：**anchor 在 `begin_replan_cycle` 冻结**，执行期不要再拿新 `read_state` 当 decode anchor（见 [EncodeAndDecode.md](./EncodeAndDecode.md)）。

---

### Q13：推荐起步配置（真机抓取）

```yaml
# conf/xarm.yaml
robot_ip: "192.168.1.198"
control_mode: position
position_mode: 0
min_arm_z_m: 0.1
position_radius: 10
position_speed: 100
position_mvacc: 2000
```

```python
# 执行侧
enc.execute_chunk(chunk, hz=5.0, max_frames=8)
# 或 vppforward ForwardConfig(control_hz=5.0)
```

验证：

```bash
python -m deployv3.xarm.probe          # 能读 pose6
# 小步 dry-run 后再 --execute
```

---

### Q14：自检口诀（下发层）

1. **先确认 mode**：position 配低频，servo 配高频。  
2. **`wait=False`**：chunk 循环生命线。  
3. **单位在 codec 边界**：上层米+弧度，SDK mm+度。  
4. **改 yaml 要重连**。  
5. **轨迹不对先查 decode/anchor，再查 control_mode/hz**。

相关单测：`deployv3/tests/test_deployv3.py` 中 `test_xarm_execute_pose6_servo_mode` / `test_xarm_execute_pose6_position_mode`。

---

## 坐标与 codec

- deploy 内部统一 **VPP euler6**：`[x,y,z]` 米 + `[rx,ry,rz]` 弧度  
- `xarm/codec.py` 负责 SDK 四元数 / RPY 与 VPP 约定互转  

---

## 探针

```bash
export PYTHONPATH=<含 deployv3 的父目录>
python -m deployv3.xarm.probe
```

需真机在线、`robot_ip` 可达。

---

## 配置示例

```yaml
robot_ip: "192.168.1.198"
control_mode: position
min_arm_z_m: 0.1
position_radius: 10
position_speed: 100
position_mvacc: 2000
```

---

## 在闭环中的位置

```text
EncodeAndDecode.read_snapshot() → XArmClient.read_state()
EncodeAndDecode.execute_step()  → XArmClient.execute_pose6()
```

anchor_pose6 取自 `read_state()` 的 `arm_end_pose_6`，在 chunk 周期内冻结。

---

## 相关文档

- [conf.md](./conf.md)  
- [EncodeAndDecode.md](./EncodeAndDecode.md)  
- [README.md](./README.md)
