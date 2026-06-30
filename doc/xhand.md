# xhand — XHand 灵巧手客户端

`xhand/` 封装 [readandact](https://github.com/roboterax/video-prediction-policy) 生态下的 **XHand RS485 直控**，供 VPP 真机 deploy 读写 12 维关节并下发 `transform_data`。

配置：`conf/xhand.yaml`、`conf/auth_info.json`、`conf/key.dat`。

**后人必读**：[transform_data 问答实录](#transform_data-问答实录)（论文不写、示教 ZMQ 与直控 RS485 之间的大坑）。

---

## 流程图速览

### 读状态（硬件度 → deploy 弧度）

```mermaid
flowchart LR
    RS485[RS485 read_hand_state] --> RAW[12 维 硬件值]
    RAW --> DEG{state_degrees?}
    DEG -->|true| RAD[÷180×π → 弧度]
    DEG -->|false| RAD
    RAD --> ST[XHandState.hand_qpos_12]
    ST --> SN[state_norm 后 12 维]
```

### 下发（deploy 弧度 → transform_data）

```mermaid
flowchart LR
    DEC[decode hand_q12 弧度] --> PREP[prepare_transform_data]
    PREP --> TD[transform_data 示教同构]
    TD --> SEND[send_transform_data readandact]
    SEND --> RS485[RS485 硬件]
```

**禁止**跳过 `prepare_transform_data` 直接发关节列表。

### 与 arm 语义差异（论文易混）

```mermaid
flowchart TB
    PRED[pred_norm 18维] --> ARM["[0:6] 相对 anchor 增量"]
    PRED --> HAND["[6:18] 绝对关节"]
    ARM --> DEC_A[denorm + 加 anchor]
    HAND --> DEC_H[denorm 即绝对弧度]
    DEC_A --> XA[xArm execute_pose6]
    DEC_H --> XH[XHand execute_q12_rad]
```

---


## 类 `XHandClient`

```python
from deployv3.xhand.client import XHandClient

hand = XHandClient()
hand.connect()
state = hand.read_state()
print(state.hand_qpos_12)  # 12 维，弧度
hand.execute_q12_rad([...])  # 弧度 → transform_data → send
hand.disconnect()
```

### `XHandState`

- `hand_qpos_12`：`List[float]`，12 关节角（**弧度**，client 内统一）

---

## 角度单位约定

| 方向 | 配置 | 行为 |
|------|------|------|
| 读回 | `state_degrees: true` | 硬件为度 → client 转弧度 |
| 下发 | `cmd_degrees: false` | `transform_data` 内为弧度（与 ZMQ `action.right` 一致） |

**禁止**跳过 `prepare_transform_data` 直接发原始关节列表。

---

## 连接与授权

`xhand.yaml` 中 `hands_count.hand_a`：

```yaml
use_hand_a: true
hand_a:
  hand_id: 0
  use_rs485: true
  rs485_serial_port: "/dev/ttyUSB0"
  rs485_baud_rate: 3000000
  auth_info_file_path: "auth_info.json"
  key_file_path: "key.dat"
```

- `auth_info.json`、`key.dat` 放在 `conf/`（与 yaml 同级）  
- `materialize_xhand_config` 解析相对路径  
- 直控模式：`connect_vision_pro: false`，不依赖 Quest / Vision Pro  

---

## transform 管线

```text
hand_q12 (rad)
  → prepare_transform_data / build_transform_data
  → send_transform_data (readandact)
```

实现：`xhand/transform.py`、`xhand/config_util.py`。

---

## transform_data 问答实录

> VPP 论文只写「12-DoF hand」或 proprio 里几个关节，**从不写** 真机下发要包成什么字典、用度还是弧度、左右手键名是什么。  
> readandact / 示教链路里真正吃的是 **`transform_data`**，不是 `List[float]`。  
> deployv3 在 `XHandClient` 里强制：**弧度 q12 → prepare_transform_data → send_transform_data**。

### 先建立心智模型：三种「手数据」别混

```mermaid
flowchart TB
    subgraph READ[读状态 read_state]
        HW1[RS485 硬件] --> DEG[常为角度 度]
        DEG --> RAD1[state_degrees=true → client 转弧度]
        RAD1 --> ST[hand_qpos_12 弧度 给 state_norm]
    end

    subgraph VPP[VPP decode]
        PN[pred_norm 6:18] --> DEN[denorm]
        DEN --> Q12[hand_q12 绝对弧度]
    end

    subgraph SEND[下发 execute_q12_rad]
        Q12 --> PREP[prepare_transform_data]
        PREP --> TD["transform_data dict"]
        TD --> SEND2[send_hand_command]
        SEND2 --> HW2[RS485]
    end
```

| 名字 | 类型 | 单位（deployv3 默认） |
|------|------|------------------------|
| `read_state().hand_qpos_12` | `List[float]` ×12 | **弧度**（client 已换算） |
| `transform_data["right"]` | `List[float]` ×12 | **弧度**（`cmd_degrees: false`） |
| `send_hand_command` 入参 | `Dict` | 见下节结构，**不是** 12 维 list |

**最大坑**：读用度、存弧度、下发 `transform_data` 里仍用弧度——但很多人以为「硬件用度所以下发也要度」，一拧就握拳或拧飞。

---

### Q1：`transform_data` 长什么样？

**答**：与示教 ZMQ / `send_data_xhand` **同构** 的字典（`transform.py`）：

```python
{
    "left": None,           # 未使用侧必须为 None
    "right": [q0, q1, ..., q11]   # 12 个 float；side=right 时
}
```

或 `left` 有 12 个数、`right` 为 `None`（`side: left`）。

**错误示例**（readandact 不吃）：

```python
send_hand_command(node, [0.1] * 12)              # ✗ 裸列表
send_hand_command(node, {"q": [0.1] * 12})       # ✗ 键名错
send_hand_command(node, {"left": [...], "right": [...]})  # ✗ 双侧同时填
```

**正确**：

```python
td = client.prepare_transform_data(q12_rad)
client.send_transform_data(td)
# 或一步到位
client.execute_q12_rad(q12_rad)
```

---

### Q2：为什么非要套一层字典？不能直接 `send_hand_command(node, q12)`？

**答**：readandact / `xhand_tele_ops` 沿示教架构设计，假设数据来自 **Vision Pro / Quest 遥操作** 或 ZMQ，格式是：

```text
action = { "left": None|12 floats, "right": None|12 floats }
```

RS485 直控只是复用同一条 `send_hand_command` 通路。deployv3 **不修改** readandact，所以在 `xhand/transform.py` 里把策略输出的 12 维弧度 **包装成示教同构**。

论文完全跳过这一层；你自己写 deploy 时若跳过，表现为：**连接成功、send 无报错但手不动**，或 SDK 内部拒收。

---

### Q3：`side` 和 `hand_id` 有什么区别？

**答**：两个不同命名空间，**都要配对**。

| 配置项 | 示例 | 作用 |
|--------|------|------|
| `hand_id` | `hand_a` | `read_hand_state(node, hand_id)`：哪只手硬件 |
| `side` | `right` | `transform_data` 里用 `"right"` 键还是 `"left"` 键 |

```yaml
# conf/xhand.yaml
hand_id: hand_a
side: right
```

**坑**：

- `side: right` 却把 12 个数塞进 `transform_data["left"]` → 手不动或错手  
- `hand_id` 与 `hands_count.hand_a` RS485 端口不对应 → 读不到 / 写不对设备  

`hand_id` / `side` / `state_degrees` / `cmd_degrees` 在 `materialize_xhand_config` 时会**剥离**，不传给 readandact yaml（deploy 专用键）。

---

### Q4：读用度、下发用弧度——到底谁用度谁用弧度？

**答**（deployv3 **默认**，与训练 ZMQ `action.right` 对齐）：

| 方向 | yaml | 行为 |
|------|------|------|
| **读** | `state_degrees: true` | 硬件返回 **度** → `read_state` 内 `math.radians` → 上层一律 **弧度** |
| **写** | `cmd_degrees: false` | `transform_data` 内 12 个数保持 **弧度**，不 `math.degrees` |

```mermaid
flowchart LR
    R[read 硬件度] -->|× π/180| SR[state 弧度]
    SQ[decode hand_q12 弧度] --> TD[transform_data 弧度]
    TD --> SEND[send_hand_command]
```

**若设 `cmd_degrees: true`**：`prepare_transform_data` 会把弧度转成度再塞进 `transform_data`。  
仅当你的 readandact / 固件路径**明确要求度**时才开；**VPP xbot 训练 action 为弧度时，应保持 `false`**。

单测：`test_prepare_transform_data_cmd_degrees_converts` 验证 true 时会 `degrees(0.1)`。

**自检**：timeline 里 `action.right` 典型值在 **±π 量级**（见 `test_action_timeline_is_radians_not_degrees`），不是 0–360。

---

### Q5：我把 `read_state` 读到的数原样塞进 `transform_data` 行不行？

**答**：若 `state_degrees: true`，`read_state` 已是 **弧度**；`cmd_degrees: false` 时 **可以原样下发**（保持当前姿态）。

但若你绕过了 client、从别处拿到 **度** 的 12 个数再 `build_transform_data`，而 `cmd_degrees: false`，等于把度当弧度发 → 手指几乎不动或微动（数值太小）。

反之：把弧度当度发（或 `cmd_degrees: true` 又传度）→ 大幅过冲。

**口诀**：**进入 `prepare_transform_data` 的永远是策略/state 用的那套弧度**；度只出现在 RS485 读回的裸硬件层。

---

### Q6：VPP 预测的 `hand_q12` 怎么进 `transform_data`？

**答**：闭环路径（论文不写）：

```text
pred_norm[:, 6:18]
  → denormalize（utils）
  → 绝对关节弧度 hand_q12
  → EncodeAndDecode.execute_step / execute_chunk
  → XHandClient.execute_q12_rad
  → prepare_transform_data
  → send_transform_data
```

注意 hand 是 **绝对** 目标角，不是相对当前 `read_state` 的 Δ（与 arm 相对 anchor 不同）。见 [utils.md](./utils.md#q4物理-action_18action_v2每一维是什么)。

---

### Q7：`prepare_transform_data` vs `build_transform_data` vs `execute_q12_rad`？

| API | 谁用 | 做什么 |
|-----|------|--------|
| `build_transform_data(q12, side=...)` | 低层 / 测试 | 已知侧别，打包 dict |
| `joints_to_transform_data` | 内部 | 可选 `degrees` 换算 + `build_transform_data` |
| `prepare_transform_data(q12)` | **推荐** | 读 conf 的 `side`、`cmd_degrees` |
| `send_transform_data(td)` | 已有 dict 时 | 只下发 |
| `execute_q12_rad(q12)` | **闭环** | 上两者合并 |

不要在外部重复 `degrees` 换算后又设 `cmd_degrees: true`（双重量纲）。

---

### Q8：常见现象 → 可能原因

| 现象 | 优先怀疑 |
|------|----------|
| 手完全不动 | 裸 list 下发；`transform_data` 键名错；`side` 与 `hand_id` 不配对 |
| 手微动、几乎握不紧 | **度当弧度** 下发（数值小一个数量级） |
| 手猛拧、过冲 | **弧度当度**；或 `cmd_degrees` 与数据单位不一致 |
| 读数正常、send 无错但不跟预测 | bounds decode 错；或 send 了错误侧 `left`/`right` |
| 只有一只手应动，另一只也动 | 双侧都非 `None` |
| 连接失败 / 授权错 | `auth_info.json` / `key.dat` 路径；与 RS485 无关 transform，但常一起排 |

---

### Q9：和示教 ZMQ / timeline 回放怎么对齐？

示教录制的 `timeline.jsonl` 里 `payload.right` 已是 **弧度**（与 `action.right` 一致）。回放脚本：

```bash
cd deployv3/xhand/tests
python3 replay_xhand_timeline.py --dry-run   # 先看 transform_data 打印
python3 replay_xhand_timeline.py             # 真机
```

流程与 deploy 一致：`prepare_transform_data` → `send_transform_data`。  
若 VPP deploy 的手势与示教回放一致、与策略不一致，问题在 **模型/bounds**；若示教回放也不对，先查 **transform_data 单位与 side**。

---

### Q10：能不能绕过 `transform_data` 调更低层 API？

**答**：deployv3 **故意不暴露**「直写 RS485 12 寄存器」接口，统一走 readandact 的 `send_hand_command(transform_data)`，保证与训练数据采集一致。

若你 fork readandact 改了协议，也要同步改 `xhand/transform.py`，否则训练和 deploy 动作空间不一致。

---

### Q11：`control_paras` 是什么？

`send_transform_data(..., control_paras=None)` 可传 readandact 的控制参数（刚度、速度等）。deployv3 默认 **None**（固件默认）。抓取调参时再查 readandact 文档；论文无此概念。

---

### Q12：与 `state_norm` 里 hand 维的关系

- **观测**：`read_state` → 弧度 → 进 `state_19[7:19]` → `state_norm`  
- **动作**：`pred_norm[6:18]` → denorm → **目标** 绝对角 → `transform_data`  

二者单位在 deploy 内都是 **弧度**；**不要**把 `state_norm` 归一化值直接塞进 `transform_data`（那是 `[-1,1]` 模型空间，不是关节角）。

---

### Q13：推荐起步配置（直控 RS485）

```yaml
hand_id: hand_a
side: right
state_degrees: true    # 读：度 → 弧度
cmd_degrees: false     # 写：transform_data 用弧度
```

```python
client.connect()
q = [0.1] * 12  # 弧度
client.execute_q12_rad(q)
```

验证：

```bash
python -m deployv3.xhand.probe
pytest deployv3/tests/test_deployv3.py::test_prepare_transform_data_wraps_rad_to_dict -q
pytest deployv3/xhand/tests/test_timeline_replay.py -q
```

---

### Q14：自检口诀

1. **下发永远是 dict**，`left`/`right` 二选一非 `None`。  
2. **`prepare_transform_data` 入口是弧度**（与 VPP decode 一致）。  
3. **读回度、写入弧度**（默认 yaml）；勿把读到的度直接当弧度 send。  
4. **`side` 与 conf 一致**，别塞错键。  
5. **别把 state_norm 当关节角下发**。

相关实现：`xhand/client.py`、`xhand/transform.py`；编排入口：`EncodeAndDecode.execute_step`。

---

## 探针

```bash
export PYTHONPATH=<含 deployv3 的父目录>
python -m deployv3.xhand.probe
```

需 RS485 连接、授权有效。

---

## 在 VPP action 中的语义

- 模型 `pred_norm[:, 6:18]`：**绝对** hand 关节（归一化 bounds 内）  
- decode 后 `hand_q12`：绝对弧度，直接 `execute_q12_rad`  
- 与 arm 相对 anchor 的语义不同，见 [README.md](./README.md#action_v2-约定全链路统一)  

---

## 相关文档

- [conf.md](./conf.md)  
- [EncodeAndDecode.md](./EncodeAndDecode.md)  
- [utils.md](./utils.md)
