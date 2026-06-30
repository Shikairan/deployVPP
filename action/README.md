# deployv3/action

真机 **step 闭环**：每控制周期采集 RealSense + xArm + XHand → VPP 单步推理 → decode → 下发。

实现**仅**位于本目录；硬件与编解码通过 `VppForward` / `EncodeAndDecode` import，不修改其它模块。

## 数据流

```text
read_snapshot → encode → policy.forward (step)
  → [replanned] reset_anchor
  → decode_step → execute_step (xArm pose6 + XHand transform_data)
```

模型每 `act_seq_len`（默认 8）步内部重规划一次；每步仍重新采图读 state。

## 运行

```bash
cd <含 deployv3 包的父目录>
export PYTHONPATH=.

# 默认 dry-run，5 步
python -m deployv3.action --task "pick the cup" --max-steps 5

# 真机下发
python -m deployv3.action --task "pick the cup" --no-dry-run --max-steps 20 --hz 5
```

或在 `action/tests/` 下：

```bash
cd deployv3/action/tests
python3 run_action_hw.py --task "pick the cup" --max-steps 3
python3 run_action_hw.py --no-dry-run --max-steps 8
```

## 参数

| 参数 | 说明 |
|------|------|
| `--task` / `--lang-text` | 语言指令 |
| `--hz` | 控制频率（默认 5） |
| `--max-steps` | 步数上限；省略则 Ctrl+C 结束 |
| `--dry-run` / `--no-dry-run` | 默认不下发 |
| `--save-d405 DIR` | 可选保存 D405 图像 |
| `--conf-root` | 指定 conf 目录 |

## 安全

- 默认 `dry_run=True`；真机运动须显式 `--no-dry-run`
- 执行经 `EncodeAndDecode.execute_step`（z 下限裁剪 + XHand `transform_data`）
- `Ctrl+C` 会 `disconnect()` 释放相机与机械臂/手

## 测试

```bash
cd deployv3/action/tests
python3 test_runner_mock.py
```
