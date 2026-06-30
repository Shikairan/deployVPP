# traindata2json 流水线状态与待办

本文档供后续 Agent 完成 **ZMQ 落盘 episode → VPP 训练用原生数据集** 的交接说明。  
三模块 **已解耦实现**（互不 `import`），**无** 一键总入口脚本。

---

## 目标数据形态

最终需对齐 [`video_dataset_instance/xhand/annotation/val/0.json`](../video_dataset_instance/xhand/annotation/val/0.json) 的 **schema**（数值可与样例不同，属独立采集系列）：

| 字段 | 说明 |
|------|------|
| `task` | 固定 `"robot_trajectory_prediction"` |
| `texts` | 任务自然语言描述（从 `{task_dir}/task.txt` 读取，如 `task2/task.txt` → `"move the apple"`） |
| `videos` | 2 路：`0.mp4` = D435 高位，`1.mp4` = D405 腕部（可选，policy `pre_encode=True` 时可不读） |
| `latent_videos` | 2 路 `.pt`：SVD VAE encode 后的 `(T,C,H,W)` |
| `episode_id` | 整数 episode 编号 |
| `video_length` | T，与 `states`/`actions`/latent 帧数一致 |
| `states` | `T × 19`：xyz(3) + quat(4) + hand(12) |
| `actions` | `T × 19`：同上语义（臂=目标位姿，手=command） |

训练索引（滑窗）由仓库内 [`step2_prepare_json.py`](../step2_prepare_json.py) 在 **完整 episode json** 上生成 `train_all.json` / `val_all.json`，本目录 **不负责** step2。

---

## 端到端数据流

```text
ZMQ episode 目录（示例：video_dataset_instance/xhand/ep_20260602_103614/）
  ├── d435_rgb/   timeline.jsonl + images/*.jpg
  ├── d405_rgb/
  ├── arm_right/
  ├── hand_qpos/
  └── action/

  [已完成] align        → align_manifest.jsonl (+ align_meta.json)
  [已完成] euler2quat   → arm7d_state.jsonl, arm7d_action.jsonl
  [已完成] stitch       → proprio.json (T×19 states/actions)
  [已完成] vae          → latent_videos/{split}/{id}/0.pt, 1.pt
  [已完成] pack         → annotation/{split}/{id}.json
  [已完成] batch        → 扫描 rsxarm/task1+task2，顺序调五模块 CLI

  [阶段二·延后] step2   → annotation_all/.../*_all.json（不改 step2_prepare_json.py）
  [阶段二·延后] yaml    → VPP_xhand_train.yaml 归一化常数重算
  [可选] mp4             → videos/.../0.mp4, 1.mp4
```

---

## 一、已完成功能

### 1. `align/` — 时间对齐 + seq 字典

**算法（D435 主时钟）：**

- 以 `d435_rgb/timeline.jsonl` **每一条** 的 `timestamp` 为基准帧；
- 对 `d405_rgb`、`arm_right`、`hand_qpos`、`action` 在各自 timeline 上取 **时间最近邻** `seq`；
- **不拒帧**；manifest 行数 = D435 帧数（示例 episode 约 **T=901**）；
- 相邻行 `t` 间隔 ≈ D435 采样间隔（约 40–50ms），非固定 10Hz。

**输出 `align_manifest.jsonl` 每行示例：**

```json
{
  "frame_k": 1,
  "t": 1780367774.551466,
  "dt_d435_prev": 0.0485,
  "d435_rgb_seq": 4,
  "d405_rgb_seq": 2,
  "arm_right_seq": 8,
  "hand_qpos_seq": 6,
  "action_seq": 6,
  "dt_abs": {"d405_rgb": 0.008, "arm_right": 0.006, ...}
}
```

**CLI：**

```bash
cd video-prediction-policy-main
python -m traindata2json.align.cli \
  --episode-dir video_dataset_instance/xhand/ep_20260602_103614 \
  --output align_manifest.jsonl \
  --meta-output align_meta.json
```

**API：**

```python
from traindata2json.align import align_episode, AlignConfig, write_manifest

rows, meta = align_episode(episode_dir, AlignConfig())
write_manifest(rows, "align_manifest.jsonl", meta=meta, meta_path="align_meta.json")
```

**测试：** `align/tests/test_align.py`（含真实 episode 帧数校验）

---

### 2. `euler2quat/` — 臂 6D → 7D（仅欧拉→四元数）

**输入：** xArm `arm_right` payload 中 6D 位姿 `[x,y,z mm, roll,pitch,yaw °]`  
**输出：** 7D `[x,y,z m, qx,qy,qz,qw]`（scipy 标量在后；`qw<0` 时取反）

| 侧车文件 | 来源字段 |
|----------|----------|
| `arm7d_state.jsonl` | `arm_end_pose` |
| `arm7d_action.jsonl` | `arm_target_pose`（缺失则回退 `arm_end_pose`） |

**每行：**

```json
{"frame_k": 0, "arm_right_seq": 8, "pose7": [0.208, -0.246, 0.178, qx, qy, qz, qw]}
```

**CLI：**

```bash
python -m traindata2json.euler2quat.cli from-manifest \
  --manifest align_manifest.jsonl \
  --episode-dir video_dataset_instance/xhand/ep_20260602_103614 \
  --out-state arm7d_state.jsonl \
  --out-action arm7d_action.jsonl
```

**API：**

```python
from traindata2json.euler2quat import pose6_to_pose7, arm7d_from_manifest, write_arm7d_jsonl, ConvertConfig

state_rows, action_rows = arm7d_from_manifest(manifest_path, episode_dir, config=ConvertConfig())
write_arm7d_jsonl(state_rows, "arm7d_state.jsonl")
write_arm7d_jsonl(action_rows, "arm7d_action.jsonl")
```

**说明：** 不做基座坐标系标定；不做手部归一化。RPY 默认 `euler_order="xyz"`，与 xArm SDK 需后续用真实数据 spot-check。

**测试：** `euler2quat/tests/test_convert.py`

---

### 3. `stitch/` — 拼接 19 维 proprio

**输入：** `align_manifest.jsonl` + `arm7d_*.jsonl` + episode 内 `hand_qpos`/`action` timeline  
**输出：** `proprio.json`

```json
{
  "video_length": T,
  "states": [[7 arm + 12 hand], ...],
  "actions": [[7 arm + 12 hand], ...],
  "frame_k": [0, 1, ...]
}
```

- 臂 7 维来自 `arm7d`（已转 quat）；
- 手 12 维 **原样**：`hand_qpos.right`（state）、`action.right`（action），单位未改（读回多为度，command 多为 0–1 归一化）。

**CLI：**

```bash
python -m traindata2json.stitch.cli \
  --manifest align_manifest.jsonl \
  --episode-dir video_dataset_instance/xhand/ep_20260602_103614 \
  --arm7d-state arm7d_state.jsonl \
  --arm7d-action arm7d_action.jsonl \
  --output proprio.json
```

**API：**

```python
from traindata2json.stitch import stitch_proprio, write_proprio

proprio = stitch_proprio(manifest_path, episode_dir, arm7d_state_path, arm7d_action_path)
write_proprio(proprio, "proprio.json")
```

**测试：** `stitch/tests/test_stitch.py`

---

### 4. `vae/` — JPG → latent (T,4,32,32)

D435 裁 `[0:720,0:720]` → resize 256；D405 上下 pad 280px → 1280×1280 → resize 256。  
模型：`/home/data/vpp/model_huggingface/svdxhand`，`AutoencoderKLTemporalDecoder`。

**CLI：**

```bash
/root/miniconda3/envs/rsl/bin/python -m traindata2json.vae.cli from-manifest \
  --manifest align_manifest.jsonl \
  --episode-dir /path/to/ep_* \
  --out-dir /home/data/vpp/xhandtraindata/latent_videos/val/0 \
  --device cuda
```

**测试：** `vae/tests/test_vae.py`

---

### 5. `pack/` — 组装 annotation json

**输入：** `proprio.json`、latent 目录、`task.txt`（texts）、`episode_id`、数据集根目录。  
**输出：** `/home/data/vpp/xhandtraindata/annotation/{split}/{id}.json`  
**校验：** `len(states)==len(actions)==video_length==latent.shape[0]`；输出无 `frame_k` 字段。

**CLI：**

```bash
python -m traindata2json.pack.cli from-proprio \
  --proprio proprio.json \
  --latent-dir /home/data/vpp/xhandtraindata/latent_videos/val/0 \
  --task-dir /home/data/rsxarm/task2 \
  --episode-id 0 --split val \
  --dataset-root /home/data/vpp/xhandtraindata
```

**测试：** `pack/tests/test_pack.py`

---

### 6. `batch/` — 多 episode 批处理

- 扫描 `/home/data/rsxarm/task1`、`task2` 下含 `d435_rgb/timeline.jsonl` 的 `ep_*`（约 374 条；`zmq_pull` 无 `task.txt` 不纳入）；
- 每 episode 顺序 subprocess：align → euler2quat → stitch → vae → pack；
- `episode_id` 自动分配；`texts` 从上级 `task.txt` 读取；
- 已处理 episode 记入 `episode_registry.jsonl`，`run-all` 自动跳过；
- 失败写入 `batch_failures.log`，摘要 `batch_summary.json`。

**CLI（全局参数在子命令前）：**

```bash
/root/miniconda3/envs/rsl/bin/python -m traindata2json.batch.cli \
  --dataset-root /home/data/vpp/xhandtraindata --split val --device cuda \
  run-all
```

**试点：** `task2/ep_20260602_165514` → `annotation/val/0.json`，T=436，`texts: ["move the apple"]`。

---

### 7. 五模块串联验证命令（示例 episode）

```bash
cd video-prediction-policy-main

python -m traindata2json.align.cli \
  --episode-dir video_dataset_instance/xhand/ep_20260602_103614 \
  --output /tmp/align_manifest.jsonl

python -m traindata2json.euler2quat.cli from-manifest \
  --manifest /tmp/align_manifest.jsonl \
  --episode-dir video_dataset_instance/xhand/ep_20260602_103614 \
  --out-state /tmp/arm7d_state.jsonl \
  --out-action /tmp/arm7d_action.jsonl

python -m traindata2json.stitch.cli \
  --manifest /tmp/align_manifest.jsonl \
  --episode-dir video_dataset_instance/xhand/ep_20260602_103614 \
  --arm7d-state /tmp/arm7d_state.jsonl \
  --arm7d-action /tmp/arm7d_action.jsonl \
  --output /tmp/proprio.json

python -m pytest traindata2json/align/tests traindata2json/euler2quat/tests traindata2json/stitch/tests -q
```

---

## 二、待完成功能（阶段二 · 延后）

> **阶段一（P0–P1）已完成：** vae、pack、batch；数据集根目录 `/home/data/vpp/xhandtraindata`。  
> 以下 **不要** 在本阶段修改 `step2_prepare_json.py` 与 `VPP_xhand_train.yaml`。

### 优先级 P1 — 训练接入（数据齐后执行）

#### 1. `step2_prepare_json.py` 适配

- 修改 `data_root`、`dataset_name`、输出 `annotation_all/.../val_all.json`；
- 在本系列数据上 **重算** `state_01/99`、`action_01/99`（勿照搬旧 `VPP_xhand_train.yaml` 常数）；
- `sequence_interval` 等与 [`policy_conf/VPP_xhand_train.yaml`](../policy_conf/VPP_xhand_train.yaml) 对齐。

#### 2. Policy / SVD 路径配置

- `pretrained_model_path` → `/home/data/model_huggingface/svdxhand`（或对应 checkpoint）；
- `data_json_path` / `data_root_path` 指向新数据集根目录。

---

### 优先级 P2 — 可选增强

| 项 | 说明 |
|----|------|
| MP4 导出 | 按 manifest 顺序写 `videos/.../0.mp4`、`1.mp4`，fps 可用 `1/median(dt_d435)` ≈ 20–22 |
| 手部归一化 | 独立模块或 stitch 后处理；`hand_qpos`（度）与 `action`（0–1）单位不一致，训练前需统一策略 |
| RPY 标定验证 | 对比 xArm 文档与 `pose6_to_pose7` 输出；必要时调整 `euler_order` 或加固定外参 |
| `convert_meta.json` | 记录 euler2quat / align 参数便于复现 |
| 质检报告 | `dt_abs` 分位数、重复 `arm_right_seq` 比例、latent 与 proprio 长度检查 |
| 一键编排脚本 | 用户曾要求模块解耦；若需要可加 `run_episode.sh` 顺序调用 CLI，**不要**三模块互相 import |

---

## 三、源数据约定（ZMQ pull）

参考 [`ep_20260602_103614/STREAM_STARTUP.md`](../video_dataset_instance/xhand/ep_20260602_103614/STREAM_STARTUP.md)。

| 目录 | 含义 |
|------|------|
| `d435_rgb` | 高位相机 ~22Hz，`images/{seq:06d}.jpg` |
| `d405_rgb` | 腕部相机 |
| `arm_right` | `arm_end_pose`（state）、`arm_target_pose`（action），mm + RPY° |
| `hand_qpos` | `payload.right` 读回，多为度 |
| `action` | `payload.right` retarget command，多为 0–1 |

**右手单臂 19 维**；无 `arm_left`。与样例 `val/0.json` **不是同一次采集**，数值范围不必一致。

---

## 四、模块边界（请勿破坏）

| 模块 | 只做 | 不做 |
|------|------|------|
| `align` | D435 主钟 + seq 字典 | 图像、VAE、欧拉、拼接 |
| `euler2quat` | 臂 6D→7D | 时间对齐、手部、读 stitch |
| `stitch` | arm7d + hand → 19 维 | 四元数转换、VAE |
| `vae` | JPG→latent | proprio、对齐 |
| `pack` | 写完整 json | step2 滑窗 |
| `batch` | 编排五模块 CLI | 业务逻辑实现 |

---

## 五、依赖与环境

| 范围 | 包 |
|------|-----|
| align / euler2quat / stitch / pack | `numpy`, `scipy`, `pytest` |
| vae / batch | `torch`, `diffusers`, `Pillow`（建议 `rsl` conda） |

---

## 六、相关仓库文件索引

| 文件 | 用途 |
|------|------|
| [`README.md`](README.md) | 六模块 CLI/API 简表 |
| `/home/data/vpp/xhandtraindata/` | 阶段一产出数据集根目录 |
| [`step1_prepare_latent.py`](../step1_prepare_latent.py) | VAE 预处理参考（HDF5 版） |
| [`step2_prepare_json.py`](../step2_prepare_json.py) | 训练索引滑窗 |
| [`policy_models/datasets/real_dataset.py`](../policy_models/datasets/real_dataset.py) | 读 latent + annotation 训练 |
| [`model_huggingface/svdxhand/vae/`](../../model_huggingface/svdxhand/vae/) | 微调 VAE 权重 |

---

## 七、建议后续 Agent 执行顺序

**阶段一（已完成 / 进行中）：**

1. ~~五模块单条试点~~（`task2/ep_20260602_165514` → `val/0`）。  
2. ~~`batch run-all`~~ 处理 `rsxarm/task1+task2` 全部 episode（失败记入 `batch_failures.log`）。

**阶段二（延后）：**

3. 跑 **step2**，更新 yaml 归一化常数。  
4. 用 `Dataset_policy` 加载 1 条 sample 做冒烟测试。

---

*文档版本：阶段一 pack+batch 落地后更新。数据集根：`/home/data/vpp/xhandtraindata`。*
