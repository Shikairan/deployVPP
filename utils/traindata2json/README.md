# traindata2json

将 ZMQ pull 落盘 episode（`*/timeline.jsonl`）转为 policy 可用的训练数据。子模块 **解耦**（互不 import），各阶段有独立 CLI；并提供 **一键总入口**。

## 一键启动（推荐）

两个位置参数：**原始数据目录**（与 `rsxarm/task2` 同结构）、**输出目录**（与 `xhandtraindata` 同结构）。

```bash
cd video-prediction-policy-main

# 建议使用带 torch/CUDA 的环境（如 rsl）
/root/miniconda3/envs/rsl/bin/python -m traindata2json \
  /home/data/rsxarm/task2 \
  /home/data/vpp/xhandtraindata
```

仅列出可处理 episode、不实际跑：

```bash
python -m traindata2json /home/data/rsxarm/task2 /home/data/vpp/xhandtraindata --dry-run
```

每次运行**默认清空输出目录**，`episode_id` 从 0 递增。train/val：`index % 50 == 4` → val（与 `step1_prepare_latent.py` 一致，约 2% val）。  
质检：若 `states` 手部 12 维（索引 7–18）**全程为 0**，记 `batch_failures.log` 并删除该条 `annotation`/`latent`。

常用可选参数：`--device cuda`、`--frame-stride 2 --frame-offset 1`、`--no-clear-output`（增量模式，不清空）。

## 数据流

```text
rsxarm/{task1,task2}/ep_*/  (ZMQ 落盘)
    → align        → align_manifest.jsonl
    → euler2quat   → arm7d_state.jsonl, arm7d_action.jsonl
    → stitch       → proprio.json
    → vae          → latent_videos/{split}/{id}/0.pt, 1.pt
    → pack         → annotation/{split}/{id}.json
```

**批量编排**（`batch` 模块顺序调用上述 CLI，见下文第 5、6 节）：

```text
/home/data/vpp/xhandtraindata/
  annotation/val/{id}.json
  latent_videos/val/{id}/0.pt, 1.pt
  episode_registry.jsonl   # 已处理 episode，run-all 自动跳过
  batch_summary.json
  batch_failures.log
```

`texts[0]` 从 episode 上级目录的 `task.txt` 读取（如 `rsxarm/task2/task.txt` → `"move the apple"`）。  
每次运行清空输出目录后 `episode_id` 从 0 递增；train/val 按 `index % 50 == 4` 划分。

**阶段二（延后）**：`step2_prepare_json.py` 滑窗索引、`VPP_xhand_train.yaml` 归一化常数 — 待数据齐后再做。

## 1. align — D435 主时钟 + 从通道最近邻 seq

以 **D435**（`d435_rgb`）每条采样的 `timestamp` 为基准；`d405_rgb` / `arm_right` / `hand_qpos` / `action` 在各自 timeline 上取与 `t_d435` **时间最近** 的 `seq`。对齐后默认 **取奇数项**（0-based 索引 1,3,5,…，`--frame-stride 2 --frame-offset 1`），有效帧率约 **11Hz**；可用 `--frame-stride 1` 保留全帧 ~22Hz。

```bash
cd video-prediction-policy-main
python -m traindata2json.align.cli \
  --episode-dir video_dataset_instance/xhand/ep_20260602_103614 \
  --output align_manifest.jsonl
```

**API**

```python
from traindata2json.align import align_episode, AlignConfig

rows, meta = align_episode("/path/to/episode", AlignConfig())
# meta: T, d435_median_dt, max_dt_abs, ...
```

## 2. euler2quat — 6D 末端 (mm+°) → 7D (m+xyzw)

```bash
python -m traindata2json.euler2quat.cli from-manifest \
  --manifest align_manifest.jsonl \
  --episode-dir video_dataset_instance/xhand/ep_20260602_103614 \
  --out-state arm7d_state.jsonl \
  --out-action arm7d_action.jsonl
```

**API**

```python
from traindata2json.euler2quat import pose6_to_pose7, arm7d_from_manifest

pose7 = pose6_to_pose7([208.0, -246.0, 178.0, -178.0, -10.5, -45.0])
arm7d_from_manifest("align_manifest.jsonl", episode_dir, "arm7d_state.jsonl", "arm7d_action.jsonl")
```

## 3. stitch — 合并 arm7d + hand/action

`hand_qpos` state：优先 `right`（度→弧度）；若 `right` 全 0 则用 `left`（同样度→弧度）。`action.right` 已是弧度，默认不转换。

```bash
python -m traindata2json.stitch.cli \
  --manifest align_manifest.jsonl \
  --episode-dir video_dataset_instance/xhand/ep_20260602_103614 \
  --arm7d-state arm7d_state.jsonl \
  --arm7d-action arm7d_action.jsonl \
  --output proprio.json
```

**API**

```python
from traindata2json.stitch import stitch_proprio

proprio = stitch_proprio(
    manifest_path="align_manifest.jsonl",
    episode_dir="/path/to/episode",
    arm7d_state_path="arm7d_state.jsonl",
    arm7d_action_path="arm7d_action.jsonl",
)
```

## 4. vae — JPG → latent (T,4,32,32)

D435：裁 `[0:720,0:720]` → 720×720；D405：上下各 pad 280px → 1280×1280；再 resize 256×256，SVD VAE encode。

```bash
python -m traindata2json.vae.cli from-manifest \
  --manifest align_manifest.jsonl \
  --episode-dir video_dataset_instance/xhand/ep_20260602_103614 \
  --out-dir latent_videos/train/0
```

**API**

```python
from traindata2json.vae import EncodeConfig, latent_pair_from_manifest, write_latent_pair

latents = latent_pair_from_manifest("align_manifest.jsonl", episode_dir, config=EncodeConfig())
write_latent_pair(latents, "latent_videos/train/0")
```

## 5. pack — proprio + latent → annotation json

```bash
python -m traindata2json.pack.cli from-proprio \
  --proprio proprio.json \
  --latent-dir /home/data/vpp/xhandtraindata/latent_videos/val/0 \
  --task-dir /home/data/rsxarm/task2 \
  --episode-id 0 \
  --split val \
  --dataset-root /home/data/vpp/xhandtraindata
```

**API**

```python
from traindata2json.pack import pack_annotation, read_task_text, allocate_episode_id

texts = read_task_text("/home/data/rsxarm/task2")
ann = pack_annotation(proprio, episode_id=0, split="val", texts=texts, dataset_root="/home/data/vpp/xhandtraindata")
```

输出 schema 对齐 `video_dataset_instance/xhand/annotation/val/0.json`：`task`, `texts`, `videos`(占位), `episode_id`, `video_length`, `latent_videos`, `states`, `actions`（无 `frame_k`）。

## 6. batch — 扫描 task1/task2 批量跑通五模块

全局参数须写在子命令**之前**：

```bash
# 列出可处理 episode（需存在 d435_rgb/timeline.jsonl）
/root/miniconda3/envs/rsl/bin/python -m traindata2json.batch.cli list

# 单条
/root/miniconda3/envs/rsl/bin/python -m traindata2json.batch.cli \
  --dataset-root /home/data/vpp/xhandtraindata --device cuda \
  run-one --episode-dir /home/data/rsxarm/task2/ep_20260602_165514

# 全量（默认清空输出目录，id 从 0，index%%50==4 → val）
/root/miniconda3/envs/rsl/bin/python -m traindata2json.batch.cli \
  --dataset-root /home/data/vpp/xhandtraindata --device cuda \
  run-all
```

## 输出契约

| 文件 | 说明 |
|------|------|
| `align_manifest.jsonl` | 每行 `frame_k`, `t`, `*_seq`, `dt_abs` |
| `arm7d_*.jsonl` | 每行 `frame_k`, `arm_right_seq`, `pose7` (len=7) |
| `proprio.json` | `video_length`, `states`, `actions`, `frame_k` (各 T×19) |
| `0.pt` / `1.pt` | D435 / D405 latent，形状 `(T, 4, 32, 32)` |
| `annotation/{split}/{id}.json` | 完整训练 episode json |
| `episode_registry.jsonl` | 每行一条已处理 episode 摘要 |

## 测试

```bash
cd video-prediction-policy-main
python -m pytest traindata2json/align/tests traindata2json/euler2quat/tests \
  traindata2json/stitch/tests traindata2json/vae/tests traindata2json/pack/tests \
  traindata2json/tests -q
```

## 依赖

| 模块 | 包 |
|------|-----|
| align / euler2quat / stitch / pack | `numpy`, `scipy`, `pytest` |
| vae / batch | `torch`, `diffusers`, `Pillow`, `pytest`（建议 `rsl` conda 环境） |
