# realsense — 双 RealSense 采集

`realsense/` 为 VPP 真机 deploy 提供 **Intel RealSense D435 + D405** 同步彩色采集，对应上游 xbot 配置的第三人称与腕部相机。

上游：[video-prediction-policy](https://github.com/roboterax/video-prediction-policy) xbot 真机 setup。

---

## 流程图速览

### 双相机 → 模型输入（论文只说 rgb_obs）

```mermaid
flowchart LR
    subgraph CAM[RealSenseDualCamera.grab]
        D435[D435 第三人称] --> F1[d435_rgb H×W×3]
        D405[D405 腕部] --> F2[d405_rgb H×W×3]
    end

    subgraph PRE[utils 预处理]
        F1 --> P1[resize·归一化]
        F2 --> P2[flip/pad·resize]
        P1 --> VAE1[VAE encode]
        P2 --> VAE2[VAE encode]
    end

    VAE1 --> LS[rgb_static latent]
    VAE2 --> LG[rgb_gripper latent]
    LS & LG --> VPP[VppPolicy]
```

### 采集时序

```mermaid
sequenceDiagram
    participant ENC as EncodeAndDecode
    participant CAM as RealSenseDualCamera
    participant D435 as D435 pipeline
    participant D405 as D405 pipeline

    ENC->>CAM: start()
    ENC->>CAM: grab()
    CAM->>D435: wait frames
    CAM->>D405: wait frames
    D435-->>CAM: d435_rgb
    D405-->>CAM: d405_rgb
    CAM-->>ENC: CameraFrame
```

### 角色对照

```mermaid
flowchart LR
    D435[D435 serial] -->|训练名 rgb_static| STATIC[场景视角]
    D405[D405 serial] -->|训练名 rgb_gripper| GRIP[腕部/夹爪视角]
```

---

## 角色映射

| 相机 | conf 键 | VPP 输入 | 典型安装 |
|------|---------|----------|----------|
| D435 | `d435_serial` | `rgb_static` | 第三人称 / 场景 |
| D405 | `d405_serial` | `rgb_gripper` | 腕部 / 夹爪视角 |

配置：`conf/realsense.yaml`。

---

## 类 `RealSenseDualCamera`

```python
from deployv3.realsense.camera import RealSenseDualCamera

cam = RealSenseDualCamera()
cam.start()
frame = cam.grab()
# frame.d435_rgb, frame.d405_rgb — (H,W,3) uint8 BGR→内部转 RGB
cam.stop()
```

### `CameraFrame`

- `d435_rgb` / `d405_rgb`：`np.ndarray`，`(height, width, 3)`  

分辨率与 fps 由 yaml 指定；打开失败时按设备能力回退 profile 列表。

---

## 配置

```yaml
d435_serial: "244222070184"
d405_serial: "409122273503"
width: 1280
height: 720
fps: 30
```

获取本机 serial：

```bash
rs-enumerate-devices
# 或
python deployv3/realsense/tests/test_realsense_hw.py --list
```

---

## 图像预处理（utils）

采集后由 `VppInputBuilder` 处理：

- D405：可选 `d405_flip_180`、`d405_pad_top_bottom`  
- resize → `output_size`（默认 256）  
- `image_mode: latent` → VAE 编码为 `(1,1,4,32,32)`  

详见 [utils.md](./utils.md)。

---

## 探针

```bash
export PYTHONPATH=<含 deployv3 的父目录>
python -m deployv3.realsense.probe
```

---

## 硬件测试脚本

```bash
cd deployv3/realsense/tests
python3 test_realsense_hw.py --dual
python3 test_realsense_hw.py --list
```

保存预览图、校验分辨率，参考 deployv1 devicetest 流程。

---

## 常见问题

| 现象 | 处理 |
|------|------|
| 设备忙 | `_release_stale_realsense` 尝试释放 `/dev/video*` |
| serial 未找到 | 检查 USB、权限、`realsense.yaml` |
| 分辨率不支持 | 自动尝试 `_ROLE_FALLBACKS` 中的 profile |

---

## 相关文档

- [conf.md](./conf.md)  
- [utils.md](./utils.md)  
- [EncodeAndDecode.md](./EncodeAndDecode.md)
