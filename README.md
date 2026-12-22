# pymecheye_example 使用说明

用于连接 Mech-Eye 3D 相机拍照（或读取离线帧），自动完成护栏裁剪、工作台平面剔除与三维点云去噪，输出去背景黑底图和干净三维点云。支持 **Windows x64** 与 **Linux x86_64**。

## 1. 环境准备

### 1.1 安装前置软件

1. **Mech-Eye SDK 2.6.0**
   - 下载地址：<https://downloads.mech-mind.com.cn/?tab=tab-sdk>
   - 默认安装路径：
     - Windows：`C:/Mech-Mind/Mech-Eye SDK-2.6.0/API/`（需包含 `include/`、`lib/MechEyeApi.lib`、`dll/MechEyeApi.dll`）
     - Linux：`/opt/mech-mind/mech-eye-sdk/`（需包含 `include/`、`lib/libMechEyeApi.so`）
2. **C++17 编译工具**
   - Windows：安装 Visual Studio 或 Visual Studio Build Tools，勾选「使用 C++ 的桌面开发」（需包含 MSVC x64 工具链与 Windows SDK），并安装 VC++ 2015–2022 x64 Redistributable。
   - Linux：安装 `g++`（支持 C++17）。
3. **uv**
   - 安装 `uv` 后无需手动安装 Python，执行 `uv sync` 时会自动准备 Python 3.14。

### 1.2 安装项目依赖

**Windows（PowerShell）**：

```powershell
# 如果 Mech-Eye SDK 安装在非默认目录，构建和运行前都需要设置该环境变量：
# $env:MECHEYE_SDK_ROOT = "C:\你的路径\Mech-Eye SDK-2.6.0\API"

uv sync --locked
```

**Linux（Bash）**：

```bash
# 如果 Mech-Eye SDK 安装在非默认目录，构建和运行前都需要设置该环境变量：
# export MECHEYE_SDK_ROOT=/你的路径/mech-eye-sdk

uv sync --locked
```

> 提示：如果后续更改了 Mech-Eye SDK 的路径或版本，请先清缓存再重装：
> ```bash
> uv cache clean pymecheye
> uv sync --locked --reinstall-package pymecheye
> ```

## 2. 修改配置

运行前按现场实际情况修改 `config/` 下的两个配置文件：

- [config/pipeline.yaml](config/pipeline.yaml)：配置相机 IP（`source.camera_ip`）、曝光模式（`source.depth_source_2d_exposure_mode`）、左右护栏裁剪距离（`preprocessing.guardrail_crop`）、工作台剔除与去噪阈值、输出路径等。
- [config/transforms.yaml](config/transforms.yaml)：配置相机到机器人基座的外参矩阵（`T_robot_base_mecheye_camera`，单位 `mm`）。

## 3. 运行命令

以下命令在 Windows PowerShell 与 Linux Bash 中均适用。

### 3.1 连接 Mech-Eye 相机实时拍照并处理

使用 `config/pipeline.yaml` 中的默认相机 IP：

```bash
uv run pymecheye-example
```

临时指定相机 IP：

```bash
uv run pymecheye-example --camera-ip 192.168.36.103
```

### 3.2 使用离线帧运行

指定包含 `image.png`、`points_mm.npy`、`metadata.json` 的目录：

```bash
uv run pymecheye-example --capture-dir <标准帧目录路径>
```

也可以直接把 `config/pipeline.yaml` 中的 `source.type` 改为 `offline`、填好 `source.capture_dir` 后运行 `uv run pymecheye-example`。

### 3.3 常用参数

| 参数 | 说明 |
| --- | --- |
| `--config <path>` | 指定自定义配置文件路径（默认 `config/pipeline.yaml`） |
| `--camera-ip <ipv4>` | 临时覆盖在线相机 IP 并以在线模式运行 |
| `--capture-dir <dir>` | 指定离线帧目录并以离线模式运行 |
| `--output-dir <dir>` | 指定本次结果输出目录（默认 `Output/processed/<capture_id>`） |
| `--black-bg-mask-mode <mode>` | 黑底图掩码模式：`pre_denoising`（默认，仅去除护栏/工作台/近场）或 `post_denoising`（同步将三维去噪剔除的噪点置黑） |
| `--no-save` | 仅在内存中运行并打印统计，不保存输出文件 |

## 4. 输出文件说明

默认输出到 `Output/processed/<capture_id>/`（在线拍照且开启 `output.save_raw_frame: true` 时，原始帧会同步保存到 `Output/raw/<capture_id>/`，可直接用于离线复现）：

| 文件 | 说明 |
| --- | --- |
| `black_bg_image.png` | 去除护栏、工作台和近场背景后的黑底图（BGR PNG） |
| `clean_cloud.ply` | 去背景与去噪后的彩色干净点云（相机坐标系，单位 `mm`，二进制 PLY） |
| `clean_cloud.npz` | 干净点云数组（`points_mm`、`colors_rgb`）与各阶段掩码（`object_mask`、`image_object_mask`、`guardrail_keep_mask`） |
| `summary.json` | 点数统计、工作台平面参数、去噪剔除明细及耗时摘要 |

## 5. Python 调用示例

```python
from pathlib import Path
from pymecheye_example import (
    capture_mecheye_frame,
    load_camera_frame,
    load_pipeline_config,
    process_frame,
)

config = load_pipeline_config()

# 方式一：在线拍照
frame = capture_mecheye_frame("192.168.36.103", capture_id="demo_001")

# 方式二：读取离线标准帧
# frame = load_camera_frame(Path("Output/raw/demo_001"))

result = process_frame(frame, config)

clean_points_mm = result.clean_points_mm        # 干净点云坐标 (N, 3)，相机系，单位 mm
clean_colors_rgb = result.clean_colors_rgb      # 对应 RGB 颜色 (N, 3)，范围 [0, 1]
black_bg_image_bgr = result.black_bg_image_bgr  # 黑底图 (H, W, 3)，uint8 BGR
```
