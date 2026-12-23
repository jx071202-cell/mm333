# StormEye V2 · Google Colab A100 云端全流程渲染指南（免上传 30GB 缓存）

本交付包采用 **云端 A100 逐帧生成 OpenVDB → Cycles 4K 渲染 16-bit PNG → 原子写入 Drive `.done` 校验戳 → 立即删除本帧临时缓存** 架构：
- **零 30–60 GB VDB 上传**：只需上传约 **1 MB** 脚本、配置与 `.blend` 到 Google Drive。
- **默认写实模式 (`--mode photoreal`)**：本机 NumPy 与 Colab A100 CuPy 共享同一份 `storm_field.py`，启动时在独立子进程校验 32³ 误差 `< 2e-3`（主进程不占显存）。
- **逐帧防漏盘与断线续渲**：每帧 VDB 转换后立即删除约 800 MB `.npy`，渲染完成并原子写入 `.done` 后立即删除 `.vdb`（异常也会在 `finally` 中清理）；Colab 断线后重跑单元格 3 即可 `--resume` 自动续渲。

## 一、上传清单（共 8 个文件，约 1 MB）
将以下文件全部放入 Google Drive 的 `/MyDrive/StormEye_V2/deliver/` 目录（无需上传 `vdb/` 目录）：
- 来自项目根目录（`StormEye_V2/`）：
  - `storm.json`
  - `storm_field.py`
  - `gen_cache.py`
- 来自 `deliver/` 目录：
  - `StormEye_V2_Colab_A100.ipynb`
  - `StormEye_V2.blend`
  - `cloud_pipeline.py`
  - `render_cloud.py`
  - `render_cloud.sh`

## 二、Google Colab A100 一键启动步骤
1. 在 Google Drive 中双击打开 `StormEye_V2_Colab_A100.ipynb`（选择使用 Google Colaboratory 打开）。
2. 菜单栏 **代码执行程序 → 更改运行时类型 → A100 GPU**。
3. 依次运行 4 个单元格：
   - **单元格 1**：检测 GPU 与 `/content` 磁盘空间，挂载 Google Drive 并核对上传包文件。
   - **单元格 2**：自动检测并下载校验官方 Linux 版 Blender 5.3.x（优先 `download.blender.org`，自动回退至 OCF / Halifax 镜像与 SHA-256 校验），校验 OpenVDB、CuPy (CUDA 12.x) 与 `ffmpeg`。
   - **单元格 3**：实时流式输出日志运行 `cloud_pipeline.py`（默认 `--preset ultra_4k --mode photoreal --resume`；建议先填 `FRAMES = '1,77'` 实测单帧耗时，确认无误再改 `FRAMES = '1-144'`；若单帧超 12 分钟可将 `SAMPLES` 改为 `512`）。
   - **单元格 4**：核查 144 帧完整性、预览中间帧，齐全后在本地 `/content` 暂存编码并原子写入无水印 24fps 4K 高码率 MP4 到 Google Drive（支持 `MP4_CODEC = 'h264'` / `'hevc'` 10-bit / `'both'`）。

## 三、命令行直接调用（Linux / 云主机）
```bash
bash render_cloud.sh --frames 1-144 --mp4 --mp4-codec h264
```

## 四、本机 Windows 无 ffmpeg 快速压制预览 MP4
在项目根目录运行内置 Blender 5.3 VSE 脚本（无需安装 `ffmpeg.exe`）：
```powershell
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --background --factory-startup --python make_preview_mp4.py -- --input-dir work\lookdev\renders\preview --pattern "storm.%04d.png" --out work\lookdev\preview_24fps.mp4 --fps 24
```
