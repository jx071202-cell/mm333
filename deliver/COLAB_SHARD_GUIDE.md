# StormEye V2 Colab A100 分片渲染与 0 漏帧验收指南

> 适用场景：Google Colab A100 渲染 `ultra_4k`（3840×2160、768 samples、144 帧 @ 24fps）。每帧在本地 `/content/stormeye_scratch` 现算 VDB、渲完原子落盘到 Google Drive 并立即清缓存，**无需上传 30–60 GB VDB**。

## 0. 准备环境（首次 / 每次重连必跑）

1. 确认 Google Drive 目录 `/content/drive/MyDrive/StormEye_V2/deliver/` 已放入轻量套件（~1 MB）：
   `storm.json`、`storm_field.py`、`gen_cache.py`、`StormEye_V2.blend`、`cloud_pipeline.py`、`render_cloud.py`、`check_render_progress.py`。
2. 在 Colab 打开 `StormEye_V2_Colab_A100.ipynb`，选择 **A100 GPU**，依次运行：
   - **Cell 1**：检查 A100 + 本地磁盘 + 挂载 Google Drive；
   - **Cell 2**：自动安装 Blender 5.3（含 OpenVDB）+ CuPy + ffmpeg。

---

## 1. 两帧快验光影与耗时（不要直接跑 144 帧！）

在 **Cell 3** 修改 `FRAMES` 先跑 2 帧关键帧：

```python
PRESET = 'ultra_4k'
FRAMES = '1,77'         # 第 1 帧基准云体 + 第 77 帧闪电峰值(pulse=1.0)
SAMPLES = None          # 默认 768；先实测单帧耗时
CYCLES_BACKEND = 'CUDA' # A100 优先 CUDA
```

运行 **Cell 3 → Cell 4** 检查预览画面与单帧耗时：
- **单帧 ≤ 8 分钟**：保持 `SAMPLES = None`（768），拆 3–4 片稳跑全片；
- **单帧 > 10–12 分钟**：将 `SAMPLES = 512`（或增加分片数），确保单片耗时远低于 Colab 单会话上限。

---

## 2. 144 帧安全分片 & 断线续渲（防 24h 会话断连）

Colab 单次会话通常在 12–24h 回收，且网络抖动会中断运行。将未完成帧拆成 **3 片（每片约 48 帧）** 或 **4 片（每片约 36 帧）**，可在多个 Colab 标签页并行，或按片接力完成。

### 一键生成剩余帧分片命令

在任意已挂载 Drive 的 Colab 单元格运行（会自动跳过已校验完成的 `1,77` 等帧）：

```bash
!python3 /content/drive/MyDrive/StormEye_V2/deliver/check_render_progress.py \
  --dir /content/drive/MyDrive/StormEye_V2/renders/ultra_4k \
  --shards 3
```

脚本会直接输出每片对应的：
- Notebook **Cell 3** 变量：`FRAMES = '2-49'` / `'50-76,78-97'` / `'98-144'`（全新开跑则为 `1-48` / `49-96` / `97-144`）；
- 以及可直接粘贴到 `!` Shell 单元格的完整 `python3 -u .../cloud_pipeline.py ... --resume` 命令。

### 多标签页并行 & 断线续跑规则

- **互不重叠**：每个 Colab 标签页严格运行不同 Shard，**严禁两个标签页渲染同一帧**（避免重复算力与 Drive 冲突副本）。
- **断线零浪费**：`cloud_pipeline.py` 默认开启 `--resume`，每帧落盘 `storm.XXXX.png` 与 `storm.XXXX.done`（含配置哈希 + PNG SHA-256）。任意时刻断连后：
  1. 新会话重跑 **Cell 1 + Cell 2**；
  2. 再跑一次 `check_render_progress.py --dir ... --shards N` 获取最新未完成切片；
  3. 粘贴命令续跑——已验完帧自动秒跳，半截/缺 `.done` 帧自动重渲。

---

## 3. 144 帧 0 漏帧终验 & 封装成片

随时或在全片跑完后运行巡检：

```bash
!python3 /content/drive/MyDrive/StormEye_V2/deliver/check_render_progress.py \
  --dir /content/drive/MyDrive/StormEye_V2/renders/ultra_4k
```

### 验收通过标准

| 检查项 | 合格标准 | 异常处理 |
| :--- | :--- | :--- |
| 已完成帧 | `144/144 (100.0%)` | 不足则加 `--shards 1`（或 `2`）生成补漏命令续跑 |
| 损坏/残缺帧 | `0`（无 `< 50KB` 文件、无缺失 `.done`） | 缺 `.done` 续跑会自动重渲；若某帧 `< 50KB` 且自带 `.done`，先删该帧 `.png` 与 `.done` 再续跑 |
| 未渲染帧 | `0` | 同上 |

确认 **144/144 且 0 残缺、0 漏帧**后，在 Notebook 运行 **Cell 4**（或执行 `cloud_pipeline.py --preset ultra_4k --frames 1-144 --out /content/drive/MyDrive/StormEye_V2/renders/ultra_4k --resume --mp4 --mp4-codec both`），即可安全输出 4K 24fps H.264 / 10-bit HEVC 母版成片。
