# StormEye V2 — Blender 5.3 ↔ Unreal Engine 5 联动指南

本手册覆盖从 **UE 5.4 / 5.5 安装（D 盘）** 到 **Movie Render Queue (MRQ) 4K 24fps 出片** 的完整桥接流程。前景网格与 144 帧相机通过 **USD** 导入，4 层 6 公里级超级单体风暴云通过 OpenVDB 原生流式导入为 **Sparse Volume Texture (SVT)** 并由 **Heterogeneous Volume** 渲染。

---

## 1. UE 5.4 / 5.5 环境准备（装在 D 盘）

1. **安装引擎到 D 盘**：在 Epic Games Launcher → Unreal Engine → Library 中安装 **UE 5.4 或 UE 5.5**，安装目录选 `D:\UE_5.4`（或 `D:\UE_5.5`），建议将 Vault Cache 也指向 D 盘以节省 C 盘空间。
2. **新建项目**：选 **Film / Video & Live Events → Blank**，路径设到 `D:\StormEye_V2_UE5\`，关闭 Starter Content，开启 **Raytracing / Lumen**（项目默认 DirectX 12 + SM6）。
3. **启用必要插件**（`Edit → Plugins`，勾选后重启编辑器）：
   - `USD Importer`（原生读取 `.usd` 场景、材质、Morph Target 与相机动画）
   - `Movie Render Queue`
   - `Movie Render Queue Additional Render Passes`（如需 16-bit EXR / 分层通道）
   - *(注：OpenVDB / `Sparse Volume Texture` 与 `Heterogeneous Volumes` 在 UE 5.3+ 已内置，无需额外插件。)*

---

## 2. 从 Blender 5.3 导出桥接包（USD + Manifest）

在 PowerShell 中先将临时目录指向 D 盘，再无头运行 [export_ue5.py](file:///D:/StormEye_V2/deliver/export_ue5.py)：

```powershell
$env:TEMP = 'D:\StormEye_V2\work\temp\TEMP'
$env:TMP  = 'D:\StormEye_V2\work\temp\TMP'

& 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe' `
  -b 'D:\StormEye_V2\deliver\StormEye_V2.blend' `
  --python 'D:\StormEye_V2\deliver\export_ue5.py' -- `
  --out 'D:\StormEye_V2\work\ue5_bridge'
```

可选参数：
- `--fbx`：同时额外导出 `StormEye_V2_foreground.fbx` 作为备选；
- `--include-lights`：如想参考 Cycles 灯光位置可开启（默认关闭，避免 Cycles 千万瓦补光导致 UE5 曝光过爆）。

脚本会在 `--out` 目录生成：
- `StormEye_V2_foreground.usd`：含公路、碎石路肩、排水沟草原、草叶形态键动画（`Inflow` BlendShape）、电线杆、已自动转网格的 36 条高压线、远景树林线、144 帧抬头相机 `Pedestrian`、`Storm_Root` 参考空物体；**已自动排除 4 个 `VOLUME` 对象**以免重复打包。
- `ue5_storm_manifest.json`：精确的 Blender → UE5 坐标换算、4 层 VDB 物理材质参数、3 次闪电脉冲 Sequencer 关键帧与 6km 风暴专用 CVars。

---

## 3. 导入 `.usd` 前景与 144 帧相机

1. **方式 A（推荐，可直接编辑资产并进 Sequencer）**：将 `StormEye_V2_foreground.usd` 拖入 Content Browser（如 `/Game/StormEye/Foreground/`），在导入弹窗中确认：
   - **Data to Import**：勾选 `Geometry`、`Cameras`、`Materials`、`Blend Shapes`、`Skeletal Mesh`（保留草叶形态键动画）。
   - **Stage Options**：无需手动改缩放或轴向——USD 文件头为 `upAxis="Z"`、`metersPerUnit=1.0`，UE5 会自动完成 **米 → 厘米（×100）** 与 **右手 → 左手（Y 轴翻转）**。
2. **方式 B（实时非破坏挂载）**：`Window → Virtual Production → USD Stage` → `File → Open` 打开 `.usd`，可直接在自动生成的 `LevelSequence` 中预览 144 帧 `Pedestrian` 镜头与草叶风动，然后执行 `Actions → Import` 落盘为 UE 资产。
3. **快速核对**：
   - `Pedestrian` 相机：起始位置 `(0, 0, 165)` cm，朝向 **`-Y`**（公路向 `-Y` 延伸，左侧落日为 `-X`，右侧雨幕为 `+X`），焦距 `16.8 mm`、画幅宽 `36.0 mm`、俯仰角约 `+22.8° → +23.28°`。
   - 帧率设为 **24 fps**，时间轴范围 **1–144 帧（6.0 s）**。

---

## 4. 导入 4 套 OpenVDB 序列为 Sparse Volume Texture (SVT)

本工程 4 层 OpenVDB 序列位于 `D:\StormEye_V2\deliver\vdb\`（半精度 `float16`，网格名均为 `density`，24 fps，共 144 帧）：

| 图层 | 序列命名规则 | 用途 |
| :--- | :--- | :--- |
| `mothership` | `vdb/mothership/mothership.%04d.vdb` | 超级单体主体旋转母舰云 |
| `upper_canopy` | `vdb/upper_canopy/upper_canopy.%04d.vdb` | 顶部云砧与暗沉云盖 |
| `rain_shaft` | `vdb/rain_shaft/rain_shaft.%04d.vdb` | 前向散射强降水雨幕 |
| `scud` | `vdb/scud/scud.%04d.vdb` | 低空入流碎云 |

导入步骤：
1. 在 Content Browser 新建 `/Game/StormEye/VDB/`，分别把每层的第 1 帧（如 `mothership.0001.vdb`）拖入。
2. 在 **OpenVDB Import Options** 弹窗中：
   - 勾选 **Import as Sequence**（自动识别 `0001`–`0144` 生成 `AnimatedSparseVolumeTexture`）。
   - **AttributesA** 的 `R` 通道绑定 VDB 网格 **`density`**。
   - **Frame Rate** 设为 `24`，Tiling 保持 `Clamp`。
3. 对全部 4 层重复上述导入（`ultra_4k` 完整 144 帧单层体积较大，导入和生成 Mip 需要数分钟，请预留 D 盘缓存空间）。

---

## 5. 放置 Heterogeneous Volume 并配置体积材质

### 5.1 `Storm_Root` 精确变换（Blender 米制 → UE5 厘米左手系）

在场景中新建一个空 Actor 命名为 `Storm_Root_SVT`，按以下精确变换放置，并将 4 个 `Heterogeneous Volume` Actor 挂为其子级（子级相对变换归零）：

| 属性 | Blender 原始值（m / RH） | UE5 目标值（cm / LH） | 说明 |
| :--- | :--- | :--- | :--- |
| **Location** | `(376, 3760, 0)` | **`(37600, -376000, 0)`** | Y 取反并 ×100 |
| **Rotation (R/P/Y)** | `(90°, 0°, 0°)` | **`(90°, 0°, 0°)`** | 将 Y-up VDB 竖直转入 Z-up |
| **Scale** | `(235, 235, 235)` | **`(23500, 23500, 23500)`** | OpenVDB 1 单位 = UE5 1 cm，故 `235 × 100` |

> **关键校验（两处易踩坑）**：
> 1. **如果直接挂到 USD 导入的 `Storm_Root` 下**：USD 空物体自身 Scale 为 `235`，此时每个 VDB 子级只需设 Scale `(100, 100, 100)`（避免 `235 × 23500` 放大 235 倍）。
> 2. **左右手镜像核对**：若 SVT 导入器未翻转 VDB 的 Y 轴导致母舰云左右/前后与前景镜像，可将 `Storm_Root_SVT` Scale 设为 `(23500, -23500, 23500)`，或在体积材质中对采样 UVW 做 `1 - Y` 翻转（部分 UE 5.4 版本对负缩放包围盒敏感，优先在材质 UVW 翻转）。
> 3. **SVT 中心偏移**：若导入后发现单层 SVT 被自动居中到自身包围盒质心，请直接查 `ue5_storm_manifest.json` 中各层的 `bounds.ue5_world_center_from_bounds_cm` 校准世界位置。

### 5.2 主体积材质与 4 层物理参数

新建主材质 `M_StormCloud_HV`：
- **Material Domain** = `Volume`，**Blend Mode** = `Additive`（UE5 Volume 域默认），勾选 **Used with Heterogeneous Volumes**。
- 节点连接：
  - `SparseVolumeTextureSampleParameter`（参数名 `SVT_Density`）→ `R` 通道 × 标量 `ExtinctionScale` → 连到 **Extinction**；
  - 颜色/高度渐变参数 → 连到 **Albedo**；
  - 散射相函数：在 UE 5.4/5.5 材质或 Directional Light / Volume 散射设置中配置各向异性（`Anisotropy / Phase`）；如需复刻 Blender 的 **Nubis 双瓣米氏散射（Dual-Lobe Mie）**，可在 Custom 节点或两路 Phase 混合中按 `weight_fwd * HG(g_fwd) + weight_back * HG(g_back)` 混合，或先用下表 `g_等效` 快速起版。

各层精确物理参数（已同步写入 `ue5_storm_manifest.json`）：

| 图层 | `Extinction` (`cm⁻¹` / UE5) | `Extinction` (`m⁻¹` / 参考) | Albedo（RGB） | 散射相函数（`g_fwd` / `g_back` / `w_back`） | 单瓣等效 `g` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`mothership`** | **`0.00125532`** | `0.125532` | 高度渐变：`[0.76,0.77,0.79]` → 银肩 `[0.935,0.94,0.95]` → 顶 `[0.79,0.805,0.825]`（参考高 `105750 cm`） | 双瓣：`0.74` / `-0.12` / `0.28` | `0.499` |
| **`upper_canopy`** | **`0.00070213`** | `0.070213` | 高度渐变：`[0.79,0.805,0.825]` → 顶 `[0.71,0.73,0.76]`（参考高 `223250 cm`） | 双瓣：`0.70` / `-0.15` / `0.32` | `0.428` |
| **`rain_shaft`** | **`0.00008255`** | `0.008255` | 常量 `[0.22, 0.24, 0.23]`（西侧 `X < -94000 cm` 且 `Z > 18330 cm` 墙云密度最高 ×3.5） | 前向散射：`0.48` / — / `0` | `0.48` |
| **`scud`** | **`0.00019149`** | `0.019149` | 常量 `[0.43, 0.46, 0.49]` | 前向散射：`0.55` / — / `0` | `0.55` |

在 4 个 `Heterogeneous Volume` Actor 的 Details 中分别创建材质实例并指定对应的 `SVT_Density`，开启 **Playing**（或拖入 Sequencer 通过 `Frame` 轨道锁定 `1 → 144` 确保逐帧精确同步）。

---

## 6. 灯光、闪电脉冲与 6km 风暴专用 CVars

### 6.1 基础氛围与 3 次闪电点光源（Sequencer）
- **主环境光**：放置 `SkyAtmosphere` + `SkyLight`（开启 Real Time Capture）+ `DirectionalLight`（从西偏低空 `-X` 射入，模拟左侧落日暖橙撕裂缝隙；确保光源勾选 **Affect Volumetric Scattering**）。
- **3 次闪电（帧 26 / 74 / 118）**：在关卡中放置 3 个 `PointLight`（颜色 `[0.65, 0.86, 1.0]`，Source Radius = `33000 cm`，Attenuation Radius = `600000 cm`，开启 Affect Volumetric）：

| 闪电名 | UE5 世界坐标（cm） | 脉冲帧区间（24 fps） | 时间区间（s） | 峰值相对强度（详见 Manifest） |
| :--- | :--- | :--- | :--- | :--- |
| `Sheet_1` | `(94000, -146875, 27495)` | 帧 `26–31`（6 帧） | `1.0417–1.2500` | `0.16, 0.55, 1.0, 0.08, 0.54, 0.1` |
| `Sheet_2` | `(106220, -159565, 30080)` | 帧 `74–82`（9 帧） | `3.0417–3.3750` | `0.09, 0.55, 0.13, 1.0, 0.32, 0.08, 0.74, 0.3, 0.08` |
| `Sheet_3` | `(135125, -176250, 39950)` | 帧 `118–124`（7 帧） | `4.8750–5.1250` | `0.12, 0.94, 0.25, 0.08, 0.61, 0.21, 0.04` |

*(注：`ue5_storm_manifest.json` 的 `lightning_pulses[*].keyframes` 已自动在脉冲前后补零关键帧，可直接写入 Sequencer 曲线。)*

### 6.2 必备控制台变量（CVars）

> **极其重要**：UE5 默认 `r.HeterogeneousVolumes.MaxTraceDistance` 仅 `30000 cm`（300 米），**不修改该值时 3.7 公里外的超级单体风暴云会被完全裁切不可见！**

将以下配置写入项目的 `Config/DefaultEngine.ini` 的 `[SystemSettings]` 段（实时视口调试用）：

```ini
[SystemSettings]
r.HeterogeneousVolumes.MaxTraceDistance=1600000
r.HeterogeneousVolumes.MaxShadowTraceDistance=1600000
r.HeterogeneousVolumes.StepSize=800
r.HeterogeneousVolumes.MaxStepCount=512
r.HeterogeneousVolumes.Shadows=1
r.HeterogeneousVolumes.Shadows.Resolution=1024
r.HeterogeneousVolumes.Shadows.StepSize=2.0
r.HeterogeneousVolumes.IndirectLighting=1
r.HeterogeneousVolumes.IndirectLighting.Mode=1
r.HeterogeneousVolumes.LightingCache=1
r.HeterogeneousVolumes.CompositeWithTranslucency=1
```

---

## 7. Movie Render Queue (MRQ) 4K 24fps 导片配置

1. 打开 `Window → Cinematics → Movie Render Queue`，添加包含 `Pedestrian` 相机轨、草叶动画轨、4 层 SVT 帧轨与 3 个闪电点光源轨的 `LevelSequence`。
2. 在 **Settings** 中配置：
   - **Output**：
     - Output Directory：`D:\StormEye_V2\work\ue5_renders\`
     - Resolution：**`3840 × 2160`**（4K UHD）
     - Custom Frame Rate：**`24 fps`**，Playback Range：`1`–`144`
   - **Export Format**：推荐 **`.exr` Sequence (16-bit Half Float, DWAA/PIZ)**（方便后期调色与 ACES/AgX 匹配），快速预览可选 `.png` Sequence。
   - **Anti-Aliasing**：`Override Anti Aliasing` = 勾选，`Spatial Sample Count = 1`、`Temporal Sample Count = 8`（或 `16`，降低体积步进噪点），`Render Warm Up Count = 16`。
   - **Console Variables**（覆盖视口参数以获得电影级体积锐度与自阴影）：
     - `r.HeterogeneousVolumes.MaxTraceDistance` = `1600000`
     - `r.HeterogeneousVolumes.MaxShadowTraceDistance` = `1600000`
     - `r.HeterogeneousVolumes.StepSize` = `400`（`ultra_4k` 英雄体素约 540 cm，400 cm 步长无带状伪影；也可试 `-1` 自动）
     - `r.HeterogeneousVolumes.MaxStepCount` = `1024`
     - `r.HeterogeneousVolumes.Shadows` = `1`
     - `r.HeterogeneousVolumes.Shadows.Resolution` = `2048`
     - `r.HeterogeneousVolumes.Shadows.StepSize` = `1.0`
     - `r.HeterogeneousVolumes.IndirectLighting` = `1`
     - `r.HeterogeneousVolumes.IndirectLighting.Mode` = `1`
3. 点击 **Render (Local)** 出图，完成后可用 `ffmpeg` 将序列合成 4K 24fps 视频。
