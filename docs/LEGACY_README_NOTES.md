# LicheeRV Nano 桌面相机仿真与回放台架（PC 端）

本目录交付 [DeepSeek 交接方案](docs/DeepSeek交接方案.md) 第一阶段的 PC 端成果。在 WSL2 Ubuntu 22.04 上用 MuJoCo 搭一个桌面台架
（固定轴转台 + 静态标定板 + 固定相机 + 随动相机），完成物理步进、双相机出图、逐帧存盘、离线回放核对，
并用现有 `bench_link.py` 复测本机合成报文。

范围仅限桌面物理、相机出图、离线回放和本机合成消息（`127.0.0.1`）。不连接 Nano、不连接 STM32、
不涉及策略控制与执行机构。

## 发射场景的初始位置随机化

在 WSL 中运行 `~/.venvs/licheerv-sim/bin/python -B dart_base_scene.py --viewer`。
位置配置位于 `position_randomization.json`，角度配置位于 `rail_randomization.json`。
默认在基地正面左右各 50°、半径 23～27 米的连续环形扇区内按面积均匀采样。
`enabled` 控制位置随机化开关，`seed` 控制位置采样序列。
配置中的位置种子优先于命令行 `--seed`，位置与角度使用独立随机流。
关闭位置随机化后恢复模型原始位置。扇区中黄色圆弧表示 25 米参考距离。

按 `N` 重采样初始位置并返回区域总览，按 `1` 查看当前位置的发射线框。
位置变化后，yaw 基准重新水平朝向绿色圆灯，pitch 使用角度配置中的朝天基准。
画面显示当前位置 XY、与基地中心的距离以及相对基地正面的扇区角度。
发射装置采用线框示意，青色三角形表示 yaw，橙色直角三角形表示 pitch，
绿色线连接发射点和圆灯中心。显示用方向线长 3 米，发射高度沿用 `LAUNCH_POS` 的 1.1 米。
飞镖随双轴姿态转动，可按 `4` 近看飞镖。

发射场景目前是独立脚本，现有 `TurntableEnv` 是另一套桌面转台任务。
发射任务的环境可在自己的 `reset()` 中复用以下初始化接口，随后设置该回合角度和观察值。

```python
from launcher_position import LauncherPositionRandomizer

# model 和 data 创建后实例化一次。
positioner = LauncherPositionRandomizer(model, data, seed=42)
info = positioner.reset(model, data, seed=42)  # 复现同一初始位置
info = positioner.reset(model, data)           # 采样序列中的下一个位置
```

该接口返回 `xy_m`、`radius_m`、`sector_offset_deg` 和 `randomized`。
当前随机化入口适用于装载预览，飞行回放仍使用原有初始化流程。

## 目录导航

| 位置 | 内容 |
|---|---|
| 项目根目录 | Python 命令入口和共用模块 |
| [docs/](docs/) | [执行方案](docs/执行方案.md)、[初次验收](docs/验收记录.md)、[整改清单](docs/DeepSeek整改清单.md)及[复测记录](docs/整改复测记录.md) |
| [mind map/](<mind map/>) | Draw.io 架构图与 PNG 预览 |
| [reference/](reference/) | 参考资料 |
| [samples/](samples/) | 固定的示例图片 |
| [runs/](runs/) | 每次仿真和验收产生的帧、清单和日志 |

## Python 与 C++ 的分工

Python 用于 MuJoCo 场景编排、模型训练实验、数据回放和自动验收。模型训练产出的权重及其输入输出约定可以独立交付，部署程序可以使用 C++ 读取模型并执行推理。

台架的本机合成通信和离线推理先保留 Python 作为对照。评估 Nano 上的通用离线推理时，用同一批样本核对输出，再测整条路径的尾延迟、吞吐和内存。结果显示有瓶颈时，再用 C++ 实现需要优化的部分并复测。

## 环境

独立虚拟环境，系统 Python 未安装 MuJoCo，也未改系统包。**新装时建议关闭 pip 下载缓存**，避免在用户级
`~/.cache/pip` 留下大文件；已经装好的环境不必重装，历史缓存也不做全局清理：

```sh
cd /mnt/e/study/rl_LicheeRV_nano
python3 -m venv ~/.venvs/licheerv-sim
~/.venvs/licheerv-sim/bin/python -m pip install --no-cache-dir 'mujoco==3.10.0'
~/.venvs/licheerv-sim/bin/python -c 'import mujoco; print(mujoco.__version__)'   # 3.10.0
```

实测环境：Python 3.10.12、mujoco 3.10.0、numpy 2.2.6、Linux-6.6.87.2-microsoft-standard-WSL2+。
图形后端由脚本自动探测：`DISPLAY` 存在时优先 `glfw`，否则优先 `egl`，再退 `osmesa`；可用 `--gl` 指定。
本机两条路都能出图，实际使用 `glfw`（`GL_RENDERER = D3D12 (NVIDIA GeForce RTX 5060)`，Mesa 23.2.1）。

## 快速开始

```sh
cd /mnt/e/study/rl_LicheeRV_nano
PY=~/.venvs/licheerv-sim/bin/python

# 1) 全流程验收（采集 + 回放 + 缺帧/损坏样本 + 台架通信）
#    默认在项目 runs/ 下新建 acceptance_<时间戳>/，启动时打印绝对路径
"$PY" -B acceptance.py

# 2) 或只跑一次采集（默认新建 runs/capture_<时间戳>/，不写当前工作目录）
"$PY" -B mujoco_desktop_scene.py

# 3) 离线回放核对（可加 --verify-render 用记录的 qpos 重渲染逐像素比对）
"$PY" -B replay_check.py runs/capture_20261201_165618 --verify-render
```

## 目录保护与重复运行

- `mujoco_desktop_scene.py` 与 `acceptance.py` 都按“本轮独占一个新目录”工作：
  - 省略输出参数时，在**脚本所在项目**的 `runs/` 下新建带时间戳的目录（同一秒内连续运行时自动加 `_01`、`_02`），
    与当前工作目录无关；脚本会打印实际输出绝对路径。
  - 显式传入 `--out` / `--work` 时，相对路径按**当前工作目录**解析；目标已存在则直接报错退出（退出码 2），
    不会覆盖、清空或复用其中的任何文件。
- `acceptance.py` 的三个破坏样本（缺记录、缺图、改像素）只写入本轮 `work/cases/` 下新复制的副本，
  不会改动 `capture/` 原始帧。
- `--dump-xml` 只向标准输出打印场景 XML，不创建任何目录或文件。
- 采集失败时 `acceptance.py` 仍会写出 `summary.md`/`acceptance.json`，其中 `first_failure` 指出第一个未通过的
  步骤，依赖采集的步骤标记为 `NOT RUN`。

## 文件

| 文件 | 用途 |
|---|---|
| `mujoco_desktop_scene.py` | 生成 MJCF 场景，物理步进，双相机渲染，写 `scene.xml`、`manifest.jsonl`、`run.json`、`frames/*.png` |
| `replay_check.py` | 离线回放核对：帧号连续性、PNG 尺寸与 SHA-256、仿真时间、两路相机位姿与画面一致性；可选重渲染比对 |
| `png_io.py` | 无第三方依赖的 8-bit RGB PNG 写入/读取，供上面两个脚本共用 |
| `bench_link_check.py` | 复跑 `bench_link.py`：正常回执、无回执超时、端口无人监听 |
| `acceptance.py` | 串起上面全部步骤，生成 `logs/`、`acceptance.json`、`summary.md` |
| `bench_link.py` | 原有模拟上位机/下位机脚本，本次未修改 |

## 场景

- 一根 `hinge` 关节（`turntable_axis`，轴 `0 0 1`，无平移自由度，故为固定轴转台），由 `<velocity>` 伺服驱动。
- 静态标定板：8×6 黑白贴片，装在带底座的深色板框上，镜头前约 0.7 m。
- 固定相机 `fixed`：面向标定板，`45°` 竖直视场。
- 随动相机 `turntable`：刚体挂在转台上（安装半径 0.145 m，高 0.22 m），朝外俯视约 9°。
- 三面静态墙 + 棋盘地面作为背景，避免黑屏空洞；`<flag contact="disable"/>`，本场景不需要接触。
- 默认 12 帧/相机、`timestep=0.002 s`、每帧 25 步（0.05 s）、转台 `1.0 rad/s`，转台从 49.8° 转到 81.3°。

`320×240×3` 的 RGB 帧由 `mujoco.Renderer` 直接取缓冲，再由 `png_io.py` 编码，不依赖 Pillow。

## 常用参数

```sh
"$PY" -B mujoco_desktop_scene.py --out runs/x --frames 16 --steps-per-frame 20 --spin-rate 0.6
"$PY" -B mujoco_desktop_scene.py --dump-xml
"$PY" -B replay_check.py runs/x --json runs/x/replay.json
"$PY" -B acceptance.py --work runs/my_round --frames 12
```

- `--frames`：采集默认 12 帧/相机；`mujoco_desktop_scene.py` 要求 ≥ 2（比较两帧才能判断画面变化），
  `acceptance.py` 要求 ≥ 4（破坏样本要取帧 0、1、3）。
- `--out` / `--work`：见上一节“目录保护与重复运行”。
- `--steps-per-frame` 至少为 1，`--spin-rate` 必须为有限正数。参数不合要求时直接退出 2，输出目录尚未创建。
- `--gl`：`auto`（默认）、`egl`、`glfw`、`osmesa`。

## 输出

```
runs/<批次>/
├── scene.xml          # 当次实际使用的 MJCF（回放重渲染时读它）
├── manifest.jsonl     # 每条：frame_id、camera、step、sim_time、image、width/height、sha256、qpos、
│                      #       turntable_angle_rad、cam_xpos、cam_xmat
├── run.json           # 绝对输出路径、环境版本、渲染后端、GL 信息、相机与转台参数、参考区域、检查结果
└── frames/0000_fixed.png, 0000_turntable.png, ...
```

`acceptance.py` 生成的是同样结构，外加 `logs/*.log`、`cases/`（人为破坏的样本）和 `summary.md`。

## 跨平台注意

回放中的 `image_hash`、`sim_time`、位姿检查与渲染实现无关；只有 `--verify-render` 的逐像素比较依赖驱动。
同一批 WSL 数据在 Windows 上用 MuJoCo 3.10.0 重渲染时最大像素差 31，会超过 `replay_check.py` 的容差 2
（14/15 通过）。因此逐像素重渲染比对只作为本机同后端基线的证据，跨平台验证请以 `image_hash` 等记录检查为准。

## 退出码

- `mujoco_desktop_scene.py`：0 全部检查通过；1 有检查失败；2 参数不合法、输出目录已存在或渲染后端/场景初始化失败。
- `replay_check.py`：0 通过；1 内容不一致（如 SHA-256 不匹配）；2 数据不完整（缺帧记录 / 缺图文件）。
- `bench_link_check.py`：0 三种通信场景均符合预期；1 有场景不符。
- `acceptance.py`：0 七个步骤全部符合预期；1 有步骤失败/未执行；2 参数不合法或 `--work` 已存在。

### GC4653 front camera

Start in WSL from `/mnt/e/study/rl_LicheeRV_nano`:

```bash
~/.venvs/licheerv-sim/bin/python -B dart_base_scene.py --viewer
```

Press **5** for the body-fixed live front view; **4** returns to the ship close-up,
**3** to the field. A cyan marker indicates the installation point. Camera mode
hides the marker and angle diagrams. Viewer aspect ratio follows its window;
RGB observations from `FrontCamera` use the exact configured resolution.

`front_camera.json` is read on startup. Defaults: enabled, 1280x720, vertical FOV
80 degrees, body-relative position `[0, 0, -0.095]` metres, RPY `[0, 0, 0]` degrees.
This is a provisional front-window position just ahead of the measured nose
(-0.09427448 m), not a surveyed lens centre inside the CAD recess. Fine-tune it
against the close-up before relying on an internal mounting position.

The `gc4653_mount` fixed body is a child of `base_link`; `gc4653_front` looks along
mount -Z, image up +Y and right +X. RPY uses `Rz(yaw) @ Ry(pitch) @ Rx(roll)`
relative to the body, independent of MJCF compiler Euler settings. Position and
rotation change together on the mount. It adds no joints, mass or collisions.
`enabled: false` removes the camera and marker; `show_marker: false` hides the marker.
Restart after editing the configuration. These are simulated pinhole parameters,
not a calibrated GC4653 lens, distortion, exposure or noise model.

For later vision integration, with a current compiled model and forwarded data:

```python
from front_camera import FrontCamera
camera = FrontCamera(model)
try:
    rgb = camera.read(data)  # uint8, (720, 1280, 3), RGB; no debug markers
finally:
    camera.close()
```

Rendering requires a working MuJoCo OpenGL backend. The offscreen buffer is enlarged
at scene build time to fit the configured resolution. A forward-facing fixed camera
does not track the lamp. At upward pitch it appears near the lower edge or outside
view; at 25 m the lamp occupies very few pixels. Existing flight behavior is unchanged.

Camera change backups: `runs/camera_backup/dart_base_scene.py` and `README.md`.
To revert only this change, restore these two files after checking for later edits,
and remove the new `front_camera.py` and `front_camera.json` if no longer referenced.
Validation images: `runs/front_camera_check/front_33.png` and `front_0.png`.

Front camera housing approximation: `front_camera.json` now has `housing.enabled`,
`distance_m` (distance ahead of optical centre), and `opening_radii_m` (horizontal
and vertical clear-opening radii). Defaults are 0.04 m and [0.056, 0.0315] m.
The annular mesh is a visual approximation, not measured hardware. Smaller opening
radii or greater distance increase obstruction. Restart after editing. The same
geometry appears in key-5 preview and FrontCamera RGB; it adds no mass or collisions.
Housing mode reduces the scene near-plane factor to 0.00001 to render nearby surfaces;
check distant surface depth artifacts if extending the field. Actual rendering was
verified at 1280x720; enabled/disabled models retain identical masses and DOFs.
First compilation rejected an unsupported geom castshadow attribute; removed before
successful verification. EGL device permission warnings occurred but rendering succeeded.
Backups for this change: runs/lens_housing_backup/ (four modified source/config/docs
files). Restore only those files after checking for subsequent changes to revert.
Validation output: runs/lens_housing_check/housing.png and generated temporary MJCFs.

### Board-matched sensor preview (2026-12-05)

Read-only references: E:/study/LicheeRV/licheeRV-nano-greenTarget/config.yaml,
src/camera.cpp, src/green_detect.cpp and src/green_detect.h. The normal 720p path
captures 1280x720, targets ~80 FPS (36MHz clock), crops centrally to 1088x720
(64-pixel width alignment), and detects every frame with sample_steps=1.
The detector uses YUV420 colour, connected components/shape filtering and tracking;
it is not a neural image-resize pipeline. Grid sampling remains part of the real
algorithm; this change does not port or run that algorithm.

Run the dedicated processed preview in WSL:

```bash
~/.venvs/licheerv-sim/bin/python -B front_camera_preview.py --seed 42
# Offline render: save final sensor.png and timestamp/config report (no GUI):
~/.venvs/licheerv-sim/bin/python -B front_camera_preview.py --frames 10 --out runs/my_sensor_test
```

This window displays native cropped sensor observations with nearest-neighbour
window scaling. It reports configured capture Hz separately from actual wall-clock
render throughput. Simulation may run slower than wall time on a slow host; it does
not claim 80 rendered frames per real second. The old key-5 viewer remains the ideal
MJCF-camera preview, not this processed sensor feed.

front_camera.json sensor settings are a local snapshot, never an automatic live
import of board configuration. sensor.enabled=false bypasses intrinsics, colour
loss and crop. enabled=true applies fx/fy/cx/cy at full resolution, then approximate
limited-range BT.601 YUV420 chroma averaging/quantization, optional seeded Gaussian
RGB noise (default zero), and the centred crop. Full-frame K is [1023.2,1022.2,
643.8,382.8]; cropped cx=547.8. The board file explicitly labels K as uncalibrated
placeholders. At fy=1022.2 the vertical FOV is about 38.8 degrees, so the target
can be out of view at 33-degree upward pitch. Do not interpret black sky as a fault.
Housing geometry stays at its existing physical dimensions; changing optics can
move its edge outside the image, just as changing lens FOV does.

FrontCamera.read(data) returns an immediate full-resolution pinhole RGB render with
configured intrinsics. FrontCamera.sample(data) returns a new processed timestamped
RGB packet only on a new simulation capture slot, otherwise None. Call it after
small physics steps. Missing slots are reported, not backfilled. Time reversal resets
the sensor; call reset() explicitly for a new episode at identical simulation time.
detection_due uses detect_stride; detect_sample_steps and exposure_us_reference are
recorded metadata, not an implemented detector or exposure integration model.

Not reproduced: 3ms motion integration, rolling shutter, real ISP auto-exposure,
black-level correction, calibrated lens distortion, gain/noise, measured pipeline
latency, JPEG encoder and hardware dropping. JPEG quality80 affects board preview/
recording downstream, not the NV12 detector input, so no JPEG degradation is applied
to observations. Do not enable arbitrary noise and call it calibrated hardware.

Validation: three rendered observations at 0,0.013,0.025 seconds and 1088x720 output;
synthetic-time 1-second scheduler test verifies 81 samples including t=0, sub-1ms
quantization, reset and detect_stride=2. Native preview launch/draw/close passed.
First GUI draw failed because mjr_drawPixels requires flattened bytes; corrected
and rerun passed. No board code modified, dependencies installed, or Git history read.
Changed front_camera.py, front_camera.json, README.md; added front_camera_preview.py.
Backups of changed files are in runs/sensor_profile_backup; generated checks are in
runs/sensor_check. To revert, restore those three files after checking for later edits
and remove the new preview script. No existing files deleted or moved. No full flight
regression or physical-camera equivalence validation performed.

### Window occlusion and adjustable timing (supersedes the added annular plate)

The extra plate is disabled (`housing.enabled=false`). The default optical position
is now [0,0,-0.075] m, 20mm deeper than the previous -0.095 m. Occlusion comes from
existing CAD window surfaces, not a synthetic black disc. Five depths (-0.09,-0.08,
-0.075,-0.07,-0.06 m) were rendered for comparison; -0.075 retains more usable view.
The small near-plane setting remains necessary to see nearby original surfaces.
No model mesh or inertial/joint data is changed. Optional old housing code remains
for compatibility but contributes no geometry under the default configuration.

Timing interfaces in front_camera.json / sensor:

```json
{
  "capture_fps": 80.0,
  "fps_range": null,
  "interval_jitter_fraction": 0.0,
  "drop_probability": 0.0,
  "seed": 0
}
```

capture_fps is used when fps_range is null. A range such as [45,65] samples a
nominal FPS once per reset/episode. Jitter 0.15 draws each interval uniformly in
[(1-0.15)/FPS,(1+0.15)/FPS]. Drop probability 0.1 discards about 10% of due frames.
These are EXAMPLE stress-test values, not measured hardware estimates. Defaults
leave the board's nominal 80Hz as a configurable reference, with no random loss.
Sensor reset restarts the configured seed; change seed per episode for a new sample.
Timing uses an independent RNG stream so image-noise changes do not alter cadence.
CaptureClock.poll(simulation_time) can be used independently; FrontCamera.sample
uses it and returns None when not due or randomly dropped. Keep caller sampling
faster than the highest capture rate. Missed caller slots are not recreated.
Packets expose nominal_fps, scheduled_time_s, capture_time_s, dropped_total and
caller_skipped_total. skipped_slots includes all slots since the last delivered
image. detection_due continues to use capture-slot index and detect_stride.
The live window shows nominal Hz separately from actual wall FPS and drop count.
Neither setting guarantees PC realtime throughput or calibrated board latency.

Checks passed: fixed 80Hz gives 81 ticks over t=0..1 inclusive; 10-second seeded
[45,65]Hz/15%-jitter/10%-drop test reproduced exactly (seed42: nominal60.593Hz,
553 delivered,54 random drops). Reset and invalid-range validation passed. Three
actual processed renders and native preview launch/draw/close passed. No extra
housing geom exists in compiled default model. Initial EGL rendering emitted
permission warnings but produced images. Existing full-flight regression was not run.

Changed files: front_camera.json, front_camera.py, front_camera_preview.py,
dart_base_scene.py, README.md. No files deleted or moved, no dependency installs.
Backups: runs/window_camera_backup/ contains the pre-change versions of these five
files. Restore only these after checking for later edits to revert this change.
Artifacts: runs/window_camera_check/window_*.png, temporary dart.xml, and
sensor/sensor.png plus sensor/timing.json. Other project files were not changed.

IMU 独立台架、数据字段、官方规格/实测区分及通信核查：[docs/IMU_BENCH.md](docs/IMU_BENCH.md)。

### 发射高度随机化

`position_randomization.json` 新增独立 `height` 配置：enabled=true、min_m=0.5、
max_m=1.5。启动及按N时均匀采样。高度指白色竖线顶端发射参考点（rail_direction_origin）
距地面高度，不是机身重心或最低点。只改变不可见rail_yaw_stage的Z位置，整个飞船、
相机和IMU随其平移；基地不动，姿态随机化逻辑保持原样。
左上角新增Height。height.enabled=false恢复固定1.1m；不影响水平位置的enabled开关。
旧配置没有height字段时保持原固定高度；seed沿用位置配置/CLI已有优先级，
高度使用独立随机流，关闭高度随机化不会改变原XY采样序列。

已验证1000次采样均在0.5..1.5m内、参考点高度一致、基地固定、种子复现、
关闭恢复1.1m和水平采样独立性。数值报告在runs/height_check/report.json。
实际主查看器启动、N重采样、4近景切换与关闭已执行。完整飞行分支本轮未验证，
本功能适用于默认姿态预览与front_camera_preview，不扩展旧--fire发射初始化。
修改launcher_position.py、position_randomization.json、dart_base_scene.py、README.md，
没有删除/移动文件或安装依赖。产物为runs/height_check下的报告、临时MJCF和禁用配置。
回退备份在runs/height_backup；恢复前先检查后续修改，只撤销本次文件差异。

### H键纯净显示与识别图像

主查看器 `dart_base_scene.py --viewer` 新增H键：隐藏/恢复自定义状态文字、
区域和方向线、全部site（含IMU/相机标记）、坐标/文字标签以及左右原生面板。
隐藏状态下1..5切换视角和N重采样不会重新显示调试内容。关闭纯净模式恢复
先前的site/可视化标志/面板状态；相机5仍保持调试标记隐藏。
这是显示开关，不改变物理状态、传感器安装、随机化或测量值。
面板运行时开关使用MuJoCo3.10的native ui0_enable/ui1_enable，经实际窗口验证；
Handle暂无公开setter，相关内部访问隔离在toggle_clean中，升级MuJoCo需复验。
默认场景测试覆盖H开关、N、4/5视角、标记/线段/面板恢复，退出码0。
完整--fire回归未执行。

识别/训练输入应使用FrontCamera.sample(data)（采帧、裁剪与颜色处理）或
FrontCamera.read(data)（即时理想RGB），不要截取桌面查看器。采集路径的Renderer
不包含viewer.user_scn和UI叠加，而且sitegroup全部关闭，与H键互相独立。
实际检查：前视渲染场景中没有site对象。将所有site放大到0.3m且改成亮紫色后，
720p RGB有246个通道值变化，最大差1个灰度级；严格逐像素一致断言未通过，
因此不宣称图像完全一致。未出现调试标记几何；该微小重复渲染差异尚未进一步归因。
报告见runs/clean_view_check/report.json。EGL设备权限警告仍出现，但渲染成功。
原模型机壳、地面和目标属于真实场景内容，继续保留；不靠抹除物体保护识别输入。

仅修改dart_base_scene.py和README.md；未新增依赖、删除或移动文件。
本次备份在runs/clean_view_backup；恢复这两份前应检查后续改动。
验收产物在runs/clean_view_check（临时MJCF和报告）。

### Simple green lamp detection

Run the sensor preview with detection overlays:

```bash
~/.venvs/licheerv-sim/bin/python -B front_camera_preview.py --pitch 0 --seed 42
```

--pitch 0 is an explicit horizontal visibility check; omitting it preserves the
existing randomized upward launch pitch, which may put the lamp outside the FOV.
The main dart_base_scene.py viewer has not been changed into a detection viewer.
GreenLightDetector uses RGB pixels only, green dominance, 8-connected components,
area, aspect and fill thresholds; no model target coordinates or hidden ground truth
are provided to the detector. Configuration: green_light_detector.json. Largest
surviving blob wins, so another similar green light can still cause ambiguity.
Yellow box and red centre cross are drawn on a copy for display, not on sensor RGB.
Window title shows GREEN + cropped-image pixel centre, or NO GREEN. Detection obeys
sensor detect_stride; skipped frames are explicitly marked and not reused as fresh
measurements. It is a prototype colour detector, not the board's YUV tracker port.

Offline --frames N saves sensor.png (raw), detected.png (annotated) and timing.json
including detector thresholds and per-frame green_light results. Existing output
folder behavior is unchanged; choose a new --out path when retaining experiments.
Result fields: detected, center_px [x,y], bbox_xyxy inclusive bounds, area_px,
radius_px (equivalent area radius), shape_reliable (>=9 pixels heuristic, not proof
of circular identity). Missing targets have null centre/bbox. Pixel origin is image
top-left, x right and y down, relative to the cropped RGB image. No control output,
trajectory adjustment, training or target/world-coordinate feedback is added.

Validation: synthetic circle, non-green, empty frame, long green stripe rejection,
centre accuracy and non-mutating annotation passed. Real simulated sensor near-view
(launch position y=22m only for test, horizontal pitch) detects the lamp with255
pixels, centre(545.46,406.64). Default-distance horizontal seed42 view detects the
lamp at(534.5,400.5), only4 pixels, so shape_reliable=false. Initial looser colour
threshold mistakenly selected green decoration on the outpost; tightening green
ratio rejected that fixture. Initial strict aspect threshold then rejected the
near-view oval; expanded to3.0 and rechecked both distances. These two examples do
not establish broad robustness. First failed near check also emitted EGL cleanup
warnings after the assertion; subsequent images were processed successfully.
Native detection preview launch/draw/close passed. No camera placement/FOV tuning
or full flight/real-video recognition validation was performed.

Added green_light_detector.py and green_light_detector.json; modified
front_camera_preview.py and README.md. No files deleted/moved or dependencies added.
Backups: runs/green_detector_backup (the two modified files). Artifacts are in
runs/green_light_check; horizontal/ is an initial false-positive example, use
horizontal_fixed/ and near/ for corrected results. To revert, restore the preview
and README after checking later edits and stop using the new detector module.

### Replacement base STL (153409)

New source copied without altering Downloads: mod/Base_installation_153409.stl.
Input is binary STL, 1,425,892 faces; all per-triangle attribute words are0, so it
contains no recoverable material colours. The screenshot's viewer materials are
not embedded in this file. Shell is rendered neutral light gray; an approximate
cylindrical lamp region is coloured green using the previous CAD lamp bounds as
reference. Original red stripes and material palette are not recovered.
The new export is already Z-up. Removed old base's90-degree X rotation, centred XY
and placed lowest Z at0. Dimensions approximately1.1904 x1.0922 x1.1851 m.
Base body stays(0,25,0), front -Y; launcher randomization uses explicit invisible
field_base_front site, avoiding the old CAD+Z-front assumption. Existing yaw-only
target reference uses the updated green geometry automatically.

Visual geometry retains ALL input triangles split into10 meshes under160k faces
each. An initial simplification attempted to close tiny parts across the recess,
so it was abandoned for visible meshes. A simplified invisible merged mesh and
existing coarse collision box remain for placement/collision; physical contact
geometry is still an approximation, not an exact concave collision model.
Some earlier intermediate reduced STLs remain unused in the generated asset folder.
No old source assets were deleted or overwritten. Geometry memory/render cost is
higher than a decimated mesh; no long-run performance benchmark performed.

Added prepare_base_stl.py, copied source STL, field_base_153409.stl/json and
mod/field_meshes/base_153409 assets. Modified dart_base_scene.py,
launcher_position.py and README.md. No new dependencies installed.
The preparation script refuses an existing output folder to avoid accidental reuse.
Verification: new scene compiles; front vector(0,-1); base position unchanged;
seed42 position/height initialization and front rendering completed. Two processed
sensor frames rendered; detection results recorded in
runs/base_replacement_check/sensor_exact/timing.json (a detection is not itself proof
of correct target identity). Full flight and long-run performance not tested.
EGL device permission warnings appeared while offscreen rendering succeeded.
Artifacts and front.png are in runs/base_replacement_check. Initial base.png is a
rear view; front.png is the final front view. Earlier sensor/ used discarded
simplified visuals; sensor_exact/ uses the final full geometry.
Backups of modified files: runs/base_replacement_backup. Restore those3 files after
checking subsequent edits to revert; new assets may remain unused without effect.

### 顶部停机板碰撞（仅碰撞层）

本次不修改任何STL、可见模型、材质、位置或朝向。通过与
runs/landing_collision_backup/dart_base_scene.py生成结果逐项比较，28个可见
几何（实际数量见runs/landing_visual_unchanged.json）、网格声明和三个场景body
变换一致。停机板维持原模型约27.5°倾角，不将其改平。

新增landing_collision.py和landing_collision.json，给153409基地生成隐藏在group2
的base_landing_plate。按新STL平面拟合，尺寸135×125mm、厚6mm；顶面中心
相对基地(-0.00025,-0.0901445,1.1244882)m。摩擦为仿真假设，可配置，未标定。
原覆盖整座基地的粗盒体顶面高于实际停机板，会造成空中接触，故在碰撞层
替换为结束于0.95m的较低粗略支撑盒。停机面之外的顶部细节没有完整碰撞分解，
不能把当前实现当成整座基地逐面精确碰撞模型。旧target_face接触已停用，
其可见组和全部视觉属性保持不变，避免旧目标占位盒造成额外接触。

新增landing_collision_check.py，启动：
~/.venvs/licheerv-sim/bin/python -B landing_collision_check.py

验收使用0.2184kg、边长30mm的独立方块，从停机板中心正上方落下，
接触始于0.166s；3秒后中心距斜面约0.014954m，与半边长15mm匹配，
速度范数约0.00367。偏离板中心X方向0.2m的负例无停机板接触，落到下方粗盒。
报告runs/landing_collision_20261205_154407/report.json；主场景编译通过且旧整座
proxy已不存在。第一次测试从法向偏移0.15m处释放，垂直下落接近板边缘并滑落，
该断言失败后改为中心正上方释放；没有将失败隐藏成稳定支撑。
未验证真实飞船落板、滑动/翻倒、停靠锁定或完整飞行；未添加吸附和控制。

修改dart_base_scene.py和README.md，新增上述三个碰撞文件；无资产、依赖、
目录移动或文件删除。实验/临时MJCF保存在runs/landing_collision_*，视觉一致性
报告位于runs/landing_visual_unchanged.json。备份在runs/landing_collision_backup。
回退时检查后续编辑，再恢复这两个修改文件并停用新增碰撞文件；模型无需恢复，
因为本次没有修改模型文件。

### Restore old base colours on the complete new STL

Active base palette is now mod/field_meshes/base_153409_colored/colors.json.
transfer_base_colors.py runs with the existing Windows Python scipy (no dependency
installed). It undoes the old colour export translation, rotates original CAD
coordinates Rx90 into the new STL frame, and queries densely sampled old surfaces
including a <=4mm barycentric lattice on large triangles. Reference samples must
be within3mm with surface-normal agreement>=0.9. This transfers the7 old colours,
including red strips, dark/light grey panels, emblem relief and green lamp.
391086 of1425892 faces have no reliable old counterpart and use neutral grey;
this includes missing modules and reference gaps. Counts are by triangle, not area.
The existing approximate green recess region is retained for new-only lamp faces.
This is a geometric colour transfer, not recovery of the new STL's absent materials;
small seams/new-only details may need manual colour refinement after inspection.

All1,425,892 source triangles are preserved exactly after the existing translation.
A sorted triangle-byte multiset comparison passed; see
runs/base_color_check/geometry_check.json. No original STL, old colour meshes,
collision settings, transforms, sensor configuration or dimensions were modified.
Only the active colour asset directory changed in dart_base_scene.py.
Verified new scene compilation, front rendering, base-front initialization and
unique green target lookup; no full flight/recognition regression performed.
Initial sparse transfer showed triangular neutral patches on large panels;
the final dense transfer resolves the visible front-panel gaps. First attempt
assets are retained in runs/base_color_backup/first_mapping, unused by scene.
EGL device permission warnings appeared but final image rendered successfully.

Added transfer_base_colors.py and mod/field_meshes/base_153409_colored assets;
modified dart_base_scene.py and README.md. No files deleted. The new first-pass
mapping directory was moved into the task backup; no original model was moved.
Backups of modified files: runs/base_color_backup. Restore those files after
checking for later edits to revert; generated assets can remain unused.
Final screenshot: runs/base_color_check/front.png. Restart original --viewer
entrypoint and press2 to inspect. The geometry remains the complete153409 export.

### Green emitter correction: conform to original lens

The first added cylinder protruded from the lens opening in oblique views and was
rejected. It is no longer used. prepare_green_lens.py extracts the curved front
optical surface from the unchanged153409 source STL, clips a smooth circular
emitting region on that surface, and reverses its inward-facing winding for
outward rendering. New vertices remain on source triangle planes; no extrusion or
forward offset is applied. Result is mod/field_meshes/base_green_lens.stl (959
triangles). Existing shell/colour geometry and landing collision configuration
remain unchanged. The emitter has contype/conaffinity0 and mass0, group1; it is
visible to sensor RGB and unaffected by H debug-overlay hiding.

base_light.json controls enabled, rgba and emission. center_m is the target-marker
position in base coordinates, not a geometry translation. The curved mesh is
already in base coordinates; regenerate it with prepare_green_lens.py to change
its surface selection. base_light.py inserts its material/mesh/geom; scene builder
uses these definitions and green_center prefers the explicit lamp-centre site.
Self-emission reproduces a bright green surface, not calibrated radiance, bloom,
automatic exposure, lens flare, white clipping or illumination of neighbouring
surfaces seen in the physical photo.

Actual render validation: front90deg, side45deg and opposite135deg images saved in
runs/lamp_fix_check/final_*.png; the side view no longer shows the floating disc.
Compiled emitter is non-contact. EGL permission warnings persisted but renders
succeeded. No full sensor-detection, flight or photometric calibration regression.
Modified dart_base_scene.py, rail_pitch.py and README.md; added base_light.py/json,
prepare_green_lens.py and derived lens mesh. Source STL, existing coloured shell,
landing_collision.py/json and spacecraft assets were not edited. No dependencies
installed. Intermediate diagnostic images are retained under runs/lamp_fix_check.
Backups of changed existing files: runs/lamp_fix_backup; restore only after checking
later edits to revert this lamp addition. Initial view_*.png show the rejected
cylinder; flush_*.png show intermediate clipping; final_*.png are the final version.

### Top housing recoloured black

The light-coloured top landing/light housing now uses exactly the existing black
palette value rgba(0.2,0.2,0.2,1). Light source surfaces in the housing region are
reassigned; the green emitter and other palette colours remain unchanged.
Added recolor_base_housing.py and base_153409_black_housing_final visual assets;
modified only the palette directory in dart_base_scene.py and this README.
Sorted triangle-byte multiset comparison with the previous coloured assets passed:
all1425892 visible triangles exactly unchanged. No source mesh, placement, sensor,
landing collision or physical parameter was edited. 198161 triangle colours changed.
First narrower bounds left white triangular pieces, so the region was expanded to
cover the complete top housing; unused initial assets remain in
base_153409_black_housing. Final native render is runs/black_housing_check/housing.png.
Compilation and rendering passed; EGL device permission warnings occurred but output
succeeded. Full flight/recognition regression not run for this colour-only change.
Backups: runs/black_housing_backup (scene and README); restore after checking later
edits to revert. No files deleted or moved, no dependencies installed.

### Two top-plate light strips: red with slight emission

Per user correction, the two narrow lamps flanking the top square plate are RED,
not blue. The reference colour is exactly the lower red strips rgba(1,0,0,1).
Only these two surfaces have added emission0.2 for slight brightening. No bloom,
physical lighting or exposure calibration is implied. Existing circular green
emitter and lower red stripes remain unchanged. The previously completed black
housing palette is retained; the active output does not use the earlier incomplete
black recolour shown in the user's old screenshot.

Added recolor_landing_strips.py and mod/field_meshes/base_153409_red_strips assets;
changed dart_base_scene.py palette path and support for per-colour emission, and
README.md. The script selects the existing two lens surfaces by local location,
plane and normal;489 faces on each side. No new emitting boxes or detached surfaces.
Full sorted triangle-byte comparison passed for all1425892 faces. Collision,
placement, sensors, source STL and existing green lens assets are unchanged.
Compiled scene and actual side45deg/top90deg renders passed; images are under
runs/red_strips_check. EGL device permission warnings appeared but output succeeded.
No full-flight/recognition regression performed. No dependencies installed, no files
deleted or moved. Backups of the two modified files: runs/red_strips_backup.
Restore after checking subsequent edits to revert; generated assets may remain unused.

独立刚体物理参数、随机化、IMU采集与验收：[docs/PHYSICS_BENCH.md](docs/PHYSICS_BENCH.md)。

### 独立飞船起飞演示

```bash
~/.venvs/licheerv-sim/bin/python -B ship_launch_trial.py --viewer --seed 42
```

打开后按空格起飞；1全景、2跟随（默认）、3机头相机。演示结束后保留窗口，
关闭即可退出。默认只展示2.5秒空中运动；--seconds可改演示时长，遇首次外部
接触即结束，不继续计算尚未验证的密集网格撞击。再次演示重新运行命令。
--speed沿用旧场景25m/s，只是当前演示初速度，不是计算得到的命中速度。
没有持续推力、轨迹修正、主动停靠或空气动力学校准。

独立生成新模型：从当前默认预览取得种子控制的XY、高度、pitch/yaw和世界
机身姿态，把船从不可见姿态支架释放到自由关节，保留其网格、质量、翼面、
相机和IMU。初速度方向严格使用机身局部-Z，即当前机头方向。
没有调用旧apply_launch_state的解析瞄准函数。保留现有水平朝向基准与偏移。
原场景生成器、模型文件、角度/位置配置和默认预览入口不修改。

每回合独立runs/ship_launch_trial_*目录：scene.xml、run.json、samples.csv、
samples.jsonl、trajectory.png。记录初始参数、MuJoCo/Python版本、IMU配置、
自由关节状态、世界位置/速度、首接触、最终速度和物理警告；传感器真值和
测量值仍分开。首接触不等于成功停靠，演示结束也不代表速度归零。

验证：种子42、25m/s、2.5s，501条200Hz样本，warnings为空；目录
runs/ship_launch_trial_20261205_162318。实际窗口测试空格、1/2/3切换与关闭通过；
GUI自动测试约1.401s提前关闭，状态stopped，warnings为空。
先前两次延长到撞地的实验在3.262s报约束arena内存不足，增至128M仍出现。
其触地后位置（包括穿地）不可用于可信的降落验收。当前入口首次接触即停止，
128M求解内存仅作用于试验副本；没有把该问题宣称修复。
受影响目录是runs/ship_launch_trial_20261205_162142和162211，保留供诊断。
真实飞船触地稳定性、气动、实机等价性未验证。

新增ship_launch_trial.py，仅修改README入口；没有覆盖旧模型或实验记录，
无依赖安装、删除、移动。产物集中runs/ship_launch_trial_*；README备份在
runs/ship_trial_readme_backup。回退只需停用新入口并撤销本说明，无需恢复场景。

基础动力学诊断、状态采集与15～17m/s对照：[docs/DYNAMICS_REVIEW.md](docs/DYNAMICS_REVIEW.md)。

试飞Reset重复发射、10秒上限和实时倍率：[docs/TRIAL_RESET_AND_TIMING.md](docs/TRIAL_RESET_AND_TIMING.md)。

最新试飞行为：已修复首次碰撞冻结，并将默认空气动力升级为 **32 单元 CAD 非线性面元/条带模型（`panel_strip`，含大攻角失速、25%→50% 动态压心、机身尾流遮挡、前翼下洗与尾板铰链气动反力矩）**，详见 [docs/NONLINEAR_PANEL_AERODYNAMICS.md](docs/NONLINEAR_PANEL_AERODYNAMICS.md)；仍可通过 `--aero-model ellipsoid` 切回旧 7 椭球模型对照（见 [docs/FLIGHT_AERODYNAMICS.md](docs/FLIGHT_AERODYNAMICS.md)）。上面的早期试飞结果为历史记录。

当前试飞随机化统一编辑`simulation_randomization.json`：位置/姿态、温湿度气压、
微风与传感器噪声。默认每次新启动抽新种子，`--seed 42`可固定复现。
P切换实时参数面板，H切换辅助线；配置与验收见
[docs/SIMULATION_RANDOMIZATION.md](docs/SIMULATION_RANDOMIZATION.md)。

当前目录与常用入口见 [PROJECT_GUIDE.md](PROJECT_GUIDE.md)。独立检查和模型工具已分别整理到tools/checks和tools/model。

### 试飞视觉检测结果窗口（2026-12-10）

```bash
bash start_simulation.sh            # MuJoCo 主窗口 + "GC4653 Front Camera" 检测结果窗口
```

`GC4653 Front Camera` 窗口现在显示**本次试飞的机头相机图像 + 视觉算法对这一帧的输出**，
不再是不做检测的原图。SPACE 发射后窗口随飞行更新（显示上限15 Hz）：

- 检出且形状可信：黄色框 + 红色中心十字，左上角 `已检出 绿色圆形灯 | DETECTED`；
- 只找到绿色候选、形状不能确认：画框，显示 `候选未确认 | GREEN CANDIDATE - SHAPE UNCONFIRMED`；
- 执行了检测但没有候选：`未检出 | NOT DETECTED`，不保留上一帧的框；
- `detect_stride` 跳过的帧：`本帧未执行检测`。

判定沿用 `green_light_detector.py` 的现有输出：`detected` 且 `shape_reliable`（面积≥9像素）才算已检出，
它只是启发式，不是严格的圆形证明。画面上的图和框永远来自同一帧。窗口标题同时显示状态和帧号。
主窗口按 `3` 仍是原图，可作对照；`--no-front-preview` 关闭该窗口。
`start_simulation.sh` 只启动试飞一个进程，不再同时启动独立的 `front_camera_preview.py`
（那个窗口用的是自己的静态场景，不是本次试飞）。

实现：`front_camera_window.py` 用 `FrontCamera(native_view=True)` 取机头原图，在后台线程渲染和检测，
主线程每帧只拷贝状态（约0.15 ms）并贴图。实测5秒试飞实时倍率0.92（旧原图窗口0.96-1.00）。
窗口按原始1280x720 1:1显示，避免几像素的灯在缩放中消失。
MuJoCo 自带字体没有中文字形，中文状态用 Pillow 绘制，字体依次取
`/mnt/c/Windows/Fonts/msyh.ttc`、`simhei.ttf`、Noto CJK、文泉驿；都找不到时只显示英文。

注意：相机固定在机身上，默认向上约33°发射时灯常在画面下缘之外，此时算法的真实输出就是未检出，
窗口如实显示未检出。seed 0 的试飞里出现了 候选未确认 → 已检出 → 未检出 的完整变化。

验证（`runs/flight_vision_check/run_det/`）：seed 0、5秒试飞，记录105个显示帧：
未检出73、候选未确认19、已检出13，框随灯移动，灯离开画面后框消失。
截图为同目录下 `frame_0001_candidate_window.png`、`frame_0026_detected_window.png`、
`frame_0040_not_detected_window.png`。未验证：R/N 重置后的长时间运行、无 Pillow 或无中文字体的环境、
detect_stride>1 的实际显示。备份在 `runs/flight_vision_backup/`（`front_camera_window.py`、
`ship_launch_trial.py`、`start_simulation.sh`、`README.md`），恢复这四个文件即可回退。
