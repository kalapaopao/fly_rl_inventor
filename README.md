<div align="center">

# Fly RL Inventor

**6-DOF Unpowered Guided Spacecraft — High-Fidelity MuJoCo Warp (GPU) Sim2Real RL Platform**

[![Physics](https://img.shields.io/badge/Physics-MuJoCo%20Warp%20GPU-76B900?style=flat-square&logo=nvidia)](https://github.com/google-deepmind/mujoco_warp)
[![RL](https://img.shields.io/badge/RL-Asymmetric%20PPO-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![Aerodynamics](https://img.shields.io/badge/Aero-32--Panel%20Nonlinear-007ACC?style=flat-square)]()
[![Sim2Real](https://img.shields.io/badge/Hardware-LicheeRV%20Nano%20%2B%20STM32-1E88E5?style=flat-square)]()
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python)]()

*从 0.5 m 滑轨弹射、32 面元非线性气动、LicheeRV Nano 视觉/STM32 延迟链路，到 RTX GPU 4096 并行强化学习训练与 60 FPS 3D 交互验收的一体化工程平台。*

[演示视频](#-演示视频) • [训练成果](#-最新训练成果) • [核心特性](#-核心特性) • [系统架构](#-系统架构) • [快速开始](#-快速开始) • [实机部署](#-实机部署) • [目录结构](#-目录结构)

</div>

---

## 🎬 演示视频

<div align="center">
  <a href="docs/vedio/放到仓库主页的视频.mp4" title="点击查看高清原视频 (1266×700 60fps)">
    <img src="docs/vedio/demo.gif" alt="Fly RL Inventor 飞行演示" width="820" />
  </a>
  <br/>
  <sub>▲ 实时演示动图（自动循环播放） · <a href="docs/vedio/放到仓库主页的视频.mp4">点击查看高清原版 MP4（1266×700 · 60 FPS · 1.4 MB）</a></sub>
</div>

---

## 🏆 最新训练成果

在全随机化室内实战环境（Full-DR, `cur=1.00`，含风扰、出轨扰动、气动/质量/惯量偏差、80 Hz 相机延迟与漏检、UART 抖动丢包）下的大样本验证对比：

| 指标 | v3.1 Baseline (1.5B Pure PPO) | **v4.0 分层蒸馏 + PPO (100% 机载)** |
| :--- | :---: | :---: |
| **验证样本量** | `12,913` episodes | `6,177` episodes |
| **顶部得分板命中率（13.5×12.5 cm）** | `77.44%` | **`80.95%`** |
| **基地 + 顶板总命中率** | `99.69%` | **`99.76%`** |
| **机头 3D 落点精度（CEP）** | `6.88 cm` | **`6.47 cm`** |
| **三轴平均误差 `|dX|, |dY|, |dZ|`** | `[4.33, 3.79, 4.42] cm` | **`[4.12, 3.55, 4.13] cm`** |

---

## ✨ 核心特性

| 维度 | 实现细节 |
| :--- | :--- |
| **🚀 官方 MuJoCo Warp (GPU) 引擎** | RTX 5060 `B=4096` 并行吞吐 **`11,600+ control-FPS`**；与 CPU 原生 MuJoCo 飞行误差 **`< 1 mm`**、首次碰撞时刻差 **`0.0 ms`** |
| **🌬️ 32 面元非线性气动** | 基于原 CAD 提取（机身 8 段 + 4 固定 X 翼 12 面元 + 4 活动尾板 12 面元），实时计算攻角/侧滑/失速/尾板铰链载荷并注入 Warp |
| **🎯 100% Sim2Real 观测与链路** | 完整模拟 **LicheeRV Nano（80 Hz 视觉 + 50 Hz PPO）↔ UART v2（延迟/抖动/丢包）↔ STM32（200 Hz IMU 50 Hz DLPF + 330 Hz 舵机）** |
| **📚 6 阶段自适应课程学习** | 3 次评估滑动窗口防抖晋级（`0.00 → 0.25 → 0.50 → 0.75 → 1.00 → 1.25 全阶段融合`），原生 per-world 质量/惯量/质心 DR |
| **🎮 极简工作台 & 60 FPS 验收** | 一键打开 **60 FPS 流畅试飞**、**场景随机化参数面板**、**通讯链路监控面板**、**GPU 训练与双页 8 图诊断面板** |

---

## 🏗️ 系统架构

```mermaid
flowchart LR
    subgraph GPU["MuJoCo Warp (GPU) · 4096 并行环境 (1 ms 物理步)"]
        RAIL["0.5m 弹射滑轨<br/>挂钩脱轨扰动"] --> RIGID["MuJoCo Warp 刚体与接触<br/>14 碰撞代理 · per-world DR"]
        AERO["32 面元非线性气动<br/>温湿度/气压/风场"] -->|xfrc / qfrc| RIGID
    end

    subgraph HW["Sim2Real 硬件延迟链路"]
        CAM["0° 水平机头相机<br/>80 Hz · 12~18 ms 延迟"] --> NANO["LicheeRV Nano<br/>绿灯识别 + 50 Hz PPO Actor"]
        IMU["ICM-42688 IMU<br/>200 Hz · 50 Hz DLPF"] -->|SPI + UART 上行| NANO
        NANO -->|UART 下行延迟/抖动| STM32["STM32 电控<br/>330 Hz PWM 舵机限速/滞后"]
    end

    RIGID --> CAM
    RIGID --> IMU
    STM32 -->|4 路尾板角度| RIGID
```

---

## ⚡ 快速开始

### 1. 启动极简图形工作台（推荐）
提供 4 个核心入口：**单次 60 FPS 流畅试飞**、**场景随机化参数面板**、**通讯链路面板**、**MuJoCo Warp GPU 训练面板**。

<div align="center">
  <img src="docs/show/真实赛场俯视图.png" alt="RM2027 真实赛场俯视图与双目标发射夹角" width="820" />
  <br/>
  <sub>▲ RM2027 真实赛场几何布局（前哨站 `15.20 m / 10.5°` · 敌方基地 `24.44 m / 15.8°` 对齐建模）</sub>
</div>

<br/>

<div align="center">
  <img src="docs/show/场景调参.png" alt="RM2027 场景随机化与 D 形落点散布区调参面板" width="820" />
  <br/>
  <sub>▲ 场景随机化与落点散布区参数面板（支持敌方基地 / 前哨站一键预设、基地随机滑块与双目标俯视联动）</sub>
</div>

<br/>

<div align="center">
  <img src="docs/show/训练面板.png" alt="MuJoCo Warp GPU 分层训练与实时诊断面板" width="820" />
  <br/>
  <sub>▲ MuJoCo Warp GPU 分层训练面板（实时资源监控、基地/前哨双专家断点管理、实时曲线诊断与一键 3D 回放）</sub>
</div>

```bash
# WSL / Linux
cd /mnt/e/study/rl_LicheeRV_nano && DISPLAY=:0 ~/.venvs/licheerv-sim/bin/python -B ui/warp_acceptance_panel.py
```

```powershell
# Windows PowerShell 一键启动
wsl -e bash -lc "cd /mnt/e/study/rl_LicheeRV_nano && DISPLAY=:0 /home/admin123/.venvs/licheerv-sim/bin/python -B ui/warp_acceptance_panel.py"
```

### 2. 单独启动常用模块

| 用途 | 命令 |
| :--- | :--- |
| **60 FPS 单次 3D 交互试飞** | `python -B sim/ship_launch_trial.py --viewer` |
| **GPU 强化学习训练面板** | `python -B ui/rl_train_panel.py` |
| **命令行无头 Warp GPU 训练** | `python -B rl/train_rl_gpu.py --backend warp --n-envs 4096 --batch-size 4096 --total-timesteps 100000000` |
| **通讯链路与延迟监控面板** | `python -B ui/link_monitor_panel.py` |
| **场景随机化参数编辑器** | `python -B ui/initialization_editor.py` |

### 3. 3D 交互试飞快捷键

| 按键 | 功能 |
| :---: | :--- |
| `SPACE` | 发射 / 暂停 |
| `R` / `N` | 重放当前种子 / 随机下一局 |
| `1` ~ `5` | 切换视角：`1` 全景 · `2` 追踪 · `3` 机头 0° · `4` 视觉锁定 0° · `5` 基地近景 |
| `H` / `P` / `Z` | 显示发射扇区辅助线 / 显示随机化参数表 / 显示 **蓝(顶板)·红(上部)·绿(底座)** 3D 得分盒 |

---

## 📐 仿真与硬件规格

| 模块 | 关键参数（统一配置：`simulation_randomization.json` / `front_camera.json`） |
| :--- | :--- |
| **发射区与姿态** | 距离 `23 ~ 27 m`（距离自适应初速 `v0(R) ± 0.25 m/s`）、扇区 `40°`（`±20°`）、高度 `0.65 ~ 0.75 m`、仰角 `33.0° ± 1.5°`、偏航 `±2.0°` |
| **机头相机** | `0°` 水平横装 `1280 × 720`（有效裁剪 `1088`）、`80 Hz`、安装偏差 `±0.5°`、像素抖动 `0~2 px`、漏检 `0~5%` |
| **室内实战扰动 (`1.00`)** | 平均风 `0 ~ 0.5 m/s`（阵风 `±0.15 m/s`）、出轨三轴角速度 `±15 deg/s`、舵机零偏 `±0.8°`、气动 `±10%`、质量 `±4%` / 惯量 `±8%` |
| **目标得分体系** | 顶部 `13.5 × 12.5 cm`（27.5° 倾角）`base_landing_plate` 最高分 > 上部红框区 > 下部绿框底座 > 脱靶按距扣分 |
| **命中黑匣子采集** | 评估命中顶板时自动保存全量随机化参数 + 50 Hz 飞行与 4 尾板时序 CSV（`hit_data_collector.py`） |

---

## 🔧 实机部署（STM32 + LicheeRV Nano）

采用**分层部署架构**，外环与内环通过 UART v2 二进制协议解耦：
- **LicheeRV Nano（外环制导，50 Hz）**：视觉绿灯识别 + 外环策略输出 2 维目标气动过载 `[cmd_ax, cmd_ay]`（`CMD 0x05` 下发）。
- **STM32（内环飞控，50 Hz 推理 / 330 Hz 舵机 PWM）**：零依赖纯 C 神经网络（`90 → 128 → 128 → 4`，约 112 KB Flash，F4/H7 硬件 FPU 耗时 `< 0.5 ms`）+ v2 抗饱和 X 尾混控 + 150 B 黑匣子 Sim2Real 遥测。

- 权重导出工具：[`tools/export_stm32_inner_loop.py`](tools/export_stm32_inner_loop.py)
- STM32 部署指南与 C 源码交接包：[`docs/STM32_INNER_LOOP_DEPLOY.md`](docs/STM32_INNER_LOOP_DEPLOY.md) / [`stm32_handover_pack/`](stm32_handover_pack/)

---

## 📁 目录结构

```text
fly_rl_inventor/
├── configs/                       # 全部 11 个仿真/相机/IMU/气动/随机化 JSON 配置
│   ├── simulation_randomization.json
│   ├── front_camera.json
│   ├── flight_aerodynamics.json
│   └── ...
├── sim/                           # MuJoCo 物理场景、气动、传感器、链路、Warp GPU 与 3D 试飞
│   ├── gpu_dart_env.py            # 4096/8192 并行 Warp GPU / PyTorch 物理与气动环境
│   ├── warp_collision_model.py    # 16 几何体极简碰撞代理生成器
│   ├── ship_launch_trial.py       # 60 FPS 原生 MuJoCo 交互试飞与 RL 3D 回放
│   ├── launch_session.py          # 单局试飞会话、滑轨与遥测记录
│   ├── flight_aerodynamics.py     # 32 面元非线性气动核心引擎
│   ├── launch_rail.py             # 0.5 m 倾斜挂钩滑轨弹射模型
│   └── vision_mcu_link.py         # LicheeRV ↔ UART v2 ↔ STM32 通信链路仿真
├── rl/                            # RL 环境、双专家/分层训练脚本、控制器与评估
│   ├── train_rm2027_dual_specialist.py
│   ├── train_outer_loop_gpu.py
│   ├── train_inner_loop_gpu.py
│   ├── train_rl_gpu.py
│   ├── rl_policy_controller.py
│   ├── outer_loop_env.py / inner_loop_env.py / dart_rl_env.py
│   └── warp_evaluation.py / eval_rl.py
├── ui/                            # 图形面板与可视化窗口
│   ├── rl_train_panel.py          # PPO GPU 训练控制与实时曲线诊断面板
│   ├── warp_acceptance_panel.py   # 极简图形工作台入口
│   ├── initialization_editor.py   # 场景/天气/传感器随机化参数编辑器
│   ├── link_monitor_panel.py      # 上下位机全链路延迟监控面板
│   └── front_camera_window.py     # 前视相机与检测预览窗口
├── scripts/                       # 启动脚本、台架测试、验收与数据采集流水线
│   ├── start_acceptance.sh / start_simulation.sh / check_deps.sh
│   ├── acceptance.py / imu_bench.py / physics_bench.py / servo_static_bench.py
│   └── collect_hit_seeds.py / hit_data_collector.py / run_overnight_pipeline.py
├── rl_vision/                     # LicheeRV Nano 板端 C++ 视觉 + 双模型 .rlp 推理工程
├── stm32_handover_pack/           # STM32 内环飞控 C 源码与电控交接包
├── mod/                           # 运行时 3D 网格与 MJCF 模型（超大 .stp 已忽略）
├── tools/                         # 自动化检查、模型处理与数据集辅助工具
└── docs/                          # 设计文档与交接报告
```

---

## 🔄 版本管理规范

* 大体积训练产出（`runs/`、`seed/`）、原始超大 CAD（`mod/*.stp`）、视频与临时备份已通过 `.gitignore` 严格隔离；
* 里程碑发布使用语义化 Tag（如 `v1.0-warp-gpu-ready`），重大实验改动推荐独立分支验证通过后再合入 `main`。
* 历史详细技术笔记归档于 [`docs/LEGACY_README_NOTES.md`](docs/LEGACY_README_NOTES.md) 与 [`PROJECT_GUIDE.md`](PROJECT_GUIDE.md)。
