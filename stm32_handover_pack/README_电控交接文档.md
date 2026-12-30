# STM32 RL 内环飞控部署 & 双目标低延迟联调交接文档（v4-Max ④ 号小脑 + UART v2.1）

> **更新日期**：2026-12-30  
> **配套小脑版本**：④ 号 `v4-Max` 对称 8 方向小脑（`inner_overload_v4_balanced8dir_20261228/best_inner_loop.pt`）  
> **配套上位机（LicheeRV Nano）**：`rl_vision` 双目标版（基地 `rm2027_base.rlp` `82.60%` + 前哨 `rm2027_outpost.rlp` `84.30%`，全自动离轨空气阻力秒切）

---

## 一、上下位机极简分工（30 秒看懂）

```text
  [ICM-42688-P] ──200Hz──▶ [ STM32 (唯一一套 ④号 v4-Max 小脑) ] ──330Hz PWM──▶ [ 4 路尾舵 ]
                                 │            ▲
             CMD 0x02 v2.1 (58B) │ 200Hz      │ 100Hz  CMD 0x05 (28B)
             921600 bps (0.63ms) │            │        921600 bps (0.30ms)
                                 ▼            │
  [GC4653 80fps] ────────▶ [ LicheeRV Nano (80fps视觉 + 基地/前哨双大脑 + 阻力秒切) ]
```

- **STM32（下位机）只管 3 件事，永远不需要切模型**：
  1. **200 Hz 读 IMU（ICM-42688-P）**并更新姿态/重力向量 `g_body`；
  2. **200 Hz 通过 UART v2.1（`921600 bps`，58 字节，传输仅 `0.63 ms`）**把姿态、角速度 `gx,gy,gz`、**三轴加速度 `ax,ay,az`** 和滑轨状态 `on_rail` 发给 LicheeRV Nano；
  3. **50 Hz 跑 ④ 号 `v4-Max` 通用小脑**（基地与前哨共用一套小脑，INT8 仅 `30.5 KB Flash`、`< 0.5 ms`），把 LicheeRV 发来的 `(cmd_ax, cmd_ay)` 跟踪为 4 路尾舵偏角，330 Hz PWM 输出。
- **LicheeRV Nano（上位机）包办视觉、双大脑与自动测速切换**：
  - 离轨瞬间（`on_rail: 1 → 0`），LicheeRV 接收 STM32 200 Hz 发来的自由飞行轴向阻力 `+az`（前哨 `~3.07 m/s²` vs 基地 `~5.33 m/s²`，绝不触碰 `±16g` 饱和），约 **`10~15 ms` 秒切**并在 **`45 ms`（约 9 帧均值）永久锁存**本发目标，全程 50 Hz 推理 + 100 Hz 下发 `CMD 0x05`。

> **为什么网络推理保持 50 Hz 而串口拉高到 200 Hz / 100 Hz @ 921600 bps？**  
> 神经网络的 6 帧/10 帧历史滑窗（`obs_stack`）是在 `dt = 20 ms`（50 Hz）下训练的，推理节拍保持 50 Hz 才能保证动态特性与仿真 100% 一致；而将 **波特率提到 `921600 bps`、上行提至 `200 Hz`、下行提至 `100 Hz`** 后，串口总线占用率仍仅 `12.6% / 3.0%`，既能把 IMU 传输延迟压到 **`~3 ms`**、把自动切目标缩短到 **`15~45 ms`**，又让单包丢帧恢复时间减半至 **`10 ms`**！

---

## 二、模型输入与输出定义（电控必看）

### 2.1 STM32 内环小脑（`inner_loop_weights.h`，④ 号 `v4-Max`）

- **小脑实测性能**：左右满舵对称误差仅 `0.4%`（`+2.51 / -2.50`）、转向滚转 `16.5°/s`、覆盖 `9.5~19.5 m/s` 全空速与 1–2 级风；INT8 逐行量化 `31,216 B`（`~30.5 KB Flash`，平均误差 `0.0037`；若 Flash 余量 `> 115 KB` 也可用 `export_stm32_inner_loop.py --quant fp32` 导出零误差 FP32 版本）。
- **输入（90 维 = 最近 6 帧 × 15 维/帧，每 20 ms 滑窗更新 1 帧）**：

| 单帧索引 | 物理量 | 单位 | 代码内缩放与限幅 | 来源 |
| :---: | :--- | :--- | :--- | :--- |
| `0..2` | 陀螺仪 `gx, gy, gz` | `rad/s` | `clamp(gyro / 5.0, -5, 5)` | STM32 本机 IMU |
| `3..5` | 加速度计（比力）`ax, ay, az` | `m/s²` | `clamp(accel / 10.0, -5, 5)` | STM32 本机 IMU（**不要减重力**） |
| `6..8` | 机体系单位重力向量 `g_bx, g_by, g_bz` | 无量纲 | 单位向量，静止水平 `(0, -1, 0)` | `InnerLoop_UpdateIMU200Hz()` 自动估算 |
| `9..12` | 上一拍网络输出 `prev_act[0..3]` | `[-1, 1]` | 初始为 `0` | `InnerLoop_Step50Hz()` 自动维护 |
| `13..14` | 目标过载指令 `ax_cmd, ay_cmd` | `m/s²` | `clamp(cmd / 6.0, -1.5, 1.5)` | 串口收 Nano（或内置阶跃测试模式） |

- **输出（4 维 `act[0..3] ∈ [-1, 1]` → v2 抗饱和混控 → 4 路尾舵偏角与 PWM）**：
  - 训练限幅 **`angle_limit_deg = 60.0f`**（`inner_loop_ctrl.c` 已同步更新为 `60.0f`；若实机机械连杆行程小于 `60°`，请按实测机械限位下调避免堵转）。
  - 通道顺序（从机尾向前看）：`ch0` 右下 (`link_001`) | `ch1` 左下 (`link_003`) | `ch2` 左上 (`link_004`) | `ch3` 右上 (`link_005`)。

---

## 三、Nano ↔ STM32 串口通讯协议（UART v2.1，推荐 `921600 bps 8N1`）

```text
帧格式： 0xA5  0x5A  |  LEN(1B)  |  SEQ(1B)  |  CMD(1B)  |  PAYLOAD(LEN B)  |  CRC16_L  CRC16_H
校验：   CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF)，校验范围 [LEN, SEQ, CMD, PAYLOAD]
```

### 3.1 STM32 → Nano：上报全量 IMU 与状态（`CMD = 0x02` v2.1，`LEN = 51`，整帧 **58 B**，**200 Hz**）
Payload 结构体 `UartV2_McuV21Wire_t`（`#pragma pack(1)`，与 `rl_vision/src/uart_v2_codec.cpp` 字节级 100% 对齐）：

| 偏移 | 类型 | 字段 | 说明 |
| :---: | :--- | :--- | :--- |
| `0..3` | `uint32_t` | `mcu_us` | STM32 单调微秒时间戳（供 Nano 精确算 `dt`） |
| `4` | `uint8_t` | `state` | 当前飞行状态 `FlightState_t`（0待机/1导轨/2阶跃/3直飞/4制导） |
| `5` | `uint8_t` | `flags` | `bit0`: `on_rail`（1在轨/0离轨）；`bit1`: `watchdog`；`bit2`: `imu_ok`；`bit3`: `impact`；`bit5`: 黑匣子触发上升沿 |
| `6..7` | `uint16_t` | `vbat_mv` | 电池电压（`mV`，无采样填 `0`） |
| `8..13` | `3 × int16_t` | `roll/pitch/yaw_cdeg` | 欧拉角 × `100`（`0.01°`，限幅 `±327°`） |
| `14..25` | `3 × float` | `gx, gy, gz` | 机体系三轴角速度（**`rad/s`**） |
| `26..37` | `3 × float` | `ax, ay, az` | 机体系三轴比力加速度（**`m/s²`**，**不要减重力**；离轨后 `+az` 即空气阻力，供 Nano 自动切前哨/基地！） |
| `38..45` | `4 × int16_t` | `fin_out_cdeg[4]` | 4 路尾舵角度 × `100`（`0.01°`，用于黑匣子对齐） |
| `46` | `uint8_t` | `last_rx_seq` | STM32 最近收到 Nano `CMD 0x05` 的 `SEQ` |
| `47..50` | `uint32_t` | `last_rx_age_us` | 距最近收到 Nano `CMD 0x05` 的微秒数 |

### 3.2 Nano → STM32：下发过载指令（`CMD = 0x05`，`LEN = 21`，整帧 **28 B**，**100 Hz**）
Payload 结构体 `UartV2_RlCmdPayload_t`（`#pragma pack(1)`，与旧版完全兼容）：

| 偏移 | 类型 | 字段 | 说明 |
| :---: | :--- | :--- | :--- |
| `0` | `uint8_t` | `vis_detected` | 1=检测到绿灯，0=未检测到 |
| `1..4` | `float` | `cmd_ax` | 目标横向过载（`m/s²`，喂给内环 `ax_cmd`，`>0` 向机右） |
| `5..8` | `float` | `cmd_ay` | 目标法向/升力过载（`m/s²`，喂给内环 `ay_cmd`，`>0` 向上拉起） |
| `9..12` | `float` | `vis_yaw_deg` | 绿灯偏航角（度，仅记录） |
| `13..16` | `float` | `vis_pitch_deg` | 绿灯俯仰角（度，仅记录） |
| `17..20` | `float` | `vis_dist_m` | 估算距离（米，仅记录） |

---

## 四、压缩包文件清单

```text
stm32_handover_pack/
├── README_电控交接文档.md              # 本文档
├── stm32_src/                          # 直接拷贝进 STM32 工程编译（零外部库依赖）
│   ├── inner_loop_weights.h            # 最新 ④ 号 v4-Max 小脑 INT8 权重（~30.5 KB Flash）
│   ├── inner_loop_ctrl.h / .c          # 50Hz RL 推理 + v2 抗饱和混控（60°）+ 200Hz 重力/阻力估算
│   ├── uart_v2_link.h / .c             # UART v2.1 58B 上行打包 + 28B CMD 0x05 解析（921600 bps）
│   ├── flight_telemetry_log.h / .c     # 150 字节定长二进制黑匣子（含 CRC16，50Hz 仅 7.5 KB/s）
│   └── stm32_main_example.c            # CubeMX / FreeRTOS 200Hz IMU+TX + 50Hz RL 完整接入模板
└── tools/
    └── parse_and_audit_flight_log.py   # 飞完后电脑端一键解包 .bin -> .csv + 打印 Sim2Real 核对报告
```

---

## 五、电控接入步骤（4 步搞定）

1. **加文件 & 开 FPU**：将 `stm32_src/` 下 `.c/.h` 加入工程，开启硬件 FPU（`-mfloat-abi=hard`）和 `-O2`；串口配置为 **`921600 bps, 8N1` + DMA 收发**（若线长干扰大，两边可同步降为 `460800 bps`）。
2. **对齐坐标系与机械参数**：
   - `IMU_ReadBodyFrame()` 必须输出 `base_link` 系（**`+X` 右、`+Y` 上、`-Z` 机头**），陀螺仪 `rad/s`，加速度计原始比力 `m/s²`（水平静止 `ay ≈ +9.81`，离轨自由飞行迎风阻力 `az ≈ +3.0 ~ +5.3`）。
   - 在 `App_FlightCtrl_Init()` 填好地面标定的 `angle_limit_deg`、`fin_trim_deg[4]`、`fin_sign[4]`。
3. **挂两个定时器**：
   - **200 Hz（5 ms）**：`App_Task_IMU_And_NanoTx_200Hz()`（读 IMU → 更新姿态/重力 → 立即发 58 B UART v2.1 帧给 Nano）。
   - **50 Hz（20 ms）**：`App_Task_Control_50Hz(enable_step_test)`（跑 ④ 号 `v4-Max` 小脑 → 写 330 Hz PWM → 录 150 B 黑匣子）。
4. **上天前 3 分钟必检**：
   - **极性检查**：给 `cmd=(0,0)`，手持机身右滚/抬头/左偏，确认 4 片尾舵均向**阻碍转动（负反馈阻尼）**方向偏转；反向则改 `fin_sign[i] = -1.0f`。
   - **静止水平读数**：确认 `accel ≈ (0, +9.81, 0)`、`g_body ≈ (0, -1.0, 0)`、`roll ≈ 0°`、`pitch ≈ 0°`。
   - **LicheeRV 联调读数**：连上 Nano 后看 5 秒状态栏，确认 `rx_mcu` 每秒涨 `~200`、`uart_tx` 每秒涨 `~100`、STM32 端 `uart_crc_err == 0`、`uart_rx_age_ms <= 15 ms`。
