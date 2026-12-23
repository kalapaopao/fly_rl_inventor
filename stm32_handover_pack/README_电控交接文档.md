# STM32 RL 内环飞控部署 & 首次实飞 Sim2Real 数采交接文档

---

## 一、核心原理（30 秒看懂）

整个飞控采用**内外环分层架构**：
- **外环（LicheeRV Nano，50 Hz）**：看绿灯，算目标过载指令 `(ax_cmd, ay_cmd)`（单位 `m/s²`），通过串口发给 STM32。
- **内环（STM32，50 Hz 推理 + 330 Hz 舵机 PWM）**：只看本机 6 轴 IMU 和目标 `(ax_cmd, ay_cmd)`，用纯 C 神经网络（`90 → 128 → 128 → 4`，**INT8 逐行量化后仅 30.5 KB Flash**，**< 0.5 ms/次**）直接输出 4 路尾舵偏角，稳定机身并跟踪目标过载。

**本次交付目的**：先把内环跑在 STM32 上**实飞一次**，同时把**通信、尾流板/舵机响应、重力姿态、空气阻力**全量录下来，用配套 Python 脚本直接算出**真实环境 vs 仿真环境的差距（Sim2Real Gap）**。

---

## 二、模型输入与输出定义（电控必看）

### 2.1 STM32 内环模型（`best_inner_loop.pt` → `inner_loop_weights.h`）

- **输入（90 维 = 最近 6 帧 × 15 维/帧，旧帧在前、新帧在后，每 20 ms 滑窗更新 1 帧）**：

| 单帧索引 | 物理量 | 单位 | 代码内缩放与限幅 | 来源 |
| :---: | :--- | :--- | :--- | :--- |
| `0..2` | 陀螺仪 `gx, gy, gz` | `rad/s` | `clamp(gyro / 5.0, -5, 5)` | STM32 本机 IMU |
| `3..5` | 加速度计（比力）`ax, ay, az` | `m/s²` | `clamp(accel / 10.0, -5, 5)` | STM32 本机 IMU（**不要减重力**） |
| `6..8` | 机体系单位重力向量 `g_bx, g_by, g_bz` | 无量纲 | 单位向量，静止水平时 `(0, -1, 0)` | `InnerLoop_UpdateIMU200Hz()` 自动估算 |
| `9..12` | 上一拍网络输出 `prev_act[0..3]` | `[-1, 1]` | 初始为 `0` | `InnerLoop_Step50Hz()` 自动维护 |
| `13..14` | 目标过载指令 `ax_cmd, ay_cmd` | `m/s²` | `clamp(cmd / 6.0, -1.5, 1.5)` | 串口收 Nano（或内置阶跃测试模式） |

> 展平为 90 维后，代码会自动做 `(x - mean) / std` 归一化并限幅 `[-10, 10]`，无需手动处理。

- **输出（4 维虚拟控制量 `act[0..3] ∈ [-1, 1]` → 混控为 4 路尾舵偏角与 PWM）**：
  - `act[0]`：俯仰 Pitch（权重 `0.75`）
  - `act[1]`：偏航 Yaw（权重 `0.75`，且 `|p|+|y|` 超过 `0.85` 自动等比压缩，防舵面饱和）
  - `act[2]`：滚转阻尼 Roll（权重 `0.18`）
  - `act[3]`：零空间对称微调（权重 `0.06`）
  - 经 `InnerLoop_MixToFinsDeg()` 混控后输出 **4 路尾舵偏角 `fin_deg[0..3]`（单位：度）** 及 **4 路 PWM 脉宽 `pwm_us[0..3]`（微秒）**：
    - `ch0`：右下 (`link_001`) | `ch1`：左下 (`link_003`) | `ch2`：左上 (`link_004`) | `ch3`：右上 (`link_005`)（从机尾向前看）

### 2.2 LicheeRV Nano 外环模型（供联调参考）
- **输入**：摄像头绿灯目标位置/速率 + STM32 上行的姿态/角速度。
- **输出**：2 维目标气动过载 `[cmd_ax, cmd_ay]`（单位 `m/s²`，范围 `[-6.0, +6.0]`），`cmd_ax > 0` 向机右机动，`cmd_ay > 0` 向上拉起。

---

## 三、Nano ↔ STM32 串口通讯协议（UART v2）

沿用现有二进制协议框架（小端序，`uart_v2_link.c/.h` 已实现好解析与打包，直接调用即可）：

```text
帧格式： 0xA5  0x5A  |  LEN(1B)  |  SEQ(1B)  |  CMD(1B)  |  PAYLOAD(LEN B)  |  CRC16_L  CRC16_H
校验：   CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF)，校验范围 [LEN, SEQ, CMD, PAYLOAD]
```

### 3.1 Nano → STM32：下发过载指令（`CMD = 0x05`，`LEN = 21`，整帧 28 B，50 Hz）
Payload 结构体 `UartV2_RlCmdPayload_t`（`#pragma pack(1)`）：

| 偏移 | 类型 | 字段 | 说明 |
| :---: | :--- | :--- | :--- |
| `0` | `uint8_t` | `vis_detected` | 1=检测到绿灯，0=未检测到 |
| `1..4` | `float` | `cmd_ax` | 目标横向过载（`m/s²`，喂给内环 `ax_cmd`） |
| `5..8` | `float` | `cmd_ay` | 目标法向/升力过载（`m/s²`，喂给内环 `ay_cmd`） |
| `9..12` | `float` | `vis_yaw_deg` | 绿灯偏航角（度，仅用于黑匣子记录核对） |
| `13..16` | `float` | `vis_pitch_deg` | 绿灯俯仰角（度，仅用于黑匣子记录核对） |
| `17..20` | `float` | `vis_dist_m` | 估算距离（米，仅用于黑匣子记录核对） |

### 3.2 STM32 → Nano：上报姿态与角速度（`CMD = 0x02`，`LEN = 26`，整帧 33 B，100 Hz）
Payload 结构体 `UartV2_McuStatePayload_t`（`#pragma pack(1)`，与现有 `uart_v2_frames.py` 完全一致）：

| 偏移 | 类型 | 字段 | 说明 |
| :---: | :--- | :--- | :--- |
| `0` | `uint8_t` | `state` | 当前飞行状态 `FlightState_t`（0待机/1导轨/2阶跃测试/3稳态/4制导） |
| `1` | `uint8_t` | `flags` | `bit0`: `rail_on`，`bit1`: `watchdog_active` |
| `2..13` | `3 × float` | `roll, pitch, yaw` | 欧拉角（度） |
| `14..25` | `3 × float` | `gx, gy, gz` | 机体系三轴角速度（`rad/s`） |

### 3.3 STM32 端怎么调通讯代码
- **接收**：在串口中断/DMA 回调里逐字节喂入 `UartV2_FeedByte(&g_uart, byte, HAL_GetMicros())`，自动校验 CRC、统计丢包数，并更新 `g_uart.last_cmd.cmd_ax / cmd_ay`。
- **发送**：在 100 Hz 定时器里调用 `UartV2_BuildMcuStateFrame(seq++, &tx_payload, tx_buf)` 得到 33 字节直接串口发出。
- **断联保护**：若超过 `100 ms` 未收到有效 `CMD 0x05`，STM32 自动将 `(cmd_ax, cmd_ay)` 置 `(0, 0)` 进入零过载直线稳态滑翔。

---

## 四、压缩包文件清单

```text
stm32_handover_pack/
├── README_电控交接文档.md              # 本文档
├── stm32_src/                          # 直接拷贝进 STM32 工程编译（零外部库依赖）
│   ├── inner_loop_weights.h            # 已导出好的 INT8 量化真实权重（仅 30.5 KB Flash，平均误差 0.28%）
│   ├── inner_loop_ctrl.h / .c          # 50Hz RL 推理 + v2 抗饱和混控 + 200Hz 重力/空气阻力估算
│   ├── uart_v2_link.h / .c             # Nano <-> STM32 串口 v2 协议解析与打包（CMD 0x05 / 0x02）
│   ├── flight_telemetry_log.h / .c     # 150 字节定长二进制黑匣子（含 CRC16，50Hz 仅 7.5 KB/s）
│   └── stm32_main_example.c            # CubeMX / FreeRTOS 完整接入模板
└── tools/
    └── parse_and_audit_flight_log.py   # 飞完后电脑端一键解包 .bin -> .csv + 打印 Sim2Real 核对报告
```

---

## 五、电控接入步骤（4 步搞定）

1. **加文件 & 开 FPU**：将 `stm32_src/` 下 `.c/.h` 加入工程，编译打开硬件 FPU（`-mfloat-abi=hard`）和 `-O2`。
2. **对齐坐标系与机械参数**：
   - `IMU_ReadBodyFrame()` 必须输出 `base_link` 系（**`+X` 右、`+Y` 上、`-Z` 机头**），陀螺仪 `rad/s`，加速度计为原始比力 `m/s²`（水平静止 `ay ≈ +9.81`）。
   - 在 `App_FlightCtrl_Init()` 填好地面标定的 `angle_limit_deg`、`fin_trim_deg[4]`、`fin_sign[4]`。
3. **挂定时器**：
   - **200 Hz（5 ms）**：`App_Task_IMU_200Hz()`（更新重力 `g_body`、离轨初速 `v_launch_est`、阻力 `drag_decel_ema`）。
   - **100 Hz（10 ms）**：发送 `CMD 0x02` 给 Nano。
   - **50 Hz（20 ms）**：`App_Task_Control_50Hz(enable_step_test)`（推理 → 写 330 Hz PWM → 录 150 B 黑匣子帧）。
4. **选首飞模式**：
   - **推荐首飞（不接 Nano 也能飞）**：传 `enable_step_test = 1`，离轨后自动执行 `0~0.35s` 直飞 → `0.35~0.75s` 拉起 `+2.5 m/s²` → `0.75~1.15s` 侧偏 `+2.5 m/s²` → `>1.15s` 回直，一趟测齐空气阻力、重力姿态和尾流板舵效。
   - **联调 Nano**：传 `enable_step_test = 0`，直接跟踪串口 `CMD 0x05` 发来的 `(cmd_ax, cmd_ay)`。

---

## 六、飞后 Sim2Real 核对 & 上天前必检

### 黑匣子解包核对（飞完把 `.bin` 拷回电脑运行）：
```bash
python tools/parse_and_audit_flight_log.py flight_log.bin
```
自动生成 `flight_log.csv` 并输出 4 项核对结果：**① 实时性/推理耗时 ② 串口延迟/丢包/CRC ③ 重力模长/离轨初速/空气阻力 ④ 尾流板饱和度与过载跟踪 MAE**。

### 上天前 3 分钟必检（不通过禁止发射）：
1. **手拿机身极性**：给 `cmd=(0,0)`，手持机身右滚/抬头/左偏，确认 4 片尾舵均向**阻碍转动（负反馈阻尼）**方向偏转；反向则改 `fin_sign[i] = -1.0f`。
2. **静止水平重力**：看日志 `accel ≈ (0, +9.81, 0)`、`g_body ≈ (0, -1.0, 0)`、`roll ≈ 0°, pitch ≈ 0°`。
3. **推理耗时**：看日志 `infer_us`，确认 `< 500 us`（远小于 `20000 us`）。
