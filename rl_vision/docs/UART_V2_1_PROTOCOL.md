# LicheeRV Nano ↔ STM32 串口通信协议 v2.2（双闭环 RL + 黑匣子全量数采与触发录像）

> **最终定稿方案（双闭环架构）**：
> - **STM32（内环）**：保留 `stm32_handover_pack` 本地 RL 内环与 `CMD 0x05` 接收，本地 200Hz IMU 直接闭环控舵；将上传帧 `CMD 0x02` 升级为 **58 字节全量遥测 + `flags bit5` 触发录像**，所有飞行黑匣子数据与视频由 LicheeRV Nano 统一落盘。
> - **LicheeRV Nano（外环 + 视觉 + 黑匣子）**：上电自启常驻 80fps 视觉识别 + 50Hz 外环 RL，下发 **`CMD 0x05`（28 B）** 目标过载指令；接收 100Hz **`CMD 0x02`（58 B）**，随触发开关完整保存 `gc4653_*.avi`、`video_frames.csv`、`mcu_telemetry.csv`、`vision_rl.csv`。

---

## 1. 物理层与串口参数

| 参数 | 要求 |
| :--- | :--- |
| 接口 | LicheeRV Nano `/dev/ttyS1` ↔ STM32 UART（3.3V TTL） |
| 数据格式 | `8N1`（8 数据位、无校验、1 停止位、无流控） |
| 波特率 | **当前默认 `115200`**（双方一致即可，也支持 `230400` / `460800` / `921600`，改 Nano 端 `config_boot.yaml` 的 `uart_baud` 即可同步） |
| 字节序 | **小端（Little-Endian）**，IEEE-754 32 位 `float` |

---

## 2. 通用帧结构

```text
+------+------+------+------+------+------------------+--------+--------+
| 0xA5 | 0x5A | LEN  | SEQ  | CMD  |   PAYLOAD(LEN)   | CRC_L  | CRC_H  |
+------+------+------+------+------+------------------+--------+--------+
   0      1      2      3      4      5 .. 4+LEN       5+LEN    6+LEN
```

- **总帧长**：`LEN + 7` 字节
- **SEQ**：`uint8_t`，发送端每帧连续递增 `0..255` 循环
- **CRC16**：**CRC-16/CCITT-FALSE**（`poly=0x1021, init=0xFFFF, refin=false, refout=false, xorout=0x0000`）
  - 校验范围：`frame[2]` 到 `frame[4 + LEN]`（即 `[LEN, SEQ, CMD, PAYLOAD]`，共 `LEN + 3` 字节）
  - 与 `stm32_handover_pack` 里的 `FlightLog_CRC16()` 完全一致；标准向量 `"123456789"` → `0x29B1`（小端发送 `B1 29`）
- **重同步规则**：若 `LEN/CMD` 非法或 CRC 校验失败，**仅丢弃 1 字节**继续搜索 `A5 5A`。

---

## 3. 坐标系与物理量约定（必须与 `inner_loop_ctrl.c` 一致）

- **机体系（`base_link`）**：
  - `+X`：机身右侧
  - `+Y`：机身正上方（静止水平正放时 `ay ≈ +9.81 m/s²`，重力向量 `g_body ≈ (0, -1, 0)`）
  - `+Z`：机尾方向（**机头朝向为 `-Z`**，滑轨弹射向前加速时 `az < 0`，自由飞行气动阻力减速时 `az > 0`）
- **陀螺仪 `gx, gy, gz`**：单位 **`rad/s`**，右手定则
- **加速度 `ax, ay, az`**：单位 **`m/s²`**，原始比力 `a_world - g`（**不要减重力**，量程 `±16g`；建议 STM32 对每个 10ms 窗口内的 200Hz/1kHz 原始加速度取均值后填入 `CMD 0x02`，避免滑轨 45ms 弹射峰值漏采）
- **4 路尾舵实际输出 `fin_out_cdeg[0..3]`**：对应 `link_001(右下), link_003(左下), link_004(左上), link_005(右上)`，单位 **`0.01°`**（`int16_t`，如 `+1234` 表示 `+12.34°`）

---

## 4. 帧定义（仅保留以下 2 条核心帧）

### 4.1 Nano → STM32：`CMD = 0x05`（外环目标过载指令，与 `stm32_handover_pack` 字节级一致）

- **发送频率**：**50 Hz**（每 20ms 一帧，连续 `SEQ` 递增，**STM32 端接收代码无需任何改动**）
- **`LEN = 0x15`（21 字节）**，整帧 **28 字节**

```c
#pragma pack(push, 1)
typedef struct {
    uint8_t vis_detected;   // [0]      1=检测到绿灯, 0=未检测到
    float   cmd_ax;         // [1..4]   外环目标横向过载 (m/s^2, 范围 [-6.0, +6.0], +X 向机右)
    float   cmd_ay;         // [5..8]   外环目标法向/升力过载 (m/s^2, 范围 [-6.0, +6.0], +Y 向上拉起)
    float   vis_yaw_deg;    // [9..12]  绿灯水平视线角 (deg, 辅助调试)
    float   vis_pitch_deg;  // [13..16] 绿灯俯仰视线角 (deg, 辅助调试)
    float   vis_dist_m;     // [17..20] 单目估算距离 (m, 无效填 -1.0f)
} UartV2_RlCmdPayload_t;    // sizeof == 21 bytes
#pragma pack(pop)
```

---

### 4.2 STM32 → Nano：`CMD = 0x02`（飞控全量遥测 + 延迟回传 + 录像触发）

- **发送频率**：**100 Hz**（每 10ms 一帧，**上电后全程持续发送**，含待发、飞行与落地后 ≥ 2 秒）
- **`LEN = 0x33`（51 字节）**，整帧 **58 字节**（Nano 亦向下兼容旧 33B 帧，但仅 58B 帧含加速度/舵角/延迟/电压全量数据）

```c
#pragma pack(push, 1)
typedef struct {
    uint32_t mcu_us;          // [0..3]   STM32 单调微秒时间戳 (us)
    uint8_t  state;           // [4]      STM32 FlightState_t (0待机/1导轨/2阶跃测试/3稳态/4制导，原样落盘记录)
    uint8_t  flags;           // [5]      按位定义（见下表，Nano 严格按 flags 位判断状态）
    uint16_t vbat_mv;         // [6..7]   电池电压 (mV), 如 7850 = 7.85V
    int16_t  roll_cdeg;       // [8..9]   横滚角 (0.01 deg)
    int16_t  pitch_cdeg;      // [10..11] 俯仰角 (0.01 deg)
    int16_t  yaw_cdeg;        // [12..13] 偏航角 (0.01 deg)
    float    gx_rad_s;        // [14..17] 机体系 X 角速度 (rad/s)
    float    gy_rad_s;        // [18..21] 机体系 Y 角速度 (rad/s)
    float    gz_rad_s;        // [22..25] 机体系 Z 角速度 (rad/s)
    float    ax_m_s2;         // [26..29] 机体系 X 原始比力加速度 (m/s^2)
    float    ay_m_s2;         // [30..33] 机体系 Y 原始比力加速度 (m/s^2)
    float    az_m_s2;         // [34..37] 机体系 Z 原始比力加速度 (m/s^2)
    int16_t  fin_out_cdeg[4]; // [38..45] STM32 本地内环实际输出给 4 路舵机的偏角 (0.01 deg)
    uint8_t  last_rx_seq;     // [46]     最近一次成功收到的 Nano CMD 0x05 帧序号 SEQ
    uint32_t last_rx_age_us;  // [47..50] 距收到 last_rx_seq 到发送本帧的时间差 (us); 未收到过填 0xFFFFFFFF
} UartV2_McuTelemetryV22_t;   // sizeof == 51 bytes (整帧 58 bytes)
#pragma pack(pop)
```

#### `flags` 按位定义（**Nano 仅依据 `flags` 位判断在轨/撞击/触发，不与 `state` 枚举冲突**）：

| Bit | 掩码 | 含义 | 说明 |
| :---: | :---: | :--- | :--- |
| `bit0` | `0x01` | `on_rail` | `1` = 仍在滑轨/待发状态（Nano 外环清零待机）；`0` = 已离轨自由飞行 |
| `bit1` | `0x02` | `imu_ok` | `1` = IMU 正常 |
| `bit2` | `0x04` | `servo_armed` | `1` = 舵机已使能 |
| `bit3` | `0x08` | `impact` | `1` = 检测到落地/撞板（Nano 立即强刷落盘并在 2s 后自动封尾） |
| `bit4` | `0x10` | `nano_rx_ok` | `1` = 近 100ms 内正常收到 Nano `CMD 0x05` |
| `bit5` | `0x20` | `trigger` | **上升沿（`0 → 1`）触发开始/停止录像与数采**（高电平建议保持 `≥ 50ms`） |

---

## 5. 触发录像、安全保护与数据完整性规则

1. **STM32 端失联与滑轨保护**：
   - `on_rail == 1` 时舵机强制中立 `0°`。
   - 连续 **`> 100 ms`** 未收到有效 `CMD 0x05`：置 `flags bit4 = 0`，本地内环自动以 `(cmd_ax, cmd_ay) = (0, 0)` 增稳滑翔，不炸机。
   - 检测到撞击/落地：置 `flags bit3 = 1`，舵机回中 `0°`，并继续发送 `CMD 0x02` 至少 **1~2 秒**确保 Nano 完整落盘。
2. **Nano 端触发状态机（`flags bit5` 上升沿）**：
   - **平时待机**：上电自启后视觉与外环 RL 全程常驻运行，SD 卡零写入，固定内存环保留 **1.5s 视频预录 + 2.5s 遥测预录**。
   - **第 1 次上升沿（发射/开始采集）**：立即创建递增目录 `flight_logs/flight_0001_.../`，将预录内容与实时数据连续写入 `gc4653_*.avi`（26.7fps 零丢帧）、`video_frames.csv`、`mcu_telemetry.csv`、`vision_rl.csv`；带有 **250ms 开关防抖**防止发射微动开关弹跳误停。
   - **第 2 次上升沿（落地/停止采集）**：后台立即写回 AVI 索引头并落盘关闭 CSV，随后进入 **5 秒防误触冷却期**（`config_boot.yaml` 中 `trigger_cooldown_s: 5`），5 秒后自动恢复待机等待下一次触发。
   - **防二次触发缺失兜底**：若第 2 次触发一直未到（或 `bit5` 粘连高电平），满 **`max_record_s = 30s`** 自动完整封尾保存，且不重复误触发；若中途暴力断电，已每 0.5s `fdatasync` 落盘的帧在下次上电时自动修复 AVI 头。
