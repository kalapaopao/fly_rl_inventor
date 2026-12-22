# LicheeRV Nano ↔ STM32 串口通信协议 v2.1（RL 闭环 + 实飞数据采集）

---

## 1. 物理层与串口参数

| 参数 | 要求 |
| :--- | :--- |
| 接口 | LicheeRV Nano `/dev/ttyS1` ↔ STM32 UART（3.3V TTL） |
| 数据格式 | `8N1`（8 数据位、无校验、1 停止位、无流控） |
| 波特率 | **推荐 `460800`**（最低 `115200`，兼容） |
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
- **SEQ**：`uint8_t`，发送端每帧递增 `0..255` 循环
- **CRC16**：**CRC-16/CCITT-FALSE**（`poly=0x1021, init=0xFFFF, refin=false, refout=false, xorout=0x0000`）
  - 计算范围：`frame[2]` 到 `frame[4 + LEN]`（即 `LEN, SEQ, CMD, PAYLOAD`，共 `LEN + 3` 字节）
  - 标准校验向量：ASCII `"123456789"` → `0x29B1`（小端发送 `B1 29`）
- **接收端重同步规则**：若 `LEN/CMD` 不合法或 CRC 错误，**仅丢弃 1 字节**后继续搜索 `A5 5A`，禁止清空整个接收缓冲区。

```c
static uint16_t crc16_ccitt_false(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; ++b)
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
    return crc;
}
```

---

## 3. 坐标系与正负号约定（必须严格一致）

- **机体系（Body Frame）**：
  - `+X`：机身右侧
  - `+Y`：机身正上方（按飞船正常正装定义；若发射倒挂 180°，由 Nano 端 `invert_180` 处理，STM32 保持固定机体系）
  - `+Z`：机尾方向（**机头朝向为 `-Z`**，发射向前加速时 `az < 0`，自由飞行气动减速时 `az > 0`）
- **角速度 `gx, gy, gz`**：单位 **`rad/s`**，右手定则，经过 50Hz 低通滤波（DLPF）
- **加速度 `ax, ay, az`**：单位 **`m/s²`**，比力 `a_world - g`（量程 `±16g = ±156.9 m/s²`；**强烈建议 STM32 对每个 10ms 发送窗口内的 200Hz/1kHz IMU 原始加速度取算术均值后上传**，避免滑轨 45ms 弹射脉冲在 100Hz 单点抽样时丢失积分面积）
- **4 路尾板通道顺序 `fin[0..3]`**：对应 `link_001, link_003, link_004, link_005`，单位 **`0.01°`**（相对于各舵机装机配平中立位的偏转角，`int16_t`，例如 `+1234` 表示 `+12.34°`）

---

## 4. 帧定义

### 4.1 STM32 → Nano：`CMD = 0x02`（飞控全量遥测 + 延迟回传）

- **发送频率**：**100 Hz**（每 10ms 一帧，全程持续发送，含待发与落地后）
- **`LEN = 0x33`（51 字节）**，整帧 **58 字节**

```c
#pragma pack(push, 1)
typedef struct {
    uint32_t mcu_us;          // [0..3]   STM32 单调微秒时间戳 (us)
    uint8_t  state;           // [4]      0=ON_RAIL(待发/滑轨) 1=FLIGHT(自由飞行) 2=IMPACT(落地/撞板) 3=FAILSAFE
    uint8_t  flags;           // [5]      bit0:on_rail  bit1:imu_ok  bit2:servo_armed  bit3:impact  bit4:nano_rx_ok  bit5:trigger(上升沿触发)
    uint16_t vbat_mv;         // [6..7]   电池电压 (mV), 如 7850 = 7.85V
    int16_t  roll_cdeg;       // [8..9]   横滚角 (0.01 deg)
    int16_t  pitch_cdeg;      // [10..11] 俯仰角 (0.01 deg)
    int16_t  yaw_cdeg;        // [12..13] 偏航角 (0.01 deg)
    float    gx_rad_s;        // [14..17] 机体系 X 角速度 (rad/s)
    float    gy_rad_s;        // [18..21] 机体系 Y 角速度 (rad/s)
    float    gz_rad_s;        // [22..25] 机体系 Z 角速度 (rad/s)
    float    ax_m_s2;         // [26..29] 机体系 X 比力加速度 (m/s^2)
    float    ay_m_s2;         // [30..33] 机体系 Y 比力加速度 (m/s^2)
    float    az_m_s2;         // [34..37] 机体系 Z 比力加速度 (m/s^2)
    int16_t  fin_out_cdeg[4]; // [38..45] STM32 当前实际输出给 4 路舵机的目标角 (0.01 deg)
    uint8_t  last_rx_seq;     // [46]     最近一次成功收到的 Nano CMD 0x03 帧序号 SEQ
    uint32_t last_rx_age_us;  // [47..50] 距收到 last_rx_seq 到发送本帧的时间差 (us); 未收到过填 0xFFFFFFFF
} UartV2McuTelemetry;         // sizeof == 51 bytes
#pragma pack(pop)
```

---

### 4.2 Nano → STM32：`CMD = 0x03`（RL 四尾板舵角指令）

- **发送频率**：**50 Hz**（每 20ms 一帧）
- **`LEN = 0x0A`（10 字节）**，整帧 **17 字节**

```c
#pragma pack(push, 1)
typedef struct {
    uint16_t dt_ms;           // [0..1] 控制周期 (ms), 固定 20
    int16_t  fin_cmd_cdeg[4]; // [2..9] 期望 4 路尾板舵偏角 (0.01 deg), 范围 [-6000, +6000]
} UartV2ServoCmd;             // sizeof == 10 bytes
#pragma pack(pop)
```

---

### 4.3 Nano → STM32：`CMD = 0x01`（视觉目标遥测，可选调试帧）

- **发送频率**：50 Hz（仅调试/兼容用，STM32 可忽略）
- **`LEN = 0x15`（21 字节）**，整帧 **28 字节**

```c
#pragma pack(push, 1)
typedef struct {
    uint8_t detected;   // [0]      0=未检测到 1=检测到
    float   yaw_deg;    // [1..4]   目标水平视线角 (deg)
    float   pitch_deg;  // [5..8]   目标俯仰视线角 (deg)
    float   vyaw_dps;   // [9..12]  水平角速度 (deg/s)
    float   vpitch_dps; // [13..16] 俯仰角速度 (deg/s)
    float   dist_m;     // [17..20] 单目测距 (m), 无效填 -1.0f
} UartV2VisionTarget;   // sizeof == 21 bytes
#pragma pack(pop)
```

---

## 5. 失联与安全保护规则（STM32 端必须实现）

1. **滑轨期保护**：`state == 0 (ON_RAIL)` 时，无论收到什么 `CMD 0x03`，4 路舵机强制保持 `0°` 中立位。
2. **通信超时看门狗**：连续 **`> 100 ms`** 未收到有效 `CMD 0x03`，置 `flags bit4 = 0`，舵机回中 `0°`（或切电控备用增稳）。
3. **撞击冻结**：检测到触地/撞板（`state == 2`），舵机回中 `0°`，但继续发送 `CMD 0x02` 至少 1 秒供 Nano 完整落盘。
4. **舵角硬限幅**：STM32 端对 `fin_cmd_cdeg[0..3]` 二次限幅至机械安全行程内，并将限幅后的实际输出填回 `fin_out_cdeg[0..3]`。

---

## 6. 触发录像与数据采集状态机（`flags bit5: trigger`）

- **触发方式**：电控通过 `CMD 0x02` 的 **`flags bit5 (0x20)` 上升沿（`0 → 1`，建议高电平保持 ≥ 50ms 确保 Nano 收到）** 向 Nano 发触发事件：
  1. **第 1 次触发（发射/开始采集）**：Nano 立即创建新目录 `flight_logs/flight_<时间戳>/`，同时开始录制 80fps `gc4653_*.avi` 视频 + 落盘 `mcu_telemetry.csv` 与 `vision_rl.csv`。
  2. **第 2 次触发（落地/停止采集）**：Nano 立即停止录像（完整写回 AVI 索引头防止损坏）并关闭 CSV 落盘。
  3. **防误触冷却锁**：第 2 次触发停止后进入冷却期（`config.yaml` 中 `trigger_cooldown_s` 可配），冷却期内忽略一切新的触发信号，冷却结束后恢复待机等待下一轮触发。
