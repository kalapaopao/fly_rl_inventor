# STM32 内环过载控制模型部署指南

## 1. 两个模型的分工与存放位置

本项目采用**分层控制架构**，两个模型分别存放在不同目录，不是放在同一个文件夹下：

| 层次 | 部署硬件 | 模型文件 | 输入 | 输出 | 运行频率 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **外环（制导）** | **LicheeRV Nano** | `runs/rl_models/outer_distill_20261222_041111/best_outer_loop.pt` | 视觉绿灯 + IMU 历史（10 帧） | 2 维过载指令 `[a_x_cmd, a_y_cmd]` | 50 Hz |
| **内环（飞控）** | **STM32** | `runs/rl_models/inner_overload_flow_v2_20261220_1524/best_inner_loop.pt` | IMU + 上一拍动作 + 过载指令（6 帧） | 4 维虚拟舵量 → 4 路舵机偏角 | 50 Hz（PWM 330 Hz） |

> **说明**：`outer_distill_20261222_041111` 目录下只有外环模型（及其蒸馏中间权重），它训练时冻结并调用的内环模型在 `runs/rl_models/inner_overload_flow_v2_20261220_1524/best_inner_loop.pt`。

---

## 2. 第一步：导出 STM32 纯 C 权重头文件

内环模型非常轻量（`90 → 128 → 128 → 4`，全连接 + `tanh`），总参数仅约 **28.7K 个 `float32`**（约 **112 KB Flash**，**< 2 KB RAM**），**无需 TFLite Micro 或 STM32Cube.AI**，直接用纯 C + 硬件 FPU 即可在 STM32F4/H7 上以 **< 0.5 ms** 完成一次推理。

在训练环境（装有 PyTorch 的 Python/WSL 环境）中运行导出脚本：

```bash
python tools/export_stm32_inner_loop.py \
    --ckpt runs/rl_models/inner_overload_flow_v2_20261220_1524/best_inner_loop.pt \
    --out  stm32_deploy/inner_loop_weights.h
```

将生成的 `inner_loop_weights.h` 复制到你的 STM32 工程 `Inc/` 目录中。

---

## 3. 第二步：坐标系与输入特征对齐（最关键！）

必须与仿真训练（`inner_loop_env.py`）严格一致，否则会出现正反馈发散：

### 3.1 机体坐标系 (`base_link`)
- **`+X`**：机身右侧
- **`+Y`**：机身正上方
- **`-Z`**：机头前方（`+Z` 指向机尾）

### 3.2 单帧 15 维特征（共堆叠最近 6 帧 = 90 维，旧帧在前、新帧在后）

| 索引 | 物理量 | 单位 | 缩放与限幅公式 |
| :---: | :--- | :--- | :--- |
| `0..2` | 陀螺仪 `gx, gy, gz` | `rad/s` | `clamp(gyro / 5.0f, -5.0f, 5.0f)` |
| `3..5` | 加速度计（比力）`ax, ay, az` | `m/s²` | `clamp(accel / 10.0f, -5.0f, 5.0f)` |
| `6..8` | 机体重力单位向量 `g_bx, g_by, g_bz` | 无量纲 | 由姿态解算（Mahony/Madgwick/互补滤波）得到的单位重力方向在机体系的投影 |
| `9..12` | 上一拍网络输出 `prev_act[0..3]` | `[-1, 1]` | 初始为 `0` |
| `13..14` | 过载指令 `ax_cmd, ay_cmd` | `m/s²` | `clamp(cmd / INNER_CMD_ACCEL_MAX, -1.5f, 1.5f)` |

> **注意**：加速度计输入的是 **IMU 直接测量的比力**（静止水平放置时 `ay ≈ +9.81 m/s²`，自由落体时约为 `0`），不需要减重力。

---

## 4. 第三步：STM32 完整 C 推理与混控代码

将下面代码保存为 `inner_loop_ctrl.c` / `inner_loop_ctrl.h` 加入 STM32 工程（编译时开启硬件 FPU：`-mfpu=fpv4-sp-d16 -mfloat-abi=hard` 和 `-O2`）：

```c
#include <math.h>
#include <string.h>
#include "inner_loop_weights.h"

typedef struct {
    float obs_hist[INNER_OBS_STACK][INNER_OBS_FRAME_DIM]; // 6 x 15 滑动窗口
    float prev_act[INNER_ACTION_DIM];                     // 上一拍 4 维输出
    int   initialized;
} InnerLoopState_t;

static inline float clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

/* 发射离轨或模式切换时调用，清空历史状态 */
void InnerLoop_Reset(InnerLoopState_t *st) {
    memset(st, 0, sizeof(*st));
}

/* 构造当前 15 维特征帧并压入 6 帧滑动窗口 */
static void InnerLoop_PushFrame(
    InnerLoopState_t *st,
    const float gyro_rad_s[3],
    const float accel_m_s2[3],
    const float g_body[3],
    float ax_cmd_m_s2,
    float ay_cmd_m_s2)
{
    float frame[INNER_OBS_FRAME_DIM];
    frame[0]  = clampf(gyro_rad_s[0]  / 5.0f,  -5.0f, 5.0f);
    frame[1]  = clampf(gyro_rad_s[1]  / 5.0f,  -5.0f, 5.0f);
    frame[2]  = clampf(gyro_rad_s[2]  / 5.0f,  -5.0f, 5.0f);
    frame[3]  = clampf(accel_m_s2[0]  / 10.0f, -5.0f, 5.0f);
    frame[4]  = clampf(accel_m_s2[1]  / 10.0f, -5.0f, 5.0f);
    frame[5]  = clampf(accel_m_s2[2]  / 10.0f, -5.0f, 5.0f);
    frame[6]  = g_body[0];
    frame[7]  = g_body[1];
    frame[8]  = g_body[2];
    frame[9]  = st->prev_act[0];
    frame[10] = st->prev_act[1];
    frame[11] = st->prev_act[2];
    frame[12] = st->prev_act[3];
    frame[13] = clampf(ax_cmd_m_s2 / INNER_CMD_ACCEL_MAX, -1.5f, 1.5f);
    frame[14] = clampf(ay_cmd_m_s2 / INNER_CMD_ACCEL_MAX, -1.5f, 1.5f);

    if (!st->initialized) {
        for (int s = 0; s < INNER_OBS_STACK; ++s) {
            memcpy(st->obs_hist[s], frame, sizeof(frame));
        }
        st->initialized = 1;
    } else {
        /* 整体左移 1 帧，新帧放末尾 */
        memmove(st->obs_hist[0], st->obs_hist[1],
                (INNER_OBS_STACK - 1) * INNER_OBS_FRAME_DIM * sizeof(float));
        memcpy(st->obs_hist[INNER_OBS_STACK - 1], frame, sizeof(frame));
    }
}

/* v2 高机动抗饱和 X 尾混控（与 gpu_dart_env.py::decoupled_action_to_fins_t 完全一致）
 * 输入: act[4] in [-1, 1]
 * 输出: fin_deg[4] 对应 [link_001(右下), link_003(左下), link_004(左上), link_005(右上)]
 */
void InnerLoop_MixToFinsDeg(const float act[4], float angle_limit_deg, float fin_deg[4]) {
    float a0 = clampf(act[0], -1.0f, 1.0f);
    float a1 = clampf(act[1], -1.0f, 1.0f);
    float a2 = clampf(act[2], -1.0f, 1.0f);
    float a3 = clampf(act[3], -1.0f, 1.0f);

    float p = 0.75f * a0;
    float y = 0.75f * a1;
    float py_l1 = fabsf(p) + fabsf(y);
    if (py_l1 > 0.85f) {
        float sc = 0.85f / py_l1;
        p *= sc;
        y *= sc;
    }
    float r = 0.18f * a2;
    float w = 0.06f * a3;

    fin_deg[0] = clampf( p - y + r + w, -1.0f, 1.0f) * angle_limit_deg;
    fin_deg[1] = clampf(-p - y + r - w, -1.0f, 1.0f) * angle_limit_deg;
    fin_deg[2] = clampf(-p + y + r + w, -1.0f, 1.0f) * angle_limit_deg;
    fin_deg[3] = clampf( p + y + r - w, -1.0f, 1.0f) * angle_limit_deg;
}

/* 50 Hz 主循环每 20 ms 调用一次 */
void InnerLoop_Step50Hz(
    InnerLoopState_t *st,
    const float gyro_rad_s[3],
    const float accel_m_s2[3],
    const float g_body[3],
    float ax_cmd_m_s2,
    float ay_cmd_m_s2,
    float angle_limit_deg,
    float out_fin_deg[4])
{
    InnerLoop_PushFrame(st, gyro_rad_s, accel_m_s2, g_body, ax_cmd_m_s2, ay_cmd_m_s2);

    /* 1. 展平并做 RunningMeanStd 归一化 */
    float x[INNER_ACTOR_DIM];
    const float *flat = &st->obs_hist[0][0];
    for (int i = 0; i < INNER_ACTOR_DIM; ++i) {
        x[i] = clampf((flat[i] - INNER_ACTOR_MEAN[i]) * INNER_ACTOR_INV_STD[i], -10.0f, 10.0f);
    }

    /* 2. FC1 (90 -> 128) + Tanh */
    float h1[INNER_HIDDEN_DIM];
    for (int i = 0; i < INNER_HIDDEN_DIM; ++i) {
        float acc = INNER_FC1_B[i];
        const float *w = INNER_FC1_W[i];
        for (int j = 0; j < INNER_ACTOR_DIM; ++j) {
            acc += w[j] * x[j];
        }
        h1[i] = tanhf(acc);
    }

    /* 3. FC2 (128 -> 128) + Tanh */
    float h2[INNER_HIDDEN_DIM];
    for (int i = 0; i < INNER_HIDDEN_DIM; ++i) {
        float acc = INNER_FC2_B[i];
        const float *w = INNER_FC2_W[i];
        for (int j = 0; j < INNER_HIDDEN_DIM; ++j) {
            acc += w[j] * h1[j];
        }
        h2[i] = tanhf(acc);
    }

    /* 4. Action Head (128 -> 4) + Clamp [-1, 1] */
    float act[INNER_ACTION_DIM];
    for (int i = 0; i < INNER_ACTION_DIM; ++i) {
        float acc = INNER_ACT_B[i];
        const float *w = INNER_ACT_W[i];
        for (int j = 0; j < INNER_HIDDEN_DIM; ++j) {
            acc += w[j] * h2[j];
        }
        act[i] = clampf(acc, -1.0f, 1.0f);
        st->prev_act[i] = act[i];
    }

    /* 5. 混控输出 4 路舵机偏角（相对于气动零位 flow_aligned） */
    InnerLoop_MixToFinsDeg(act, angle_limit_deg, out_fin_deg);
}
```

---

## 5. 第四步：STM32 调度、串口通信与安全逻辑

1. **定时器分工**：
   - **200 Hz（5 ms）**：读取 6 轴 IMU（50 Hz DLPF 低通滤波），更新姿态解算得到 `g_body[3]`。
   - **50 Hz（20 ms）**：调用 `InnerLoop_Step50Hz(...)`，得到 `out_fin_deg[4]`，加上机械零位偏置 `servo_trim_deg[4]` 后写入 4 路舵机 PWM 比较寄存器。
   - **330 Hz PWM**：驱动 PTK 7350MG-D 数字舵机（周期 ~3.03 ms，1500 μs 对应零位）。
2. **与 LicheeRV Nano 的串口联动**：
   - 正常巡航/制导时，STM32 接收 LicheeRV Nano 外环模型发来的 `(ax_cmd, ay_cmd)`（单位 `m/s²`）。
   - **超时看门狗（必须加）**：如果超过 `100 ms` 未收到 Nano 的有效帧，将 `ax_cmd = 0, ay_cmd = 0`，此时内环会自动保持零过载直飞稳态，不会失控。
   - **导轨锁定（必须加）**：在发射导轨上（离轨前）强制 4 路舵机保持 `0°` 中立位，检测到离轨（轴向加速度峰值回落或光电/微动开关触发）后再调用 `InnerLoop_Reset()` 并开始闭环控制。

---

## 6. 实机上电前必做的 3 项地面验证

1. **PC 与 STM32 数值一致性对拍**：喂入同一组测试 `obs_hist`，确认 STM32 输出的 `act[4]` 与 PyTorch 推理误差 `< 1e-4`。
2. **手拿机身极性测试**：给 `ax_cmd = 0, ay_cmd = 0`，手拿机身向右滚转/抬头/偏航时，观察 4 片尾舵偏转方向是否产生**反向阻尼力矩**（与 `stm32_flight_controller.py` 中 `X_MIXER` 一致）。
3. **推理耗时测试**：用 DWT 周期计数器或 GPIO 翻转测 `InnerLoop_Step50Hz` 耗时，确保远小于 `20 ms`（典型值 `< 0.5 ms`）。
