/* Example STM32 integration template (CubeMX / Bare-metal / FreeRTOS).
 * Shows how to wire:
 *   - UART RX ISR                -> UartV2_FeedByte() (parses Nano CMD 0x05)
 *   - 200 Hz IMU interrupt/task  -> InnerLoop_UpdateIMU200Hz()
 *   - 100 Hz UART TX task        -> UartV2_BuildMcuStateFrame() (sends CMD 0x02 to Nano)
 *   -  50 Hz control task        -> InnerLoop_Step50Hz() + FlightLog_Finalize()
 *   - Internal SRAM blackbox     -> Stores 500 frames (10 s @ 50 Hz, ~75 KB) for post-flight dump
 */
#include "inner_loop_ctrl.h"
#include "uart_v2_link.h"
#include "flight_telemetry_log.h"
#include <string.h>

/* ---- User Hardware Hooks (replace with your HAL/BSP functions) ---- */
extern uint32_t HAL_GetMicros(void);
extern void     IMU_ReadBodyFrame(float gyro_rad_s[3], float accel_m_s2[3]);
extern void     Servo_WritePWM_us(const uint16_t pwm_us[4]);
extern void     UART_Nano_SendBytes(const uint8_t *buf, size_t len);
extern void     Log_WriteFrame(const uint8_t *buf, size_t len); /* SD / Flash / UART DMA */
extern uint8_t  LaunchRail_IsOnRail(void);                      /* Switch or accel detector */

/* ---- Shared State ---- */
static InnerLoopCtrl_t g_ctrl;
static UartV2_Parser_t g_uart;
static FlightState_t   g_state = FLIGHT_STATE_IDLE;
static uint32_t        g_flight_start_us = 0;
static uint8_t         g_tx_seq = 0;
static uint8_t         g_last_wd_active = 0;

/* Optional: 10-second SRAM blackbox (500 x 150 B = 75 KB; adjust for your MCU RAM) */
#define BLACKBOX_MAX_FRAMES 500
static FlightLogRecord_t g_blackbox[BLACKBOX_MAX_FRAMES];
static uint32_t          g_bb_count = 0;

/* Call once at startup */
void App_FlightCtrl_Init(void) {
    InnerLoop_Init(&g_ctrl);
    UartV2_ParserInit(&g_uart);

    /* TODO: Fill in your bench-calibrated mechanical zero-lift trim & servo polarity */
    g_ctrl.angle_limit_deg = 25.0f;
    g_ctrl.fin_trim_deg[0] = 0.0f;
    g_ctrl.fin_trim_deg[1] = 0.0f;
    g_ctrl.fin_trim_deg[2] = 0.0f;
    g_ctrl.fin_trim_deg[3] = 0.0f;
    g_ctrl.fin_sign[0]     = 1.0f;
    g_ctrl.fin_sign[1]     = 1.0f;
    g_ctrl.fin_sign[2]     = 1.0f;
    g_ctrl.fin_sign[3]     = 1.0f;

    g_state = FLIGHT_STATE_RAIL;
    g_bb_count = 0;
}

/* Call from UART RX interrupt or DMA ring-buffer drain for each received byte from Nano */
void App_UART_Nano_OnRxByte(uint8_t byte) {
    UartV2_FeedByte(&g_uart, byte, HAL_GetMicros());
}

/* Call at 200 Hz (every 5 ms) */
void App_Task_IMU_200Hz(void) {
    float gyro[3], accel[3];
    IMU_ReadBodyFrame(gyro, accel);
    uint8_t on_rail = LaunchRail_IsOnRail();
    InnerLoop_UpdateIMU200Hz(&g_ctrl, gyro, accel, 0.005f, on_rail);
}

/* Call at 100 Hz (every 10 ms) to report attitude & gyro back to LicheeRV Nano */
void App_Task_NanoTx_100Hz(void) {
    float gyro[3], accel[3];
    IMU_ReadBodyFrame(gyro, accel);

    UartV2_McuStatePayload_t tx;
    tx.state     = (uint8_t)g_state;
    tx.flags     = (uint8_t)((LaunchRail_IsOnRail() ? 0x01u : 0x00u)
                           | (g_last_wd_active ? 0x02u : 0x00u));
    tx.roll_deg  = g_ctrl.euler_deg[0];
    tx.pitch_deg = g_ctrl.euler_deg[1];
    tx.yaw_deg   = g_ctrl.euler_deg[2];
    tx.gx_rad_s  = gyro[0];
    tx.gy_rad_s  = gyro[1];
    tx.gz_rad_s  = gyro[2];

    uint8_t frame[33];
    size_t n = UartV2_BuildMcuStateFrame(g_tx_seq++, &tx, frame);
    UART_Nano_SendBytes(frame, n);
}

/* Call at 50 Hz (every 20 ms) */
void App_Task_Control_50Hz(uint8_t enable_step_test_mode) {
    uint32_t now_us = HAL_GetMicros();
    float gyro[3], accel[3];
    IMU_ReadBodyFrame(gyro, accel);

    uint8_t on_rail = LaunchRail_IsOnRail();
    if (!on_rail && g_state == FLIGHT_STATE_RAIL) {
        /* Just left the launch rail -> start flight timer */
        g_flight_start_us = now_us;
        InnerLoop_ResetFlight(&g_ctrl);
        g_state = enable_step_test_mode ? FLIGHT_STATE_STEP_TEST : FLIGHT_STATE_GUIDED;
    }

    /* Check Nano UART watchdog (100 ms timeout) */
    uint32_t age_us = now_us - g_uart.last_rx_us;
    uint16_t age_ms = (!g_uart.has_seq || age_us > 65535000u) ? 65535u : (uint16_t)(age_us / 1000u);
    uint8_t  wd_active = (age_ms > 100u) ? 1u : 0u;
    g_last_wd_active = wd_active;

    /* Select target overload command (ax_cmd, ay_cmd) */
    float ax_cmd = 0.0f, ay_cmd = 0.0f;
    if (g_state == FLIGHT_STATE_STEP_TEST) {
        float t_flight = (float)(now_us - g_flight_start_us) * 1e-6f;
        InnerLoop_GetStepTestCmd(t_flight, &ax_cmd, &ay_cmd);
    } else if (g_state == FLIGHT_STATE_GUIDED && !wd_active) {
        ax_cmd = g_uart.last_cmd.cmd_ax;
        ay_cmd = g_uart.last_cmd.cmd_ay;
    } else {
        /* Watchdog fallback or GLIDE_HOLD: zero-overload straight glide */
        ax_cmd = 0.0f;
        ay_cmd = 0.0f;
    }

    /* Run RL inner-loop inference + X-tail mixer */
    float    rl_act[4], fin_deg[4];
    uint16_t pwm_us[4];
    uint32_t t0 = HAL_GetMicros();
    InnerLoop_Step50Hz(&g_ctrl, gyro, accel, ax_cmd, ay_cmd, on_rail, rl_act, fin_deg, pwm_us);
    uint32_t infer_us = HAL_GetMicros() - t0;

    /* Output to 330 Hz digital servos */
    Servo_WritePWM_us(pwm_us);

    /* Pack & record Sim2Real telemetry frame */
    FlightLogRecord_t rec;
    memset(&rec, 0, sizeof(rec));
    rec.flight_state    = (uint8_t)g_state;
    rec.t_us            = now_us;
    rec.infer_us        = (infer_us > 65535u) ? 65535u : (uint16_t)infer_us;
    rec.rail_on         = on_rail;
    rec.watchdog_active = wd_active;
    rec.uart_rx_age_ms  = age_ms;
    rec.uart_rx_seq     = g_uart.last_seq;
    rec.vis_detected    = g_uart.last_cmd.vis_detected;
    rec.uart_crc_err    = g_uart.crc_err;
    rec.uart_drop_cnt   = g_uart.drop_cnt;
    rec.cmd_ax          = ax_cmd;
    rec.cmd_ay          = ay_cmd;
    rec.vis_yaw_deg     = g_uart.last_cmd.vis_yaw_deg;
    rec.vis_pitch_deg   = g_uart.last_cmd.vis_pitch_deg;

    memcpy(rec.gyro_rad_s,  gyro,              sizeof(rec.gyro_rad_s));
    memcpy(rec.accel_m_s2,  accel,             sizeof(rec.accel_m_s2));
    memcpy(rec.g_body,      g_ctrl.g_body,     sizeof(rec.g_body));
    memcpy(rec.euler_deg,   g_ctrl.euler_deg,  sizeof(rec.euler_deg));
    rec.v_launch_est      = g_ctrl.v_launch_est;
    rec.drag_decel_ema    = g_ctrl.drag_decel_ema;

    memcpy(rec.rl_act,      rl_act,            sizeof(rec.rl_act));
    memcpy(rec.fin_cmd_deg, fin_deg,           sizeof(rec.fin_cmd_deg));
    memcpy(rec.pwm_us,      pwm_us,            sizeof(rec.pwm_us));

    FlightLog_Finalize(&rec);

    /* Store in SRAM blackbox and/or stream to SD/Flash/Nano */
    if (g_bb_count < BLACKBOX_MAX_FRAMES) {
        g_blackbox[g_bb_count++] = rec;
    }
    Log_WriteFrame((const uint8_t *)&rec, sizeof(rec));
}
