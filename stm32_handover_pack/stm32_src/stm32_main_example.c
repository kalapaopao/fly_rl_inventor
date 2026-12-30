/* Example STM32 integration template (CubeMX / Bare-metal / FreeRTOS).
 * High-rate low-latency dual-loop architecture (921600 bps UART v2.1):
 *   - UART RX ISR / DMA          -> UartV2_FeedByte() (parses Nano 100 Hz CMD 0x05, 28 B = 0.30 ms)
 *   - 200 Hz IMU + UART TX task  -> InnerLoop_UpdateIMU200Hz() + UartV2_BuildMcuStateFrame() (58 B = 0.63 ms)
 *   -  50 Hz RL control task     -> InnerLoop_Step50Hz() (v4-Max inner loop) + 330 Hz PWM + Blackbox
 *   - Internal SRAM blackbox     -> Stores 500 frames (10 s @ 50 Hz, ~75 KB) for post-flight Sim2Real audit
 *
 * NOTE: STM32 runs ONE universal v4-Max inner-loop cerebellum for both Base & Outpost.
 *       LicheeRV Nano receives 200 Hz ax/ay/az over UART v2.1 and automatically switches
 *       between rm2027_base.rlp and rm2027_outpost.rlp within ~20-45 ms after rail exit.
 */
#include "inner_loop_ctrl.h"
#include "uart_v2_link.h"
#include "flight_telemetry_log.h"
#include <math.h>
#include <string.h>

/* ---- User Hardware Hooks (replace with your HAL/BSP functions) ---- */
extern uint32_t HAL_GetMicros(void);
extern void     IMU_ReadBodyFrame(float gyro_rad_s[3], float accel_m_s2[3]);
extern uint16_t Power_ReadVbatMv(void);                         /* Return 0 if no ADC */
extern void     Servo_WritePWM_us(const uint16_t pwm_us[4]);
extern void     UART_Nano_SendBytes(const uint8_t *buf, size_t len); /* Use UART DMA @ 921600 bps */
extern void     Log_WriteFrame(const uint8_t *buf, size_t len); /* SD / Flash / UART DMA */
extern uint8_t  LaunchRail_IsOnRail(void);                      /* Microswitch: 1=on rail, 0=free flight */
extern uint8_t  Trigger_IsActive(void);                         /* Optional record trigger bit (0 if unused) */

/* ---- Shared State ---- */
static InnerLoopCtrl_t g_ctrl;
static UartV2_Parser_t g_uart;
static FlightState_t   g_state = FLIGHT_STATE_IDLE;
static uint32_t        g_flight_start_us = 0;
static uint8_t         g_tx_seq = 0;
static uint8_t         g_last_wd_active = 0;
static uint8_t         g_impact_detected = 0;
static float           g_last_fin_deg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

/* Optional: 10-second SRAM blackbox (500 x 150 B = 75 KB; adjust for your MCU RAM) */
#define BLACKBOX_MAX_FRAMES 500
static FlightLogRecord_t g_blackbox[BLACKBOX_MAX_FRAMES];
static uint32_t          g_bb_count = 0;

/* Call once at startup (configure UART1/USART to 921600 bps, 8N1, DMA TX + RX) */
void App_FlightCtrl_Init(void) {
    InnerLoop_Init(&g_ctrl);
    UartV2_ParserInit(&g_uart);

    /* TODO: Fill in your bench-calibrated mechanical zero-lift trim & servo polarity */
    g_ctrl.angle_limit_deg = 60.0f;  /* Matches v4-Max training limit; lower only if mechanical stop < 60 deg */
    g_ctrl.fin_trim_deg[0] = 0.0f;
    g_ctrl.fin_trim_deg[1] = 0.0f;
    g_ctrl.fin_trim_deg[2] = 0.0f;
    g_ctrl.fin_trim_deg[3] = 0.0f;
    g_ctrl.fin_sign[0]     = 1.0f;
    g_ctrl.fin_sign[1]     = 1.0f;
    g_ctrl.fin_sign[2]     = 1.0f;
    g_ctrl.fin_sign[3]     = 1.0f;

    g_state = FLIGHT_STATE_RAIL;
    g_impact_detected = 0;
    g_bb_count = 0;
}

/* Call from UART RX interrupt or DMA ring-buffer drain for each received byte from Nano */
void App_UART_Nano_OnRxByte(uint8_t byte) {
    UartV2_FeedByte(&g_uart, byte, HAL_GetMicros());
}

/* Call at 200 Hz (every 5 ms): updates attitude/gravity + immediately transmits 58 B UART v2.1 frame.
 * At 921600 bps DMA, 58 bytes takes only 0.63 ms on wire (12.6% bus load), giving LicheeRV Nano
 * ultra-low ~3 ms IMU latency and ~15-45 ms Base/Outpost auto-switching after rail exit.
 */
void App_Task_IMU_And_NanoTx_200Hz(void) {
    uint32_t now_us = HAL_GetMicros();
    float gyro[3], accel[3];
    IMU_ReadBodyFrame(gyro, accel);
    uint8_t on_rail = LaunchRail_IsOnRail();

    InnerLoop_UpdateIMU200Hz(&g_ctrl, gyro, accel, 0.005f, on_rail);

    /* Simple impact detector (>80 m/s^2 shock after 0.4 s free flight) for Nano blackbox auto-close */
    if (on_rail) {
        g_impact_detected = 0;
    } else if (!g_impact_detected && (now_us - g_flight_start_us) > 400000u) {
        float anorm = sqrtf(accel[0] * accel[0] + accel[1] * accel[1] + accel[2] * accel[2]);
        if (anorm > 80.0f) {
            g_impact_detected = 1;
        }
    }

    uint32_t rx_age_us = g_uart.has_seq ? (now_us - g_uart.last_rx_us) : 0xFFFFFFFFu;

    UartV2_McuStatePayload_t tx;
    tx.mcu_us         = now_us;
    tx.state          = (uint8_t)g_state;
    tx.flags          = (uint8_t)((on_rail ? UART_V2_FLAG_ON_RAIL : 0u)
                                | (g_last_wd_active ? UART_V2_FLAG_WATCHDOG : 0u)
                                | UART_V2_FLAG_IMU_OK
                                | (g_impact_detected ? UART_V2_FLAG_IMPACT : 0u)
                                | (Trigger_IsActive() ? UART_V2_FLAG_TRIGGER : 0u));
    tx.vbat_mv        = Power_ReadVbatMv();
    tx.roll_deg       = g_ctrl.euler_deg[0];
    tx.pitch_deg      = g_ctrl.euler_deg[1];
    tx.yaw_deg        = g_ctrl.euler_deg[2];
    tx.gx_rad_s       = gyro[0];
    tx.gy_rad_s       = gyro[1];
    tx.gz_rad_s       = gyro[2];
    tx.ax_m_s2        = accel[0];
    tx.ay_m_s2        = accel[1];
    tx.az_m_s2        = accel[2];
    memcpy(tx.fin_out_deg, g_last_fin_deg, sizeof(tx.fin_out_deg));
    tx.last_rx_seq    = g_uart.last_seq;
    tx.last_rx_age_us = rx_age_us;

    uint8_t frame[UART_V2_FRAME_MCU_V21];
    size_t n = UartV2_BuildMcuStateFrame(g_tx_seq++, &tx, frame);
    UART_Nano_SendBytes(frame, n);
}

/* Call at 50 Hz (every 20 ms — matches trained inner-loop obs_stack dt=0.02s!) */
void App_Task_Control_50Hz(uint8_t enable_step_test_mode) {
    uint32_t now_us = HAL_GetMicros();
    float gyro[3], accel[3];
    IMU_ReadBodyFrame(gyro, accel);

    uint8_t on_rail = LaunchRail_IsOnRail();
    if (on_rail && g_state != FLIGHT_STATE_RAIL) {
        /* Reloaded onto launch rail for next shot */
        InnerLoop_ResetFlight(&g_ctrl);
        g_state = FLIGHT_STATE_RAIL;
    } else if (!on_rail && g_state == FLIGHT_STATE_RAIL) {
        /* Just left the launch rail -> start flight timer.
         * IMPORTANT: Do NOT call InnerLoop_ResetFlight() here! Keep the catapult -16g obs_hist
         * and v_launch_est built during rail acceleration (reset happens when reloading onto rail). */
        g_flight_start_us = now_us;
        g_state = enable_step_test_mode ? FLIGHT_STATE_STEP_TEST : FLIGHT_STATE_GUIDED;
    }

    /* Check Nano UART watchdog (100 ms timeout; Nano sends at 100 Hz = every 10 ms) */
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

    /* Run RL v4-Max inner-loop inference + X-tail mixer */
    float    rl_act[4], fin_deg[4];
    uint16_t pwm_us[4];
    uint32_t t0 = HAL_GetMicros();
    InnerLoop_Step50Hz(&g_ctrl, gyro, accel, ax_cmd, ay_cmd, on_rail, rl_act, fin_deg, pwm_us);
    uint32_t infer_us = HAL_GetMicros() - t0;

    memcpy(g_last_fin_deg, fin_deg, sizeof(g_last_fin_deg));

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

    if (g_bb_count < BLACKBOX_MAX_FRAMES) {
        g_blackbox[g_bb_count++] = rec;
    }
    Log_WriteFrame((const uint8_t *)&rec, sizeof(rec));
}
