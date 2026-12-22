/* STM32 Sim2Real Blackbox Telemetry Logger
 *
 * Fixed-size binary frame (150 bytes/frame) at 50 Hz = 7.5 KB/s (10 s flight = 75 KB).
 * Can be stored in internal SRAM ring buffer, external SPI Flash / SD card, OR streamed
 * over UART DMA to LicheeRV Nano for recording.
 *
 * Captures ALL 4 Sim2Real verification groups:
 *   1. Timing & state (t_us, flight_state, rail_on, watchdog, infer_us)
 *   2. UART comms link (rx_seq, rx_age_ms, crc_err, drop_cnt, cmd_ax/ay, vision summary)
 *   3. IMU + Air/Gravity estimation (gyro, accel specific force, g_body, euler, v_launch_est, drag_decel_ema)
 *   4. Tail-fin / servo response (rl_act[4], fin_cmd_deg[4], pwm_us[4], fin_fb_deg[4])
 */
#ifndef STM32_FLIGHT_TELEMETRY_LOG_H
#define STM32_FLIGHT_TELEMETRY_LOG_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLIGHT_LOG_SYNC0  0xAAu
#define FLIGHT_LOG_SYNC1  0x55u
#define FLIGHT_LOG_VER    1u

#pragma pack(push, 1)
typedef struct {
    /* Header (4 B) */
    uint8_t  sync0;             /* 0xAA */
    uint8_t  sync1;             /* 0x55 */
    uint8_t  version;           /* 1 */
    uint8_t  flight_state;      /* FlightState_t */

    /* Timing & Flags (12 B) */
    uint32_t t_us;              /* Monotonic MCU timestamp (us) */
    uint16_t infer_us;          /* RL inference duration (us) */
    uint8_t  rail_on;           /* 1=on rail, 0=free flight */
    uint8_t  watchdog_active;   /* 1=Nano link timeout -> forced (0,0) */
    uint16_t uart_rx_age_ms;    /* Time since last valid Nano packet (ms) */
    uint8_t  uart_rx_seq;       /* Last received Nano SEQ */
    uint8_t  vis_detected;      /* 1 if Nano sees green beacon */

    /* Link Health Counters (4 B) */
    uint16_t uart_crc_err;      /* Cumulative UART CRC errors */
    uint16_t uart_drop_cnt;     /* Cumulative UART SEQ gaps / drops */

    /* Outer-loop & Vision Commands (16 B) */
    float    cmd_ax;            /* Target lateral overload (m/s^2) */
    float    cmd_ay;            /* Target lift overload (m/s^2) */
    float    vis_yaw_deg;       /* Green beacon yaw (deg, from Nano) */
    float    vis_pitch_deg;     /* Green beacon pitch (deg, from Nano) */

    /* IMU Raw Specific Force & Gyro (24 B) */
    float    gyro_rad_s[3];     /* [gx, gy, gz] rad/s */
    float    accel_m_s2[3];     /* [ax, ay, az] m/s^2 (specific force) */

    /* Gravity & Air/Drag Estimation (32 B) */
    float    g_body[3];         /* Estimated unit gravity vector in body frame */
    float    euler_deg[3];      /* [roll, pitch, yaw] deg */
    float    v_launch_est;      /* Estimated launch speed (m/s) */
    float    drag_decel_ema;    /* Estimated axial air drag deceleration (m/s^2) */

    /* Tail-fin / Servo Response (56 B) */
    float    rl_act[4];         /* Raw RL policy output [-1, 1] */
    float    fin_cmd_deg[4];    /* Mixed aerodynamic fin target (deg) */
    float    fin_fb_deg[4];     /* Optional servo feedback angle (deg, 0 if N/A) */
    uint16_t pwm_us[4];         /* Actual PWM pulse widths written to timer (us) */

    /* Footer CRC-16/CCITT-FALSE over bytes [0 .. sizeof-3] (2 B) */
    uint16_t crc16;
} FlightLogRecord_t;
#pragma pack(pop)

/* Compute CRC-16/CCITT-FALSE (same polynomial 0x1021 as UART v2 protocol) */
uint16_t FlightLog_CRC16(const uint8_t *data, size_t len);

/* Fill header & CRC16 so the record is ready to write to Flash/SD/UART */
void FlightLog_Finalize(FlightLogRecord_t *rec);

#ifdef __cplusplus
}
#endif

#endif /* STM32_FLIGHT_TELEMETRY_LOG_H */
