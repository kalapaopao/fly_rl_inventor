/* UART v2.1/v2.2 Binary Link Parser & Builder (LicheeRV Nano <-> STM32)
 *
 * Recommended serial settings: 921600 bps, 8N1, DMA TX/RX (460800 bps also supported).
 *   - 58 B CMD 0x02 v2.1 @ 921600 bps = 0.63 ms wire time (200 Hz = 12.6% bus load)
 *   - 28 B CMD 0x05      @ 921600 bps = 0.30 ms wire time (100 Hz =  3.0% bus load)
 *
 * Frame layout (little-endian, byte-exact match to rl_vision/src/uart_v2_codec.cpp):
 *   [0xA5, 0x5A] | LEN(u8) | SEQ(u8) | CMD(u8) | PAYLOAD(LEN) | CRC16_L | CRC16_H
 *   CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF) over [LEN, SEQ, CMD, PAYLOAD].
 *
 * Commands:
 *   CMD 0x02 v2.1 (STM32 -> Nano, 200 Hz, LEN=51, total 58 B):
 *     mcu_us(u32), state(u8), flags(u8), vbat_mv(u16),
 *     roll/pitch/yaw_cdeg(3*i16), gx/gy/gz_rad_s(3*f32), ax/ay/az_m_s2(3*f32),
 *     fin_out_cdeg[4](4*i16), last_rx_seq(u8), last_rx_age_us(u32)
 *   CMD 0x05      (Nano -> STM32, 100 Hz, LEN=21, total 28 B):
 *     vis_detected(u8), cmd_ax, cmd_ay, vis_yaw_deg, vis_pitch_deg, vis_dist_m (5*f32)
 */
#ifndef STM32_UART_V2_LINK_H
#define STM32_UART_V2_LINK_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UART_V2_HEAD0          0xA5u
#define UART_V2_HEAD1          0x5Au
#define UART_V2_CMD_MCU        0x02u
#define UART_V2_LEN_MCU_V21    51u
#define UART_V2_FRAME_MCU_V21  58u
#define UART_V2_CMD_RL_CMD     0x05u
#define UART_V2_LEN_RL_CMD     21u
#define UART_V2_FRAME_RL_CMD   28u

/* CMD 0x02 v2.1 flags bitmask (matches rl_vision/board_app/camera.cpp & uart_serial_posix.hpp) */
#define UART_V2_FLAG_ON_RAIL   0x01u  /* bit0: 1=on launch rail, 0=free flight */
#define UART_V2_FLAG_WATCHDOG  0x02u  /* bit1: 1=Nano link timeout fallback */
#define UART_V2_FLAG_IMU_OK    0x04u  /* bit2: 1=IMU healthy */
#define UART_V2_FLAG_IMPACT    0x08u  /* bit3: 1=impact detected (auto-finalize Nano blackbox) */
#define UART_V2_FLAG_TRIGGER   0x20u  /* bit5: rising edge starts/stops Nano blackbox recording */

#define UART_V2_MAX_PAYLOAD    64u

#pragma pack(push, 1)
typedef struct {
    uint8_t vis_detected;   /* 1=green beacon detected, 0=not detected */
    float   cmd_ax;         /* Target lateral aerodynamic overload (m/s^2, +-6.0) */
    float   cmd_ay;         /* Target normal/lift aerodynamic overload (m/s^2, +-6.0) */
    float   vis_yaw_deg;    /* Green beacon yaw angle (deg, for logging) */
    float   vis_pitch_deg;  /* Green beacon pitch angle (deg, for logging) */
    float   vis_dist_m;     /* Estimated target distance (m, for logging) */
} UartV2_RlCmdPayload_t;

/* Wire-exact 51-byte CMD 0x02 v2.1 payload (little-endian) */
typedef struct {
    uint32_t mcu_us;          /* Monotonic STM32 microsecond clock */
    uint8_t  state;           /* FlightState_t */
    uint8_t  flags;           /* UART_V2_FLAG_* bitmask */
    uint16_t vbat_mv;         /* Battery voltage (mV, 0 if unavailable) */
    int16_t  roll_cdeg;       /* Roll  (0.01 deg, clamped +-32700) */
    int16_t  pitch_cdeg;      /* Pitch (0.01 deg, clamped +-32700) */
    int16_t  yaw_cdeg;        /* Yaw   (0.01 deg, clamped +-32700) */
    float    gx_rad_s;        /* Body gyro X (rad/s) */
    float    gy_rad_s;        /* Body gyro Y (rad/s) */
    float    gz_rad_s;        /* Body gyro Z (rad/s) */
    float    ax_m_s2;         /* Body proper accel X (m/s^2, do NOT subtract gravity) */
    float    ay_m_s2;         /* Body proper accel Y (m/s^2, stationary level ~ +9.81) */
    float    az_m_s2;         /* Body proper accel Z (m/s^2, free-flight +az = air drag!) */
    int16_t  fin_out_cdeg[4]; /* Commanded/actual tail fin angles (0.01 deg, +-18000) */
    uint8_t  last_rx_seq;     /* Last valid CMD 0x05 SEQ received from Nano */
    uint32_t last_rx_age_us;  /* Microseconds since last valid CMD 0x05 */
} UartV2_McuV21Wire_t;
#pragma pack(pop)

/* Convenient float-unit struct for application code calling UartV2_BuildMcuStateFrameV21() */
typedef struct {
    uint32_t mcu_us;
    uint8_t  state;
    uint8_t  flags;
    uint16_t vbat_mv;
    float    roll_deg;
    float    pitch_deg;
    float    yaw_deg;
    float    gx_rad_s;
    float    gy_rad_s;
    float    gz_rad_s;
    float    ax_m_s2;
    float    ay_m_s2;
    float    az_m_s2;
    float    fin_out_deg[4];
    uint8_t  last_rx_seq;
    uint32_t last_rx_age_us;
} UartV2_McuStatePayload_t;

typedef struct {
    uint8_t  buf[80];
    uint8_t  len;
    uint8_t  expected_total;

    /* Latest decoded Nano -> STM32 RL command */
    UartV2_RlCmdPayload_t last_cmd;
    uint8_t  last_seq;
    uint8_t  has_seq;
    uint32_t last_rx_us;
    uint16_t crc_err;
    uint16_t drop_cnt;
} UartV2_Parser_t;

void UartV2_ParserInit(UartV2_Parser_t *p);

/* Feed received bytes from UART RX ISR / DMA buffer.
 * Returns 1 when a valid CMD 0x05 frame is decoded, 0 otherwise.
 */
uint8_t UartV2_FeedByte(UartV2_Parser_t *p, uint8_t byte, uint32_t now_us);

/* Pack STM32 -> Nano CMD 0x02 v2.1 frame into out_buf (requires >= 58 bytes).
 * Returns frame length (58 bytes).
 */
size_t UartV2_BuildMcuStateFrame(
    uint8_t seq,
    const UartV2_McuStatePayload_t *payload,
    uint8_t out_buf[UART_V2_FRAME_MCU_V21]);

#ifdef __cplusplus
}
#endif

#endif /* STM32_UART_V2_LINK_H */
