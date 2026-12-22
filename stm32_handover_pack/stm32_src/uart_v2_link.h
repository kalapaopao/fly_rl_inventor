/* UART v2 Binary Link Parser & Builder (LicheeRV Nano <-> STM32)
 *
 * Frame layout (little-endian, matches uart_v2_frames.py):
 *   [0xA5, 0x5A] | LEN(u8) | SEQ(u8) | CMD(u8) | PAYLOAD(LEN) | CRC16_L | CRC16_H
 *   CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF) over [LEN, SEQ, CMD, PAYLOAD].
 *
 * Commands:
 *   CMD 0x02 (STM32 -> Nano, 100 Hz, LEN=26): state(u8), flags(u8), roll, pitch, yaw, gx, gy, gz (6 x float32)
 *   CMD 0x05 (Nano -> STM32,  50 Hz, LEN=21): vis_detected(u8), cmd_ax, cmd_ay, vis_yaw_deg, vis_pitch_deg, vis_dist_m (5 x float32)
 */
#ifndef STM32_UART_V2_LINK_H
#define STM32_UART_V2_LINK_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define UART_V2_HEAD0      0xA5u
#define UART_V2_HEAD1      0x5Au
#define UART_V2_CMD_MCU    0x02u
#define UART_V2_LEN_MCU    26u
#define UART_V2_CMD_RL_CMD 0x05u
#define UART_V2_LEN_RL_CMD 21u

#define UART_V2_MAX_PAYLOAD 32u

#pragma pack(push, 1)
typedef struct {
    uint8_t vis_detected;   /* 1=green beacon detected, 0=not detected */
    float   cmd_ax;         /* Target lateral aerodynamic overload (m/s^2, +-6.0) */
    float   cmd_ay;         /* Target normal/lift aerodynamic overload (m/s^2, +-6.0) */
    float   vis_yaw_deg;    /* Green beacon yaw angle (deg, for logging) */
    float   vis_pitch_deg;  /* Green beacon pitch angle (deg, for logging) */
    float   vis_dist_m;     /* Estimated target distance (m, for logging) */
} UartV2_RlCmdPayload_t;

typedef struct {
    uint8_t state;          /* FlightState_t */
    uint8_t flags;          /* bit0: rail_on, bit1: watchdog_active */
    float   roll_deg;
    float   pitch_deg;
    float   yaw_deg;
    float   gx_rad_s;
    float   gy_rad_s;
    float   gz_rad_s;
} UartV2_McuStatePayload_t;
#pragma pack(pop)

typedef struct {
    uint8_t  buf[64];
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

/* Pack STM32 -> Nano CMD 0x02 frame into out_buf (requires >= 33 bytes).
 * Returns frame length (33 bytes).
 */
size_t UartV2_BuildMcuStateFrame(
    uint8_t seq,
    const UartV2_McuStatePayload_t *payload,
    uint8_t out_buf[33]);

#ifdef __cplusplus
}
#endif

#endif /* STM32_UART_V2_LINK_H */
