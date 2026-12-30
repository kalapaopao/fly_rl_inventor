#include "uart_v2_link.h"
#include "flight_telemetry_log.h"
#include <math.h>
#include <string.h>

static int16_t _to_cdeg(float deg, float limit_deg) {
    if (deg > limit_deg) deg = limit_deg;
    if (deg < -limit_deg) deg = -limit_deg;
    return (int16_t)lroundf(deg * 100.0f);
}

void UartV2_ParserInit(UartV2_Parser_t *p) {
    memset(p, 0, sizeof(*p));
}

uint8_t UartV2_FeedByte(UartV2_Parser_t *p, uint8_t byte, uint32_t now_us) {
    /* Sync on 0xA5 0x5A */
    if (p->len == 0u) {
        if (byte == UART_V2_HEAD0) {
            p->buf[p->len++] = byte;
        }
        return 0u;
    }
    if (p->len == 1u) {
        if (byte == UART_V2_HEAD1) {
            p->buf[p->len++] = byte;
        } else {
            p->len = (byte == UART_V2_HEAD0) ? 1u : 0u;
            if (p->len == 1u) p->buf[0] = UART_V2_HEAD0;
        }
        return 0u;
    }

    p->buf[p->len++] = byte;

    /* Byte 2 is LEN */
    if (p->len == 3u) {
        uint8_t payload_len = p->buf[2];
        if (payload_len > UART_V2_MAX_PAYLOAD) {
            p->len = 0u;
            return 0u;
        }
        p->expected_total = (uint8_t)(payload_len + 7u); /* 2 head + 1 len + 1 seq + 1 cmd + payload + 2 crc */
        return 0u;
    }

    if (p->len < p->expected_total) {
        return 0u;
    }

    /* Full frame received: check CRC16 over [LEN, SEQ, CMD, PAYLOAD] */
    uint8_t payload_len = p->buf[2];
    uint8_t seq         = p->buf[3];
    uint8_t cmd         = p->buf[4];
    uint16_t rx_crc = (uint16_t)p->buf[p->expected_total - 2u]
                    | ((uint16_t)p->buf[p->expected_total - 1u] << 8);
    uint16_t calc_crc = FlightLog_CRC16(&p->buf[2], (size_t)payload_len + 3u);

    p->len = 0u; /* Reset parser for next frame */

    if (rx_crc != calc_crc) {
        p->crc_err++;
        return 0u;
    }

    if (cmd == UART_V2_CMD_RL_CMD && payload_len == UART_V2_LEN_RL_CMD) {
        if (p->has_seq) {
            uint8_t gap = (uint8_t)(seq - p->last_seq);
            if (gap > 1u) {
                p->drop_cnt += (uint16_t)(gap - 1u);
            }
        }
        p->last_seq   = seq;
        p->has_seq    = 1u;
        p->last_rx_us = now_us;
        memcpy(&p->last_cmd, &p->buf[5], sizeof(UartV2_RlCmdPayload_t));
        return 1u;
    }
    return 0u;
}

size_t UartV2_BuildMcuStateFrame(
    uint8_t seq,
    const UartV2_McuStatePayload_t *payload,
    uint8_t out_buf[UART_V2_FRAME_MCU_V21])
{
    UartV2_McuV21Wire_t wire;
    wire.mcu_us         = payload->mcu_us;
    wire.state          = payload->state;
    wire.flags          = payload->flags;
    wire.vbat_mv        = payload->vbat_mv;
    wire.roll_cdeg      = _to_cdeg(payload->roll_deg, 327.0f);
    wire.pitch_cdeg     = _to_cdeg(payload->pitch_deg, 327.0f);
    wire.yaw_cdeg       = _to_cdeg(payload->yaw_deg, 327.0f);
    wire.gx_rad_s       = payload->gx_rad_s;
    wire.gy_rad_s       = payload->gy_rad_s;
    wire.gz_rad_s       = payload->gz_rad_s;
    wire.ax_m_s2        = payload->ax_m_s2;
    wire.ay_m_s2        = payload->ay_m_s2;
    wire.az_m_s2        = payload->az_m_s2;
    for (int i = 0; i < 4; ++i) {
        wire.fin_out_cdeg[i] = _to_cdeg(payload->fin_out_deg[i], 180.0f);
    }
    wire.last_rx_seq    = payload->last_rx_seq;
    wire.last_rx_age_us = payload->last_rx_age_us;

    out_buf[0] = UART_V2_HEAD0;
    out_buf[1] = UART_V2_HEAD1;
    out_buf[2] = UART_V2_LEN_MCU_V21;
    out_buf[3] = seq;
    out_buf[4] = UART_V2_CMD_MCU;
    memcpy(&out_buf[5], &wire, sizeof(UartV2_McuV21Wire_t));
    uint16_t crc = FlightLog_CRC16(&out_buf[2], (size_t)UART_V2_LEN_MCU_V21 + 3u);
    out_buf[5 + UART_V2_LEN_MCU_V21]     = (uint8_t)(crc & 0xFFu);
    out_buf[5 + UART_V2_LEN_MCU_V21 + 1] = (uint8_t)((crc >> 8) & 0xFFu);
    return UART_V2_FRAME_MCU_V21;
}
