#include "uart_v2_link.h"
#include "flight_telemetry_log.h"
#include <string.h>

void UartV2_ParserInit(UartV2_Parser_t *p) {
    memset(p, 0, sizeof(*p));
}

uint8_t UartV2_FeedByte(UartV2_Parser_t *p, uint8_t byte, uint32_t now_us) {
    /* Sync on 0xA5 0x5A */
    if (p->len == 0) {
        if (byte == UART_V2_HEAD0) {
            p->buf[p->len++] = byte;
        }
        return 0;
    }
    if (p->len == 1) {
        if (byte == UART_V2_HEAD1) {
            p->buf[p->len++] = byte;
        } else {
            p->len = (byte == UART_V2_HEAD0) ? 1 : 0;
            if (p->len == 1) p->buf[0] = UART_V2_HEAD0;
        }
        return 0;
    }

    p->buf[p->len++] = byte;

    /* Byte 2 is LEN */
    if (p->len == 3) {
        uint8_t payload_len = p->buf[2];
        if (payload_len > UART_V2_MAX_PAYLOAD) {
            p->len = 0;
            return 0;
        }
        p->expected_total = (uint8_t)(payload_len + 7u); /* 2 head + 1 len + 1 seq + 1 cmd + payload + 2 crc */
        return 0;
    }

    if (p->len < p->expected_total) {
        return 0;
    }

    /* Full frame received: check CRC16 over [LEN, SEQ, CMD, PAYLOAD] */
    uint8_t payload_len = p->buf[2];
    uint8_t seq         = p->buf[3];
    uint8_t cmd         = p->buf[4];
    uint16_t rx_crc = (uint16_t)p->buf[p->expected_total - 2u]
                    | ((uint16_t)p->buf[p->expected_total - 1u] << 8);
    uint16_t calc_crc = FlightLog_CRC16(&p->buf[2], (size_t)payload_len + 3u);

    p->len = 0; /* Reset parser for next frame */

    if (rx_crc != calc_crc) {
        p->crc_err++;
        return 0;
    }

    if (cmd == UART_V2_CMD_RL_CMD && payload_len == UART_V2_LEN_RL_CMD) {
        if (p->has_seq) {
            uint8_t gap = (uint8_t)(seq - p->last_seq);
            if (gap > 1u) {
                p->drop_cnt += (uint16_t)(gap - 1u);
            }
        }
        p->last_seq   = seq;
        p->has_seq    = 1;
        p->last_rx_us = now_us;
        memcpy(&p->last_cmd, &p->buf[5], sizeof(UartV2_RlCmdPayload_t));
        return 1;
    }
    return 0;
}

size_t UartV2_BuildMcuStateFrame(
    uint8_t seq,
    const UartV2_McuStatePayload_t *payload,
    uint8_t out_buf[33])
{
    out_buf[0] = UART_V2_HEAD0;
    out_buf[1] = UART_V2_HEAD1;
    out_buf[2] = UART_V2_LEN_MCU;
    out_buf[3] = seq;
    out_buf[4] = UART_V2_CMD_MCU;
    memcpy(&out_buf[5], payload, sizeof(UartV2_McuStatePayload_t));
    uint16_t crc = FlightLog_CRC16(&out_buf[2], (size_t)UART_V2_LEN_MCU + 3u);
    out_buf[31] = (uint8_t)(crc & 0xFFu);
    out_buf[32] = (uint8_t)((crc >> 8) & 0xFFu);
    return 33u;
}
