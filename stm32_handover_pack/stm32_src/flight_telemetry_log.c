#include "flight_telemetry_log.h"

uint16_t FlightLog_CRC16(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; ++b) {
            if (crc & 0x8000u) {
                crc = (uint16_t)((crc << 1) ^ 0x1021u);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

void FlightLog_Finalize(FlightLogRecord_t *rec) {
    rec->sync0   = FLIGHT_LOG_SYNC0;
    rec->sync1   = FLIGHT_LOG_SYNC1;
    rec->version = FLIGHT_LOG_VER;
    rec->crc16   = FlightLog_CRC16((const uint8_t *)rec, sizeof(FlightLogRecord_t) - sizeof(uint16_t));
}
