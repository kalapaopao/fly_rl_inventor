#pragma once

#include "rl_vision/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rl_vision {

/// Byte-exact C++17 port of uart_v2_frames.py (LicheeRV Nano <-> STM32 binary protocol v2).
/// Frame layout: A5 5A | LEN | SEQ | CMD | PAYLOAD(LEN) | CRC16_L CRC16_H (little-endian)
/// CRC-16/CCITT-FALSE over [LEN, SEQ, CMD, PAYLOAD].
namespace uart_v2 {

constexpr uint8_t kHead0 = 0xA5;
constexpr uint8_t kHead1 = 0x5A;
constexpr size_t kOverhead = 7;

constexpr uint8_t kCmdTarget = 0x01;   // Nano -> STM32: vision target (LEN=0x15, total 28B)
constexpr uint8_t kLenTarget = 0x15;

constexpr uint8_t kCmdMcu = 0x02;      // STM32 -> Nano: attitude/IMU state
constexpr uint8_t kLenMcu = 0x1A;      // Legacy v2.0 (26B payload, total 33B)
constexpr uint8_t kLenMcuV21 = 0x33;   // v2.1 full telemetry (51B payload, total 58B)

constexpr uint8_t kCmdServo = 0x03;    // Nano -> STM32: 4-fin deflection cmd (LEN=0x0A, total 17B)
constexpr uint8_t kLenServo = 0x0A;

constexpr uint8_t kCmdServoAck = 0x04; // STM32 -> Nano: servo ack (LEN=0x11, total 24B)
constexpr uint8_t kLenServoAck = 0x11;

constexpr uint8_t kCmdRlCmd = 0x05;    // Nano -> STM32: dual-loop outer overload cmd (LEN=0x15, total 28B)
constexpr uint8_t kLenRlCmd = 0x15;

struct McuStatePayload {
    bool is_v21 = false;
    uint32_t mcu_us = 0;
    uint8_t state = 0;
    uint8_t flags = 0;
    uint16_t vbat_mv = 0;
    float roll_deg = 0.0f;
    float pitch_deg = 0.0f;
    float yaw_deg = 0.0f;
    float gx_rad_s = 0.0f; // v2.1: rad/s directly; v2.0: converted from dps
    float gy_rad_s = 0.0f;
    float gz_rad_s = 0.0f;
    float ax_m_s2 = 0.0f;  // v2.1: real ICM-42688 proper acceleration (m/s^2)
    float ay_m_s2 = 0.0f;
    float az_m_s2 = 0.0f;
    std::array<float, 4> fin_out_deg = {0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t last_rx_seq = 0;
    uint32_t last_rx_age_us = 0xFFFFFFFFu;
};

struct ServoCmdPayload {
    uint16_t dt_ms = 20;
    std::array<float, 4> deflection_deg = {0.0f, 0.0f, 0.0f, 0.0f};
};

struct ServoAckPayload {
    uint8_t ack_seq = 0;
    std::array<float, 4> target_deg = {0.0f, 0.0f, 0.0f, 0.0f};
    std::array<float, 4> actual_deg = {0.0f, 0.0f, 0.0f, 0.0f};
};

/// Dual-loop Nano -> STM32 outer-loop overload command (matches stm32_handover_pack UartV2_RlCmdPayload_t).
struct RlCmdPayload {
    bool vis_detected = false;
    float cmd_ax = 0.0f;         // Target lateral aerodynamic overload (m/s^2, [-6.0, +6.0])
    float cmd_ay = 0.0f;         // Target normal/lift aerodynamic overload (m/s^2, [-6.0, +6.0])
    float vis_yaw_deg = 0.0f;    // Green beacon horizontal LOS angle (deg)
    float vis_pitch_deg = 0.0f;  // Green beacon vertical LOS angle (deg)
    float vis_dist_m = -1.0f;    // Estimated distance (m, -1 if unavailable)
};

struct ParsedFrame {
    uint8_t cmd = 0;
    uint8_t seq = 0;
    std::vector<uint8_t> payload;
};

uint16_t crc16_ccitt_false(const uint8_t* data, size_t len);

std::vector<uint8_t> encode_target(uint8_t seq, const UartTargetTelemetry& t);
std::vector<uint8_t> encode_servo(uint8_t seq, uint16_t dt_ms,
                                  const std::array<float, 4>& deflection_deg,
                                  float limit_deg = 60.0f);
std::vector<uint8_t> encode_servo_ack(uint8_t seq,
                                      const std::array<float, 4>& target_deg,
                                      const std::array<float, 4>& actual_deg);
std::vector<uint8_t> encode_mcu(uint8_t seq, const McuStatePayload& mcu);
std::vector<uint8_t> encode_rl_cmd(uint8_t seq, const RlCmdPayload& cmd);

bool decode_mcu(const uint8_t* payload, size_t len, McuStatePayload& out);
bool decode_servo(const uint8_t* payload, size_t len, ServoCmdPayload& out);
bool decode_servo_ack(const uint8_t* payload, size_t len, ServoAckPayload& out);
bool decode_rl_cmd(const uint8_t* payload, size_t len, RlCmdPayload& out);

/// Streaming byte parser with 1-byte resync on bad CRC/LEN (exact match to uart_v2_frames.py).
class FrameParser {
public:
    void reset();
    std::vector<ParsedFrame> feed(const uint8_t* data, size_t len);

    uint64_t crc_errors() const { return crc_errors_; }
    uint64_t len_errors() const { return len_errors_; }
    uint64_t resync_bytes() const { return resync_bytes_; }

private:
    std::vector<uint8_t> buf_;
    uint64_t crc_errors_ = 0;
    uint64_t len_errors_ = 0;
    uint64_t resync_bytes_ = 0;
};

} // namespace uart_v2
} // namespace rl_vision
