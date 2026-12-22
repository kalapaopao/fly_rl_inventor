#include "rl_vision/uart_v2_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rl_vision {
namespace uart_v2 {

namespace {
constexpr float kDegScale = 100.0f;

inline void put_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFF);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

inline void put_i16_le(uint8_t* dst, int16_t v) {
    put_u16_le(dst, static_cast<uint16_t>(v));
}

inline void put_f32_le(uint8_t* dst, float v) {
    static_assert(sizeof(float) == 4, "float must be 32-bit");
    std::memcpy(dst, &v, 4);
}

inline uint16_t get_u16_le(const uint8_t* src) {
    return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
}

inline int16_t get_i16_le(const uint8_t* src) {
    return static_cast<int16_t>(get_u16_le(src));
}

inline float get_f32_le(const uint8_t* src) {
    float v = 0.0f;
    std::memcpy(&v, src, 4);
    return v;
}

inline int16_t to_centideg(float deg, float limit_deg) {
    const float clamped = std::max(-limit_deg, std::min(limit_deg, deg));
    return static_cast<int16_t>(std::lround(clamped * kDegScale));
}

std::vector<uint8_t> build_frame(uint8_t cmd, uint8_t seq, const uint8_t* payload, uint8_t len) {
    std::vector<uint8_t> frame(static_cast<size_t>(len) + kOverhead);
    frame[0] = kHead0;
    frame[1] = kHead1;
    frame[2] = len;
    frame[3] = seq;
    frame[4] = cmd;
    if (len > 0 && payload != nullptr) {
        std::memcpy(frame.data() + 5, payload, len);
    }
    const uint16_t crc = crc16_ccitt_false(frame.data() + 2, static_cast<size_t>(len) + 3);
    put_u16_le(frame.data() + 5 + len, crc);
    return frame;
}

inline void put_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFF);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFF);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFF);
}

inline uint32_t get_u32_le(const uint8_t* src) {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

bool is_valid_len_for_cmd(uint8_t len, uint8_t cmd) {
    return (len == kLenTarget && cmd == kCmdTarget) ||
           ((len == kLenMcu || len == kLenMcuV21) && cmd == kCmdMcu) ||
           (len == kLenServo && cmd == kCmdServo) ||
           (len == kLenServoAck && cmd == kCmdServoAck) ||
           (len == kLenRlCmd && cmd == kCmdRlCmd);
}
} // namespace

uint16_t crc16_ccitt_false(const uint8_t* data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000) ? static_cast<uint16_t>((crc << 1) ^ 0x1021)
                                 : static_cast<uint16_t>(crc << 1);
        }
    }
    return crc;
}

std::vector<uint8_t> encode_target(uint8_t seq, const UartTargetTelemetry& t) {
    uint8_t p[kLenTarget] = {};
    p[0] = t.detected ? 1 : 0;
    put_f32_le(p + 1, t.yaw_deg);
    put_f32_le(p + 5, t.pitch_deg);
    put_f32_le(p + 9, t.vyaw_dps);
    put_f32_le(p + 13, t.vpitch_dps);
    put_f32_le(p + 17, t.dist_m);
    return build_frame(kCmdTarget, seq, p, kLenTarget);
}

std::vector<uint8_t> encode_servo(uint8_t seq, uint16_t dt_ms,
                                  const std::array<float, 4>& deflection_deg,
                                  float limit_deg) {
    uint8_t p[kLenServo] = {};
    put_u16_le(p, dt_ms);
    for (int i = 0; i < 4; ++i) {
        put_i16_le(p + 2 + i * 2, to_centideg(deflection_deg[i], limit_deg));
    }
    return build_frame(kCmdServo, seq, p, kLenServo);
}

std::vector<uint8_t> encode_servo_ack(uint8_t seq,
                                      const std::array<float, 4>& target_deg,
                                      const std::array<float, 4>& actual_deg) {
    uint8_t p[kLenServoAck] = {};
    p[0] = seq;
    for (int i = 0; i < 4; ++i) {
        put_i16_le(p + 1 + i * 2, to_centideg(target_deg[i], 180.0f));
        put_i16_le(p + 9 + i * 2, to_centideg(actual_deg[i], 180.0f));
    }
    return build_frame(kCmdServoAck, seq, p, kLenServoAck);
}

std::vector<uint8_t> encode_mcu(uint8_t seq, const McuStatePayload& mcu) {
    if (mcu.is_v21) {
        uint8_t p[kLenMcuV21] = {};
        put_u32_le(p + 0, mcu.mcu_us);
        p[4] = mcu.state;
        p[5] = mcu.flags;
        put_u16_le(p + 6, mcu.vbat_mv);
        put_i16_le(p + 8, to_centideg(mcu.roll_deg, 327.0f));
        put_i16_le(p + 10, to_centideg(mcu.pitch_deg, 327.0f));
        put_i16_le(p + 12, to_centideg(mcu.yaw_deg, 327.0f));
        put_f32_le(p + 14, mcu.gx_rad_s);
        put_f32_le(p + 18, mcu.gy_rad_s);
        put_f32_le(p + 22, mcu.gz_rad_s);
        put_f32_le(p + 26, mcu.ax_m_s2);
        put_f32_le(p + 30, mcu.ay_m_s2);
        put_f32_le(p + 34, mcu.az_m_s2);
        for (int i = 0; i < 4; ++i) put_i16_le(p + 38 + i * 2, to_centideg(mcu.fin_out_deg[i], 180.0f));
        p[46] = mcu.last_rx_seq;
        put_u32_le(p + 47, mcu.last_rx_age_us);
        return build_frame(kCmdMcu, seq, p, kLenMcuV21);
    }
    constexpr float kRadToDeg = 57.2957795130823208768f;
    uint8_t p[kLenMcu] = {};
    p[0] = mcu.state;
    p[1] = mcu.flags;
    put_f32_le(p + 2, mcu.roll_deg);
    put_f32_le(p + 6, mcu.pitch_deg);
    put_f32_le(p + 10, mcu.yaw_deg);
    put_f32_le(p + 14, mcu.gx_rad_s * kRadToDeg);
    put_f32_le(p + 18, mcu.gy_rad_s * kRadToDeg);
    put_f32_le(p + 22, mcu.gz_rad_s * kRadToDeg);
    return build_frame(kCmdMcu, seq, p, kLenMcu);
}

std::vector<uint8_t> encode_rl_cmd(uint8_t seq, const RlCmdPayload& cmd) {
    uint8_t p[kLenRlCmd] = {};
    p[0] = cmd.vis_detected ? 1 : 0;
    put_f32_le(p + 1, cmd.cmd_ax);
    put_f32_le(p + 5, cmd.cmd_ay);
    put_f32_le(p + 9, cmd.vis_yaw_deg);
    put_f32_le(p + 13, cmd.vis_pitch_deg);
    put_f32_le(p + 17, cmd.vis_dist_m);
    return build_frame(kCmdRlCmd, seq, p, kLenRlCmd);
}

bool decode_mcu(const uint8_t* payload, size_t len, McuStatePayload& out) {
    if (payload == nullptr) return false;
    if (len == kLenMcuV21) {
        out = McuStatePayload{};
        out.is_v21 = true;
        out.mcu_us = get_u32_le(payload + 0);
        out.state = payload[4];
        out.flags = payload[5];
        out.vbat_mv = get_u16_le(payload + 6);
        out.roll_deg = static_cast<float>(get_i16_le(payload + 8)) / kDegScale;
        out.pitch_deg = static_cast<float>(get_i16_le(payload + 10)) / kDegScale;
        out.yaw_deg = static_cast<float>(get_i16_le(payload + 12)) / kDegScale;
        out.gx_rad_s = get_f32_le(payload + 14);
        out.gy_rad_s = get_f32_le(payload + 18);
        out.gz_rad_s = get_f32_le(payload + 22);
        out.ax_m_s2 = get_f32_le(payload + 26);
        out.ay_m_s2 = get_f32_le(payload + 30);
        out.az_m_s2 = get_f32_le(payload + 34);
        for (int i = 0; i < 4; ++i) {
            out.fin_out_deg[i] = static_cast<float>(get_i16_le(payload + 38 + i * 2)) / kDegScale;
        }
        out.last_rx_seq = payload[46];
        out.last_rx_age_us = get_u32_le(payload + 47);
        return true;
    }
    if (len == kLenMcu) {
        constexpr float kDegToRad = 0.01745329251994329577f;
        out = McuStatePayload{};
        out.is_v21 = false;
        out.state = payload[0];
        out.flags = payload[1];
        out.roll_deg = get_f32_le(payload + 2);
        out.pitch_deg = get_f32_le(payload + 6);
        out.yaw_deg = get_f32_le(payload + 10);
        out.gx_rad_s = get_f32_le(payload + 14) * kDegToRad;
        out.gy_rad_s = get_f32_le(payload + 18) * kDegToRad;
        out.gz_rad_s = get_f32_le(payload + 22) * kDegToRad;
        return true;
    }
    return false;
}

bool decode_servo(const uint8_t* payload, size_t len, ServoCmdPayload& out) {
    if (payload == nullptr || len != kLenServo) return false;
    out.dt_ms = get_u16_le(payload);
    for (int i = 0; i < 4; ++i) {
        out.deflection_deg[i] = static_cast<float>(get_i16_le(payload + 2 + i * 2)) / kDegScale;
    }
    return true;
}

bool decode_servo_ack(const uint8_t* payload, size_t len, ServoAckPayload& out) {
    if (payload == nullptr || len != kLenServoAck) return false;
    out.ack_seq = payload[0];
    for (int i = 0; i < 4; ++i) {
        out.target_deg[i] = static_cast<float>(get_i16_le(payload + 1 + i * 2)) / kDegScale;
        out.actual_deg[i] = static_cast<float>(get_i16_le(payload + 9 + i * 2)) / kDegScale;
    }
    return true;
}

bool decode_rl_cmd(const uint8_t* payload, size_t len, RlCmdPayload& out) {
    if (payload == nullptr || len != kLenRlCmd) return false;
    out.vis_detected = (payload[0] != 0);
    out.cmd_ax = get_f32_le(payload + 1);
    out.cmd_ay = get_f32_le(payload + 5);
    out.vis_yaw_deg = get_f32_le(payload + 9);
    out.vis_pitch_deg = get_f32_le(payload + 13);
    out.vis_dist_m = get_f32_le(payload + 17);
    return true;
}

void FrameParser::reset() {
    buf_.clear();
    crc_errors_ = 0;
    len_errors_ = 0;
    resync_bytes_ = 0;
}

std::vector<ParsedFrame> FrameParser::feed(const uint8_t* data, size_t len) {
    if (data && len > 0) {
        buf_.insert(buf_.end(), data, data + len);
    }
    std::vector<ParsedFrame> out;
    size_t pos = 0;
    while (pos + 2 <= buf_.size()) {
        // Find A5 5A header
        size_t start = pos;
        bool found = false;
        for (; start + 1 < buf_.size(); ++start) {
            if (buf_[start] == kHead0 && buf_[start + 1] == kHead1) {
                found = true;
                break;
            }
        }
        if (!found) {
            // Keep trailing 0xA5 if present
            pos = (buf_.back() == kHead0) ? (buf_.size() - 1) : buf_.size();
            break;
        }
        if (buf_.size() - start < 5) {
            pos = start;
            break;
        }
        const uint8_t plen = buf_[start + 2];
        const uint8_t seq = buf_[start + 3];
        const uint8_t cmd = buf_[start + 4];
        const size_t total = static_cast<size_t>(plen) + kOverhead;
        if (!is_valid_len_for_cmd(plen, cmd)) {
            ++len_errors_;
            ++resync_bytes_;
            pos = start + 1;
            continue;
        }
        if (buf_.size() - start < total) {
            pos = start;
            break;
        }
        const uint16_t rx_crc = get_u16_le(buf_.data() + start + total - 2);
        const uint16_t calc_crc = crc16_ccitt_false(buf_.data() + start + 2, static_cast<size_t>(plen) + 3);
        if (rx_crc != calc_crc) {
            ++crc_errors_;
            ++resync_bytes_;
            pos = start + 1;
            continue;
        }
        ParsedFrame pf{};
        pf.cmd = cmd;
        pf.seq = seq;
        pf.payload.assign(buf_.begin() + static_cast<ptrdiff_t>(start + 5),
                          buf_.begin() + static_cast<ptrdiff_t>(start + 5 + plen));
        out.push_back(std::move(pf));
        pos = start + total;
    }
    if (pos > 0) {
        buf_.erase(buf_.begin(), buf_.begin() + static_cast<ptrdiff_t>(pos));
    }
    return out;
}

} // namespace uart_v2
} // namespace rl_vision
