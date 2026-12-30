#pragma once

#include "rl_vision/types.hpp"
#include "rl_vision/uart_v2_codec.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#if defined(__linux__)
#include <errno.h>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace rl_vision {

/// Convert STM32 CMD 0x02 (v2.1 or v2.0) payload into body-frame ImuSample for RL inference.
inline ImuSample mcu_payload_to_imu(const uart_v2::McuStatePayload& mcu) {
    constexpr float kDegToRad = 0.01745329251994329577f;
    ImuSample imu{};
    imu.gyro_rad_s[0] = mcu.gx_rad_s;
    imu.gyro_rad_s[1] = mcu.gy_rad_s;
    imu.gyro_rad_s[2] = mcu.gz_rad_s;

    // Unit gravity vector in base_link (+X right, +Y up, -Z nose; level upright = (0, -1, 0))
    // Matches stm32_handover_pack/inner_loop_ctrl.c::InnerLoop_UpdateIMU200Hz().
    const float r = mcu.roll_deg * kDegToRad;
    const float p = mcu.pitch_deg * kDegToRad;
    const float cr = std::cos(r), sr = std::sin(r);
    const float cp = std::cos(p), sp = std::sin(p);
    imu.g_body[0] = -cp * sr;
    imu.g_body[1] = -cp * cr;
    imu.g_body[2] = -sp;

    // Real ICM-42688-P proper acceleration (m/s^2) from v2.1 (clipped +-16g)
    auto clip16g = [](float v) { return (v < -156.9064f) ? -156.9064f : ((v > 156.9064f) ? 156.9064f : v); };
    imu.accel_m_s2[0] = clip16g(mcu.ax_m_s2);
    imu.accel_m_s2[1] = clip16g(mcu.ay_m_s2);
    imu.accel_m_s2[2] = clip16g(mcu.az_m_s2);
    return imu;
}

/// Non-blocking POSIX UART v2 transceiver for LicheeRV Nano (/dev/ttyS1 <-> STM32).
/// Uses a fixed pre-allocated 256-frame RAM ring buffer (zero heap allocations during standby/flight)
/// and per-frame trigger/impact edge detection so short pulses are never missed across batched reads.
class UartV2Serial {
public:
    static constexpr size_t kPrerollCap = 512;  // ~2.56s @ 200Hz (~38 KB fixed static memory)

    ~UartV2Serial() { close_port(); }

    bool open_port(const std::string& dev, int baud) {
#if !defined(__linux__)
        (void)dev; (void)baud;
        return false;
#else
        close_port();
        fd_ = ::open(dev.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
        if (fd_ < 0) return false;

        if (::isatty(fd_) == 1) {
            struct termios tio {};
            if (tcgetattr(fd_, &tio) != 0) {
                close_port();
                return false;
            }
            cfmakeraw(&tio);
            tio.c_cflag |= (CLOCAL | CREAD);
            tio.c_cflag &= ~CRTSCTS;
            tio.c_cc[VMIN] = 0;
            tio.c_cc[VTIME] = 0;

            speed_t spd = B115200;
            switch (baud) {
                case 115200: spd = B115200; break;
                case 230400: spd = B230400; break;
                case 460800: spd = B460800; break;
                case 921600: spd = B921600; break;
                default: spd = B115200; break;
            }
            cfsetispeed(&tio, spd);
            cfsetospeed(&tio, spd);
            if (tcsetattr(fd_, TCSANOW, &tio) != 0) {
                close_port();
                return false;
            }
            tcflush(fd_, TCIOFLUSH);
        }
        parser_.reset();
        preroll_head_ = 0;
        preroll_count_ = 0;
        pending_trig_edges_ = 0;
        saw_impact_ = false;
        return true;
#endif
    }

    void close_port() {
#if defined(__linux__)
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    bool is_open() const { return fd_ >= 0; }

    struct StampedMcuFrame {
        uint64_t nano_rx_us = 0;
        uint8_t seq = 0;
        uart_v2::McuStatePayload payload{};
    };

    static void write_mcu_csv_row(FILE* fp, const StampedMcuFrame& r) {
        if (!fp) return;
        const auto& m = r.payload;
        std::fprintf(fp,
            "%llu,%u,%u,%u,%u,%u,%.2f,%.2f,%.2f,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%u,%u\n",
            static_cast<unsigned long long>(r.nano_rx_us),
            m.mcu_us, static_cast<unsigned>(r.seq),
            static_cast<unsigned>(m.state), static_cast<unsigned>(m.flags),
            static_cast<unsigned>(m.vbat_mv),
            m.roll_deg, m.pitch_deg, m.yaw_deg,
            m.gx_rad_s, m.gy_rad_s, m.gz_rad_s,
            m.ax_m_s2, m.ay_m_s2, m.az_m_s2,
            m.fin_out_deg[0], m.fin_out_deg[1],
            m.fin_out_deg[2], m.fin_out_deg[3],
            static_cast<unsigned>(m.last_rx_seq),
            m.last_rx_age_us);
    }

    /// Dump the ~2.5s pre-trigger MCU ring buffer into a newly opened CSV.
    void flush_preroll_to_csv(FILE* fp) {
        if (!fp) return;
        const size_t start = (preroll_head_ + kPrerollCap - preroll_count_) % kPrerollCap;
        for (size_t i = 0; i < preroll_count_; ++i) {
            write_mcu_csv_row(fp, preroll_[(start + i) % kPrerollCap]);
        }
        preroll_head_ = 0;
        preroll_count_ = 0;
        std::fflush(fp);
    }

    /// Drain all currently buffered RX bytes and update latest STM32 CMD 0x02 / 0x04 states.
    /// Optional `on_mcu` callback fires once for EVERY decoded 200Hz CMD 0x02 frame (zero heap allocs).
    template <typename OnMcuFn>
    int poll_rx_cb(FILE* mcu_csv, uint64_t nano_rx_us, OnMcuFn&& on_mcu) {
#if !defined(__linux__)
        (void)mcu_csv; (void)nano_rx_us; (void)on_mcu;
        return 0;
#else
        if (fd_ < 0) return 0;
        uint8_t tmp[512];
        int total_frames = 0;
        while (true) {
            const ssize_t n = ::read(fd_, tmp, sizeof(tmp));
            if (n <= 0) break;
            const auto frames = parser_.feed(tmp, static_cast<size_t>(n));
            for (const auto& f : frames) {
                ++total_frames;
                if (f.cmd == uart_v2::kCmdMcu) {
                    if (uart_v2::decode_mcu(f.payload.data(), f.payload.size(), last_mcu_)) {
                        has_mcu_ = true;
                        ++rx_mcu_frames_;
                        const bool trig_bit = ((last_mcu_.flags & 0x20u) != 0);
                        if (trig_bit && !prev_trig_bit_) {
                            ++pending_trig_edges_;
                        }
                        prev_trig_bit_ = trig_bit;
                        if ((last_mcu_.flags & 0x08u) != 0) {
                            saw_impact_ = true;
                        }
                        on_mcu(last_mcu_);
                        StampedMcuFrame item{nano_rx_us, f.seq, last_mcu_};
                        if (mcu_csv) {
                            write_mcu_csv_row(mcu_csv, item);
                        } else {
                            preroll_[preroll_head_] = item;
                            preroll_head_ = (preroll_head_ + 1) % kPrerollCap;
                            if (preroll_count_ < kPrerollCap) ++preroll_count_;
                        }
                    }
                } else if (f.cmd == uart_v2::kCmdServoAck) {
                    if (uart_v2::decode_servo_ack(f.payload.data(), f.payload.size(), last_ack_)) {
                        ++rx_ack_frames_;
                    }
                }
            }
        }
        return total_frames;
#endif
    }

    int poll_rx(FILE* mcu_csv = nullptr, uint64_t nano_rx_us = 0) {
        return poll_rx_cb(mcu_csv, nano_rx_us, [](const uart_v2::McuStatePayload&) {});
    }

    unsigned consume_trigger_edges() {
        const unsigned e = pending_trig_edges_;
        pending_trig_edges_ = 0;
        return e;
    }

    bool consume_impact_seen() {
        const bool s = saw_impact_;
        saw_impact_ = false;
        return s;
    }

    void clear_impact_seen() { saw_impact_ = false; }

    bool send_frame(const std::vector<uint8_t>& bytes) {
#if !defined(__linux__)
        (void)bytes;
        return false;
#else
        if (fd_ < 0 || bytes.empty()) return false;
        const ssize_t w = ::write(fd_, bytes.data(), bytes.size());
        if (w == static_cast<ssize_t>(bytes.size())) {
            ++tx_frames_;
            return true;
        }
        ++tx_errors_;
        return false;
#endif
    }

    bool has_mcu() const { return has_mcu_; }
    const uart_v2::McuStatePayload& last_mcu() const { return last_mcu_; }
    const uart_v2::ServoAckPayload& last_ack() const { return last_ack_; }
    uint64_t tx_frames() const { return tx_frames_; }
    uint64_t tx_errors() const { return tx_errors_; }
    uint64_t rx_mcu_frames() const { return rx_mcu_frames_; }
    uint64_t rx_ack_frames() const { return rx_ack_frames_; }
    uint64_t crc_errors() const { return parser_.crc_errors(); }

private:
    int fd_ = -1;
    uart_v2::FrameParser parser_;
    bool has_mcu_ = false;
    bool prev_trig_bit_ = false;
    unsigned pending_trig_edges_ = 0;
    bool saw_impact_ = false;
    uart_v2::McuStatePayload last_mcu_{};
    uart_v2::ServoAckPayload last_ack_{};
    uint64_t tx_frames_ = 0;
    uint64_t tx_errors_ = 0;
    uint64_t rx_mcu_frames_ = 0;
    uint64_t rx_ack_frames_ = 0;
    std::array<StampedMcuFrame, kPrerollCap> preroll_{};
    size_t preroll_head_ = 0;
    size_t preroll_count_ = 0;
};

} // namespace rl_vision
