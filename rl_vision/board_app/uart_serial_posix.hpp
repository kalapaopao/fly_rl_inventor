#pragma once

#include "rl_vision/types.hpp"
#include "rl_vision/uart_v2_codec.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#if defined(__linux__)
#include <errno.h>
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace rl_vision {

/// Convert STM32 CMD 0x02 attitude/gyro payload into body-frame ImuSample for RL inference.
inline ImuSample mcu_payload_to_imu(const uart_v2::McuStatePayload& mcu) {
    constexpr float kDegToRad = 0.01745329251994329577f;
    ImuSample imu{};
    imu.gyro_rad_s[0] = mcu.gx_dps * kDegToRad;
    imu.gyro_rad_s[1] = mcu.gy_dps * kDegToRad;
    imu.gyro_rad_s[2] = mcu.gz_dps * kDegToRad;

    // Unit gravity vector in body frame from roll/pitch
    const float r = mcu.roll_deg * kDegToRad;
    const float p = mcu.pitch_deg * kDegToRad;
    const float cr = std::cos(r), sr = std::sin(r);
    const float cp = std::cos(p), sp = std::sin(p);
    imu.g_body[0] = sp;
    imu.g_body[1] = -cp * sr;
    imu.g_body[2] = -cp * cr;

    // Proper acceleration is not yet in legacy CMD 0x02; default to free-flight ~0 lateral, mild drag
    imu.accel_m_s2[0] = 0.0f;
    imu.accel_m_s2[1] = 0.0f;
    imu.accel_m_s2[2] = 0.0f;
    return imu;
}

/// Non-blocking POSIX UART v2 transceiver for LicheeRV Nano (/dev/ttyS1 <-> STM32).
class UartV2Serial {
public:
    ~UartV2Serial() { close_port(); }

    bool open_port(const std::string& dev, int baud) {
#if !defined(__linux__)
        (void)dev; (void)baud;
        return false;
#else
        close_port();
        fd_ = ::open(dev.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
        if (fd_ < 0) return false;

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
        parser_.reset();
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

    /// Drain all currently buffered RX bytes and update latest STM32 CMD 0x02 / 0x04 states.
    int poll_rx() {
#if !defined(__linux__)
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
    uart_v2::McuStatePayload last_mcu_{};
    uart_v2::ServoAckPayload last_ack_{};
    uint64_t tx_frames_ = 0;
    uint64_t tx_errors_ = 0;
    uint64_t rx_mcu_frames_ = 0;
    uint64_t rx_ack_frames_ = 0;
};

} // namespace rl_vision
