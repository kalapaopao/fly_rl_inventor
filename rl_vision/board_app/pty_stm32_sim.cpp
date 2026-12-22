// Cross-compiled on-board PTY STM32 UART v2.1 simulator for full hardware-in-the-loop smoke testing.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <pty.h>
#include <termios.h>
#include <unistd.h>
#include <vector>

#include "rl_vision/uart_v2_codec.hpp"

namespace {

uint16_t crc16_ccitt(const uint8_t* data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int b = 0; b < 8; ++b)
            crc = (crc & 0x8000) ? static_cast<uint16_t>((crc << 1) ^ 0x1021) : static_cast<uint16_t>(crc << 1);
    }
    return crc;
}

#pragma pack(push, 1)
struct RawMcu51 {
    uint32_t mcu_us;
    uint8_t state;
    uint8_t flags;
    uint16_t vbat_mv;
    int16_t roll_cdeg;
    int16_t pitch_cdeg;
    int16_t yaw_cdeg;
    float gx, gy, gz;
    float ax, ay, az;
    int16_t fin_out[4];
    uint8_t last_rx_seq;
    uint32_t last_rx_age_us;
};
#pragma pack(pop)

std::vector<uint8_t> pack_mcu(uint8_t seq, const RawMcu51& p) {
    std::vector<uint8_t> f(58);
    f[0] = 0xA5; f[1] = 0x5A; f[2] = 51; f[3] = seq; f[4] = 0x02;
    std::memcpy(&f[5], &p, 51);
    const uint16_t crc = crc16_ccitt(&f[2], 54);
    f[56] = static_cast<uint8_t>(crc & 0xFF);
    f[57] = static_cast<uint8_t>((crc >> 8) & 0xFF);
    return f;
}

}  // namespace

int main() {
    int master_fd = -1, slave_fd = -1;
    char slave_name[128]{};
    if (openpty(&master_fd, &slave_fd, slave_name, nullptr, nullptr) != 0) {
        perror("openpty");
        return 1;
    }
    struct termios tio{};
    if (tcgetattr(master_fd, &tio) == 0) {
        cfmakeraw(&tio);
        tcsetattr(master_fd, TCSANOW, &tio);
    }
    if (tcgetattr(slave_fd, &tio) == 0) {
        cfmakeraw(&tio);
        tcsetattr(slave_fd, TCSANOW, &tio);
    }
    fcntl(master_fd, F_SETFL, O_NONBLOCK);
    if (FILE* pf = fopen("/tmp/smoke_pty_path", "w")) {
        fprintf(pf, "%s\n", slave_name);
        fclose(pf);
    }
    printf("PTY_SLAVE=%s\n", slave_name);
    fflush(stdout);

    rl_vision::uart_v2::FrameParser rx_parser;
    uint8_t tx_seq = 0;
    uint8_t last_nano_seq = 0;
    bool has_nano_seq = false;
    unsigned long rx_rl_cmd_cnt = 0;
    unsigned long rx_seq_drops = 0;
    float last_cmd_ax = 0.0f, last_cmd_ay = 0.0f;

    // 23.0s @ 100Hz = 2300 ticks:
    //   0.0..8.0s  : Camera init + 4s ISP settle + standby pre-roll
    //   8.00..8.04s: Trigger 1 rising edge -> starts flight_0001
    //   8.08..8.11s: 80ms switch bounce -> must be DEBOUNCED
    //   10.20..10.26s: Trigger 2 rising edge -> stops flight_0001 (~2.2s + 1.5s preroll = ~3.7s video)
    //   11.20..11.26s: Trigger during 3s cooldown -> must be IGNORED
    //   14.00..23.00s: Trigger 1 LATCHED HIGH (no Trigger 2!) -> auto-stops at max_record_s=5s (t=19.0s) without loop!
    for (int tick = 0; tick < 2600; ++tick) {
        const double t_s = tick * 0.01;
        RawMcu51 m{};
        m.mcu_us = static_cast<uint32_t>(tick * 10000);
        m.vbat_mv = 7950;
        m.roll_cdeg = static_cast<int16_t>(300.0 * std::sin(t_s * 2.0));
        m.pitch_cdeg = -450;
        m.yaw_cdeg = 120;
        m.gx = 0.05f; m.gy = -0.02f; m.gz = 0.01f;
        m.ax = 0.1f; m.ay = 0.2f; m.az = (t_s >= 8.0 && t_s < 10.2) ? 4.5f : -9.8f;
        m.last_rx_seq = last_nano_seq;
        m.last_rx_age_us = 4200;

        bool trig = false;
        if (t_s >= 8.00 && t_s < 8.04) trig = true;
        else if (t_s >= 8.08 && t_s < 8.11) trig = true;
        else if (t_s >= 10.20 && t_s < 10.26) trig = true;
        else if (t_s >= 11.20 && t_s < 11.26) trig = true;
        else if (t_s >= 14.00) trig = true;

        m.state = ((t_s >= 8.0 && t_s < 10.2) || (t_s >= 14.0 && t_s < 19.5)) ? 1 : 0;
        m.flags = static_cast<uint8_t>((m.state == 0 ? 0x01 : 0x00) | 0x02 | 0x04 | (trig ? 0x20 : 0x00));

        const auto pkt = pack_mcu(tx_seq++, m);
        (void)::write(master_fd, pkt.data(), pkt.size());

        uint8_t rbuf[256];
        while (true) {
            const ssize_t rn = ::read(master_fd, rbuf, sizeof(rbuf));
            if (rn <= 0) break;
            for (const auto& f : rx_parser.feed(rbuf, static_cast<size_t>(rn))) {
                if (f.cmd == rl_vision::uart_v2::kCmdRlCmd) {
                    rl_vision::uart_v2::RlCmdPayload cmd{};
                    if (rl_vision::uart_v2::decode_rl_cmd(f.payload.data(), f.payload.size(), cmd)) {
                        if (has_nano_seq) {
                            const uint8_t gap = static_cast<uint8_t>(f.seq - last_nano_seq);
                            if (gap > 1) rx_seq_drops += (gap - 1);
                        }
                        last_nano_seq = f.seq;
                        has_nano_seq = true;
                        last_cmd_ax = cmd.cmd_ax;
                        last_cmd_ay = cmd.cmd_ay;
                        ++rx_rl_cmd_cnt;
                    }
                }
            }
        }
        usleep(10000);
    }

    printf("PTY_SIM_DONE tx_mcu=%u rx_cmd05=%lu seq_drops=%lu last_cmd=(%.2f,%.2f)\n",
           static_cast<unsigned>(tx_seq), rx_rl_cmd_cnt, rx_seq_drops, last_cmd_ax, last_cmd_ay);
    close(master_fd);
    close(slave_fd);
    return (rx_rl_cmd_cnt > 400 && rx_seq_drops == 0) ? 0 : 2;
}
