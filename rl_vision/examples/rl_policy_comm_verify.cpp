#include "rl_vision/rl_policy_runner.hpp"
#include "rl_vision/rl_vision_frontend.hpp"
#include "rl_vision/uart_v2_codec.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace rl_vision;

namespace {

bool verify_parity(const RlPolicyRunner& policy, const std::string& parity_path, TargetModel target = TargetModel::kBase) {
    FILE* fp = std::fopen(parity_path.c_str(), "rb");
    if (!fp) {
        std::fprintf(stderr, "[PARITY] Cannot open %s\n", parity_path.c_str());
        return false;
    }
    uint32_t hdr[3] = {};
    if (std::fread(hdr, sizeof(uint32_t), 3, fp) != 3) {
        std::fclose(fp);
        return false;
    }
    const uint32_t n_cases = hdr[0];
    const uint32_t o_dim = hdr[1];
    const uint32_t i_dim = hdr[2];
    if (o_dim != policy.meta().outer_actor_dim || i_dim != policy.meta().inner_actor_dim) {
        std::fprintf(stderr, "[PARITY] Dim mismatch!\n");
        std::fclose(fp);
        return false;
    }

    std::vector<float> xo(o_dim), xi(i_dim);
    float yo_ref[2] = {}, yi_ref[4] = {};
    float max_err_o = 0.0f;
    float max_err_i = 0.0f;

    for (uint32_t c = 0; c < n_cases; ++c) {
        if (std::fread(xo.data(), sizeof(float), o_dim, fp) != o_dim ||
            std::fread(yo_ref, sizeof(float), 2, fp) != 2 ||
            std::fread(xi.data(), sizeof(float), i_dim, fp) != i_dim ||
            std::fread(yi_ref, sizeof(float), 4, fp) != 4) {
            std::fclose(fp);
            return false;
        }
        const auto yo = policy.forward_outer_raw(xo.data(), o_dim, target);
        const auto yi = policy.forward_inner_raw(xi.data(), i_dim, target);
        for (int k = 0; k < 2; ++k) max_err_o = std::max(max_err_o, std::fabs(yo[k] - yo_ref[k]));
        for (int k = 0; k < 4; ++k) max_err_i = std::max(max_err_i, std::fabs(yi[k] - yi_ref[k]));
    }
    std::fclose(fp);

    const bool ok = (max_err_o < 1e-5f) && (max_err_i < 1e-5f);
    std::printf("[%s] PyTorch vs C++17 Parity [%s] (%u cases): outer_max_err=%.2e, inner_max_err=%.2e\n",
                ok ? "PASS" : "FAIL", target_model_name(target), n_cases, max_err_o, max_err_i);
    return ok;
}

bool verify_uart_v2() {
    // 1. Standard CRC-16/CCITT-FALSE check vector ("123456789" -> 0x29B1)
    const uint8_t vec[] = {'1','2','3','4','5','6','7','8','9'};
    const uint16_t crc = uart_v2::crc16_ccitt_false(vec, sizeof(vec));
    if (crc != 0x29B1) {
        std::fprintf(stderr, "[FAIL] CRC16 vector expected 0x29B1, got 0x%04X\n", crc);
        return false;
    }

    // 2. Documented CMD 0x01 frame (SEQ 7 -> CRC 0x8E42 -> little-endian 42 8E)
    UartTargetTelemetry t{};
    t.detected = true;
    t.yaw_deg = 12.34f;
    t.pitch_deg = 5.67f;
    t.vyaw_dps = 45.20f;
    t.vpitch_dps = -12.30f;
    t.dist_m = 3.456f;
    const auto f_target = uart_v2::encode_target(7, t);
    if (f_target.size() != 28 || f_target[26] != 0x42 || f_target[27] != 0x8E) {
        std::fprintf(stderr, "[FAIL] CMD 0x01 documented CRC mismatch: %02X %02X\n",
                     f_target[26], f_target[27]);
        return false;
    }

    // 3. CMD 0x03 servo frame + corruption resync + round-trip decode
    const std::array<float, 4> fins = {12.34f, -25.50f, 45.00f, -60.00f};
    const auto f_servo = uart_v2::encode_servo(19, 20, fins, 60.0f);
    auto corrupted = f_servo;
    corrupted[6] ^= 0x04; // flip 1 bit in payload

    std::vector<uint8_t> stream = {0x00, 0xA5};
    stream.insert(stream.end(), corrupted.begin(), corrupted.end());
    stream.insert(stream.end(), f_servo.begin(), f_servo.end());

    uart_v2::FrameParser parser;
    const auto parsed = parser.feed(stream.data(), stream.size());
    if (parsed.size() != 1 || parsed[0].cmd != uart_v2::kCmdServo || parsed[0].seq != 19 ||
        parser.crc_errors() != 1) {
        std::fprintf(stderr, "[FAIL] UART v2 parser resync failed (parsed=%zu crc_err=%llu)\n",
                     parsed.size(), static_cast<unsigned long long>(parser.crc_errors()));
        return false;
    }

    uart_v2::ServoCmdPayload dec{};
    if (!uart_v2::decode_servo(parsed[0].payload.data(), parsed[0].payload.size(), dec) ||
        dec.dt_ms != 20 || std::fabs(dec.deflection_deg[1] - (-25.50f)) > 0.02f) {
        std::fprintf(stderr, "[FAIL] CMD 0x03 decode mismatch\n");
        return false;
    }

    std::printf("[PASS] UART v2 Codec: CRC16=0x29B1, CMD01(28B)=0x8E42, CMD03(17B) + resync OK\n");
    return true;
}

void paint_nv21_beacon(std::vector<uint8_t>& y_plane,
                       std::vector<uint8_t>& vu_plane,
                       int w, int h, float cx, float cy, float r) {
    std::fill(y_plane.begin(), y_plane.end(), static_cast<uint8_t>(26));
    std::fill(vu_plane.begin(), vu_plane.end(), static_cast<uint8_t>(128));
    const int x0 = std::max(0, static_cast<int>(cx - r - 1));
    const int x1 = std::min(w - 1, static_cast<int>(cx + r + 1));
    const int y0 = std::max(0, static_cast<int>(cy - r - 1));
    const int y1 = std::min(h - 1, static_cast<int>(cy + r + 1));
    const float r2 = r * r;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const float dx = static_cast<float>(x) - cx;
            const float dy = static_cast<float>(y) - cy;
            if (dx * dx + dy * dy <= r2) {
                y_plane[static_cast<size_t>(y) * w + x] = 175;
                vu_plane[static_cast<size_t>(y >> 1) * w + (x & ~1) + 0] = 48;
                vu_plane[static_cast<size_t>(y >> 1) * w + (x & ~1) + 1] = 56;
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string rlp_path = "rl_vision/models/rm2027_base.rlp";
    std::string parity_path = "rl_vision/models/rm2027_base_parity.bin";
    std::string outpost_rlp_path = "rl_vision/models/rm2027_outpost.rlp";
    std::string outpost_parity_path = "rl_vision/models/rm2027_outpost_parity.bin";
    if (argc >= 2) rlp_path = argv[1];
    if (argc >= 3) parity_path = argv[2];
    if (argc >= 4) outpost_rlp_path = argv[3];
    if (argc >= 5) outpost_parity_path = argv[4];

    RlPolicyRunner policy;
    std::string err;
    if (!policy.load(rlp_path, &err)) {
        std::fprintf(stderr, "[FAIL] Load Base policy failed: %s\n", err.c_str());
        return 1;
    }

    const auto& m = policy.meta();
    std::printf("[INFO] Loaded BASE %s | fv=%u outer=(%u->%u->2, stack=%u) inner=(%u->%u->4, stack=%u) "
                "mixer=v%u limit=%.1fdeg cam_pitch=%.1fdeg\n",
                rlp_path.c_str(), m.outer_feature_version,
                m.outer_actor_dim, m.outer_hidden_dim, m.outer_obs_stack,
                m.inner_actor_dim, m.inner_hidden_dim, m.inner_obs_stack,
                m.mixer_version, m.servo_limit_deg, m.cam_pitch_nom_deg);

    if (!verify_parity(policy, parity_path, TargetModel::kBase)) return 1;

    if (!outpost_rlp_path.empty()) {
        if (FILE* fchk = std::fopen(outpost_rlp_path.c_str(), "rb")) {
            std::fclose(fchk);
            if (!policy.load_outpost(outpost_rlp_path, &err)) {
                std::fprintf(stderr, "[FAIL] Load Outpost policy failed: %s\n", err.c_str());
                return 1;
            }
            std::printf("[INFO] Loaded OUTPOST %s (dual-target ready!)\n", outpost_rlp_path.c_str());
            if (!verify_parity(policy, outpost_parity_path, TargetModel::kOutpost)) return 1;
        }
    }
    if (!verify_uart_v2()) return 1;

    // Full closed-loop Vision (80Hz NV21) -> RL Policy (50Hz) -> UART v2 Frame loopback
    RlVisionConfig vcfg{};
    vcfg.invert_180 = m.invert_180;
    vcfg.cam_pitch_nom_deg = m.cam_pitch_nom_deg;
    vcfg.cam_yaw_nom_deg = m.cam_yaw_nom_deg;
    vcfg.outer_feature_version = static_cast<int>(m.outer_feature_version);
    RlVisionFrontend vision(vcfg);

    constexpr int W = 1280, H = 720;
    std::vector<uint8_t> y_plane(static_cast<size_t>(W) * H);
    std::vector<uint8_t> vu_plane(static_cast<size_t>(W) * (H / 2));
    ImageView img{PixelFormat::kNV21, W, H, y_plane.data(), vu_plane.data(), nullptr, W, W, 0, 1088};

    uart_v2::FrameParser rx_parser;
    double sum_vis_us = 0.0;
    double sum_rl_us = 0.0;
    int rl_steps = 0;
    uint8_t seq = 0;

    constexpr int kFrames = 100;
    for (int i = 0; i < kFrames; ++i) {
        const double t = i * (1.0 / 80.0);
        const bool on_rail = (i < 10);
        const float u = 643.8f + 90.0f * std::sin(static_cast<float>(t) * 2.0f);
        const float v = 382.8f - 45.0f * std::cos(static_cast<float>(t) * 1.5f);
        const float r = 6.0f + 12.0f * (static_cast<float>(i) / kFrames);

        paint_nv21_beacon(y_plane, vu_plane, W, H, u, v, r);

        const auto tv0 = std::chrono::steady_clock::now();
        const VisionFrameOutput vout = vision.process_frame(img, t);
        const auto tv1 = std::chrono::steady_clock::now();
        sum_vis_us += std::chrono::duration<double, std::micro>(tv1 - tv0).count();

        if (i % 2 == 0) {
            ImuSample imu{};
            imu.gyro_rad_s[0] = 0.08f * std::sin(static_cast<float>(t) * 3.0f);
            imu.gyro_rad_s[1] = -0.05f * std::cos(static_cast<float>(t) * 2.5f);
            imu.gyro_rad_s[2] = 0.02f;
            imu.accel_m_s2[0] = 0.2f;
            imu.accel_m_s2[1] = -0.3f;
            imu.accel_m_s2[2] = on_rail ? -180.0f : 3.5f;
            imu.g_body[0] = 0.0f;
            imu.g_body[1] = 0.0f;
            imu.g_body[2] = -1.0f;

            const auto tr0 = std::chrono::steady_clock::now();
            const RlPolicyOutput rout = policy.step(vision, imu, on_rail, 0.02f, t);
            const auto tr1 = std::chrono::steady_clock::now();
            sum_rl_us += std::chrono::duration<double, std::micro>(tr1 - tr0).count();
            ++rl_steps;

            // Encode CMD 0x03 (4-fin servo cmd) & CMD 0x01 (telemetry), verify loopback parse
            const auto f_cmd = uart_v2::encode_servo(seq++, 20, rout.fin_deg, m.servo_limit_deg);
            const auto f_vis = uart_v2::encode_target(seq++, vout.uart_telemetry);
            const auto p1 = rx_parser.feed(f_cmd.data(), f_cmd.size());
            const auto p2 = rx_parser.feed(f_vis.data(), f_vis.size());
            if (p1.size() != 1 || p2.size() != 1) {
                std::fprintf(stderr, "[FAIL] Loopback frame parse error at step %d\n", i);
                return 1;
            }
            if (i == 0 || i == 20 || i == 60 || i == 98) {
                std::printf("  step=%2d rail=%d det=%.0f dx=%+.3f dy=%+.3f | "
                            "outer=(%+.2f,%+.2f) | fins_deg=(%+.1f,%+.1f,%+.1f,%+.1f)\n",
                            i, on_rail ? 1 : 0, vout.rl_obs.detected, vout.rl_obs.dx, vout.rl_obs.dy,
                            rout.outer_cmd_norm[0], rout.outer_cmd_norm[1],
                            rout.fin_deg[0], rout.fin_deg[1], rout.fin_deg[2], rout.fin_deg[3]);
            }
        }
    }

    std::printf("[PASS] End-to-End Vision->RL->UARTv2 OK | Vision avg=%.1f us/frame | "
                "RL Policy avg=%.1f us/step (%d steps) | UART CRC errors=%llu\n",
                sum_vis_us / kFrames, sum_rl_us / std::max(1, rl_steps), rl_steps,
                static_cast<unsigned long long>(rx_parser.crc_errors()));
    return 0;
}
