#include "rl_vision/rl_vision_frontend.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace rl_vision;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

bool nearf(float a, float b, float tol) {
    return std::fabs(a - b) <= tol;
}

// Helper: convert RGB to BT.601 YUV
void rgb_to_yuv(uint8_t r, uint8_t g, uint8_t b, uint8_t& y, uint8_t& u, uint8_t& v) {
    const int yi = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
    const int ui = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
    const int vi = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
    y = static_cast<uint8_t>(std::max(0, std::min(255, yi)));
    u = static_cast<uint8_t>(std::max(0, std::min(255, ui)));
    v = static_cast<uint8_t>(std::max(0, std::min(255, vi)));
}

// Helper: draw a synthetic circle into an RGB888 buffer
void draw_circle_rgb(std::vector<uint8_t>& rgb, int w, int h,
                     float cx, float cy, float radius,
                     uint8_t r, uint8_t g, uint8_t b) {
    const int x0 = std::max(0, static_cast<int>(std::floor(cx - radius - 1)));
    const int x1 = std::min(w - 1, static_cast<int>(std::ceil(cx + radius + 1)));
    const int y0 = std::max(0, static_cast<int>(std::floor(cy - radius - 1)));
    const int y1 = std::min(h - 1, static_cast<int>(std::ceil(cy + radius + 1)));
    const float r2 = radius * radius;
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const float dx = static_cast<float>(x) - cx;
            const float dy = static_cast<float>(y) - cy;
            if (dx * dx + dy * dy <= r2) {
                const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
                rgb[idx + 0] = r;
                rgb[idx + 1] = g;
                rgb[idx + 2] = b;
            }
        }
    }
}

// Helper: pack RGB888 buffer into NV21 (Y plane + interleaved VU plane)
void rgb_to_nv21(const std::vector<uint8_t>& rgb, int w, int h,
                 std::vector<uint8_t>& y_plane, std::vector<uint8_t>& vu_plane) {
    y_plane.resize(static_cast<size_t>(w) * h);
    vu_plane.resize(static_cast<size_t>(w) * (h / 2));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            uint8_t yy, uu, vv;
            rgb_to_yuv(rgb[idx], rgb[idx + 1], rgb[idx + 2], yy, uu, vv);
            y_plane[static_cast<size_t>(y) * w + x] = yy;
            if ((y & 1) == 0 && (x & 1) == 0) {
                const size_t uv_idx = static_cast<size_t>(y / 2) * w + x;
                vu_plane[uv_idx + 0] = vv;
                vu_plane[uv_idx + 1] = uu;
            }
        }
    }
}

void test_nv21_and_overexposed_white_core() {
    const int W = 1280, H = 720;
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3, 25);

    // Pure white ceiling light distractor (NO green halo -> must be ignored)
    draw_circle_rgb(rgb, W, H, 300.0f, 180.0f, 18.0f, 250, 250, 250);

    // Real overexposed green beacon at (720, 310): green halo (r=14) + saturated white core (r=8)
    draw_circle_rgb(rgb, W, H, 720.0f, 310.0f, 14.0f, 20, 235, 30);
    draw_circle_rgb(rgb, W, H, 720.0f, 310.0f, 8.0f, 252, 255, 250);

    std::vector<uint8_t> y_plane, vu_plane;
    rgb_to_nv21(rgb, W, H, y_plane, vu_plane);

    ImageView nv21{};
    nv21.format = PixelFormat::kNV21;
    nv21.width = W;
    nv21.height = H;
    nv21.data0 = y_plane.data();
    nv21.data1 = vu_plane.data();
    nv21.stride0 = W;
    nv21.stride1 = W;
    nv21.crop_width = 1088;

    GreenBeaconDetector det;
    const DetectionResult res = det.detect(nv21);
    check(res.detected, "NV21 overexposed beacon should be detected");
    check(nearf(res.u_px, 720.0f, 1.5f), "NV21 overexposed centroid u near 720");
    check(nearf(res.v_px, 310.0f, 1.5f), "NV21 overexposed centroid v near 310");
    check(res.core_px > 50, "NV21 white core should be fused into beacon blob");
    check(nearf(res.radius_px, 14.0f, 2.0f), "NV21 fused radius near 14 px");
}

void test_rl_observation_exact_alignment() {
    const int W = 1280, H = 720;
    RlVisionConfig cfg{};
    cfg.use_kalman_velocity = false; // Exact finite-difference mode matching FastPinholeVision
    RlVisionFrontend fe(cfg);

    // Frame 0 at t=0.10s: target at (771.8, 292.8) -> dx = +0.20, dy = +0.25
    // cx=643.8, W/2=640 -> u = 643.8 + 0.20*640 = 771.8
    // cy=382.8, H/2=360 -> v = 382.8 - 0.25*360 = 292.8
    std::vector<uint8_t> rgb0(static_cast<size_t>(W) * H * 3, 15);
    draw_circle_rgb(rgb0, W, H, 771.8f, 292.8f, 12.0f, 10, 220, 20);
    ImageView view0{PixelFormat::kRGB888, W, H, rgb0.data(), nullptr, nullptr, W * 3, 0, 0, 1088};

    const VisionFrameOutput out0 = fe.process_frame(view0, 0.10);
    check(out0.rl_obs.detected > 0.5f, "Frame 0 detected");
    check(nearf(out0.rl_obs.dx, 0.20f, 0.01f), "Frame 0 dx == +0.20");
    check(nearf(out0.rl_obs.dy, 0.25f, 0.01f), "Frame 0 dy == +0.25 (+dy is UP)");
    check(nearf(out0.rl_obs.r_norm, 12.0f / 120.0f, 0.02f), "Frame 0 r_norm == 0.10");
    check(nearf(out0.rl_obs.age_norm, 0.0f, 1e-4f), "Frame 0 age_norm == 0");

    // Frame 1 at t=0.20s (dt=0.10s): move dx by +0.10 -> vdx = (0.10/0.10)/5.0 = +0.20
    std::vector<uint8_t> rgb1(static_cast<size_t>(W) * H * 3, 15);
    draw_circle_rgb(rgb1, W, H, 835.8f, 292.8f, 12.0f, 10, 220, 20);
    ImageView view1{PixelFormat::kRGB888, W, H, rgb1.data(), nullptr, nullptr, W * 3, 0, 0, 1088};

    const VisionFrameOutput out1 = fe.process_frame(view1, 0.20);
    check(out1.detection.used_roi, "Frame 1 should use fast ROI path");
    check(nearf(out1.rl_obs.dx, 0.30f, 0.01f), "Frame 1 dx == +0.30");
    check(nearf(out1.rl_obs.vdx, 0.20f, 0.02f), "Frame 1 vdx == +0.20");
    check(nearf(out1.rl_obs.vdy, 0.0f, 0.02f), "Frame 1 vdy == 0.0");

    // Frame 2 at t=0.30s: dropout (black frame) -> hold dx/dy/r_norm, zero detected/vdx/vdy, age_norm = 0.1/0.5 = 0.2
    std::vector<uint8_t> rgb2(static_cast<size_t>(W) * H * 3, 10);
    ImageView view2{PixelFormat::kRGB888, W, H, rgb2.data(), nullptr, nullptr, W * 3, 0, 0, 1088};

    const VisionFrameOutput out2 = fe.process_frame(view2, 0.30);
    check(out2.rl_obs.detected < 0.5f, "Frame 2 dropout detected == 0");
    check(nearf(out2.rl_obs.dx, 0.30f, 0.01f), "Frame 2 holds last dx");
    check(nearf(out2.rl_obs.vdx, 0.0f, 1e-4f), "Frame 2 zeros vdx");
    check(nearf(out2.rl_obs.age_norm, 0.20f, 1e-4f), "Frame 2 age_norm == 0.20");
}

void test_outer_memory_and_actor_frame_22() {
    RlVisionConfig cfg{};
    cfg.invert_180 = true;
    RlVisionFrontend fe(cfg);

    ImuSample imu{};
    imu.gyro_rad_s[0] = 0.5f;
    imu.gyro_rad_s[1] = -0.4f;
    imu.gyro_rad_s[2] = 0.1f;
    imu.accel_m_s2[0] = 1.0f;
    imu.accel_m_s2[1] = -2.0f;
    imu.accel_m_s2[2] = -200.0f; // Forward launch acceleration on rail (-Z_body is nose)
    imu.g_body[0] = 0.0f;
    imu.g_body[1] = 0.0f;
    imu.g_body[2] = -1.0f;

    // Integrate 5 steps of 20ms on rail -> v_launch_int = 200 * 0.10 = 20.0 m/s
    RlOuterMemoryFeatures mem{};
    for (int i = 0; i < 5; ++i) {
        mem = fe.update_outer_memory(imu, true, 0.02f, 0.02 * (i + 1));
    }
    check(nearf(mem.v_launch_norm, (20.0f - 18.63f) / 3.0f, 1e-3f), "On-rail v_launch_norm matches outer_loop_env.py");
    check(nearf(mem.vis_seen_ever, 0.0f, 1e-4f), "vis_seen_ever == 0 before acquisition");

    // Check 22-dim Actor frame with sim_time masked (Stage 2 v2)
    const std::array<float, 4> prev_act = {0.1f, -0.2f, 0.3f, -0.4f};
    const auto frame = fe.build_actor_frame_22(imu, prev_act, 0.5f, false, 0.10, true);
    check(nearf(frame[0], 0.1f, 1e-4f), "Actor frame[0] gyro_x / 5");
    check(nearf(frame[15], 1.0f, 1e-4f), "Actor frame[15] age_norm == 1 before first detection");
    check(nearf(frame[16], 0.1f, 1e-4f), "Actor frame[16] prev_action[0]");
    check(nearf(frame[20], 0.0f, 1e-4f), "Actor frame[20] sim_time masked to 0 in Stage 2 v2");
    check(nearf(frame[21], 0.0f, 1e-4f), "Actor frame[21] on_rail == 0");
}

void test_kalman_gate_rejects_single_frame_distractor() {
    BeaconKalmanTracker tracker;
    DetectionResult d0{};
    d0.detected = true;
    d0.u_px = 640.0f;
    d0.v_px = 360.0f;
    d0.radius_px = 10.0f;
    tracker.update(d0, 0.000);

    DetectionResult d1 = d0;
    d1.u_px = 645.0f;
    tracker.update(d1, 0.0125);

    // Sudden 400px jump for 1 frame (reflection distractor) -> must be gate-rejected
    DetectionResult bad = d0;
    bad.u_px = 200.0f;
    bad.v_px = 100.0f;
    const TrackState st = tracker.update(bad, 0.0250);
    check(st.gate_rejected, "Single-frame 400px jump should be gate-rejected");
    check(!st.raw_detected, "Gate-rejected frame should report raw_detected=false");
    check(st.locked && nearf(st.u_px, 645.0f, 15.0f), "Tracker should coast near true target");
}

} // namespace

int main() {
    test_nv21_and_overexposed_white_core();
    test_rl_observation_exact_alignment();
    test_outer_memory_and_actor_frame_22();
    test_kalman_gate_rejects_single_frame_distractor();

    if (g_failures == 0) {
        std::printf("PASS all rl_vision C++ tests!\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED %d test(s).\n", g_failures);
    return 1;
}
