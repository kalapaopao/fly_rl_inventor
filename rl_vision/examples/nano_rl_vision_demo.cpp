#include "rl_vision/rl_vision_frontend.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace rl_vision;

namespace {
void paint_green_beacon_nv21(std::vector<uint8_t>& y_plane,
                             std::vector<uint8_t>& vu_plane,
                             int w, int h,
                             float cx, float cy, float radius) {
    // Fill dark neutral background
    std::fill(y_plane.begin(), y_plane.end(), static_cast<uint8_t>(28));
    std::fill(vu_plane.begin(), vu_plane.end(), static_cast<uint8_t>(128));

    const int x0 = std::max(0, static_cast<int>(cx - radius - 1));
    const int x1 = std::min(w - 1, static_cast<int>(cx + radius + 1));
    const int y0 = std::max(0, static_cast<int>(cy - radius - 1));
    const int y1 = std::min(h - 1, static_cast<int>(cy + radius + 1));
    const float r2 = radius * radius;
    const float core_r2 = (radius * 0.45f) * (radius * 0.45f);

    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const float dx = static_cast<float>(x) - cx;
            const float dy = static_cast<float>(y) - cy;
            const float d2 = dx * dx + dy * dy;
            if (d2 <= core_r2) {
                // Overexposed white core
                y_plane[static_cast<size_t>(y) * w + x] = 248;
                vu_plane[static_cast<size_t>(y >> 1) * w + (x & ~1) + 0] = 124;
                vu_plane[static_cast<size_t>(y >> 1) * w + (x & ~1) + 1] = 124;
            } else if (d2 <= r2) {
                // Saturated green halo (BT.601 green: high Y, low U, low V)
                y_plane[static_cast<size_t>(y) * w + x] = 170;
                vu_plane[static_cast<size_t>(y >> 1) * w + (x & ~1) + 0] = 48;
                vu_plane[static_cast<size_t>(y >> 1) * w + (x & ~1) + 1] = 56;
            }
        }
    }
}
} // namespace

int main() {
    constexpr int W = 1280;
    constexpr int H = 720;
    constexpr int kFrames = 160; // 2.0 seconds @ 80Hz

    std::vector<uint8_t> y_plane(static_cast<size_t>(W) * H);
    std::vector<uint8_t> vu_plane(static_cast<size_t>(W) * (H / 2));

    ImageView frame{};
    frame.format = PixelFormat::kNV21;
    frame.width = W;
    frame.height = H;
    frame.data0 = y_plane.data();
    frame.data1 = vu_plane.data();
    frame.stride0 = W;
    frame.stride1 = W;
    frame.crop_width = 1088;

    RlVisionConfig cfg{};
    RlVisionFrontend frontend(cfg);

    ImuSample imu{};
    imu.g_body[2] = -1.0f;
    imu.accel_m_s2[2] = 4.0f; // mild drag deceleration in free flight

    double total_us = 0.0;
    int roi_hits = 0;

    for (int i = 0; i < kFrames; ++i) {
        const double t = i * (1.0 / 80.0);
        const float target_u = 643.8f + 160.0f * std::sin(static_cast<float>(t) * 2.5f);
        const float target_v = 382.8f - 90.0f * std::cos(static_cast<float>(t) * 1.8f);
        const float target_r = 6.0f + 14.0f * (static_cast<float>(i) / kFrames);

        paint_green_beacon_nv21(y_plane, vu_plane, W, H, target_u, target_v, target_r);

        const auto t0 = std::chrono::steady_clock::now();
        const VisionFrameOutput out = frontend.process_frame(frame, t);
        const auto t1 = std::chrono::steady_clock::now();
        const double dt_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        total_us += dt_us;
        if (out.detection.used_roi) ++roi_hits;

        // Simulate 50Hz RL outer-loop update every ~1.6 frames
        if (i % 2 == 0) {
            const RlOuterMemoryFeatures mem = frontend.update_outer_memory(imu, false, 0.02f, t);
            if (i % 40 == 0) {
                std::printf("frame=%3d t=%.3fs roi=%d det=%.0f dx=%+.3f dy=%+.3f vdx=%+.3f r=%.3f "
                            "lam_dot=(%+.2f,%+.2f) cost=%.1fus\n",
                            i, t, out.detection.used_roi ? 1 : 0,
                            out.rl_obs.detected, out.rl_obs.dx, out.rl_obs.dy,
                            out.rl_obs.vdx, out.rl_obs.r_norm,
                            mem.lam_dot_x, mem.lam_dot_y, dt_us);
            }
        }
    }

    std::printf("Done: %d NV21 frames (1280x720 crop 1088), avg=%.1f us/frame (%.0f fps), ROI hits=%d/%d\n",
                kFrames, total_us / kFrames, 1e6 / (total_us / kFrames), roi_hits, kFrames);
    return 0;
}
