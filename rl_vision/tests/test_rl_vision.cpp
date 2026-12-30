#include "rl_vision/rl_vision_frontend.hpp"
#include "rl_vision/rl_policy_runner.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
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
    cfg.tracker.acquire_confirm_frames = 1; // Legacy single-frame alignment test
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

void test_yolo_gate_rejects_huge_bright_green_distractor() {
    const int W = 1280, H = 720;
    std::vector<uint8_t> rgb(static_cast<size_t>(W) * H * 3, 18);

    // Huge bright fake green distractor at (260, 220) (e.g. venue screen / reflection)
    draw_circle_rgb(rgb, W, H, 260.0f, 220.0f, 28.0f, 10, 250, 15);
    // Small real distant green beacon at (740, 320)
    draw_circle_rgb(rgb, W, H, 740.0f, 320.0f, 5.0f, 10, 220, 20);

    ImageView view{PixelFormat::kRGB888, W, H, rgb.data(), nullptr, nullptr, W * 3, 0, 0, 1088};

    RlVisionConfig cfg{};
    cfg.yolo_gate.enabled = true;
    cfg.yolo_gate.require_yolo_for_acquire = true;
    cfg.yolo_gate.max_age_s = 0.15f;
    RlVisionFrontend fe(cfg);

    // Before YOLO arrives: must NOT acquire the huge fake green distractor
    const VisionFrameOutput out_wait = fe.process_frame(view, 0.05);
    check(!out_wait.detection.detected, "YoloGate blocks unverified distractor before YOLO arrives");

    // TPU YOLO publishes a `base` box around the real distant base (700..780, 280..420)
    YoloGateSnapshot snap{};
    snap.timestamp_s = 0.09;
    snap.frame_seq = 1;
    snap.add_box(YoloBox{700.0f, 280.0f, 780.0f, 420.0f, 0.82f, YoloClassId::kBase});
    fe.update_yolo_gate(snap);

    const VisionFrameOutput out_gated = fe.process_frame(view, 0.10);
    check(out_gated.detection.detected, "YoloGate detects real small beacon inside base box");
    check(out_gated.detection.used_yolo_gate, "YoloGate flag is set");
    check(nearf(out_gated.detection.u_px, 740.0f, 1.5f), "YoloGate locks onto real beacon u=740, ignoring distractor");
    check(nearf(out_gated.detection.v_px, 320.0f, 1.5f), "YoloGate locks onto real beacon v=320");

    // Stale YOLO (t=0.40s, age=0.31s > 0.15s) while already locked:
    // Kalman ROI fallback keeps tracking real beacon at (740, 320) without jumping to (260, 220)
    const VisionFrameOutput out_stale = fe.process_frame(view, 0.40);
    check(out_stale.detection.detected, "Stale YOLO falls back to strict Kalman ROI when locked");
    check(nearf(out_stale.detection.u_px, 740.0f, 1.5f), "Kalman ROI fallback stays on real beacon");
}

class MockYoloRunner : public IYoloRunner {
public:
    bool infer(const ImageView& resized_img, double timestamp_s, YoloGateSnapshot& out) override {
        (void)resized_img;
        (void)timestamp_s;
        LetterboxTransform tf{};
        tf.src_width = 1280;
        tf.src_height = 720;
        tf.src_crop_width = 1088;
        tf.dst_width = 320;
        tf.dst_height = 320;
        tf.keep_aspect_letterbox = true;
        // Center of 320x320 letterbox maps to center of 1088x720 crop -> (640, 360)
        out.add_box(map_yolo_box_to_camera(140.0f, 140.0f, 180.0f, 180.0f, 0.90f, YoloClassId::kBase, tf));
        return true;
    }
};

void test_letterbox_and_async_yolo_worker() {
    LetterboxTransform tf{};
    tf.src_width = 1280;
    tf.src_height = 720;
    tf.src_crop_width = 1088;
    tf.dst_width = 320;
    tf.dst_height = 320;
    tf.keep_aspect_letterbox = true;

    const YoloBox mapped = map_yolo_box_to_camera(160.0f, 160.0f, 160.0f, 160.0f, 0.9f, YoloClassId::kBase, tf);
    check(nearf(mapped.x0, 640.0f, 1.0f), "Letterbox center maps to camera x=640");
    check(nearf(mapped.y0, 360.0f, 1.0f), "Letterbox center maps to camera y=360");

    RlVisionConfig cfg{};
    cfg.yolo_gate.enabled = true;
    RlVisionFrontend fe(cfg);

    MockYoloRunner mock_runner;
    AsyncYoloWorker worker(&mock_runner, &fe.yolo_gate_buffer());
    worker.start();

    std::vector<uint8_t> small_rgb(320 * 320 * 3, 20);
    ImageView ch1{PixelFormat::kRGB888, 320, 320, small_rgb.data(), nullptr, nullptr, 320 * 3, 0, 0, 0};
    worker.submit_frame(ch1, 1.25);

    // Wait briefly for async thread to publish
    for (int i = 0; i < 50 && worker.frames_inferred() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    worker.stop();

    check(worker.frames_inferred() >= 1, "AsyncYoloWorker inferred submitted frame");
    const YoloGateSnapshot snap = fe.yolo_gate_buffer().latest();
    check(snap.count == 1 && nearf(static_cast<float>(snap.timestamp_s), 1.25f, 1e-4f),
          "AsyncYoloWorker published snapshot into frontend YoloGateBuffer");
}

void test_dual_track_kalman_handoff() {
    const int W = 1280, H = 720;
    RlVisionConfig cfg{};
    cfg.yolo_gate.enabled = true;
    cfg.yolo_gate.require_yolo_for_acquire = false; // Peer dual-track relay
    cfg.tracker.acquire_confirm_frames = 2;
    RlVisionFrontend fe(cfg);

    // Frame 0: far-range green blob A at (300, 500) with 0 YOLO boxes -> pending (not locked yet!)
    std::vector<uint8_t> rgb_a(static_cast<size_t>(W) * H * 3, 10);
    draw_circle_rgb(rgb_a, W, H, 300.0f, 500.0f, 8.0f, 10, 220, 20);
    ImageView view_a{PixelFormat::kRGB888, W, H, rgb_a.data(), nullptr, nullptr, W * 3, 0, 0, 1088};

    YoloGateSnapshot empty_snap{};
    empty_snap.timestamp_s = 0.10;
    empty_snap.count = 0;
    fe.update_yolo_gate(empty_snap);
    const VisionFrameOutput o0 = fe.process_frame(view_a, 0.10);
    check(!o0.track.locked, "DualTrack F0: single-frame flash must NOT lock (acquire_confirm_frames=2)");

    // Frame 1: 2nd consecutive frame at A (304, 496) -> locks via traditional green-beacon track!
    empty_snap.timestamp_s = 0.1125;
    fe.update_yolo_gate(empty_snap);
    const VisionFrameOutput o1 = fe.process_frame(view_a, 0.1125);
    check(o1.track.locked && !o1.track.yolo_verified, "DualTrack F1: locks on 2nd frame via peer green track");
    check(nearf(o1.track.u_px, 300.0f, 3.0f), "DualTrack F1: locked u near 300");

    // Frame 2: YOLO confirms true target B at (780, 320) far outside A's Kalman gate!
    std::vector<uint8_t> rgb_ab = rgb_a;
    draw_circle_rgb(rgb_ab, W, H, 780.0f, 320.0f, 10.0f, 10, 230, 20);
    ImageView view_ab{PixelFormat::kRGB888, W, H, rgb_ab.data(), nullptr, nullptr, W * 3, 0, 0, 1088};
    YoloGateSnapshot yolo_b{};
    yolo_b.timestamp_s = 0.125;
    yolo_b.add_box(YoloBox{740.0f, 270.0f, 820.0f, 350.0f, 0.85f, YoloClassId::kBase});
    fe.update_yolo_gate(yolo_b);
    const VisionFrameOutput o2 = fe.process_frame(view_ab, 0.125);
    check(o2.track.locked && o2.track.yolo_verified && o2.track.target_switched,
          "DualTrack F2: YOLO cleanly hands off from false target A to true target B");
    check(nearf(o2.track.u_px, 780.0f, 3.0f) && nearf(o2.track.v_px, 320.0f, 3.0f),
          "DualTrack F2: switched position exact at B (780, 320)");
    check(nearf(o2.track.vu_px_s, 0.0f, 1e-3f) && nearf(o2.track.vv_px_s, 0.0f, 1e-3f),
          "DualTrack F2: velocity cleanly reset to 0 (no velocity spike on handoff!)");
}

void test_dual_target_switcher_and_runner() {
    // 1. Standard +-16g ICM-42688-P saturated rail launch -> two-stage free-flight drag switching
    TargetSwitchConfig cfg{};
    cfg.mode = TargetSwitchMode::kAuto;
    cfg.default_target = TargetModel::kBase;
    cfg.drag_thresh_m_s2 = 4.10f;
    RlTargetSwitcher sw(cfg);

    // Shot 1: Outpost launch (saturated -156.9 m/s^2 on rail, 1 delayed negative bleed tick, then drag ~3.05 m/s^2)
    ImuSample imu{};
    imu.g_body[1] = -1.0f;
    imu.accel_m_s2[2] = -156.9064f;
    for (int k = 0; k < 3; ++k) {
        const auto st = sw.update(imu, true, 0.02f);
        check(!st.latched && st.rail_saturated, "Outpost on-rail saturated should not latch prematurely");
    }
    // 1st post-rail tick still carries delayed negative rail pulse -> must be ignored!
    imu.accel_m_s2[2] = -35.0f;
    TargetSwitchState st = sw.update(imu, false, 0.02f);
    check(!st.latched && st.active == TargetModel::kBase, "Delayed negative rail pulse must be ignored");

    // 1st clean positive drag sample -> instant preliminary switch to OUTPOST (~20-40ms!)
    imu.accel_m_s2[2] = 3.05f;
    st = sw.update(imu, false, 0.02f);
    check(!st.latched && st.active == TargetModel::kOutpost, "1st clean drag sample triggers instant preliminary OUTPOST switch");

    // 3 more clean samples -> permanently latched at 4 samples (~80-100ms)
    for (int k = 0; k < 3; ++k) {
        st = sw.update(imu, false, 0.02f);
    }
    check(st.latched && st.just_latched && st.active == TargetModel::kOutpost && st.reason == 3,
          "Outpost saturated launch confirms & latches via two-stage drag detector");
    check(st.v_est_m_s > 13.0f && st.v_est_m_s < 16.0f, "Outpost drag-estimated speed near 14.35 m/s");

    // Mid-flight gust spike must NOT flip an already latched Outpost target back to Base
    imu.accel_m_s2[2] = 6.50f;
    st = sw.update(imu, false, 0.02f);
    check(st.latched && st.active == TargetModel::kOutpost, "Latched target must never flip mid-flight");

    // Shot 2: Reload onto rail -> unlocks, then Base launch (saturated rail, drag ~5.05 m/s^2)
    imu.accel_m_s2[2] = -156.9064f;
    for (int k = 0; k < 2; ++k) {
        st = sw.update(imu, true, 0.02f);
        check(!st.latched, "Reloading onto rail unlocks previous shot latch");
    }
    imu.accel_m_s2[2] = 5.05f;
    for (int k = 0; k < 15; ++k) {
        st = sw.update(imu, false, 0.02f);
    }
    check(st.latched && st.active == TargetModel::kBase && st.reason == 3,
          "Base saturated launch latches BASE via free-flight drag window");

    // Shot 3: Unsaturated high-G IMU (e.g. +-32g / HIL): 14.4 m/s -> immediate rail-exit latch!
    imu.accel_m_s2[2] = -120.0f; // 6 * 0.02 * 120 = 14.4 m/s (< 150 sat thresh, < 16.5 speed thresh)
    for (int k = 0; k < 6; ++k) {
        st = sw.update(imu, true, 0.02f);
    }
    imu.accel_m_s2[2] = 3.0f;
    st = sw.update(imu, false, 0.02f);
    check(st.latched && st.just_latched && st.active == TargetModel::kOutpost && st.reason == 2,
          "Unsaturated high-G Outpost launch latches immediately at rail exit");
    check(nearf(st.v_est_m_s, 14.4f, 0.05f), "Unsaturated rail velocity integral exact");

    // Shot 4: Stationary bench test (az ~ 0, never on rail) must NOT falsely latch Outpost
    RlTargetSwitcher sw_bench(cfg);
    imu.accel_m_s2[2] = 0.05f;
    for (int k = 0; k < 30; ++k) {
        st = sw_bench.update(imu, false, 0.02f);
    }
    check(!st.latched && st.active == TargetModel::kBase, "Bench test stays safely on default target");

    // Shot 5: Unflagged launch fallback (rail switch disconnected, >40 m/s^2 kick then drag ~2.85 m/s^2)
    RlTargetSwitcher sw_nofg(cfg);
    imu.accel_m_s2[2] = -156.9f;
    for (int k = 0; k < 3; ++k) sw_nofg.update(imu, false, 0.02f);
    imu.accel_m_s2[2] = 2.85f;
    for (int k = 0; k < 15; ++k) st = sw_nofg.update(imu, false, 0.02f);
    check(st.latched && st.active == TargetModel::kOutpost && st.reason == 3,
          "Unflagged launch impulse still arms drag switcher cleanly");

    // Shot 6: Manual override modes
    TargetSwitchConfig cfg_force = cfg;
    cfg_force.mode = TargetSwitchMode::kForceOutpost;
    RlTargetSwitcher sw_fo(cfg_force);
    st = sw_fo.update(imu, false, 0.02f);
    check(st.latched && st.active == TargetModel::kOutpost && st.reason == 1, "ForceOutpost mode works");

    // Shot 7: High-rate 200Hz STM32 IMU stream (dt=5ms) with 2s static 33-deg rail idle (-az=5.34 m/s^2)
    RlTargetSwitcher sw_200(cfg);
    // Sit idle on 33-deg rail for 2.0s (400 ticks @ 200Hz) -> rail_v_int must stay 0.0 (no static-gravity drift!)
    imu.accel_m_s2[1] = -8.23f;
    imu.accel_m_s2[2] = -5.34f;
    for (int k = 0; k < 400; ++k) {
        st = sw_200.update(imu, true, 0.005f);
    }
    check(!st.latched && nearf(st.rail_v_int_m_s, 0.0f, 1e-4f), "2s static 33-deg rail idle must not drift rail_v_int");
    // Now real catapult impulse (-16g) for 60ms
    imu.accel_m_s2[2] = -156.9064f;
    for (int k = 0; k < 12; ++k) sw_200.update(imu, true, 0.005f);
    // 1 tick delayed negative bleed (5ms)
    imu.accel_m_s2[2] = -40.0f;
    st = sw_200.update(imu, false, 0.005f);
    check(!st.latched && st.active == TargetModel::kBase, "200Hz delayed rail bleed ignored");
    // 1st clean Outpost drag sample (10ms) -> instant preliminary switch!
    imu.accel_m_s2[2] = 3.05f;
    st = sw_200.update(imu, false, 0.005f);
    check(!st.latched && st.active == TargetModel::kOutpost, "200Hz 1st clean sample switches immediately at 10ms");
    // Keep feeding until 45ms -> must latch cleanly at ~45ms (8 more 5ms ticks = 45ms total air_time)
    bool latched_200 = false;
    for (int k = 0; k < 8; ++k) {
        st = sw_200.update(imu, false, 0.005f);
        if (st.just_latched) latched_200 = true;
    }
    check(latched_200 && st.latched && st.active == TargetModel::kOutpost && st.reason == 3,
          "200Hz IMU stream confirms & latches Outpost cleanly at 45ms");
}

} // namespace

int main() {
    test_nv21_and_overexposed_white_core();
    test_rl_observation_exact_alignment();
    test_outer_memory_and_actor_frame_22();
    test_kalman_gate_rejects_single_frame_distractor();
    test_yolo_gate_rejects_huge_bright_green_distractor();
    test_letterbox_and_async_yolo_worker();
    test_dual_track_kalman_handoff();
    test_dual_target_switcher_and_runner();

    if (g_failures == 0) {
        std::printf("PASS all rl_vision C++ tests!\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED %d test(s).\n", g_failures);
    return 1;
}
