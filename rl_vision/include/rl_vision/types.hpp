#pragma once

#include <cstdint>
#include <array>

namespace rl_vision {

/// Supported input image pixel layouts.
/// On LicheeRV Nano (SG2002/CV181x ISP), NV21 or I420 is the zero-copy native format.
enum class PixelFormat : uint8_t {
    kNV21 = 0,   // Y plane (W*H) + interleaved VU plane (W*H/2)
    kI420 = 1,   // Y plane (W*H) + U plane (W*H/4) + V plane (W*H/4)
    kRGB888 = 2, // Interleaved R, G, B (W*H*3)
    kBGR888 = 3, // Interleaved B, G, R (W*H*3)
    kNV12 = 4,   // Y plane (W*H) + interleaved UV plane (W*H/2) — SG2002 VI native format
};

/// Non-owning view over a camera frame buffer (zero-copy).
struct ImageView {
    PixelFormat format = PixelFormat::kNV21;
    int width = 1280;
    int height = 720;

    // For RGB888/BGR888: data0 = rgb buffer, stride0 = row stride in bytes (>= width*3).
    // For NV21: data0 = Y plane (stride0 >= width), data1 = VU plane (stride1 >= width).
    // For I420: data0 = Y plane, data1 = U plane (stride1 >= width/2), data2 = V plane (stride2 >= width/2).
    const uint8_t* data0 = nullptr;
    const uint8_t* data1 = nullptr;
    const uint8_t* data2 = nullptr;
    int stride0 = 0;
    int stride1 = 0;
    int stride2 = 0;

    // Optional horizontal crop window matching front_camera.json (e.g., crop_width = 1088).
    // If crop_width <= 0 or crop_width >= width, full width [0, width) is scanned.
    int crop_width = 0;
};

/// GC4653 camera intrinsics matching front_camera.json.
struct CameraIntrinsics {
    int width = 1280;
    int height = 720;
    int crop_width = 1088;
    float fx = 1023.2f;
    float fy = 1022.2f;
    float cx = 643.8f;
    float cy = 382.8f;
    float target_radius_m = 0.085f; // RM base green beacon physical radius (m)
};

/// Integer pixel bounding box [x0, y0] .. [x1, y1] inclusive.
struct BBox {
    int x0 = 0;
    int y0 = 0;
    int x1 = 0;
    int y1 = 0;

    int width() const { return (x1 >= x0) ? (x1 - x0 + 1) : 0; }
    int height() const { return (y1 >= y0) ? (y1 - y0 + 1) : 0; }
};

/// Raw green-beacon detection result for a single frame.
struct DetectionResult {
    bool detected = false;
    float u_px = 0.0f;           // Sub-pixel horizontal center [0, W)
    float v_px = 0.0f;           // Sub-pixel vertical center [0, H)
    float radius_px = 0.0f;      // Equivalent radius sqrt(area / pi)
    int area_px = 0;             // Total merged pixels (green halo + optional white core)
    int green_px = 0;            // Pure green-chroma pixels
    int core_px = 0;             // Overexposed white-core pixels merged into blob
    BBox bbox{};
    float confidence = 0.0f;     // [0, 1] composite quality score
    bool shape_reliable = false; // area_px >= 9 (matches green_light_detector.py)
    bool used_roi = false;       // Whether fast ROI scan succeeded
    bool used_yolo_gate = false; // Whether search was constrained by YoloGate
    int num_candidates = 0;      // Number of valid blobs before selection
};

/// 7-dim base RL vision observation, 100% aligned with:
/// - dart_rl_env.py::FastPinholeVision
/// - rl_policy_controller.py::_build_obs (indices 9..15)
struct RlVisionObs {
    float detected = 0.0f; // 1.0 if detected on latest processed frame, else 0.0
    float dx = 0.0f;       // clamp((u - cx) / (0.5 * W), -1.5, 1.5), holds last valid on dropout
    float dy = 0.0f;       // clamp((cy - v) / (0.5 * H), -1.5, 1.5), +dy is UP in image
    float vdx = 0.0f;      // clamp(d(dx)/dt, -5, 5) / 5.0 (0.0 on dropout)
    float vdy = 0.0f;      // clamp(d(dy)/dt, -5, 5) / 5.0 (0.0 on dropout)
    float r_norm = 0.0f;   // clamp(r_px / 120.0, 0.0, 1.0), holds last valid on dropout
    float age_norm = 1.0f; // clamp(age_s / 0.5, 0.0, 1.0), 1.0 before first detection
};

/// Stage 2 outer-loop strapdown LOS & persistent beacon memory features,
/// 100% aligned with outer_loop_env.py & rl_policy_controller.py (v2: 8 dims, v3: 11 dims).
struct RlOuterMemoryFeatures {
    // v2 & v3 common fields
    float v_launch_norm = 0.0f;  // v2 only: clamp((v_launch_int - 18.63) / 3.0, -3.0, 3.0)
    float t_air_norm = 0.0f;     // v3 only: clamp(t_air / 2.5, 0.0, 1.5)
    float drag_decel_ema = 0.0f; // clamp(ema(accel_z / 5.0), -3.0, 5.0)
    float lam_dot_x = 0.0f;      // strapdown inertial LOS rate X (yaw) in [-3, 3]
    float lam_dot_y = 0.0f;      // strapdown inertial LOS rate Y (pitch) in [-3, 3]
    float vis_r_dot = 0.0f;      // v3 only: apparent radius growth rate EMA in [-3, 3]
    float vis_mem_dx = 0.0f;     // persistent last-valid dx in [-1.5, 1.5]
    float vis_mem_dy = 0.0f;     // persistent last-valid dy in [-1.5, 1.5]
    float vis_mem_r = 0.0f;      // persistent last-valid r_norm in [0, 1]
    float plate_mem_dx = 0.0f;   // v3 only: pinhole-projected top plate dx in [-1.5, 1.5]
    float plate_mem_dy = 0.0f;   // v3 only: pinhole-projected top plate dy in [-1.5, 1.5]
    float vis_seen_ever = 0.0f;  // 1.0 once green beacon has been acquired in current flight

    std::array<float, 8> to_array() const {
        return {
            v_launch_norm, drag_decel_ema,
            lam_dot_x, lam_dot_y,
            vis_mem_dx, vis_mem_dy, vis_mem_r, vis_seen_ever
        };
    }

    std::array<float, 11> to_array_v3() const {
        return {
            t_air_norm, drag_decel_ema,
            lam_dot_x, lam_dot_y,
            vis_r_dot,
            vis_mem_dx, vis_mem_dy, vis_mem_r,
            plate_mem_dx, plate_mem_dy,
            vis_seen_ever
        };
    }
};

/// Onboard IMU snapshot in body frame (matching rl_policy_controller.py).
struct ImuSample {
    float gyro_rad_s[3] = {0.0f, 0.0f, 0.0f};   // DLPF-filtered angular velocity [gx, gy, gz]
    float accel_m_s2[3] = {0.0f, 0.0f, 0.0f};   // Proper acceleration [ax, ay, az] (clipped +-16g)
    float g_body[3] = {0.0f, 0.0f, -1.0f};      // Unit gravity vector in body frame
};

/// Legacy UART v2 CMD 0x01 telemetry fields (compatible with uart_v2_frames.py).
struct UartTargetTelemetry {
    bool detected = false;
    float yaw_deg = 0.0f;
    float pitch_deg = 0.0f;
    float vyaw_dps = 0.0f;
    float vpitch_dps = 0.0f;
    float dist_m = -1.0f;
};

} // namespace rl_vision
