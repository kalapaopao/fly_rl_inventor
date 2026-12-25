#pragma once

#include "rl_vision/types.hpp"
#include "rl_vision/green_beacon_detector.hpp"
#include "rl_vision/beacon_kalman_tracker.hpp"
#include "rl_vision/yolo_gate.hpp"

#include <array>

namespace rl_vision {

/// Configuration for the complete RL vision frontend.
struct RlVisionConfig {
    CameraIntrinsics camera{};
    DetectorConfig detector{};
    TrackerConfig tracker{};
    YoloGateConfig yolo_gate{};

    // Coordinate & mounting convention (matches rl_policy_controller.py & outer_loop_env.py)
    bool invert_180 = true;
    float cam_pitch_nom_deg = -5.0f; // Nominal camera pitch offset (simulation_randomization.json)
    float cam_yaw_nom_deg = 0.0f;    // Nominal camera yaw offset
    int outer_feature_version = 3;   // 3 (default, 11 extra dims) or 2 (8 extra dims)

    // If true, use Kalman-filtered (u, v, vu, vv) for dx/dy/vdx/vdy on detected frames;
    // if false, use raw finite-difference velocity matching FastPinholeVision exactly.
    bool use_kalman_velocity = true;

    // Maximum flight duration used to normalize sim_time in legacy 22-dim Actor frame.
    float max_flight_s = 3.5f;
};

/// Combined output of processing one camera frame through the RL vision pipeline.
struct VisionFrameOutput {
    DetectionResult detection{};
    TrackState track{};
    RlVisionObs rl_obs{};
    UartTargetTelemetry uart_telemetry{};
    // YOLO gate diagnostics for flight black-box CSV analysis
    int yolo_boxes = 0;
    float yolo_max_conf = 0.0f;
    float yolo_infer_ms = 0.0f;
};

/// End-to-end C++17 RL Vision Frontend for LicheeRV Nano.
///
/// Responsibilities:
///   1. Runs GreenBeaconDetector (with Kalman ROI prior) + BeaconKalmanTracker at ~80Hz.
///   2. Produces the exact 7-dim RL vision observation (detected, dx, dy, vdx, vdy, r_norm, age_norm)
///      matching dart_rl_env.py::FastPinholeVision and rl_policy_controller.py.
///   3. Updates Stage 2 v2 outer-loop flight memory & strapdown inertial LOS rates
///      (v_launch_int, drag_decel_ema, lam_dot_x, lam_dot_y, vis_mem_dx/dy/r, vis_seen_ever)
///      at control rate (50Hz), matching outer_loop_env.py.
///   4. Builds the exact 22-dim Actor observation frame + 8-dim Stage 2 v2 extra vector
///      ready for onboard RL policy inference.
class RlVisionFrontend {
public:
    explicit RlVisionFrontend(const RlVisionConfig& cfg = RlVisionConfig{});

    /// Reset all tracker, vision-memory, and flight-memory states before a new launch.
    void reset();

    const RlVisionConfig& config() const { return cfg_; }

    /// Thread-safe: publish latest asynchronous TPU YOLO detection snapshot (called at 30..60Hz).
    void update_yolo_gate(const YoloGateSnapshot& snapshot);

    /// Update latest body gyro rates (rad/s) for YOLO latency box shift & dynamic expansion.
    void update_gyro_hint(float gx_rad_s, float gy_rad_s, float gz_rad_s);

    /// Access internal thread-safe YoloGateBuffer (e.g. to bind directly to AsyncYoloWorker).
    YoloGateBuffer& yolo_gate_buffer() { return yolo_buffer_; }
    const YoloGateBuffer& yolo_gate_buffer() const { return yolo_buffer_; }

    /// Process a single camera frame (NV21, I420, RGB888, or BGR888) at monotonic timestamp `timestamp_s`.
    /// Call this at camera rate (~80Hz).
    VisionFrameOutput process_frame(const ImageView& img, double timestamp_s);

    /// Query the latest 7-dim RL vision observation at control timestamp `now_s`
    /// (updates `age_norm` accurately even between camera frames).
    RlVisionObs current_rl_obs(double now_s) const;

    /// Update Stage 2 v2 onboard memory (v_launch_int, drag_decel_ema, lam_dot_x/y, vis_mem_*)
    /// at control rate (50Hz, dt_s = 0.02s). Matches outer_loop_env.py::_update_onboard_memory().
    RlOuterMemoryFeatures update_outer_memory(const ImuSample& imu,
                                              bool on_rail,
                                              float control_dt_s,
                                              double now_s);

    /// Build the 22-dim single-step Actor observation frame matching rl_policy_controller.py::_build_obs().
    /// If `mask_sim_time` is true (Stage 2 v2), slot 20 is forced to 0.0f.
    std::array<float, 22> build_actor_frame_22(const ImuSample& imu,
                                               const std::array<float, 4>& prev_action,
                                               float flight_time_s,
                                               bool on_rail,
                                               double now_s,
                                               bool mask_sim_time = true) const;

    /// Latest Stage 2 v2 8-dim memory features.
    RlOuterMemoryFeatures current_outer_memory() const;

    const GreenBeaconDetector& detector() const { return detector_; }
    const BeaconKalmanTracker& tracker() const { return tracker_; }

private:
    RlVisionConfig cfg_;
    GreenBeaconDetector detector_;
    BeaconKalmanTracker tracker_;
    YoloGateBuffer yolo_buffer_;

    // Last RL vision observation state (mirrors FastPinholeVision.last_obs)
    RlVisionObs last_vis_{};
    bool has_prev_valid_ = false;
    double prev_valid_t_ = -1.0;
    float prev_valid_dx_ = 0.0f;
    float prev_valid_dy_ = 0.0f;
    double last_valid_t_ = -1.0;

    // Strapdown camera angular rate & v3 plate-projection factors (matches outer_loop_env.py)
    std::array<float, 3> last_gyro_rad_s_{0.0f, 0.0f, 0.0f};
    float cam_sx_ = 0.0f;
    float cam_sy_ = 0.0f;
    float cam_half_w_over_fx_ = 0.0f;
    float cam_half_h_over_fy_ = 0.0f;
    float cam_2fx_over_w_ = 0.0f;
    float cam_2fy_over_h_ = 0.0f;
    float cam_fx_r_ = 0.0f;
    float gyro_sign_x_ = 1.0f;
    float gyro_sign_y_ = -1.0f;
    float r_cam_nom_t_[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}; // row-major R_cam_nom^T

    // Stage 2 v2/v3 persistent flight-memory buffers
    float v_launch_int_ = 0.0f;
    float t_air_ = 0.0f;
    float drag_decel_ema_ = 0.0f;
    float lam_dot_x_ = 0.0f;
    float lam_dot_y_ = 0.0f;
    float vis_r_dot_ = 0.0f;
    float vis_mem_dx_ = 0.0f;
    float vis_mem_dy_ = 0.0f;
    float vis_mem_r_ = 0.0f;
    float plate_mem_dx_ = 0.0f;
    float plate_mem_dy_ = 0.0f;
    float vis_seen_ever_ = 0.0f;
};

} // namespace rl_vision
