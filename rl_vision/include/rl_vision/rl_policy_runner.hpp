#pragma once

#include "rl_vision/rl_vision_frontend.hpp"
#include "rl_vision/types.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace rl_vision {

/// Metadata parsed from an exported .rlp hierarchical RL policy file.
struct RlPolicyMeta {
    uint32_t format_version = 0;
    uint32_t outer_feature_version = 3;
    uint32_t outer_obs_stack = 10;
    uint32_t outer_frame_dim = 22;
    uint32_t outer_extra_dim = 11;
    uint32_t outer_actor_dim = 231;
    uint32_t outer_hidden_dim = 256;
    uint32_t inner_obs_stack = 6;
    uint32_t inner_frame_dim = 15;
    uint32_t inner_actor_dim = 90;
    uint32_t inner_hidden_dim = 128;
    uint32_t mixer_version = 2;
    bool invert_180 = true;
    float servo_limit_deg = 60.0f;
    float cam_pitch_nom_deg = -5.0f;
    float cam_yaw_nom_deg = 0.0f;
};

/// Target model slot for dual-model (Base + Outpost) onboard switching.
enum class TargetModel : uint8_t {
    kBase = 0,
    kOutpost = 1,
};

/// Operating mode for launch-speed-based target model switching.
enum class TargetSwitchMode : uint8_t {
    kAuto = 0,         // Automatically select Outpost vs Base per shot from IMU launch/drag physics
    kForceBase = 1,    // Lock to Base model
    kForceOutpost = 2, // Lock to Outpost model
};

/// Configuration for automatic launch-speed target switching (Outpost ~14.35 m/s vs Base ~18.8 m/s).
/// Handles BOTH:
///   1) High-G unsaturated IMU on-rail velocity integral (v_launch_int < speed_thresh_m_s -> Outpost)
///   2) Standard +-16g ICM-42688-P (which saturates on rail) via free-flight axial drag deceleration
///      window t_air in [drag_win_start_s, drag_win_end_s] (a_drag ~ k_D * v^2, never saturates +-16g!).
struct TargetSwitchConfig {
    TargetSwitchMode mode = TargetSwitchMode::kAuto;
    TargetModel default_target = TargetModel::kBase;

    // Path 1: Unsaturated on-rail velocity integration (active only if peak |-az| < rail_sat_accel_m_s2)
    float speed_thresh_m_s = 16.5f;
    float min_valid_speed_m_s = 11.0f;
    float rail_sat_accel_m_s2 = 150.0f;

    // Path 2: Two-stage free-flight axial drag detector (100% immune to +-16g rail saturation)
    // Outpost (14.35 m/s): 2.31~4.06 m/s^2 (med 3.07); Base (18.8 m/s): 4.14~6.74 m/s^2 (med 5.26)
    // Stage 1: Instant preliminary switch on the 1st clean positive drag sample (az in [drag_sample_min, drag_sample_max])
    //          at t_air ~ 0.02-0.04s so neither Base nor Outpost suffers early trajectory distortion.
    // Stage 2: Permanently latch after drag_confirm_samples (default 4 clean samples, ~0.10-0.12s).
    float drag_thresh_m_s2 = 4.10f;
    float drag_min_valid_m_s2 = 1.20f;   // Rejects stationary bench az ~ 0 from false Outpost latch
    float drag_sample_min_m_s2 = 0.50f;  // Rejects delayed negative rail-acceleration bleed
    float drag_sample_max_m_s2 = 15.0f;  // Rejects anomalous impact spikes
    float drag_confirm_min_s = 0.045f;   // Minimum clean air-time window (45ms -> ~9 samples @ 200Hz, ~4 @ 50Hz)
    float drag_win_max_s = 0.30f;        // Abandon window if dart never reaches flying drag (bench)
    int drag_confirm_samples = 4;

    // Fallback launch impulse detector in case hardware rail switch (flags bit0) is disconnected
    float unflagged_launch_accel_m_s2 = 40.0f;

    // Reference drag-to-speed calibration (v_est = ref_base_speed * sqrt(drag / ref_base_drag))
    float ref_base_speed_m_s = 18.8f;
    float ref_base_drag_m_s2 = 5.26f;
};

/// Live diagnostic state of RlTargetSwitcher (logged to vision_rl.csv & console).
struct TargetSwitchState {
    TargetModel active = TargetModel::kBase;
    bool latched = false;         // Locked for remainder of current flight (no mid-flight flipping)
    bool rail_saturated = false;  // True if |-az| hit +-16g saturation during rail launch
    bool just_latched = false;    // Single-tick rising pulse when latch decision completes
    uint8_t reason = 0;           // 0=default, 1=forced, 2=rail_v_int, 3=free_flight_drag
    float rail_v_int_m_s = 0.0f;
    float drag_win_avg_m_s2 = 0.0f;
    float v_est_m_s = 0.0f;
};

inline const char* target_model_name(TargetModel t) {
    return (t == TargetModel::kOutpost) ? "OUTPOST" : "BASE";
}

inline const char* target_switch_reason_name(uint8_t reason) {
    switch (reason) {
        case 1: return "forced";
        case 2: return "rail_v_int";
        case 3: return "free_flight_drag";
        default: return "default";
    }
}

/// Stateful per-shot target switcher driven by onboard IMU + rail flag.
class RlTargetSwitcher {
public:
    explicit RlTargetSwitcher(const TargetSwitchConfig& cfg = TargetSwitchConfig{});

    void configure(const TargetSwitchConfig& cfg);
    void reset();

    /// Update state machine at control rate (50Hz) or IMU rate (100Hz). Zero heap allocations.
    TargetSwitchState update(const ImuSample& imu, bool on_rail, float dt_s);

    const TargetSwitchConfig& config() const { return cfg_; }
    TargetSwitchState state() const { return state_; }

private:
    TargetSwitchConfig cfg_{};
    TargetSwitchState state_{};
    bool prev_on_rail_ = false;
    bool saw_launch_this_shot_ = false;
    bool rail_launch_started_ = false;
    bool in_unflagged_pulse_ = false;
    float rail_v_int_ = 0.0f;
    bool rail_saturated_ = false;
    float air_time_s_ = 0.0f;
    float drag_sum_ = 0.0f;
    int drag_cnt_ = 0;
};

/// Single 50Hz control-step output from the hierarchical RL policy.
struct RlPolicyOutput {
    TargetModel active_target = TargetModel::kBase;
    std::array<float, 2> outer_cmd_norm = {0.0f, 0.0f};   // Filtered 2D overload command [-1, 1]
    std::array<float, 4> inner_act_4dof = {0.0f, 0.0f, 0.0f, 0.0f}; // [pitch, yaw, roll, warp] [-1, 1]
    std::array<float, 4> fin_norm = {0.0f, 0.0f, 0.0f, 0.0f};       // 4 tail fins [-1, 1]
    std::array<float, 4> fin_deg = {0.0f, 0.0f, 0.0f, 0.0f};        // 4 tail fins in degrees
};

/// Anti-saturation orthogonal X-tail mixer matching dart_rl_env.py::decoupled_action_to_fins().
std::array<float, 4> decoupled_action_to_fins(const std::array<float, 4>& act, int mixer_version = 2);

/// Zero-dependency C++17 Stage 1+2 Hierarchical RL Policy Inference Engine.
/// Loads Base (primary) + optional Outpost (secondary) weights exported by tools/export_rl_policy.py (.rlp)
/// and runs in <0.5ms on SG2002 C906. Zero heap allocations during step() and zero-latency target switching.
class RlPolicyRunner {
public:
    bool load(const std::string& rlp_path, std::string* err_out = nullptr);
    bool load_outpost(const std::string& outpost_rlp_path, std::string* err_out = nullptr);
    bool is_loaded() const { return loaded_; }
    bool has_outpost() const { return has_outpost_; }
    const RlPolicyMeta& meta() const { return meta_; }

    /// Select active target model (instantaneous, shares flight history without discontinuity).
    void set_active_target(TargetModel target);
    TargetModel active_target() const { return active_target_; }

    /// Reset observation stacks, outer command filter, and previous action before a new flight.
    void reset();

    /// Execute one 50Hz control step directly coupled to RlVisionFrontend + ImuSample.
    /// Updates vision.update_outer_memory() internally to guarantee exact ordering with training.
    RlPolicyOutput step(RlVisionFrontend& vision,
                        const ImuSample& imu,
                        bool on_rail,
                        float control_dt_s,
                        double now_s);

    /// Low-level raw MLP forward passes (for exact PyTorch golden parity tests).
    std::array<float, 2> forward_outer_raw(const float* raw_obs, size_t len) const;
    std::array<float, 2> forward_outer_raw(const float* raw_obs, size_t len, TargetModel target) const;
    std::array<float, 4> forward_inner_raw(const float* raw_obs, size_t len) const;
    std::array<float, 4> forward_inner_raw(const float* raw_obs, size_t len, TargetModel target) const;

    const std::array<float, 4>& prev_action() const { return prev_action_; }

private:
    struct MlpWeights {
        uint32_t in_dim = 0;
        uint32_t hid_dim = 0;
        uint32_t out_dim = 0;
        std::vector<float> mean;
        std::vector<float> std;
        std::vector<float> w0; // hid x in
        std::vector<float> b0; // hid
        std::vector<float> w1; // hid x hid
        std::vector<float> b1; // hid
        std::vector<float> w2; // out x hid
        std::vector<float> b2; // out
    };

    static bool parse_rlp_file(const std::string& rlp_path,
                               RlPolicyMeta& meta_out,
                               MlpWeights& outer_out,
                               MlpWeights& inner_out,
                               std::string* err_out);
    void run_mlp(const MlpWeights& net, const float* raw_obs, float* out_buf) const;

    bool loaded_ = false;
    bool has_outpost_ = false;
    TargetModel active_target_ = TargetModel::kBase;
    RlPolicyMeta meta_{};
    MlpWeights outer_{};
    MlpWeights inner_{};
    MlpWeights outer_outpost_{};
    MlpWeights inner_outpost_{};

    // Pre-allocated runtime state & scratch buffers (zero heap alloc in step())
    bool has_outer_history_ = false;
    bool has_inner_history_ = false;
    bool rail_launch_started_ = false;
    std::vector<float> outer_hist_;
    std::vector<float> inner_hist_;
    std::vector<float> outer_obs_buf_;
    mutable std::vector<float> scratch_x_;
    mutable std::vector<float> scratch_h0_;
    mutable std::vector<float> scratch_h1_;

    std::array<float, 2> prev_outer_cmd_ = {0.0f, 0.0f};
    std::array<float, 4> prev_action_ = {0.0f, 0.0f, 0.0f, 0.0f};
};

} // namespace rl_vision
