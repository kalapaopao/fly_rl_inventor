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

/// Single 50Hz control-step output from the hierarchical RL policy.
struct RlPolicyOutput {
    std::array<float, 2> outer_cmd_norm = {0.0f, 0.0f};   // Filtered 2D overload command [-1, 1]
    std::array<float, 4> inner_act_4dof = {0.0f, 0.0f, 0.0f, 0.0f}; // [pitch, yaw, roll, warp] [-1, 1]
    std::array<float, 4> fin_norm = {0.0f, 0.0f, 0.0f, 0.0f};       // 4 tail fins [-1, 1]
    std::array<float, 4> fin_deg = {0.0f, 0.0f, 0.0f, 0.0f};        // 4 tail fins in degrees
};

/// Anti-saturation orthogonal X-tail mixer matching dart_rl_env.py::decoupled_action_to_fins().
std::array<float, 4> decoupled_action_to_fins(const std::array<float, 4>& act, int mixer_version = 2);

/// Zero-dependency C++17 Stage 1+2 Hierarchical RL Policy Inference Engine.
/// Loads weights exported by tools/export_rl_policy.py (.rlp) and runs in <0.5ms on SG2002 C906.
/// Zero heap allocations during step().
class RlPolicyRunner {
public:
    bool load(const std::string& rlp_path, std::string* err_out = nullptr);
    bool is_loaded() const { return loaded_; }
    const RlPolicyMeta& meta() const { return meta_; }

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
    std::array<float, 4> forward_inner_raw(const float* raw_obs, size_t len) const;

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

    void run_mlp(const MlpWeights& net, const float* raw_obs, float* out_buf) const;

    bool loaded_ = false;
    RlPolicyMeta meta_{};
    MlpWeights outer_{};
    MlpWeights inner_{};

    // Pre-allocated runtime state & scratch buffers (zero heap alloc in step())
    bool has_outer_history_ = false;
    bool has_inner_history_ = false;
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
