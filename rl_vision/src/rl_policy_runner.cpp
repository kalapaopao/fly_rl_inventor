#include "rl_vision/rl_policy_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace rl_vision {

namespace {
inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

bool read_exact(FILE* fp, void* dst, size_t nbytes) {
    return std::fread(dst, 1, nbytes, fp) == nbytes;
}

bool read_f32_vec(FILE* fp, std::vector<float>& vec, size_t count) {
    vec.resize(count);
    return read_exact(fp, vec.data(), count * sizeof(float));
}
} // namespace

std::array<float, 4> decoupled_action_to_fins(const std::array<float, 4>& act, int mixer_version) {
    const float a0 = clampf(act[0], -1.0f, 1.0f);
    const float a1 = clampf(act[1], -1.0f, 1.0f);
    const float a2 = clampf(act[2], -1.0f, 1.0f);
    const float a3 = clampf(act[3], -1.0f, 1.0f);

    float p = 0.0f, y = 0.0f, l1_lim = 0.85f, r_gain = 0.18f, w_gain = 0.06f;
    if (mixer_version <= 1) {
        p = 0.65f * a0;
        y = 0.65f * a1;
        l1_lim = 0.72f;
        r_gain = 0.25f;
        w_gain = 0.08f;
    } else {
        p = 0.75f * a0;
        y = 0.75f * a1;
        l1_lim = 0.85f;
        r_gain = 0.18f;
        w_gain = 0.06f;
    }

    const float py_l1 = std::fabs(p) + std::fabs(y);
    if (py_l1 > l1_lim && py_l1 > 1e-8f) {
        const float sc = l1_lim / py_l1;
        p *= sc;
        y *= sc;
    }
    const float r = r_gain * a2;
    const float w = w_gain * a3;

    return {
        clampf( p - y + r + w, -1.0f, 1.0f),
        clampf(-p - y + r - w, -1.0f, 1.0f),
        clampf(-p + y + r + w, -1.0f, 1.0f),
        clampf( p + y + r - w, -1.0f, 1.0f),
    };
}

RlTargetSwitcher::RlTargetSwitcher(const TargetSwitchConfig& cfg) {
    configure(cfg);
}

void RlTargetSwitcher::configure(const TargetSwitchConfig& cfg) {
    cfg_ = cfg;
    reset();
}

void RlTargetSwitcher::reset() {
    prev_on_rail_ = false;
    saw_launch_this_shot_ = false;
    rail_launch_started_ = false;
    in_unflagged_pulse_ = false;
    rail_v_int_ = 0.0f;
    rail_saturated_ = false;
    air_time_s_ = 0.0f;
    drag_sum_ = 0.0f;
    drag_cnt_ = 0;

    state_ = TargetSwitchState{};
    if (cfg_.mode == TargetSwitchMode::kForceBase) {
        state_.active = TargetModel::kBase;
        state_.latched = true;
        state_.reason = 1;
    } else if (cfg_.mode == TargetSwitchMode::kForceOutpost) {
        state_.active = TargetModel::kOutpost;
        state_.latched = true;
        state_.reason = 1;
    } else {
        state_.active = cfg_.default_target;
        state_.latched = false;
        state_.reason = 0;
    }
}

TargetSwitchState RlTargetSwitcher::update(const ImuSample& imu, bool on_rail, float dt_s) {
    state_.just_latched = false;
    if (cfg_.mode == TargetSwitchMode::kForceBase) {
        state_.active = TargetModel::kBase;
        state_.latched = true;
        state_.reason = 1;
        return state_;
    }
    if (cfg_.mode == TargetSwitchMode::kForceOutpost) {
        state_.active = TargetModel::kOutpost;
        state_.latched = true;
        state_.reason = 1;
        return state_;
    }

    const float dt = (dt_s > 1e-4f && dt_s < 0.25f) ? dt_s : 0.02f;
    const float a_fwd = clampf(-imu.accel_m_s2[2], 0.0f, 600.0f);

    // Fallback launch-pulse detector when hardware rail microswitch is disconnected (on_rail always false)
    bool effective_on_rail = on_rail;
    if (!on_rail) {
        if (a_fwd >= cfg_.unflagged_launch_accel_m_s2) {
            effective_on_rail = true;
            in_unflagged_pulse_ = true;
        } else if (in_unflagged_pulse_) {
            in_unflagged_pulse_ = false;
        }
    } else {
        in_unflagged_pulse_ = false;
    }

    if (effective_on_rail) {
        if (!prev_on_rail_) {
            // Entering launch rail for a new shot: unlock and clear per-shot accumulators
            rail_v_int_ = 0.0f;
            rail_saturated_ = false;
            rail_launch_started_ = false;
            air_time_s_ = 0.0f;
            drag_sum_ = 0.0f;
            drag_cnt_ = 0;
            saw_launch_this_shot_ = true;
            state_.active = cfg_.default_target;
            state_.latched = false;
            state_.rail_saturated = false;
            state_.reason = 0;
            state_.rail_v_int_m_s = 0.0f;
            state_.drag_win_avg_m_s2 = 0.0f;
            state_.v_est_m_s = 0.0f;
        }
        // Only integrate launch velocity after real catapult impulse starts (>35 m/s^2),
        // preventing static 33-deg rail gravity (-az ~ 5.34 m/s^2) from drifting rail_v_int_ while idle.
        if (a_fwd >= 35.0f) {
            rail_launch_started_ = true;
        }
        if (a_fwd >= cfg_.rail_sat_accel_m_s2) {
            rail_saturated_ = true;
        }
        if (rail_launch_started_ && a_fwd > 2.0f) {
            rail_v_int_ += a_fwd * dt;
        }
        state_.rail_v_int_m_s = rail_v_int_;
        state_.rail_saturated = rail_saturated_;
    } else {
        if (prev_on_rail_) {
            // Exact rail-exit edge (true -> false)
            air_time_s_ = 0.0f;
            drag_sum_ = 0.0f;
            drag_cnt_ = 0;
            // Path 1: Unsaturated high-G IMU velocity integral (e.g. +-32g IMU or HIL simulator)
            if (!rail_saturated_ && rail_v_int_ >= cfg_.min_valid_speed_m_s) {
                state_.active = (rail_v_int_ < cfg_.speed_thresh_m_s)
                    ? TargetModel::kOutpost : TargetModel::kBase;
                state_.v_est_m_s = rail_v_int_;
                state_.latched = true;
                state_.just_latched = true;
                state_.reason = 2;
            }
        }

        if (saw_launch_this_shot_ && !state_.latched) {
            air_time_s_ += dt;
            const float az_drag = imu.accel_m_s2[2];
            // Collect only clean positive free-flight drag samples (filters delayed rail pulse az < 0)
            if (az_drag >= cfg_.drag_sample_min_m_s2 && az_drag <= cfg_.drag_sample_max_m_s2) {
                drag_sum_ += az_drag;
                ++drag_cnt_;
                const float drag_avg = drag_sum_ / static_cast<float>(drag_cnt_);
                state_.drag_win_avg_m_s2 = drag_avg;
                if (drag_avg >= cfg_.drag_min_valid_m_s2) {
                    // Stage 1: Instant preliminary switch on the 1st clean sample (~20-40ms after rail exit)
                    state_.active = (drag_avg < cfg_.drag_thresh_m_s2)
                        ? TargetModel::kOutpost : TargetModel::kBase;
                    const float ratio = std::max(0.0f, drag_avg / std::max(0.1f, cfg_.ref_base_drag_m_s2));
                    state_.v_est_m_s = cfg_.ref_base_speed_m_s * std::sqrt(ratio);
                    // Stage 2: Permanently latch after both >= drag_confirm_samples AND >= drag_confirm_min_s
                    // (At 200Hz STM32 IMU: ~9 clean samples in 45ms; at 50Hz: 4 clean samples in 80ms)
                    if (drag_cnt_ >= cfg_.drag_confirm_samples &&
                        air_time_s_ >= cfg_.drag_confirm_min_s - 1e-4f) {
                        state_.latched = true;
                        state_.just_latched = true;
                        state_.reason = 3;
                    }
                }
            }
            if (!state_.latched && air_time_s_ >= cfg_.drag_win_max_s) {
                // Bench / non-flight release never reached sustained flying drag -> keep default unlocked
                saw_launch_this_shot_ = false;
                state_.active = cfg_.default_target;
                state_.v_est_m_s = 0.0f;
            }
        }
    }

    prev_on_rail_ = effective_on_rail;
    return state_;
}

bool RlPolicyRunner::parse_rlp_file(const std::string& rlp_path,
                                    RlPolicyMeta& meta_out,
                                    MlpWeights& outer_out,
                                    MlpWeights& inner_out,
                                    std::string* err_out) {
    FILE* fp = std::fopen(rlp_path.c_str(), "rb");
    if (!fp) {
        if (err_out) *err_out = "Cannot open .rlp file: " + rlp_path;
        return false;
    }

    char magic[4] = {};
    uint32_t u32s[13] = {};
    float f32s[3] = {};
    if (!read_exact(fp, magic, 4) ||
        !read_exact(fp, u32s, sizeof(u32s)) ||
        !read_exact(fp, f32s, sizeof(f32s))) {
        std::fclose(fp);
        if (err_out) *err_out = "Truncated .rlp header: " + rlp_path;
        return false;
    }

    if (std::memcmp(magic, "RLP1", 4) != 0 || u32s[0] != 1) {
        std::fclose(fp);
        if (err_out) *err_out = "Invalid .rlp magic or unsupported format version: " + rlp_path;
        return false;
    }

    meta_out.format_version = u32s[0];
    meta_out.outer_feature_version = u32s[1];
    meta_out.outer_obs_stack = u32s[2];
    meta_out.outer_frame_dim = u32s[3];
    meta_out.outer_extra_dim = u32s[4];
    meta_out.outer_actor_dim = u32s[5];
    meta_out.outer_hidden_dim = u32s[6];
    meta_out.inner_obs_stack = u32s[7];
    meta_out.inner_frame_dim = u32s[8];
    meta_out.inner_actor_dim = u32s[9];
    meta_out.inner_hidden_dim = u32s[10];
    meta_out.mixer_version = u32s[11];
    meta_out.invert_180 = (u32s[12] != 0);
    meta_out.servo_limit_deg = f32s[0];
    meta_out.cam_pitch_nom_deg = f32s[1];
    meta_out.cam_yaw_nom_deg = f32s[2];

    auto load_net = [&](MlpWeights& net, uint32_t in_d, uint32_t hid_d, uint32_t out_d) -> bool {
        net.in_dim = in_d;
        net.hid_dim = hid_d;
        net.out_dim = out_d;
        return read_f32_vec(fp, net.mean, in_d) &&
               read_f32_vec(fp, net.std, in_d) &&
               read_f32_vec(fp, net.w0, static_cast<size_t>(hid_d) * in_d) &&
               read_f32_vec(fp, net.b0, hid_d) &&
               read_f32_vec(fp, net.w1, static_cast<size_t>(hid_d) * hid_d) &&
               read_f32_vec(fp, net.b1, hid_d) &&
               read_f32_vec(fp, net.w2, static_cast<size_t>(out_d) * hid_d) &&
               read_f32_vec(fp, net.b2, out_d);
    };

    const bool ok =
        load_net(outer_out, meta_out.outer_actor_dim, meta_out.outer_hidden_dim, 2) &&
        load_net(inner_out, meta_out.inner_actor_dim, meta_out.inner_hidden_dim, 4);
    std::fclose(fp);

    if (!ok) {
        if (err_out) *err_out = "Truncated .rlp weights payload: " + rlp_path;
        return false;
    }
    return true;
}

bool RlPolicyRunner::load(const std::string& rlp_path, std::string* err_out) {
    loaded_ = false;
    has_outpost_ = false;
    active_target_ = TargetModel::kBase;

    if (!parse_rlp_file(rlp_path, meta_, outer_, inner_, err_out)) {
        return false;
    }

    outer_hist_.assign(static_cast<size_t>(meta_.outer_obs_stack) * meta_.outer_frame_dim, 0.0f);
    inner_hist_.assign(static_cast<size_t>(meta_.inner_obs_stack) * meta_.inner_frame_dim, 0.0f);
    outer_obs_buf_.assign(meta_.outer_actor_dim, 0.0f);

    const uint32_t max_in = std::max(meta_.outer_actor_dim, meta_.inner_actor_dim);
    const uint32_t max_hid = std::max(meta_.outer_hidden_dim, meta_.inner_hidden_dim);
    scratch_x_.assign(max_in, 0.0f);
    scratch_h0_.assign(max_hid, 0.0f);
    scratch_h1_.assign(max_hid, 0.0f);

    loaded_ = true;
    reset();
    return true;
}

bool RlPolicyRunner::load_outpost(const std::string& outpost_rlp_path, std::string* err_out) {
    if (!loaded_) {
        if (err_out) *err_out = "Must call load() for primary Base model before load_outpost()";
        return false;
    }
    RlPolicyMeta om{};
    MlpWeights oo{}, oi{};
    if (!parse_rlp_file(outpost_rlp_path, om, oo, oi, err_out)) {
        return false;
    }
    if (om.outer_feature_version != meta_.outer_feature_version ||
        om.outer_obs_stack != meta_.outer_obs_stack ||
        om.outer_frame_dim != meta_.outer_frame_dim ||
        om.outer_extra_dim != meta_.outer_extra_dim ||
        om.outer_actor_dim != meta_.outer_actor_dim ||
        om.inner_obs_stack != meta_.inner_obs_stack ||
        om.inner_frame_dim != meta_.inner_frame_dim ||
        om.inner_actor_dim != meta_.inner_actor_dim ||
        om.mixer_version != meta_.mixer_version ||
        om.invert_180 != meta_.invert_180) {
        if (err_out) *err_out = "Outpost .rlp metadata incompatible with Base .rlp: " + outpost_rlp_path;
        return false;
    }

    outer_outpost_ = std::move(oo);
    inner_outpost_ = std::move(oi);
    const uint32_t max_hid = std::max(
        static_cast<uint32_t>(scratch_h0_.size()),
        std::max(om.outer_hidden_dim, om.inner_hidden_dim));
    if (max_hid > scratch_h0_.size()) {
        scratch_h0_.assign(max_hid, 0.0f);
        scratch_h1_.assign(max_hid, 0.0f);
    }
    has_outpost_ = true;
    return true;
}

void RlPolicyRunner::set_active_target(TargetModel target) {
    if (target == TargetModel::kOutpost && has_outpost_) {
        active_target_ = TargetModel::kOutpost;
    } else {
        active_target_ = TargetModel::kBase;
    }
}

void RlPolicyRunner::reset() {
    has_outer_history_ = false;
    has_inner_history_ = false;
    rail_launch_started_ = false;
    std::fill(outer_hist_.begin(), outer_hist_.end(), 0.0f);
    std::fill(inner_hist_.begin(), inner_hist_.end(), 0.0f);
    prev_outer_cmd_ = {0.0f, 0.0f};
    prev_action_ = {0.0f, 0.0f, 0.0f, 0.0f};
}

void RlPolicyRunner::run_mlp(const MlpWeights& net, const float* raw_obs, float* out_buf) const {
    const uint32_t D = net.in_dim;
    const uint32_t H = net.hid_dim;
    const uint32_t O = net.out_dim;

    for (uint32_t j = 0; j < D; ++j) {
        scratch_x_[j] = clampf((raw_obs[j] - net.mean[j]) / net.std[j], -10.0f, 10.0f);
    }

    // Layer 0: Tanh(W0 * x + b0)
    for (uint32_t i = 0; i < H; ++i) {
        const float* row = net.w0.data() + static_cast<size_t>(i) * D;
        float acc = net.b0[i];
        for (uint32_t j = 0; j < D; ++j) {
            acc += row[j] * scratch_x_[j];
        }
        scratch_h0_[i] = std::tanh(acc);
    }

    // Layer 1: Tanh(W1 * h0 + b1)
    for (uint32_t i = 0; i < H; ++i) {
        const float* row = net.w1.data() + static_cast<size_t>(i) * H;
        float acc = net.b1[i];
        for (uint32_t j = 0; j < H; ++j) {
            acc += row[j] * scratch_h0_[j];
        }
        scratch_h1_[i] = std::tanh(acc);
    }

    // Output Head: clamp(W2 * h1 + b2, -1, 1)
    for (uint32_t i = 0; i < O; ++i) {
        const float* row = net.w2.data() + static_cast<size_t>(i) * H;
        float acc = net.b2[i];
        for (uint32_t j = 0; j < H; ++j) {
            acc += row[j] * scratch_h1_[j];
        }
        out_buf[i] = clampf(acc, -1.0f, 1.0f);
    }
}

std::array<float, 2> RlPolicyRunner::forward_outer_raw(const float* raw_obs, size_t len) const {
    return forward_outer_raw(raw_obs, len, active_target_);
}

std::array<float, 2> RlPolicyRunner::forward_outer_raw(const float* raw_obs, size_t len, TargetModel target) const {
    std::array<float, 2> out = {0.0f, 0.0f};
    if (!loaded_ || len != meta_.outer_actor_dim) return out;
    const MlpWeights& net = (target == TargetModel::kOutpost && has_outpost_) ? outer_outpost_ : outer_;
    run_mlp(net, raw_obs, out.data());
    return out;
}

std::array<float, 4> RlPolicyRunner::forward_inner_raw(const float* raw_obs, size_t len) const {
    return forward_inner_raw(raw_obs, len, active_target_);
}

std::array<float, 4> RlPolicyRunner::forward_inner_raw(const float* raw_obs, size_t len, TargetModel target) const {
    std::array<float, 4> out = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!loaded_ || len != meta_.inner_actor_dim) return out;
    const MlpWeights& net = (target == TargetModel::kOutpost && has_outpost_) ? inner_outpost_ : inner_;
    run_mlp(net, raw_obs, out.data());
    return out;
}

RlPolicyOutput RlPolicyRunner::step(RlVisionFrontend& vision,
                                    const ImuSample& imu,
                                    bool on_rail,
                                    float control_dt_s,
                                    double now_s) {
    RlPolicyOutput out{};
    if (!loaded_) return out;
    const TargetModel active = (active_target_ == TargetModel::kOutpost && has_outpost_)
        ? TargetModel::kOutpost : TargetModel::kBase;
    out.active_target = active;

    // Sim2Real Rail-Idle Alignment (prevents -15% to -18.5% Plate drop!):
    // In GPU training, t=0 fills all 10 outer / 6 inner history slots with accel=[0,0,0] right before
    // the high-G catapult impulse. On real hardware, the dart sits idle on the 33-deg rail for seconds
    // reading static 1g gravity (ay~-8.2, az~-5.3 m/s^2). Hold zero-accel t=0 history until real
    // catapult acceleration (-az >= 35 m/s^2) or rail exit begins.
    ImuSample imu_eff = imu;
    if (on_rail) {
        if (-imu.accel_m_s2[2] >= 35.0f) {
            rail_launch_started_ = true;
        }
        if (!rail_launch_started_) {
            imu_eff.accel_m_s2[0] = 0.0f;
            imu_eff.accel_m_s2[1] = 0.0f;
            imu_eff.accel_m_s2[2] = 0.0f;
            has_outer_history_ = false;
            has_inner_history_ = false;
        }
    } else {
        rail_launch_started_ = true;
    }

    const bool mask_sim_time = (meta_.outer_feature_version >= 2);
    const std::array<float, 22> frame22 = vision.build_actor_frame_22(
        imu_eff, prev_action_, static_cast<float>(now_s), on_rail, now_s, mask_sim_time);

    const RlOuterMemoryFeatures mem = vision.update_outer_memory(imu_eff, on_rail, control_dt_s, now_s);

    // Push frame22 into outer_hist_ ring buffer
    const size_t fd = meta_.outer_frame_dim;
    const size_t st = meta_.outer_obs_stack;
    if (!has_outer_history_) {
        for (size_t k = 0; k < st; ++k) {
            std::memcpy(outer_hist_.data() + k * fd, frame22.data(), fd * sizeof(float));
        }
        has_outer_history_ = true;
    } else {
        std::memmove(outer_hist_.data(), outer_hist_.data() + fd, (st - 1) * fd * sizeof(float));
        std::memcpy(outer_hist_.data() + (st - 1) * fd, frame22.data(), fd * sizeof(float));
    }

    // Assemble full outer observation: [obs_stack * 22] + [extra (11 for v3, 8 for v2)]
    const size_t base_dim = st * fd;
    std::memcpy(outer_obs_buf_.data(), outer_hist_.data(), base_dim * sizeof(float));
    if (meta_.outer_feature_version >= 3 && meta_.outer_extra_dim == 11) {
        const auto ex11 = mem.to_array_v3();
        std::memcpy(outer_obs_buf_.data() + base_dim, ex11.data(), 11 * sizeof(float));
    } else if (meta_.outer_feature_version == 2 && meta_.outer_extra_dim == 8) {
        const auto ex8 = mem.to_array();
        std::memcpy(outer_obs_buf_.data() + base_dim, ex8.data(), 8 * sizeof(float));
    }

    // Run active Stage 2 Outer-Loop MLP (Base or Outpost)
    std::array<float, 2> raw_cmd = {0.0f, 0.0f};
    const MlpWeights& outer_net = (active == TargetModel::kOutpost) ? outer_outpost_ : outer_;
    run_mlp(outer_net, outer_obs_buf_.data(), raw_cmd.data());

    std::array<float, 2> outer_cmd = raw_cmd;
    if (meta_.outer_feature_version >= 3) {
        outer_cmd[0] = clampf(0.70f * raw_cmd[0] + 0.30f * prev_outer_cmd_[0], -1.0f, 1.0f);
        outer_cmd[1] = clampf(0.70f * raw_cmd[1] + 0.30f * prev_outer_cmd_[1], -1.0f, 1.0f);
    }
    if (on_rail) {
        outer_cmd = {0.0f, 0.0f};
    }
    prev_outer_cmd_ = outer_cmd;
    out.outer_cmd_norm = outer_cmd;

    // Build 15-dim Stage 1 Inner-Loop frame (exact match to outer_loop_env.py & rl_policy_controller.py)
    const std::array<float, 15> in_frame = {
        clampf(imu_eff.gyro_rad_s[0] / 5.0f, -5.0f, 5.0f),
        clampf(imu_eff.gyro_rad_s[1] / 5.0f, -5.0f, 5.0f),
        clampf(imu_eff.gyro_rad_s[2] / 5.0f, -5.0f, 5.0f),
        clampf(imu_eff.accel_m_s2[0] / 10.0f, -5.0f, 5.0f),
        clampf(imu_eff.accel_m_s2[1] / 10.0f, -5.0f, 5.0f),
        clampf(imu_eff.accel_m_s2[2] / 10.0f, -5.0f, 5.0f),
        imu_eff.g_body[0],
        imu_eff.g_body[1],
        imu_eff.g_body[2],
        prev_action_[0],
        prev_action_[1],
        prev_action_[2],
        prev_action_[3],
        clampf(outer_cmd[0], -1.0f, 1.0f),
        clampf(outer_cmd[1], -1.0f, 1.0f),
    };

    const size_t ifd = meta_.inner_frame_dim;
    const size_t ist = meta_.inner_obs_stack;
    if (!has_inner_history_) {
        for (size_t k = 0; k < ist; ++k) {
            std::memcpy(inner_hist_.data() + k * ifd, in_frame.data(), ifd * sizeof(float));
        }
        has_inner_history_ = true;
    } else {
        std::memmove(inner_hist_.data(), inner_hist_.data() + ifd, (ist - 1) * ifd * sizeof(float));
        std::memcpy(inner_hist_.data() + (ist - 1) * ifd, in_frame.data(), ifd * sizeof(float));
    }

    // Run Stage 1 Inner-Loop MLP
    std::array<float, 4> act4 = {0.0f, 0.0f, 0.0f, 0.0f};
    const MlpWeights& inner_net = (active == TargetModel::kOutpost) ? inner_outpost_ : inner_;
    run_mlp(inner_net, inner_hist_.data(), act4.data());
    if (on_rail) {
        act4 = {0.0f, 0.0f, 0.0f, 0.0f};
    }
    prev_action_ = act4;
    out.inner_act_4dof = act4;

    if (on_rail) {
        out.fin_norm = {0.0f, 0.0f, 0.0f, 0.0f};
        out.fin_deg = {0.0f, 0.0f, 0.0f, 0.0f};
    } else {
        out.fin_norm = decoupled_action_to_fins(act4, static_cast<int>(meta_.mixer_version));
        for (int i = 0; i < 4; ++i) {
            out.fin_deg[i] = out.fin_norm[i] * meta_.servo_limit_deg;
        }
    }
    return out;
}

} // namespace rl_vision
