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

bool RlPolicyRunner::load(const std::string& rlp_path, std::string* err_out) {
    loaded_ = false;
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
        if (err_out) *err_out = "Truncated .rlp header";
        return false;
    }

    if (std::memcmp(magic, "RLP1", 4) != 0 || u32s[0] != 1) {
        std::fclose(fp);
        if (err_out) *err_out = "Invalid .rlp magic or unsupported format version";
        return false;
    }

    meta_.format_version = u32s[0];
    meta_.outer_feature_version = u32s[1];
    meta_.outer_obs_stack = u32s[2];
    meta_.outer_frame_dim = u32s[3];
    meta_.outer_extra_dim = u32s[4];
    meta_.outer_actor_dim = u32s[5];
    meta_.outer_hidden_dim = u32s[6];
    meta_.inner_obs_stack = u32s[7];
    meta_.inner_frame_dim = u32s[8];
    meta_.inner_actor_dim = u32s[9];
    meta_.inner_hidden_dim = u32s[10];
    meta_.mixer_version = u32s[11];
    meta_.invert_180 = (u32s[12] != 0);
    meta_.servo_limit_deg = f32s[0];
    meta_.cam_pitch_nom_deg = f32s[1];
    meta_.cam_yaw_nom_deg = f32s[2];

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
        load_net(outer_, meta_.outer_actor_dim, meta_.outer_hidden_dim, 2) &&
        load_net(inner_, meta_.inner_actor_dim, meta_.inner_hidden_dim, 4);
    std::fclose(fp);

    if (!ok) {
        if (err_out) *err_out = "Truncated .rlp weights payload";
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

void RlPolicyRunner::reset() {
    has_outer_history_ = false;
    has_inner_history_ = false;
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
    std::array<float, 2> out = {0.0f, 0.0f};
    if (!loaded_ || len != meta_.outer_actor_dim) return out;
    run_mlp(outer_, raw_obs, out.data());
    return out;
}

std::array<float, 4> RlPolicyRunner::forward_inner_raw(const float* raw_obs, size_t len) const {
    std::array<float, 4> out = {0.0f, 0.0f, 0.0f, 0.0f};
    if (!loaded_ || len != meta_.inner_actor_dim) return out;
    run_mlp(inner_, raw_obs, out.data());
    return out;
}

RlPolicyOutput RlPolicyRunner::step(RlVisionFrontend& vision,
                                    const ImuSample& imu,
                                    bool on_rail,
                                    float control_dt_s,
                                    double now_s) {
    RlPolicyOutput out{};
    if (!loaded_) return out;

    const bool mask_sim_time = (meta_.outer_feature_version >= 2);
    const std::array<float, 22> frame22 = vision.build_actor_frame_22(
        imu, prev_action_, static_cast<float>(now_s), on_rail, now_s, mask_sim_time);

    const RlOuterMemoryFeatures mem = vision.update_outer_memory(imu, on_rail, control_dt_s, now_s);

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

    // Run Stage 2 Outer-Loop MLP
    std::array<float, 2> raw_cmd = {0.0f, 0.0f};
    run_mlp(outer_, outer_obs_buf_.data(), raw_cmd.data());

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
        clampf(imu.gyro_rad_s[0] / 5.0f, -5.0f, 5.0f),
        clampf(imu.gyro_rad_s[1] / 5.0f, -5.0f, 5.0f),
        clampf(imu.gyro_rad_s[2] / 5.0f, -5.0f, 5.0f),
        clampf(imu.accel_m_s2[0] / 10.0f, -5.0f, 5.0f),
        clampf(imu.accel_m_s2[1] / 10.0f, -5.0f, 5.0f),
        clampf(imu.accel_m_s2[2] / 10.0f, -5.0f, 5.0f),
        imu.g_body[0],
        imu.g_body[1],
        imu.g_body[2],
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
    run_mlp(inner_, inner_hist_.data(), act4.data());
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
