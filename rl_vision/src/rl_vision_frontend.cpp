#include "rl_vision/rl_vision_frontend.hpp"

#include <algorithm>
#include <cmath>

namespace rl_vision {

namespace {
constexpr float kRadToDeg = 57.2957795130823208768f;

inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
} // namespace

RlVisionFrontend::RlVisionFrontend(const RlVisionConfig& cfg)
    : cfg_(cfg), detector_(cfg.detector), tracker_(cfg.tracker) {
    // Exact camera pixel-rate -> rad/s conversion factors matching outer_loop_env.py
    cam_sx_ = 5.0f * (static_cast<float>(cfg_.camera.width) / (2.0f * cfg_.camera.fx));
    cam_sy_ = 5.0f * (static_cast<float>(cfg_.camera.height) / (2.0f * cfg_.camera.fy));
    gyro_sign_x_ = cfg_.invert_180 ? 1.0f : -1.0f;
    gyro_sign_y_ = cfg_.invert_180 ? -1.0f : 1.0f;
    reset();
}

void RlVisionFrontend::reset() {
    tracker_.reset();
    last_vis_ = RlVisionObs{};
    has_prev_valid_ = false;
    prev_valid_t_ = -1.0;
    prev_valid_dx_ = 0.0f;
    prev_valid_dy_ = 0.0f;
    last_valid_t_ = -1.0;

    v_launch_int_ = 0.0f;
    drag_decel_ema_ = 0.0f;
    lam_dot_x_ = 0.0f;
    lam_dot_y_ = 0.0f;
    vis_mem_dx_ = 0.0f;
    vis_mem_dy_ = 0.0f;
    vis_mem_r_ = 0.0f;
    vis_seen_ever_ = 0.0f;
}

VisionFrameOutput RlVisionFrontend::process_frame(const ImageView& img, double timestamp_s) {
    VisionFrameOutput out{};

    const SearchPrior prior = tracker_.make_search_prior(timestamp_s);
    out.detection = detector_.detect(img, prior);
    out.track = tracker_.update(out.detection, timestamp_s);

    const float half_w = 0.5f * static_cast<float>(cfg_.camera.width);
    const float half_h = 0.5f * static_cast<float>(cfg_.camera.height);

    if (out.track.raw_detected) {
        const float u = cfg_.use_kalman_velocity ? out.track.u_px : out.detection.u_px;
        const float v = cfg_.use_kalman_velocity ? out.track.v_px : out.detection.v_px;
        const float r_px = cfg_.use_kalman_velocity ? out.track.radius_px : out.detection.radius_px;

        // Exact normalized coordinates matching dart_rl_env.py::FastPinholeVision
        const float dx = clampf((u - cfg_.camera.cx) / half_w, -1.5f, 1.5f);
        const float dy = clampf((cfg_.camera.cy - v) / half_h, -1.5f, 1.5f);
        const float r_norm = clampf(r_px / 120.0f, 0.0f, 1.0f);

        float vdx = 0.0f;
        float vdy = 0.0f;
        if (cfg_.use_kalman_velocity) {
            const float dx_rate = out.track.vu_px_s / half_w;
            const float dy_rate = -out.track.vv_px_s / half_h; // +dy is up (-v)
            vdx = clampf(dx_rate, -5.0f, 5.0f) / 5.0f;
            vdy = clampf(dy_rate, -5.0f, 5.0f) / 5.0f;
        } else if (has_prev_valid_ && (timestamp_s - prev_valid_t_) > 1e-4) {
            const float dt_v = static_cast<float>(timestamp_s - prev_valid_t_);
            vdx = clampf((dx - prev_valid_dx_) / dt_v, -5.0f, 5.0f) / 5.0f;
            vdy = clampf((dy - prev_valid_dy_) / dt_v, -5.0f, 5.0f) / 5.0f;
        }

        has_prev_valid_ = true;
        prev_valid_t_ = timestamp_s;
        prev_valid_dx_ = dx;
        prev_valid_dy_ = dy;
        last_valid_t_ = timestamp_s;

        last_vis_.detected = 1.0f;
        last_vis_.dx = dx;
        last_vis_.dy = dy;
        last_vis_.vdx = vdx;
        last_vis_.vdy = vdy;
        last_vis_.r_norm = r_norm;
        last_vis_.age_norm = 0.0f;

        // Legacy UART v2 CMD 0x01 telemetry (yaw/pitch in degrees, distance in meters)
        out.uart_telemetry.detected = true;
        out.uart_telemetry.yaw_deg = std::atan2(u - cfg_.camera.cx, cfg_.camera.fx) * kRadToDeg;
        out.uart_telemetry.pitch_deg = std::atan2(cfg_.camera.cy - v, cfg_.camera.fy) * kRadToDeg;
        out.uart_telemetry.vyaw_dps = (out.track.vu_px_s / cfg_.camera.fx) * kRadToDeg;
        out.uart_telemetry.vpitch_dps = (-out.track.vv_px_s / cfg_.camera.fy) * kRadToDeg;
        out.uart_telemetry.dist_m = (r_px > 0.5f)
            ? (cfg_.camera.fx * cfg_.camera.target_radius_m / r_px)
            : -1.0f;
    } else {
        // Dropout behavior matches FastPinholeVision: hold last dx/dy/r_norm, zero detected/vdx/vdy
        last_vis_.detected = 0.0f;
        last_vis_.vdx = 0.0f;
        last_vis_.vdy = 0.0f;
        out.uart_telemetry.detected = false;
        out.uart_telemetry.dist_m = -1.0f;
    }

    out.rl_obs = current_rl_obs(timestamp_s);
    return out;
}

RlVisionObs RlVisionFrontend::current_rl_obs(double now_s) const {
    RlVisionObs obs = last_vis_;
    const float age_s = (last_valid_t_ >= 0.0)
        ? static_cast<float>(std::max(0.0, now_s - last_valid_t_))
        : 1.0f;
    obs.age_norm = clampf(age_s / 0.5f, 0.0f, 1.0f);
    return obs;
}

RlOuterMemoryFeatures RlVisionFrontend::update_outer_memory(const ImuSample& imu,
                                                            bool on_rail,
                                                            float control_dt_s,
                                                            double now_s) {
    // 1. On-rail IMU axial launch acceleration integral (nose = -Z_body -> forward = -accel_z)
    const float a_fwd = clampf(-imu.accel_m_s2[2], 0.0f, 600.0f);
    if (on_rail) {
        v_launch_int_ += a_fwd * control_dt_s;
        drag_decel_ema_ = 0.0f;
    } else {
        // 2. Free-flight axial drag deceleration EMA
        const float drag_n = clampf(imu.accel_m_s2[2] / 5.0f, -3.0f, 5.0f);
        drag_decel_ema_ = 0.88f * drag_decel_ema_ + 0.12f * drag_n;
    }

    // 3. Strapdown inertial LOS rates (camera rate + IMU body gyro)
    const RlVisionObs vis = current_rl_obs(now_s);
    if (vis.detected > 0.5f) {
        const float raw_lx = clampf(cam_sx_ * vis.vdx + gyro_sign_x_ * imu.gyro_rad_s[1], -3.0f, 3.0f);
        const float raw_ly = clampf(cam_sy_ * vis.vdy + gyro_sign_y_ * imu.gyro_rad_s[0], -3.0f, 3.0f);
        lam_dot_x_ = 0.55f * lam_dot_x_ + 0.45f * raw_lx;
        lam_dot_y_ = 0.55f * lam_dot_y_ + 0.45f * raw_ly;

        // 4. Persistent green-beacon memory
        vis_mem_dx_ = vis.dx;
        vis_mem_dy_ = vis.dy;
        vis_mem_r_ = vis.r_norm;
        vis_seen_ever_ = 1.0f;
    } else {
        lam_dot_x_ *= 0.85f;
        lam_dot_y_ *= 0.85f;
    }

    return current_outer_memory();
}

RlOuterMemoryFeatures RlVisionFrontend::current_outer_memory() const {
    RlOuterMemoryFeatures f{};
    f.v_launch_norm = clampf((v_launch_int_ - 18.63f) / 3.0f, -3.0f, 3.0f);
    f.drag_decel_ema = clampf(drag_decel_ema_, -3.0f, 5.0f);
    f.lam_dot_x = clampf(lam_dot_x_, -3.0f, 3.0f);
    f.lam_dot_y = clampf(lam_dot_y_, -3.0f, 3.0f);
    f.vis_mem_dx = clampf(vis_mem_dx_, -1.5f, 1.5f);
    f.vis_mem_dy = clampf(vis_mem_dy_, -1.5f, 1.5f);
    f.vis_mem_r = clampf(vis_mem_r_, 0.0f, 1.0f);
    f.vis_seen_ever = vis_seen_ever_;
    return f;
}

std::array<float, 22> RlVisionFrontend::build_actor_frame_22(const ImuSample& imu,
                                                             const std::array<float, 4>& prev_action,
                                                             float flight_time_s,
                                                             bool on_rail,
                                                             double now_s,
                                                             bool mask_sim_time) const {
    const RlVisionObs v = current_rl_obs(now_s);
    return {
        clampf(imu.gyro_rad_s[0] / 5.0f, -5.0f, 5.0f),
        clampf(imu.gyro_rad_s[1] / 5.0f, -5.0f, 5.0f),
        clampf(imu.gyro_rad_s[2] / 5.0f, -5.0f, 5.0f),
        clampf(imu.accel_m_s2[0] / 30.0f, -5.0f, 5.0f),
        clampf(imu.accel_m_s2[1] / 30.0f, -5.0f, 5.0f),
        clampf(imu.accel_m_s2[2] / 30.0f, -5.0f, 5.0f),
        imu.g_body[0],
        imu.g_body[1],
        imu.g_body[2],
        v.detected,
        v.dx,
        v.dy,
        v.vdx,
        v.vdy,
        v.r_norm,
        v.age_norm,
        prev_action[0],
        prev_action[1],
        prev_action[2],
        prev_action[3],
        mask_sim_time ? 0.0f : clampf(flight_time_s / std::max(0.1f, cfg_.max_flight_s), 0.0f, 1.5f),
        on_rail ? 1.0f : 0.0f,
    };
}

} // namespace rl_vision
