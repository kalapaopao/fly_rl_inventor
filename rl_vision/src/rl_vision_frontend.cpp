#include "rl_vision/rl_vision_frontend.hpp"

#include <algorithm>
#include <cmath>

namespace rl_vision {

namespace {
constexpr float kRadToDeg = 57.2957795130823208768f;
constexpr float kDegToRad = 0.01745329251994329577f;
constexpr float kPlateDzFromGreenM = 0.0767f;
constexpr float kPlateDbackFromGreenM = 0.0977f;

inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
} // namespace

RlVisionFrontend::RlVisionFrontend(const RlVisionConfig& cfg)
    : cfg_(cfg), detector_(cfg.detector), tracker_(cfg.tracker) {
    const float w = static_cast<float>(cfg_.camera.width);
    const float h = static_cast<float>(cfg_.camera.height);
    // Exact camera conversion factors matching outer_loop_env.py
    cam_sx_ = 5.0f * (w / (2.0f * cfg_.camera.fx));
    cam_sy_ = 5.0f * (h / (2.0f * cfg_.camera.fy));
    cam_half_w_over_fx_ = 0.5f * w / cfg_.camera.fx;
    cam_half_h_over_fy_ = 0.5f * h / cfg_.camera.fy;
    cam_2fx_over_w_ = 2.0f * cfg_.camera.fx / w;
    cam_2fy_over_h_ = 2.0f * cfg_.camera.fy / h;
    cam_fx_r_ = cfg_.camera.fx * cfg_.camera.target_radius_m;
    gyro_sign_x_ = cfg_.invert_180 ? 1.0f : -1.0f;
    gyro_sign_y_ = cfg_.invert_180 ? -1.0f : 1.0f;

    // Nominal R_cam_in_body = (R_inv if invert_180 else I) @ R_y @ R_p, stored transposed
    const float cp = std::cos(cfg_.cam_pitch_nom_deg * kDegToRad);
    const float sp = std::sin(cfg_.cam_pitch_nom_deg * kDegToRad);
    const float cy = std::cos(cfg_.cam_yaw_nom_deg * kDegToRad);
    const float sy = std::sin(cfg_.cam_yaw_nom_deg * kDegToRad);
    // R_y @ R_p
    float rcb[9] = {
        cy,  sy * sp,  sy * cp,
        0.0f,     cp,      -sp,
       -sy,  cy * sp,  cy * cp
    };
    if (cfg_.invert_180) {
        // Left-multiply by diag(-1, -1, 1) -> negate rows 0 and 1
        for (int c = 0; c < 3; ++c) {
            rcb[0 * 3 + c] = -rcb[0 * 3 + c];
            rcb[1 * 3 + c] = -rcb[1 * 3 + c];
        }
    }
    // Transpose into r_cam_nom_t_
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            r_cam_nom_t_[r * 3 + c] = rcb[c * 3 + r];
        }
    }
    reset();
}

void RlVisionFrontend::reset() {
    tracker_.reset();
    yolo_buffer_.reset();
    last_vis_ = RlVisionObs{};
    has_prev_valid_ = false;
    prev_valid_t_ = -1.0;
    prev_valid_dx_ = 0.0f;
    prev_valid_dy_ = 0.0f;
    last_valid_t_ = -1.0;

    v_launch_int_ = 0.0f;
    t_air_ = 0.0f;
    drag_decel_ema_ = 0.0f;
    lam_dot_x_ = 0.0f;
    lam_dot_y_ = 0.0f;
    vis_r_dot_ = 0.0f;
    vis_mem_dx_ = 0.0f;
    vis_mem_dy_ = 0.0f;
    vis_mem_r_ = 0.0f;
    plate_mem_dx_ = 0.0f;
    plate_mem_dy_ = 0.0f;
    vis_seen_ever_ = 0.0f;
    last_gyro_rad_s_ = {0.0f, 0.0f, 0.0f};
}

void RlVisionFrontend::update_yolo_gate(const YoloGateSnapshot& snapshot) {
    yolo_buffer_.publish(snapshot);
}

void RlVisionFrontend::update_gyro_hint(float gx_rad_s, float gy_rad_s, float gz_rad_s) {
    last_gyro_rad_s_ = {gx_rad_s, gy_rad_s, gz_rad_s};
}

VisionFrameOutput RlVisionFrontend::process_frame(const ImageView& img, double timestamp_s) {
    VisionFrameOutput out{};

    SearchPrior prior = tracker_.make_search_prior(timestamp_s);

    // Apply asynchronous TPU YoloGate (peer dual-track relay with traditional green-beacon track)
    bool yolo_verified_frame = false;
    if (cfg_.yolo_gate.enabled) {
        const YoloGateSnapshot snap = yolo_buffer_.latest();
        const bool fresh = (snap.timestamp_s >= 0.0) &&
                           ((timestamp_s - snap.timestamp_s) <= static_cast<double>(cfg_.yolo_gate.max_age_s));

        int active_x0 = 0;
        int active_x1 = img.width;
        if (img.crop_width > 0 && img.crop_width < img.width) {
            active_x0 = (img.width - img.crop_width) / 2;
            active_x1 = active_x0 + img.crop_width;
        }

        if (fresh) {
            const float dt_yolo = static_cast<float>(std::max(0.0, timestamp_s - snap.timestamp_s));
            // Gyro-compensated box shift & dynamic expansion during 50..70ms YOLO latency
            const float shift_u = gyro_sign_x_ * last_gyro_rad_s_[1] * dt_yolo * cfg_.camera.fx;
            const float shift_v = -gyro_sign_y_ * last_gyro_rad_s_[0] * dt_yolo * cfg_.camera.fy;
            const float omega_mag = std::sqrt(last_gyro_rad_s_[0] * last_gyro_rad_s_[0] +
                                              last_gyro_rad_s_[1] * last_gyro_rad_s_[1]);
            const float extra_pad = cfg_.yolo_gate.gyro_expand_scale * omega_mag * dt_yolo * cfg_.camera.fx;

            out.yolo_infer_ms = snap.infer_ms;
            int n_valid_boxes = 0;
            float max_conf = 0.0f;
            for (int i = 0; i < snap.count && i < YoloGateSnapshot::kMaxBoxes; ++i) {
                const YoloBox& box = snap.boxes[static_cast<size_t>(i)];
                // Enemy team color filter (0 = blue, 1 = red)
                if (cfg_.yolo_gate.enemy_color == EnemyColorFilter::kBlue &&
                    box.class_id != YoloClassId::kTargetBlue) {
                    continue;
                }
                if (cfg_.yolo_gate.enemy_color == EnemyColorFilter::kRed &&
                    box.class_id != YoloClassId::kTargetRed) {
                    continue;
                }
                const float min_sc = (box.class_id == YoloClassId::kBase)
                    ? cfg_.yolo_gate.base_min_score
                    : cfg_.yolo_gate.light_min_score;
                if (box.score < min_sc) continue;
                if (box.score > max_conf) max_conf = box.score;
                if (n_valid_boxes < SearchPrior::kMaxGateRegions) {
                    prior.gate_regions[static_cast<size_t>(n_valid_boxes++)] =
                        expand_yolo_box_to_bbox(box, cfg_.yolo_gate, active_x0, active_x1, img.height,
                                                shift_u, shift_v, extra_pad);
                }
            }
            out.yolo_boxes = n_valid_boxes;
            out.yolo_max_conf = max_conf;
            if (n_valid_boxes > 0) {
                // YOLO found valid enemy target box(es): constrain green-beacon centroid strictly inside them
                prior.gate_active = true;
                prior.num_gate_regions = n_valid_boxes;
                yolo_verified_frame = true;
            } else if (cfg_.yolo_gate.require_yolo_for_acquire && !prior.valid) {
                // Strict mode: block unverified acquisition when YOLO sees 0 boxes
                prior.gate_active = true;
                prior.num_gate_regions = 0;
            }
            // Dual-track relay (require_yolo_for_acquire==false): when far-range YOLO has 0 boxes,
            // leave gate_active=false so peer traditional green-beacon track acquires at 20m!
        } else if (prior.valid && cfg_.yolo_gate.allow_tracker_fallback_when_stale) {
            // Stale YOLO while already locked: stay strictly inside Kalman ROI (no full-frame distractor scan)
            const int half = std::max(
                cfg_.detector.roi_min_half_size_px,
                static_cast<int>(std::ceil(cfg_.detector.roi_radius_scale * std::max(prior.radius_px, 4.0f))));
            BBox kalman_box{};
            kalman_box.x0 = std::max(active_x0, std::min(active_x1 - 1, static_cast<int>(std::floor(prior.u_px)) - half));
            kalman_box.y0 = std::max(0, std::min(img.height - 1, static_cast<int>(std::floor(prior.v_px)) - half));
            kalman_box.x1 = std::max(kalman_box.x0, std::min(active_x1 - 1, static_cast<int>(std::ceil(prior.u_px)) + half));
            kalman_box.y1 = std::max(kalman_box.y0, std::min(img.height - 1, static_cast<int>(std::ceil(prior.v_px)) + half));
            prior.gate_active = true;
            prior.num_gate_regions = 1;
            prior.gate_regions[0] = kalman_box;
        } else if (cfg_.yolo_gate.require_yolo_for_acquire) {
            // Stale/absent YOLO and not yet locked: block unverified acquisition
            prior.gate_active = true;
            prior.num_gate_regions = 0;
        }
    }

    out.detection = detector_.detect(img, prior);
    out.track = tracker_.update(out.detection, timestamp_s, yolo_verified_frame, out.yolo_max_conf);
    if (out.track.target_switched) {
        has_prev_valid_ = false; // prevent finite-difference velocity spike on clean target handoff
    }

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
    // 1. On-rail IMU axial launch acceleration integral (v2) & post-release air clock (v3)
    const float a_fwd = clampf(-imu.accel_m_s2[2], 0.0f, 600.0f);
    if (on_rail) {
        v_launch_int_ += a_fwd * control_dt_s;
        t_air_ = 0.0f;
        drag_decel_ema_ = 0.0f;
    } else {
        t_air_ += control_dt_s;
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

        // 4. Apparent green-beacon radius growth rate EMA (v3)
        if (vis_mem_r_ > 0.005f && control_dt_s > 1e-5f) {
            const float raw_rdot = clampf((vis.r_norm - vis_mem_r_) / control_dt_s, -3.0f, 3.0f);
            vis_r_dot_ = 0.60f * vis_r_dot_ + 0.40f * raw_rdot;
        } else {
            vis_r_dot_ *= 0.85f;
        }

        // 5. Onboard pinhole projection of top landing plate center (v3)
        if (cfg_.outer_feature_version >= 3) {
            const float r_px = std::max(vis.r_norm * 120.0f, 2.0f);
            const float d_est = clampf(cam_fx_r_ / r_px, 0.8f, 30.0f);
            const float rel_gx = vis.dx * cam_half_w_over_fx_ * d_est;
            const float rel_gy = vis.dy * cam_half_h_over_fy_ * d_est;
            const float rel_gz = -d_est;
            const float neg_g[3] = {-imu.g_body[0], -imu.g_body[1], -imu.g_body[2]};
            const float up_x = r_cam_nom_t_[0] * neg_g[0] + r_cam_nom_t_[1] * neg_g[1] + r_cam_nom_t_[2] * neg_g[2];
            const float up_y = r_cam_nom_t_[3] * neg_g[0] + r_cam_nom_t_[4] * neg_g[1] + r_cam_nom_t_[5] * neg_g[2];
            const float up_z = r_cam_nom_t_[6] * neg_g[0] + r_cam_nom_t_[7] * neg_g[1] + r_cam_nom_t_[8] * neg_g[2];
            const float rel_px = rel_gx + kPlateDzFromGreenM * up_x;
            const float rel_py = rel_gy + kPlateDzFromGreenM * up_y;
            const float rel_pz = rel_gz + kPlateDzFromGreenM * up_z - kPlateDbackFromGreenM;
            const float d_p = std::max(-rel_pz, 0.3f);
            plate_mem_dx_ = clampf((rel_px / d_p) * cam_2fx_over_w_, -1.5f, 1.5f);
            plate_mem_dy_ = clampf((rel_py / d_p) * cam_2fy_over_h_, -1.5f, 1.5f);
        }

        // 6. Persistent green-beacon memory
        vis_mem_dx_ = vis.dx;
        vis_mem_dy_ = vis.dy;
        vis_mem_r_ = vis.r_norm;
        vis_seen_ever_ = 1.0f;
    } else {
        lam_dot_x_ *= 0.85f;
        lam_dot_y_ *= 0.85f;
        vis_r_dot_ *= 0.85f;
    }

    return current_outer_memory();
}

RlOuterMemoryFeatures RlVisionFrontend::current_outer_memory() const {
    RlOuterMemoryFeatures f{};
    f.v_launch_norm = clampf((v_launch_int_ - 18.63f) / 3.0f, -3.0f, 3.0f);
    f.t_air_norm = clampf(t_air_ / 2.5f, 0.0f, 1.5f);
    f.drag_decel_ema = clampf(drag_decel_ema_, -3.0f, 5.0f);
    f.lam_dot_x = clampf(lam_dot_x_, -3.0f, 3.0f);
    f.lam_dot_y = clampf(lam_dot_y_, -3.0f, 3.0f);
    f.vis_r_dot = clampf(vis_r_dot_, -3.0f, 3.0f);
    f.vis_mem_dx = clampf(vis_mem_dx_, -1.5f, 1.5f);
    f.vis_mem_dy = clampf(vis_mem_dy_, -1.5f, 1.5f);
    f.vis_mem_r = clampf(vis_mem_r_, 0.0f, 1.0f);
    f.plate_mem_dx = clampf(plate_mem_dx_, -1.5f, 1.5f);
    f.plate_mem_dy = clampf(plate_mem_dy_, -1.5f, 1.5f);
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
