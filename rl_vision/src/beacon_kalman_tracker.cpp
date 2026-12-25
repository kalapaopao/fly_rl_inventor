#include "rl_vision/beacon_kalman_tracker.hpp"

#include <algorithm>
#include <cmath>

namespace rl_vision {

void BeaconKalmanTracker::AxisKF::init(float p, float v) {
    pos = p;
    vel = v;
    p00 = 16.0f;
    p01 = 0.0f;
    p11 = 400.0f;
}

void BeaconKalmanTracker::AxisKF::predict(float dt, float q_pos, float q_vel, float vel_decay) {
    if (dt <= 0.0f) return;
    // State transition: pos' = pos + vel * dt, vel' = vel * exp(-vel_decay * dt)
    const float decay = std::exp(-vel_decay * dt);
    pos += vel * dt;
    vel *= decay;

    // Covariance prediction P = F P F^T + Q
    const float np00 = p00 + 2.0f * dt * p01 + dt * dt * p11 + q_pos * dt;
    const float np01 = (p01 + dt * p11) * decay;
    const float np11 = p11 * decay * decay + q_vel * dt;
    p00 = np00;
    p01 = np01;
    p11 = np11;
}

void BeaconKalmanTracker::AxisKF::update(float meas, float r_var) {
    const float innov = meas - pos;
    const float s = p00 + r_var;
    if (s <= 1e-6f) return;

    const float k0 = p00 / s;
    const float k1 = p01 / s;

    pos += k0 * innov;
    vel += k1 * innov;

    const float np00 = (1.0f - k0) * p00;
    const float np01 = (1.0f - k0) * p01;
    const float np11 = std::max(1e-3f, p11 - k1 * p01);
    p00 = std::max(1e-3f, np00);
    p01 = np01;
    p11 = np11;
}

BeaconKalmanTracker::BeaconKalmanTracker(const TrackerConfig& cfg) : cfg_(cfg) {
    reset();
}

void BeaconKalmanTracker::reset() {
    kf_u_ = AxisKF{};
    kf_v_ = AxisKF{};
    state_ = TrackState{};
    has_last_update_ = false;
    last_update_t_ = 0.0;
    last_valid_t_ = -1.0;
    has_pending_ = false;
    pending_u_ = 0.0f;
    pending_v_ = 0.0f;
    pending_count_ = 0;
}

SearchPrior BeaconKalmanTracker::make_search_prior(double timestamp_s) const {
    SearchPrior prior{};
    if (!state_.locked || !has_last_update_) {
        prior.valid = false;
        return prior;
    }
    const float dt = static_cast<float>(std::max(0.0, std::min(0.25, timestamp_s - last_update_t_)));
    prior.valid = true;
    prior.u_px = kf_u_.pos + kf_u_.vel * dt;
    prior.v_px = kf_v_.pos + kf_v_.vel * dt;
    prior.radius_px = std::max(2.0f, state_.radius_px);
    const float age = (last_valid_t_ >= 0.0) ? static_cast<float>(std::max(0.0, timestamp_s - last_valid_t_)) : 0.0f;
    prior.gate_px = cfg_.gate_px_base + cfg_.gate_px_per_sec * age;
    return prior;
}

void BeaconKalmanTracker::init_lock(const DetectionResult& det, double timestamp_s, bool yolo_verified, bool switched) {
    // Cleanly reset KF position & zero velocity (prevents velocity spike on target handoff!)
    kf_u_.init(det.u_px, 0.0f);
    kf_v_.init(det.v_px, 0.0f);
    state_.locked = true;
    state_.raw_detected = true;
    state_.yolo_verified = yolo_verified;
    state_.target_switched = switched;
    state_.u_px = det.u_px;
    state_.v_px = det.v_px;
    state_.vu_px_s = 0.0f;
    state_.vv_px_s = 0.0f;
    state_.radius_px = det.radius_px;
    state_.missed_frames = 0;
    state_.age_s = 0.0f;
    state_.gate_rejected = false;
    last_valid_t_ = timestamp_s;
    has_pending_ = false;
    pending_count_ = 0;
}

TrackState BeaconKalmanTracker::update(const DetectionResult& det, double timestamp_s,
                                       bool yolo_verified, float yolo_conf) {
    float dt = 0.0f;
    if (has_last_update_) {
        dt = static_cast<float>(std::max(0.0, std::min(0.5, timestamp_s - last_update_t_)));
    }
    has_last_update_ = true;
    last_update_t_ = timestamp_s;

    state_.gate_rejected = false;
    state_.raw_detected = false;
    state_.target_switched = false;

    if (state_.locked && dt > 0.0f) {
        kf_u_.predict(dt, cfg_.process_noise_pos, cfg_.process_noise_vel, cfg_.velocity_decay_per_s);
        kf_v_.predict(dt, cfg_.process_noise_pos, cfg_.process_noise_vel, cfg_.velocity_decay_per_s);
    }

    if (det.detected) {
        if (!state_.locked) {
            // Initial acquisition: require `acquire_confirm_frames` consecutive consistent frames
            // (YOLO-verified detections can lock immediately on 1st frame or obey confirm count)
            const int need = yolo_verified ? 1 : std::max(1, cfg_.acquire_confirm_frames);
            if (need <= 1) {
                init_lock(det, timestamp_s, yolo_verified, false);
                return state_;
            }
            if (has_pending_) {
                const float pdu = det.u_px - pending_u_;
                const float pdv = det.v_px - pending_v_;
                if (std::sqrt(pdu * pdu + pdv * pdv) <= cfg_.gate_px_base) {
                    ++pending_count_;
                    pending_u_ = det.u_px;
                    pending_v_ = det.v_px;
                    if (pending_count_ >= need) {
                        init_lock(det, timestamp_s, yolo_verified, false);
                        return state_;
                    }
                } else {
                    pending_u_ = det.u_px;
                    pending_v_ = det.v_px;
                    pending_count_ = 1;
                }
            } else {
                has_pending_ = true;
                pending_u_ = det.u_px;
                pending_v_ = det.v_px;
                pending_count_ = 1;
            }
            state_.age_s = (last_valid_t_ >= 0.0)
                ? static_cast<float>(std::max(0.0, timestamp_s - last_valid_t_))
                : 1.0f;
            return state_;
        }

        // Innovation gating to reject sudden single-frame distractors
        const float du = det.u_px - kf_u_.pos;
        const float dv = det.v_px - kf_v_.pos;
        const float dist = std::sqrt(du * du + dv * dv);
        const float age_before = (last_valid_t_ >= 0.0)
            ? static_cast<float>(std::max(0.0, timestamp_s - last_valid_t_))
            : 0.0f;
        const float gate = cfg_.gate_px_base + cfg_.gate_px_per_sec * age_before;

        if (dist <= gate) {
            const float r_var = cfg_.meas_noise_px * cfg_.meas_noise_px;
            kf_u_.update(det.u_px, r_var);
            kf_v_.update(det.v_px, r_var);

            state_.raw_detected = true;
            if (yolo_verified) state_.yolo_verified = true;
            state_.u_px = kf_u_.pos;
            state_.v_px = kf_v_.pos;
            state_.vu_px_s = kf_u_.vel;
            state_.vv_px_s = kf_v_.vel;
            state_.radius_px = (1.0f - cfg_.radius_ema_alpha) * state_.radius_px +
                               cfg_.radius_ema_alpha * det.radius_px;
            state_.missed_frames = 0;
            state_.age_s = 0.0f;
            last_valid_t_ = timestamp_s;
            has_pending_ = false;
            pending_count_ = 0;
            return state_;
        }

        // Dual-track handoff: if current lock was unverified far-range blob and a YOLO-verified
        // target arrives outside the gate:
        //   - High-confidence YOLO (>= yolo_high_conf_override, default 0.75): switch immediately (vel=0)
        //   - Moderate-confidence YOLO (< 0.75): require `reacquire_confirm_frames` (2) consecutive frames
        //     below so a single spurious low-conf YOLO false positive cannot hijack the track!
        if (yolo_verified && !state_.yolo_verified && yolo_conf >= cfg_.yolo_high_conf_override) {
            init_lock(det, timestamp_s, true, true);
            return state_;
        }

        // Outside gate: check if this is a persistent real re-acquisition
        state_.gate_rejected = true;
        if (has_pending_) {
            const float pdu = det.u_px - pending_u_;
            const float pdv = det.v_px - pending_v_;
            if (std::sqrt(pdu * pdu + pdv * pdv) <= cfg_.gate_px_base) {
                ++pending_count_;
                pending_u_ = det.u_px;
                pending_v_ = det.v_px;
                if (pending_count_ >= std::max(1, cfg_.reacquire_confirm_frames)) {
                    init_lock(det, timestamp_s, yolo_verified, true);
                    return state_;
                }
            } else {
                pending_u_ = det.u_px;
                pending_v_ = det.v_px;
                pending_count_ = 1;
            }
        } else {
            has_pending_ = true;
            pending_u_ = det.u_px;
            pending_v_ = det.v_px;
            pending_count_ = 1;
            if (cfg_.reacquire_confirm_frames <= 1) {
                init_lock(det, timestamp_s, yolo_verified, true);
                return state_;
            }
        }
    } else {
        has_pending_ = false;
        pending_count_ = 0;
    }

    // Missed frame or gate-rejected: coast briefly if locked
    if (state_.locked) {
        ++state_.missed_frames;
        state_.u_px = kf_u_.pos;
        state_.v_px = kf_v_.pos;
        state_.vu_px_s = kf_u_.vel;
        state_.vv_px_s = kf_v_.vel;
        state_.age_s = (last_valid_t_ >= 0.0)
            ? static_cast<float>(std::max(0.0, timestamp_s - last_valid_t_))
            : 1.0f;
        if (state_.missed_frames > cfg_.max_coast_frames || state_.age_s > cfg_.max_coast_time_s) {
            state_.locked = false;
        }
    } else {
        state_.age_s = (last_valid_t_ >= 0.0)
            ? static_cast<float>(std::max(0.0, timestamp_s - last_valid_t_))
            : 1.0f;
    }

    return state_;
}

} // namespace rl_vision
