#pragma once

#include "rl_vision/types.hpp"
#include "rl_vision/green_beacon_detector.hpp"

namespace rl_vision {

/// Configuration for the 2D constant-velocity Kalman beacon tracker.
struct TrackerConfig {
    float process_noise_pos = 25.0f;     // px^2 / s^2
    float process_noise_vel = 1600.0f;   // px^2 / s^4 (handles agile dart maneuvers)
    float meas_noise_px = 2.0f;          // Measurement std dev in pixels
    float velocity_decay_per_s = 1.5f;   // Mild velocity damping during coasting
    float radius_ema_alpha = 0.35f;      // EMA smoothing for target radius_px

    // Gating & track lifecycle
    float gate_px_base = 120.0f;         // Base innovation gate when locked
    float gate_px_per_sec = 900.0f;      // Gate expansion per second of dropout
    int max_coast_frames = 8;            // Max consecutive missed frames before dropping lock
    float max_coast_time_s = 0.15f;      // Max dropout time before dropping lock
    int acquire_confirm_frames = 2;      // Consecutive consistent frames for initial lock (anti-flash)
    int reacquire_confirm_frames = 2;    // Consecutive consistent frames to accept a jumped target
    float yolo_high_conf_override = 0.75f; // High-conf YOLO box (>=0.75) may override unverified blob immediately; lower conf needs 2 consecutive frames
};

/// Filtered tracker output for each frame.
struct TrackState {
    bool locked = false;          // True when tracker has a valid active lock (including brief coast)
    bool raw_detected = false;    // True ONLY when detector matched a measurement this frame
    bool yolo_verified = false;   // True once current track has been verified by a YOLO target box
    bool target_switched = false; // True on the exact frame the tracker cleanly switched to a new target
    float u_px = 0.0f;            // Filtered pixel X
    float v_px = 0.0f;            // Filtered pixel Y
    float vu_px_s = 0.0f;         // Filtered pixel velocity X (px/s)
    float vv_px_s = 0.0f;         // Filtered pixel velocity Y (px/s)
    float radius_px = 0.0f;       // Smoothed radius (px)
    int missed_frames = 0;        // Consecutive frames without accepted detection
    float age_s = 1.0f;           // Time since last accepted detection (s)
    bool gate_rejected = false;   // True if detector found a blob that failed innovation gate
};

/// Lightweight 2D constant-velocity Kalman filter [u, v, vu, vv] for 80Hz green-beacon tracking.
/// Decoupled X and Y 2x2 Kalman filters (exact for isotropic noise, ultra-fast on RISC-V).
class BeaconKalmanTracker {
public:
    explicit BeaconKalmanTracker(const TrackerConfig& cfg = TrackerConfig{});

    void reset();
    void set_config(const TrackerConfig& cfg) { cfg_ = cfg; }
    const TrackerConfig& config() const { return cfg_; }

    /// Build a search ROI prior for the detector at timestamp `timestamp_s`.
    SearchPrior make_search_prior(double timestamp_s) const;

    /// Update tracker with a new detector result at monotonic timestamp `timestamp_s`.
    /// Set `yolo_verified=true` when the detection came from inside a team-matched YOLO gate box.
    TrackState update(const DetectionResult& det, double timestamp_s,
                      bool yolo_verified = false, float yolo_conf = 0.0f);

    const TrackState& state() const { return state_; }

private:
    struct AxisKF {
        float pos = 0.0f;
        float vel = 0.0f;
        float p00 = 100.0f;
        float p01 = 0.0f;
        float p11 = 1000.0f;

        void init(float p, float v = 0.0f);
        void predict(float dt, float q_pos, float q_vel, float vel_decay);
        void update(float meas, float r_var);
    };

    void init_lock(const DetectionResult& det, double timestamp_s, bool yolo_verified, bool switched);

    TrackerConfig cfg_;
    AxisKF kf_u_{};
    AxisKF kf_v_{};
    TrackState state_{};

    bool has_last_update_ = false;
    double last_update_t_ = 0.0;
    double last_valid_t_ = -1.0;

    // Pending re-acquisition candidate when an outlier jumps outside the gate
    bool has_pending_ = false;
    float pending_u_ = 0.0f;
    float pending_v_ = 0.0f;
    int pending_count_ = 0;
};

} // namespace rl_vision
