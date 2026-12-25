#pragma once

#include "rl_vision/types.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace rl_vision {

/// Semantic target classes for the SG2002 TPU YOLO model.
/// Recommended 2-class design:
///   - kBase: whole target/base structure (high recall at 15..27m)
///   - kGreenLight: green beacon itself (takes over at close range <8m when base exceeds FOV)
enum class YoloClassId : uint8_t {
    kBase = 0,        // Legacy alias / class 0: dart_target_blue
    kGreenLight = 1,  // Legacy alias / class 1: dart_target_red
    kTargetBlue = 0,
    kTargetRed = 1,
};

/// Enemy team filter for 2-class RM2027 YOLO model (0=blue, 1=red).
enum class EnemyColorFilter : uint8_t {
    kAny = 0,
    kBlue = 1,
    kRed = 2,
};

/// Single YOLO detection box in full-resolution camera pixel coordinates [0, W) x [0, H).
struct YoloBox {
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float score = 0.0f;
    YoloClassId class_id = YoloClassId::kBase;
};

/// Snapshot published asynchronously by the TPU YOLO thread (e.g. 30..60Hz).
struct YoloGateSnapshot {
    static constexpr int kMaxBoxes = 8;

    double timestamp_s = -1.0;
    uint64_t frame_seq = 0;
    float infer_ms = 0.0f;
    int count = 0;
    std::array<YoloBox, kMaxBoxes> boxes{};

    bool add_box(const YoloBox& box) {
        if (count >= kMaxBoxes) return false;
        boxes[static_cast<size_t>(count++)] = box;
        return true;
    }
};

/// Configuration for fusing asynchronous TPU YOLO boxes into the 80Hz green-beacon detector.
struct YoloGateConfig {
    /// Set true when a TPU YOLO thread is feeding update_yolo_gate().
    /// Default false preserves 100% backward-compatible pure traditional mode.
    bool enabled = false;

    /// Maximum allowed age of the latest YOLO snapshot before it is considered stale (s).
    float max_age_s = 0.15f;

    /// Enemy team color filter (kBlue: class 0 only, kRed: class 1 only, kAny: both).
    EnemyColorFilter enemy_color = EnemyColorFilter::kAny;

    /// Per-class minimum confidence thresholds.
    float base_min_score = 0.35f;
    float light_min_score = 0.30f;

    /// Fractional box expansion on each side to absorb 40Hz TPU -> 80Hz CPU latency.
    float base_expand_ratio = 0.15f;
    float light_expand_ratio = 0.35f;

    /// Extra pixel padding per (rad/s * delay_s * fx) of gyro angular motion during YOLO latency.
    float gyro_expand_scale = 0.25f;

    /// Minimum pixel padding added around each expanded YOLO box.
    float min_pad_px = 24.0f;

    /// If true and YOLO is temporarily stale while Kalman tracker is locked,
    /// restrict scanning to the Kalman ROI instead of dropping immediately.
    bool allow_tracker_fallback_when_stale = true;

    /// Dual-track relay default (false): peer traditional green-beacon track can acquire at 20m
    /// when YOLO has 0 boxes; once YOLO confirms a box at <14m, tracker cleanly hands off to it.
    bool require_yolo_for_acquire = false;
};

/// Parameters describing how VPSS Ch1 resized/letterboxed the camera frame for YOLO input.
struct LetterboxTransform {
    int src_width = 1280;
    int src_height = 720;
    int src_crop_width = 1088; // 0 or >= src_width means full width
    int dst_width = 320;
    int dst_height = 320;
    bool keep_aspect_letterbox = true; // true: centered letterbox; false: direct stretch
};

/// Map a bounding box from YOLO input space (e.g. 320x320 or 384x256) back to
/// full-resolution camera coordinates (e.g. 1280x720).
YoloBox map_yolo_box_to_camera(float x0_in, float y0_in, float x1_in, float y1_in,
                               float score, YoloClassId class_id,
                               const LetterboxTransform& tf);

/// Expand a camera-space YoloBox into an integer BBox clamped to [active_x0, active_x1) x [0, img_h).
/// Optional gyro latency compensation shifts the box by (shift_u_px, shift_v_px) and adds extra_pad_px.
BBox expand_yolo_box_to_bbox(const YoloBox& box,
                             const YoloGateConfig& cfg,
                             int active_x0, int active_x1, int img_h,
                             float shift_u_px = 0.0f, float shift_v_px = 0.0f,
                             float extra_pad_px = 0.0f);

/// Thread-safe double-buffered mailbox between the 30..60Hz TPU YOLO thread and 80Hz CPU thread.
class YoloGateBuffer {
public:
    void reset();
    void publish(const YoloGateSnapshot& snapshot);
    YoloGateSnapshot latest() const;

private:
    mutable std::mutex mutex_;
    YoloGateSnapshot latest_{};
};

/// Abstract interface for a YOLO backend (e.g. SG2002 cviruntime / cvi_tdl, or PC mock).
class IYoloRunner {
public:
    virtual ~IYoloRunner() = default;

    /// Run YOLO inference on a resized image (e.g. VPSS Ch1 320x320 RGB) and fill `out`.
    /// Returns true on successful inference (even if 0 objects were detected).
    virtual bool infer(const ImageView& resized_img, double timestamp_s, YoloGateSnapshot& out) = 0;
};

/// Non-blocking asynchronous worker for the SG2002 TPU thread.
/// Uses a single-slot "drop-old-keep-latest" mailbox so submit_frame() NEVER blocks
/// the 80Hz camera/RL main loop even if TPU latency fluctuates.
class AsyncYoloWorker {
public:
    AsyncYoloWorker(IYoloRunner* runner, YoloGateBuffer* gate_buffer);
    ~AsyncYoloWorker();

    AsyncYoloWorker(const AsyncYoloWorker&) = delete;
    AsyncYoloWorker& operator=(const AsyncYoloWorker&) = delete;

    void start();
    void stop();

    /// Copy-in a resized VPSS Ch1 frame (e.g. 320x320 RGB = 300KB) into the single-slot mailbox.
    /// Overwrites any unprocessed older frame immediately; never blocks.
    void submit_frame(const ImageView& resized_img, double timestamp_s);

    uint64_t frames_submitted() const { return submitted_.load(std::memory_order_relaxed); }
    uint64_t frames_inferred() const { return inferred_.load(std::memory_order_relaxed); }
    uint64_t frames_dropped() const { return dropped_.load(std::memory_order_relaxed); }

private:
    void worker_loop();

    IYoloRunner* runner_ = nullptr;
    YoloGateBuffer* gate_buffer_ = nullptr;

    std::thread thread_;
    std::mutex slot_mutex_;
    std::condition_variable slot_cv_;

    bool running_ = false;
    bool has_pending_ = false;
    double pending_t_ = 0.0;
    PixelFormat pending_fmt_ = PixelFormat::kRGB888;
    int pending_w_ = 0;
    int pending_h_ = 0;
    std::vector<uint8_t> pending_buf_;
    std::vector<uint8_t> work_buf_;

    std::atomic<uint64_t> submitted_{0};
    std::atomic<uint64_t> inferred_{0};
    std::atomic<uint64_t> dropped_{0};
};

} // namespace rl_vision
