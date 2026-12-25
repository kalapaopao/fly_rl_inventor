#include "rl_vision/yolo_gate.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rl_vision {

namespace {
inline int clamp_int(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
} // namespace

YoloBox map_yolo_box_to_camera(float x0_in, float y0_in, float x1_in, float y1_in,
                               float score, YoloClassId class_id,
                               const LetterboxTransform& tf) {
    YoloBox out{};
    out.score = score;
    out.class_id = class_id;

    int active_x0 = 0;
    int active_w = tf.src_width;
    if (tf.src_crop_width > 0 && tf.src_crop_width < tf.src_width) {
        active_x0 = (tf.src_width - tf.src_crop_width) / 2;
        active_w = tf.src_crop_width;
    }
    const float src_w = static_cast<float>(std::max(1, active_w));
    const float src_h = static_cast<float>(std::max(1, tf.src_height));
    const float dst_w = static_cast<float>(std::max(1, tf.dst_width));
    const float dst_h = static_cast<float>(std::max(1, tf.dst_height));

    float sx = 1.0f;
    float sy = 1.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;

    if (tf.keep_aspect_letterbox) {
        const float scale = std::min(dst_w / src_w, dst_h / src_h);
        sx = scale;
        sy = scale;
        pad_x = 0.5f * (dst_w - src_w * scale);
        pad_y = 0.5f * (dst_h - src_h * scale);
    } else {
        sx = dst_w / src_w;
        sy = dst_h / src_h;
    }

    const float cam_x0 = static_cast<float>(active_x0) + (x0_in - pad_x) / std::max(1e-6f, sx);
    const float cam_y0 = (y0_in - pad_y) / std::max(1e-6f, sy);
    const float cam_x1 = static_cast<float>(active_x0) + (x1_in - pad_x) / std::max(1e-6f, sx);
    const float cam_y1 = (y1_in - pad_y) / std::max(1e-6f, sy);

    out.x0 = clampf(std::min(cam_x0, cam_x1), 0.0f, static_cast<float>(tf.src_width - 1));
    out.y0 = clampf(std::min(cam_y0, cam_y1), 0.0f, static_cast<float>(tf.src_height - 1));
    out.x1 = clampf(std::max(cam_x0, cam_x1), 0.0f, static_cast<float>(tf.src_width - 1));
    out.y1 = clampf(std::max(cam_y0, cam_y1), 0.0f, static_cast<float>(tf.src_height - 1));
    return out;
}

BBox expand_yolo_box_to_bbox(const YoloBox& box,
                             const YoloGateConfig& cfg,
                             int active_x0, int active_x1, int img_h,
                             float shift_u_px, float shift_v_px,
                             float extra_pad_px) {
    const float bw = std::max(1.0f, box.x1 - box.x0);
    const float bh = std::max(1.0f, box.y1 - box.y0);
    const float ratio = (box.class_id == YoloClassId::kBase)
        ? cfg.base_expand_ratio
        : cfg.light_expand_ratio;

    const float pad_x = std::max(cfg.min_pad_px, bw * ratio) + std::max(0.0f, extra_pad_px);
    const float pad_y = std::max(cfg.min_pad_px, bh * ratio) + std::max(0.0f, extra_pad_px);

    const float x0_s = box.x0 + shift_u_px;
    const float y0_s = box.y0 + shift_v_px;
    const float x1_s = box.x1 + shift_u_px;
    const float y1_s = box.y1 + shift_v_px;

    BBox out{};
    out.x0 = clamp_int(static_cast<int>(std::floor(x0_s - pad_x)), active_x0, std::max(active_x0, active_x1 - 1));
    out.y0 = clamp_int(static_cast<int>(std::floor(y0_s - pad_y)), 0, std::max(0, img_h - 1));
    out.x1 = clamp_int(static_cast<int>(std::ceil(x1_s + pad_x)), out.x0, std::max(out.x0, active_x1 - 1));
    out.y1 = clamp_int(static_cast<int>(std::ceil(y1_s + pad_y)), out.y0, std::max(out.y0, img_h - 1));
    return out;
}

void YoloGateBuffer::reset() {
    std::lock_guard<std::mutex> lk(mutex_);
    latest_ = YoloGateSnapshot{};
}

void YoloGateBuffer::publish(const YoloGateSnapshot& snapshot) {
    std::lock_guard<std::mutex> lk(mutex_);
    latest_ = snapshot;
}

YoloGateSnapshot YoloGateBuffer::latest() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return latest_;
}

AsyncYoloWorker::AsyncYoloWorker(IYoloRunner* runner, YoloGateBuffer* gate_buffer)
    : runner_(runner), gate_buffer_(gate_buffer) {}

AsyncYoloWorker::~AsyncYoloWorker() {
    stop();
}

void AsyncYoloWorker::start() {
    std::lock_guard<std::mutex> lk(slot_mutex_);
    if (running_ || runner_ == nullptr || gate_buffer_ == nullptr) {
        return;
    }
    running_ = true;
    has_pending_ = false;
    thread_ = std::thread(&AsyncYoloWorker::worker_loop, this);
}

void AsyncYoloWorker::stop() {
    {
        std::lock_guard<std::mutex> lk(slot_mutex_);
        if (!running_) return;
        running_ = false;
    }
    slot_cv_.notify_all();
    if (thread_.joinable()) {
        thread_.join();
    }
}

void AsyncYoloWorker::submit_frame(const ImageView& resized_img, double timestamp_s) {
    if (resized_img.data0 == nullptr || resized_img.width <= 0 || resized_img.height <= 0) {
        return;
    }
    if (resized_img.format != PixelFormat::kRGB888 && resized_img.format != PixelFormat::kBGR888) {
        return;
    }

    const int row_bytes = resized_img.width * 3;
    const size_t total_bytes = static_cast<size_t>(row_bytes) * static_cast<size_t>(resized_img.height);

    {
        std::lock_guard<std::mutex> lk(slot_mutex_);
        if (!running_) return;
        if (has_pending_) {
            dropped_.fetch_add(1, std::memory_order_relaxed);
        }
        pending_buf_.resize(total_bytes);
        if (resized_img.stride0 == row_bytes || resized_img.stride0 <= 0) {
            std::memcpy(pending_buf_.data(), resized_img.data0, total_bytes);
        } else {
            for (int y = 0; y < resized_img.height; ++y) {
                std::memcpy(pending_buf_.data() + static_cast<size_t>(y) * row_bytes,
                            resized_img.data0 + static_cast<size_t>(y) * resized_img.stride0,
                            static_cast<size_t>(row_bytes));
            }
        }
        pending_fmt_ = resized_img.format;
        pending_w_ = resized_img.width;
        pending_h_ = resized_img.height;
        pending_t_ = timestamp_s;
        has_pending_ = true;
    }
    submitted_.fetch_add(1, std::memory_order_relaxed);
    slot_cv_.notify_one();
}

void AsyncYoloWorker::worker_loop() {
    uint64_t seq = 0;
    while (true) {
        double ts = 0.0;
        PixelFormat fmt = PixelFormat::kRGB888;
        int w = 0;
        int h = 0;
        {
            std::unique_lock<std::mutex> lk(slot_mutex_);
            slot_cv_.wait(lk, [this] { return !running_ || has_pending_; });
            if (!running_) break;
            work_buf_.swap(pending_buf_);
            ts = pending_t_;
            fmt = pending_fmt_;
            w = pending_w_;
            h = pending_h_;
            has_pending_ = false;
        }

        ImageView view{};
        view.format = fmt;
        view.width = w;
        view.height = h;
        view.data0 = work_buf_.data();
        view.stride0 = w * 3;

        YoloGateSnapshot snap{};
        snap.timestamp_s = ts;
        snap.frame_seq = ++seq;
        if (runner_->infer(view, ts, snap)) {
            snap.timestamp_s = ts;
            snap.frame_seq = seq;
            gate_buffer_->publish(snap);
            inferred_.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

} // namespace rl_vision
