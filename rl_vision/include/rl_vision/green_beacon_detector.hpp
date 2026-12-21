#pragma once

#include "rl_vision/types.hpp"
#include <array>
#include <vector>

namespace rl_vision {

/// Configuration for the robust green-beacon detector.
struct DetectorConfig {
    bool enabled = true;

    // --- RGB thresholds (aligned with green_light_detector.json) ---
    int rgb_green_min = 65;
    int rgb_green_excess_min = 25;
    float rgb_green_ratio_min = 2.0f; // Slightly relaxed vs 2.5 to tolerate bright halos

    // --- YUV420 (BT.601) thresholds for direct zero-conversion ISP scanning ---
    // Pure green in BT.601 has low U (Cb) and low V (Cr).
    int yuv_y_min = 45;
    int yuv_u_max = 115;
    int yuv_v_max = 112;
    int yuv_chroma_excess_min = 28; // (128 - U) + (128 - V) >= threshold

    // --- Overexposure white-core + green-halo fusion ---
    // At close/medium range with 3ms exposure, LED center saturates to white with a green halo.
    bool enable_white_core_fusion = true;
    int white_core_y_min = 220;     // YUV luma threshold for saturated core
    int white_core_rgb_min = 215;   // RGB min(r,g,b) threshold for saturated core
    int halo_min_green_px = 2;      // Blob must contain at least this many genuine green pixels

    // --- Geometry & shape filters (aligned with green_light_detector.json) ---
    int area_min_px = 2;
    float area_max_fraction = 0.08f;
    float aspect_max = 3.0f;
    float fill_min = 0.35f;

    // --- Speed / ROI acceleration for 80fps on LicheeRV Nano (SG2002 C906) ---
    int full_frame_stride = 2;      // Coarse scan stride on full frame (1 or 2)
    int roi_min_half_size_px = 96;  // Minimum ROI half-width/height around predicted target
    float roi_radius_scale = 5.0f;  // Dynamic ROI half-size = max(min, scale * r_px)
    int max_blob_pixels = 65536;    // Safety cap on flood-fill queue per blob

    // --- Temporal association gating ---
    float track_gate_px = 180.0f;   // Soft distance scale for temporal proximity bonus
};

/// Optional prior from tracker and/or asynchronous TPU YOLO gate
/// to enable fast ROI scan and semantic distractor rejection.
struct SearchPrior {
    static constexpr int kMaxGateRegions = 8;

    bool valid = false;
    float u_px = 0.0f;
    float v_px = 0.0f;
    float radius_px = 8.0f;
    float gate_px = 180.0f;

    /// When gate_active is true, detector ONLY searches inside gate_regions[0..num_gate_regions-1].
    /// If gate_active is true and num_gate_regions == 0, detector returns empty immediately.
    bool gate_active = false;
    int num_gate_regions = 0;
    std::array<BBox, kMaxGateRegions> gate_regions{};
};

/// Fast, zero-dependency C++17 green-beacon detector supporting NV21, I420, RGB888, BGR888.
/// Features:
///   1. Direct YUV420 scanning (zero RGB conversion overhead on LicheeRV Nano).
///   2. Overexposed white-core + green-halo connected-component fusion.
///   3. Two-stage ROI -> full-frame coarse-to-fine fallback for guaranteed >=80fps.
///   4. Multi-cue candidate scoring (area, circularity, greenness, temporal proximity).
///   5. Intensity-weighted sub-pixel centroid estimation.
class GreenBeaconDetector {
public:
    explicit GreenBeaconDetector(const DetectorConfig& cfg = DetectorConfig{});

    void set_config(const DetectorConfig& cfg) { cfg_ = cfg; }
    const DetectorConfig& config() const { return cfg_; }

    /// Run detection on an image view with an optional tracker prior.
    DetectionResult detect(const ImageView& img, const SearchPrior& prior = SearchPrior{}) const;

private:
    enum PixelClass : uint8_t {
        kBackground = 0,
        kGreen = 1,
        kWhiteCore = 2,
    };

    struct RoiWindow {
        int x0 = 0;
        int y0 = 0;
        int x1 = 0; // exclusive
        int y1 = 0; // exclusive
        int stride = 1;
    };

    DetectionResult scan_window(const ImageView& img,
                                const RoiWindow& win,
                                const SearchPrior& prior,
                                bool used_roi) const;

    PixelClass classify_pixel(const ImageView& img, int x, int y, uint8_t& weight_out) const;

    DetectorConfig cfg_;

    // Reusable scratch buffers to avoid heap allocations per frame (real-time safe).
    mutable std::vector<uint8_t> mask_buf_;
    mutable std::vector<uint8_t> weight_buf_;
    mutable std::vector<uint8_t> visited_buf_;
    mutable std::vector<int> stack_buf_;
};

} // namespace rl_vision
