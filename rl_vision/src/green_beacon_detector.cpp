#include "rl_vision/green_beacon_detector.hpp"

#include <algorithm>
#include <cmath>

namespace rl_vision {

namespace {
constexpr float kPi = 3.14159265358979323846f;

inline int clamp_int(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}
} // namespace

GreenBeaconDetector::GreenBeaconDetector(const DetectorConfig& cfg) : cfg_(cfg) {}

GreenBeaconDetector::PixelClass GreenBeaconDetector::classify_pixel(
    const ImageView& img, int x, int y, uint8_t& weight_out) const {
    if (img.format == PixelFormat::kNV21 || img.format == PixelFormat::kNV12) {
        const int y_val = img.data0[y * img.stride0 + x];
        if (y_val < cfg_.yuv_y_min) {
            weight_out = 0;
            return kBackground;
        }
        const int uv_row = (y >> 1) * img.stride1;
        const int uv_col = (x & ~1);
        // NV21: interleaved V, U; NV12: interleaved U, V
        const int b0 = img.data1[uv_row + uv_col];
        const int b1 = img.data1[uv_row + uv_col + 1];
        const int u_val = (img.format == PixelFormat::kNV12) ? b0 : b1;
        const int v_val = (img.format == PixelFormat::kNV12) ? b1 : b0;

        const int excess = (128 - u_val) + (128 - v_val);
        if (u_val <= cfg_.yuv_u_max && v_val <= cfg_.yuv_v_max &&
            excess >= cfg_.yuv_chroma_excess_min) {
            const int w = std::min(255, excess * 2 + (y_val >> 2));
            weight_out = static_cast<uint8_t>(std::max(1, w));
            return kGreen;
        }
        if (cfg_.enable_white_core_fusion && y_val >= cfg_.white_core_y_min &&
            u_val <= 145 && v_val <= 145) {
            weight_out = static_cast<uint8_t>(y_val);
            return kWhiteCore;
        }
        weight_out = 0;
        return kBackground;
    }

    if (img.format == PixelFormat::kI420) {
        const int y_val = img.data0[y * img.stride0 + x];
        if (y_val < cfg_.yuv_y_min) {
            weight_out = 0;
            return kBackground;
        }
        const int u_val = img.data1[(y >> 1) * img.stride1 + (x >> 1)];
        const int v_val = img.data2[(y >> 1) * img.stride2 + (x >> 1)];

        const int excess = (128 - u_val) + (128 - v_val);
        if (u_val <= cfg_.yuv_u_max && v_val <= cfg_.yuv_v_max &&
            excess >= cfg_.yuv_chroma_excess_min) {
            const int w = std::min(255, excess * 2 + (y_val >> 2));
            weight_out = static_cast<uint8_t>(std::max(1, w));
            return kGreen;
        }
        if (cfg_.enable_white_core_fusion && y_val >= cfg_.white_core_y_min &&
            u_val <= 145 && v_val <= 145) {
            weight_out = static_cast<uint8_t>(y_val);
            return kWhiteCore;
        }
        weight_out = 0;
        return kBackground;
    }

    // RGB888 or BGR888
    const uint8_t* px = img.data0 + y * img.stride0 + x * 3;
    const int r = (img.format == PixelFormat::kRGB888) ? px[0] : px[2];
    const int g = px[1];
    const int b = (img.format == PixelFormat::kRGB888) ? px[2] : px[0];

    const int other = (r > b) ? r : b;
    const int excess = g - other;
    if (g >= cfg_.rgb_green_min &&
        excess >= cfg_.rgb_green_excess_min &&
        static_cast<float>(g) >= cfg_.rgb_green_ratio_min * static_cast<float>(other)) {
        const int w = std::min(255, excess + (g >> 1));
        weight_out = static_cast<uint8_t>(std::max(1, w));
        return kGreen;
    }

    if (cfg_.enable_white_core_fusion) {
        const int min_c = std::min(r, std::min(g, b));
        if (min_c >= cfg_.white_core_rgb_min && g >= r - 12 && g >= b - 12) {
            weight_out = static_cast<uint8_t>(g);
            return kWhiteCore;
        }
    }

    weight_out = 0;
    return kBackground;
}

DetectionResult GreenBeaconDetector::scan_window(const ImageView& img,
                                                 const RoiWindow& win,
                                                 const SearchPrior& prior,
                                                 bool used_roi) const {
    DetectionResult best{};
    const int s = std::max(1, win.stride);
    const int gw = (win.x1 - win.x0 + s - 1) / s;
    const int gh = (win.y1 - win.y0 + s - 1) / s;
    if (gw <= 0 || gh <= 0) {
        return best;
    }

    const size_t grid_size = static_cast<size_t>(gw) * static_cast<size_t>(gh);
    if (mask_buf_.size() < grid_size) {
        mask_buf_.resize(grid_size);
        weight_buf_.resize(grid_size);
        visited_buf_.resize(grid_size);
    }
    std::fill_n(visited_buf_.data(), grid_size, static_cast<uint8_t>(0));

    // Pass 1: classify pixels in window into compact grid
    int green_count_total = 0;
    for (int gy = 0; gy < gh; ++gy) {
        const int y = win.y0 + gy * s;
        const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(gw);
        for (int gx = 0; gx < gw; ++gx) {
            const int x = win.x0 + gx * s;
            uint8_t w = 0;
            const PixelClass cls = classify_pixel(img, x, y, w);
            mask_buf_[row_off + gx] = static_cast<uint8_t>(cls);
            weight_buf_[row_off + gx] = w;
            if (cls == kGreen) {
                ++green_count_total;
            }
        }
    }

    if (green_count_total < cfg_.halo_min_green_px) {
        return best;
    }

    const float full_area = static_cast<float>(img.width) * static_cast<float>(img.height);
    const float max_area_px = full_area * cfg_.area_max_fraction;
    const int cell_area = s * s;

    float best_score = -1.0f;
    int valid_candidates = 0;

    // Pass 2: 8-connected flood-fill seeded ONLY by kGreen pixels,
    // expanding across kGreen + kWhiteCore (overexposed LED center fusion).
    for (int gy = 0; gy < gh; ++gy) {
        const size_t row_off = static_cast<size_t>(gy) * static_cast<size_t>(gw);
        for (int gx = 0; gx < gw; ++gx) {
            const size_t idx = row_off + gx;
            if (mask_buf_[idx] != kGreen || visited_buf_[idx]) {
                continue;
            }

            stack_buf_.clear();
            stack_buf_.push_back(static_cast<int>(idx));
            visited_buf_[idx] = 1;

            int cells = 0;
            int green_cells = 0;
            int core_cells = 0;
            int min_gx = gx, max_gx = gx;
            int min_gy = gy, max_gy = gy;
            double sum_w = 0.0;
            double sum_wx = 0.0;
            double sum_wy = 0.0;
            double sum_green_w = 0.0;

            while (!stack_buf_.empty()) {
                const int cur = stack_buf_.back();
                stack_buf_.pop_back();
                const int cy = cur / gw;
                const int cx = cur - cy * gw;

                const uint8_t cls = mask_buf_[cur];
                const double w = static_cast<double>(std::max<uint8_t>(1, weight_buf_[cur]));
                const double px_x = static_cast<double>(win.x0 + cx * s);
                const double px_y = static_cast<double>(win.y0 + cy * s);

                ++cells;
                if (cls == kGreen) {
                    ++green_cells;
                    sum_green_w += w;
                } else {
                    ++core_cells;
                }

                sum_w += w;
                sum_wx += w * px_x;
                sum_wy += w * px_y;

                if (cx < min_gx) min_gx = cx;
                if (cx > max_gx) max_gx = cx;
                if (cy < min_gy) min_gy = cy;
                if (cy > max_gy) max_gy = cy;

                if (cells >= cfg_.max_blob_pixels) {
                    continue;
                }

                const int ny0 = (cy > 0) ? (cy - 1) : 0;
                const int ny1 = (cy + 1 < gh) ? (cy + 1) : (gh - 1);
                const int nx0 = (cx > 0) ? (cx - 1) : 0;
                const int nx1 = (cx + 1 < gw) ? (cx + 1) : (gw - 1);
                for (int ny = ny0; ny <= ny1; ++ny) {
                    const size_t nrow = static_cast<size_t>(ny) * static_cast<size_t>(gw);
                    for (int nx = nx0; nx <= nx1; ++nx) {
                        const size_t nidx = nrow + nx;
                        if (!visited_buf_[nidx] && mask_buf_[nidx] != kBackground) {
                            visited_buf_[nidx] = 1;
                            stack_buf_.push_back(static_cast<int>(nidx));
                        }
                    }
                }
            }

            const int area_px = cells * cell_area;
            const int green_px = green_cells * cell_area;
            const int core_px = core_cells * cell_area;

            if (green_px < cfg_.halo_min_green_px) continue;
            if (area_px < cfg_.area_min_px || static_cast<float>(area_px) > max_area_px) continue;

            const int bw_cells = max_gx - min_gx + 1;
            const int bh_cells = max_gy - min_gy + 1;
            const float aspect = static_cast<float>(std::max(bw_cells, bh_cells)) /
                                 static_cast<float>(std::max(1, std::min(bw_cells, bh_cells)));
            if (aspect > cfg_.aspect_max) continue;

            const float fill = static_cast<float>(cells) /
                               static_cast<float>(bw_cells * bh_cells);
            if (fill < cfg_.fill_min) continue;

            // Reject huge saturated blobs with tiny accidental green edge
            if (core_px > 0 && static_cast<float>(green_px) < 0.08f * static_cast<float>(area_px) && green_px < 12) {
                continue;
            }

            ++valid_candidates;

            const float u_c = static_cast<float>(sum_wx / sum_w);
            const float v_c = static_cast<float>(sum_wy / sum_w);
            const float radius_px = std::sqrt(static_cast<float>(area_px) / kPi);

            // Multi-cue candidate quality score:
            //   - area & green intensity
            //   - circularity / compactness (fill near pi/4 ~= 0.785, aspect near 1.0)
            //   - temporal proximity bonus when tracker prior is valid
            const float compact_score = std::min(1.0f, fill / 0.785f) * (1.0f / aspect);
            const float mean_green_w = static_cast<float>(sum_green_w / std::max(1, green_cells));
            const float green_score = std::min(1.0f, mean_green_w / 140.0f);
            const float area_score = std::log2(1.0f + static_cast<float>(area_px));

            float prox_bonus = 1.0f;
            if (prior.valid) {
                const float du = u_c - prior.u_px;
                const float dv = v_c - prior.v_px;
                const float dist = std::sqrt(du * du + dv * dv);
                const float gate = std::max(30.0f, prior.gate_px > 0.0f ? prior.gate_px : cfg_.track_gate_px);
                prox_bonus = 0.35f + 1.65f * std::exp(-0.5f * (dist / gate) * (dist / gate));
            }

            const float score = area_score * (0.45f + 0.35f * compact_score + 0.20f * green_score) * prox_bonus;
            if (score > best_score) {
                best_score = score;
                best.detected = true;
                best.u_px = u_c;
                best.v_px = v_c;
                best.radius_px = radius_px;
                best.area_px = area_px;
                best.green_px = green_px;
                best.core_px = core_px;
                best.bbox.x0 = win.x0 + min_gx * s;
                best.bbox.y0 = win.y0 + min_gy * s;
                best.bbox.x1 = std::min(img.width - 1, win.x0 + max_gx * s + (s - 1));
                best.bbox.y1 = std::min(img.height - 1, win.y0 + max_gy * s + (s - 1));
                best.confidence = std::min(1.0f, 0.5f * compact_score + 0.35f * green_score +
                                                 0.15f * std::min(1.0f, static_cast<float>(area_px) / 25.0f));
                best.shape_reliable = (area_px >= 9);
                best.used_roi = used_roi;
            }
        }
    }

    best.num_candidates = valid_candidates;
    return best;
}

DetectionResult GreenBeaconDetector::detect(const ImageView& img, const SearchPrior& prior) const {
    DetectionResult empty{};
    if (!cfg_.enabled || img.width <= 0 || img.height <= 0 || img.data0 == nullptr) {
        return empty;
    }
    if ((img.format == PixelFormat::kNV21 || img.format == PixelFormat::kNV12) && img.data1 == nullptr) {
        return empty;
    }
    if (img.format == PixelFormat::kI420 && (img.data1 == nullptr || img.data2 == nullptr)) {
        return empty;
    }

    // Active horizontal scan bounds (respects front_camera.json crop_width if set)
    int active_x0 = 0;
    int active_x1 = img.width;
    if (img.crop_width > 0 && img.crop_width < img.width) {
        active_x0 = (img.width - img.crop_width) / 2;
        active_x1 = active_x0 + img.crop_width;
    }

    // Semantic YOLO-gated mode: NEVER scan outside allowed YOLO regions.
    if (prior.gate_active) {
        if (prior.num_gate_regions <= 0) {
            return empty;
        }

        // Fast path: if Kalman tracker is locked, try intersection of Kalman ROI with gate regions first
        if (prior.valid) {
            const int half = std::max(
                cfg_.roi_min_half_size_px,
                static_cast<int>(std::ceil(cfg_.roi_radius_scale * std::max(prior.radius_px, 4.0f))));
            const int rx0 = clamp_int(static_cast<int>(std::floor(prior.u_px)) - half, active_x0, active_x1 - 1);
            const int ry0 = clamp_int(static_cast<int>(std::floor(prior.v_px)) - half, 0, img.height - 1);
            const int rx1 = clamp_int(static_cast<int>(std::ceil(prior.u_px)) + half + 1, rx0 + 1, active_x1);
            const int ry1 = clamp_int(static_cast<int>(std::ceil(prior.v_px)) + half + 1, ry0 + 1, img.height);

            for (int i = 0; i < prior.num_gate_regions && i < SearchPrior::kMaxGateRegions; ++i) {
                const BBox& g = prior.gate_regions[static_cast<size_t>(i)];
                const int ix0 = std::max(rx0, clamp_int(g.x0, active_x0, active_x1 - 1));
                const int iy0 = std::max(ry0, clamp_int(g.y0, 0, img.height - 1));
                const int ix1 = std::min(rx1, clamp_int(g.x1 + 1, active_x0 + 1, active_x1));
                const int iy1 = std::min(ry1, clamp_int(g.y1 + 1, 1, img.height));
                if (ix1 > ix0 && iy1 > iy0) {
                    RoiWindow win{ix0, iy0, ix1, iy1, 1};
                    DetectionResult res = scan_window(img, win, prior, true);
                    if (res.detected) {
                        res.used_yolo_gate = true;
                        return res;
                    }
                }
            }
        }

        // Fallback: scan each YOLO gate region (stride=1 for small/medium boxes, coarse+refine for huge boxes)
        DetectionResult best_gated{};
        int total_candidates = 0;
        for (int i = 0; i < prior.num_gate_regions && i < SearchPrior::kMaxGateRegions; ++i) {
            const BBox& g = prior.gate_regions[static_cast<size_t>(i)];
            const int gx0 = clamp_int(g.x0, active_x0, active_x1 - 1);
            const int gy0 = clamp_int(g.y0, 0, img.height - 1);
            const int gx1 = clamp_int(g.x1 + 1, gx0 + 1, active_x1);
            const int gy1 = clamp_int(g.y1 + 1, gy0 + 1, img.height);
            const int pixels = (gx1 - gx0) * (gy1 - gy0);
            const int stride = (pixels > 160000) ? std::max(1, cfg_.full_frame_stride) : 1;

            RoiWindow win{gx0, gy0, gx1, gy1, stride};
            DetectionResult cand = scan_window(img, win, prior, false);
            if (cand.detected && stride > 1) {
                const int pad = std::max(16, static_cast<int>(std::ceil(cand.radius_px * 1.5f)));
                RoiWindow refine{};
                refine.x0 = clamp_int(cand.bbox.x0 - pad, gx0, gx1 - 1);
                refine.y0 = clamp_int(cand.bbox.y0 - pad, gy0, gy1 - 1);
                refine.x1 = clamp_int(cand.bbox.x1 + pad + 1, refine.x0 + 1, gx1);
                refine.y1 = clamp_int(cand.bbox.y1 + pad + 1, refine.y0 + 1, gy1);
                refine.stride = 1;
                DetectionResult fine = scan_window(img, refine, prior, false);
                if (fine.detected) cand = fine;
            }
            total_candidates += cand.num_candidates;
            if (cand.detected && (!best_gated.detected || cand.confidence > best_gated.confidence)) {
                best_gated = cand;
            }
        }
        best_gated.used_yolo_gate = true;
        best_gated.num_candidates = total_candidates;
        return best_gated;
    }

    // Stage 1 (non-gated traditional mode): Fast stride=1 ROI search around Kalman prediction when locked
    if (prior.valid) {
        const int half = std::max(
            cfg_.roi_min_half_size_px,
            static_cast<int>(std::ceil(cfg_.roi_radius_scale * std::max(prior.radius_px, 4.0f))));
        RoiWindow roi{};
        roi.x0 = clamp_int(static_cast<int>(std::floor(prior.u_px)) - half, active_x0, active_x1 - 1);
        roi.y0 = clamp_int(static_cast<int>(std::floor(prior.v_px)) - half, 0, img.height - 1);
        roi.x1 = clamp_int(static_cast<int>(std::ceil(prior.u_px)) + half + 1, roi.x0 + 1, active_x1);
        roi.y1 = clamp_int(static_cast<int>(std::ceil(prior.v_px)) + half + 1, roi.y0 + 1, img.height);
        roi.stride = 1;

        DetectionResult res = scan_window(img, roi, prior, true);
        if (res.detected) {
            return res;
        }
    }

    // Stage 2: Full-frame scan (coarse stride for speed, followed by stride=1 refinement)
    RoiWindow full{};
    full.x0 = active_x0;
    full.y0 = 0;
    full.x1 = active_x1;
    full.y1 = img.height;
    full.stride = std::max(1, cfg_.full_frame_stride);

    DetectionResult coarse = scan_window(img, full, prior, false);
    if (!coarse.detected || full.stride == 1) {
        return coarse;
    }

    // Refine coarse detection at stride=1 around its bounding box for exact sub-pixel centroid & radius
    const int pad = std::max(16, static_cast<int>(std::ceil(coarse.radius_px * 1.5f)));
    RoiWindow refine{};
    refine.x0 = clamp_int(coarse.bbox.x0 - pad, active_x0, active_x1 - 1);
    refine.y0 = clamp_int(coarse.bbox.y0 - pad, 0, img.height - 1);
    refine.x1 = clamp_int(coarse.bbox.x1 + pad + 1, refine.x0 + 1, active_x1);
    refine.y1 = clamp_int(coarse.bbox.y1 + pad + 1, refine.y0 + 1, img.height);
    refine.stride = 1;

    DetectionResult fine = scan_window(img, refine, prior, false);
    return fine.detected ? fine : coarse;
}

} // namespace rl_vision
