"""4-Stage Anti-False-Positive Visual Target Detector:
  Stage 1: Central ROI Spatial Gate (switches to local Tracking Window once locked)
  Stage 2: YOLOv8 Team-Color Semantic Gate (`dart_target_blue` / `dart_target_red` from config)
  Stage 3: In-Box Sub-Pixel Green Circular Beacon Localization + Shape Validation
  Stage 4: Multi-Frame Consistency Confirmation (`confirm_frames=2`)
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import json
from pathlib import Path
import numpy as np


class GreenLightDetector:
    def __init__(self, path=_REPO_ROOT / 'configs' / 'green_light_detector.json'):
        self._cfg_path = Path(path).resolve()
        self.config = json.loads(self._cfg_path.read_text(encoding='utf-8'))
        c = self.config
        if type(c['enabled']) is not bool:
            raise ValueError('enabled must be boolean')
        for key in ('green_min', 'green_excess_min', 'green_ratio_min', 'area_min_px', 'area_max_fraction', 'aspect_max', 'fill_min'):
            if not np.isfinite(c[key]) or c[key] < 0:
                raise ValueError(f'invalid {key}')
        if not 0 < c['area_max_fraction'] <= 1 or not 0 < c['fill_min'] <= 1 or c['aspect_max'] < 1 or c['area_min_px'] < 1:
            raise ValueError('invalid blob shape thresholds')

        self._yolo = None
        self._yolo_cfg = dict(c.get('yolo_gate') or {})
        self._roi_cfg = dict(c.get('center_roi') or {})
        self._trk_cfg = dict(c.get('tracking_gate') or {})
        self.reset()

        if self._yolo_cfg.get('enabled', False):
            w_path = Path(self._yolo_cfg.get('weights', ''))
            if not w_path.is_absolute():
                w_path = (self._cfg_path.parent / w_path).resolve()
            if w_path.exists():
                try:
                    from ultralytics import YOLO
                    self._yolo = YOLO(str(w_path))
                except Exception as exc:
                    print(f"[GreenLightDetector] YOLO gate init skipped ({exc}); falling back to blob.", flush=True)
            else:
                print(f"[GreenLightDetector] YOLO weights not found: {w_path}; falling back to blob.", flush=True)

    def reset(self):
        """Reset multi-frame tracking & confirmation state (call at start of each flight)."""
        self._locked = False
        self._yolo_verified = False
        self._last_center = None
        self._confirm_streak = 0
        self._lost_streak = 0

    def _active_search_roi(self, w: int, h: int) -> tuple[int, int, int, int, str]:
        """Stage 1: Return (x0, y0, x1, y1, mode) for current search gate."""
        if self._trk_cfg.get('enabled', True) and self._locked and self._last_center is not None:
            r = float(self._trk_cfg.get('max_jump_px', 140.0))
            cx, cy = self._last_center
            return (
                max(0, int(round(cx - r))),
                max(0, int(round(cy - r))),
                min(w, int(round(cx + r))),
                min(h, int(round(cy + r))),
                'track_window',
            )
        if self._roi_cfg.get('enabled', True):
            x0 = max(0, int(round(float(self._roi_cfg.get('x_min_frac', 0.18)) * w)))
            x1 = min(w, int(round(float(self._roi_cfg.get('x_max_frac', 0.82)) * w)))
            y0 = max(0, int(round(float(self._roi_cfg.get('y_min_frac', 0.12)) * h)))
            y1 = min(h, int(round(float(self._roi_cfg.get('y_max_frac', 0.88)) * h)))
            return (x0, y0, x1, y1, 'center_roi')
        return (0, 0, w, h, 'full_frame')

    def _detect_blob_in_roi(self, rgb, roi_xyxy=None):
        c = self.config
        h, w = rgb.shape[:2]
        if roi_xyxy is not None:
            x0, y0, x1, y1 = roi_xyxy
            x0, y0 = max(0, int(x0)), max(0, int(y0))
            x1, y1 = min(w, int(x1)), min(h, int(y1))
            if x1 <= x0 or y1 <= y0:
                return None
            patch = rgb[y0:y1, x0:x1]
        else:
            x0, y0 = 0, 0
            patch = rgb

        f = patch.astype(np.int16)
        r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        other = np.maximum(r, b)
        mask = (g >= c['green_min']) & (g - other >= c['green_excess_min']) & (g >= c['green_ratio_min'] * other)
        ph, pw = mask.shape
        seen = np.zeros_like(mask)
        candidates = []
        max_area = h * w * c['area_max_fraction']
        for y, x in zip(*np.nonzero(mask)):
            if seen[y, x]:
                continue
            seen[y, x] = True
            stack = [(int(y), int(x))]
            points = []
            while stack:
                yy, xx = stack.pop()
                points.append((yy, xx))
                for ny in range(max(0, yy - 1), min(ph, yy + 2)):
                    for nx in range(max(0, xx - 1), min(pw, xx + 2)):
                        if mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            if not c['area_min_px'] <= len(points) <= max_area:
                continue
            p = np.asarray(points)
            lo = p.min(axis=0)
            hi = p.max(axis=0)
            bh, bw = hi - lo + 1
            if max(bh, bw) / min(bh, bw) > c['aspect_max'] or len(p) / (bh * bw) < c['fill_min']:
                continue
            candidates.append((len(p), p, lo, hi))
        if not candidates:
            return None
        area, p, lo, hi = max(candidates, key=lambda item: item[0])
        cy, cx = p.mean(axis=0)
        return dict(
            detected=True,
            center_px=[float(cx + x0), float(cy + y0)],
            bbox_xyxy=[int(lo[1] + x0), int(lo[0] + y0), int(hi[1] + x0), int(hi[0] + y0)],
            area_px=area,
            radius_px=float(np.sqrt(area / np.pi)),
            shape_reliable=bool(area >= 9),
        )

    def _apply_tracking_gate(self, raw_det, gate_roi, gate_mode):
        """Stage 4: Multi-frame confirmation & temporal continuity gate."""
        missing = {
            'detected': False, 'center_px': None, 'bbox_xyxy': None,
            'area_px': 0, 'radius_px': None,
            'yolo_box_xyxy': None, 'yolo_conf': 0.0, 'yolo_class': None,
            'gate_roi_xyxy': list(gate_roi), 'gate_mode': gate_mode,
        }
        if not self._trk_cfg.get('enabled', True):
            if raw_det is None:
                return missing
            raw_det['gate_roi_xyxy'] = list(gate_roi)
            raw_det['gate_mode'] = gate_mode
            return raw_det

        confirm_n = max(1, int(self._trk_cfg.get('confirm_frames', 2)))
        max_jump = float(self._trk_cfg.get('max_jump_px', 140.0))
        max_lost = max(1, int(self._trk_cfg.get('max_lost_frames', 6)))

        if raw_det is None:
            self._confirm_streak = 0
            if self._locked:
                self._lost_streak += 1
                if self._lost_streak > max_lost:
                    self._locked = False
                    self._yolo_verified = False
                    self._last_center = None
                    self._lost_streak = 0
            return missing

        cx, cy = raw_det['center_px']
        is_yolo = raw_det.get('yolo_box_xyxy') is not None
        switched = False
        if self._locked and is_yolo and (not self._yolo_verified) and self._last_center is not None:
            dist = float(np.hypot(cx - self._last_center[0], cy - self._last_center[1]))
            if dist > max_jump:
                # Dual-track handoff: YOLO-verified true target overrides unverified far-range blob cleanly
                self._last_center = (cx, cy)
                self._yolo_verified = True
                self._lost_streak = 0
                self._confirm_streak = confirm_n
                switched = True
        if not switched:
            if self._last_center is not None:
                dist = float(np.hypot(cx - self._last_center[0], cy - self._last_center[1]))
                if dist <= max_jump:
                    self._confirm_streak += 1
                else:
                    self._confirm_streak = 1
            else:
                self._confirm_streak = 1
            self._last_center = (cx, cy)
            self._lost_streak = 0
            if not self._locked:
                need = 1 if is_yolo else confirm_n
                if self._confirm_streak >= need:
                    self._locked = True
                    if is_yolo:
                        self._yolo_verified = True
                else:
                    missing['pending_confirm'] = True
                    return missing
            elif is_yolo:
                self._yolo_verified = True

        raw_det['gate_roi_xyxy'] = list(gate_roi)
        raw_det['gate_mode'] = gate_mode
        raw_det['yolo_verified'] = self._yolo_verified
        raw_det['target_switched'] = switched
        return raw_det

    def detect(self, rgb):
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError('expected HxWx3 uint8 RGB')
        h, w = rgb.shape[:2]
        gx0, gy0, gx1, gy1, gmode = self._active_search_roi(w, h)
        gate_roi = (gx0, gy0, gx1, gy1)
        if not self.config['enabled']:
            return self._apply_tracking_gate(None, gate_roi, gmode)

        raw_det = None
        if self._yolo is not None:
            ycfg = self._yolo_cfg
            conf_th = float(ycfg.get('conf', 0.25))
            imgsz = int(ycfg.get('imgsz', 640))
            pad = int(ycfg.get('pad_px', 10))
            team = str(ycfg.get('team_color', 'any')).lower()
            allow_cls = {0} if team == 'blue' else ({1} if team == 'red' else {0, 1})

            # Stage 2: Run team-locked YOLOv8 at native scale (preserves trained object scale!)
            # Stage 1: Strictly filter detections to those whose center falls inside `gate_roi`
            res = self._yolo.predict(rgb[:, :, ::-1], imgsz=imgsz, conf=conf_th, verbose=False)[0]
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for idx in np.argsort(-confs):
                    cid = int(clss[idx])
                    if cid not in allow_cls:
                        continue
                    bx = xyxy[idx]
                    bcx = 0.5 * (bx[0] + bx[2])
                    bcy = 0.5 * (bx[1] + bx[3])
                    if not (gx0 <= bcx <= gx1 and gy0 <= bcy <= gy1):
                        continue
                    # Stage 3: In-box sub-pixel green circular beacon localization
                    sub_roi = [bx[0] - pad, bx[1] - pad, bx[2] + pad, bx[3] + pad]
                    blob = self._detect_blob_in_roi(rgb, roi_xyxy=sub_roi)
                    if blob is not None:
                        blob['yolo_box_xyxy'] = [int(round(v)) for v in bx.tolist()]
                        blob['yolo_conf'] = float(confs[idx])
                        blob['yolo_class'] = 'dart_target_blue' if cid == 0 else 'dart_target_red'
                        raw_det = blob
                        break
            if raw_det is None and bool(ycfg.get('fallback_to_blob', False)):
                blob = self._detect_blob_in_roi(rgb, roi_xyxy=gate_roi)
                if blob is not None:
                    blob.update(yolo_box_xyxy=None, yolo_conf=0.0, yolo_class=None)
                    raw_det = blob
        else:
            blob = self._detect_blob_in_roi(rgb, roi_xyxy=gate_roi)
            if blob is not None:
                blob.update(yolo_box_xyxy=None, yolo_conf=0.0, yolo_class=None)
                raw_det = blob

        return self._apply_tracking_gate(raw_det, gate_roi, gmode)


def _draw_rect(image, box, color, thick=2):
    h, w = image.shape[:2]
    x0, y0, x1, y1 = [max(0, min(w - 1, int(box[0]))), max(0, min(h - 1, int(box[1]))),
                      max(0, min(w - 1, int(box[2]))), max(0, min(h - 1, int(box[3])))]
    image[y0:min(h, y0 + thick), x0:x1 + 1] = color
    image[max(0, y1 - thick + 1):y1 + 1, x0:x1 + 1] = color
    image[y0:y1 + 1, x0:min(w, x0 + thick)] = color
    image[y0:y1 + 1, max(0, x1 - thick + 1):x1 + 1] = color


def annotate(rgb, result):
    image = rgb.copy()
    h, w = image.shape[:2]
    # Stage 1: Always draw active spatial gate (gray = center ROI, magenta = locked track window)
    groi = result.get('gate_roi_xyxy')
    if groi is not None:
        gcol = [200, 80, 255] if result.get('gate_mode') == 'track_window' else [90, 120, 90]
        _draw_rect(image, groi, gcol, thick=1)
    if not result['detected']:
        return image
    # Stage 2: Draw YOLO gate box
    ybox = result.get('yolo_box_xyxy')
    if ybox is not None:
        ycol = [0, 220, 255] if result.get('yolo_class') == 'dart_target_blue' else [255, 60, 60]
        _draw_rect(image, ybox, ycol, thick=2)
    # Stage 3: Draw green beacon box + red sub-pixel crosshair
    x0, y0, x1, y1 = result['bbox_xyxy']
    _draw_rect(image, [x0 - 4, y0 - 4, x1 + 4, y1 + 4], [255, 220, 0], thick=2)
    x, y = np.rint(result['center_px']).astype(int)
    image[max(0, y - 5):min(h, y + 6), x] = [255, 0, 0]
    image[y, max(0, x - 5):min(w, x + 6)] = [255, 0, 0]
    return image
