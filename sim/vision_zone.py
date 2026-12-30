"""Centre vision box shared by the RL reward and the camera overlays.

The vision observation gives normalized green-light offsets:
  dx = (u - cx) / (0.5 * width)    (+ = right of optical axis)
  dy = (cy - v) / (0.5 * height)   (+ = above optical axis)
While the green light is detected inside this box the policy receives a single
positive per-step vision reward; while it is detected OUTSIDE the box it
receives a smaller per-step penalty.  The box is centred slightly below the
optical axis (VISION_BOX_CENTER_DY < 0, because dy is positive upward), so the
green light is kept a little below the image centre and the nose points above it
toward the top plate.  Edit the constants here to change the box, its offset or
the rewards.

Two coordinate helpers are provided for drawing:
  sensor_pixel_box(): the box on the board-matched sensor image (front_camera.json
      intrinsics, optionally after the configured centre crop).
  native_pixel_box(): the same angular region projected onto the wide native
      camera view (fovy_deg, e.g. 80 degrees) used by the GC4653 window.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import math

import numpy as np

VISION_BOX_HALF_WIDTH = 0.50
VISION_BOX_HALF_HEIGHT = 0.50
VISION_BOX_CENTER_DY = -0.25   # negative = box shifted DOWN below the optical axis
VISION_REWARD = 1.0             # per 20 ms (50 Hz) control step while detected inside the box
VISION_OUTSIDE_PENALTY = 0.25   # per 20 ms step while detected OUTSIDE the box (reward magnitude 4x)
VISION_BOX_COLOR = (0, 255, 255)


def inside(dx, dy):
    return (abs(float(dx)) <= VISION_BOX_HALF_WIDTH
            and abs(float(dy) - VISION_BOX_CENTER_DY) <= VISION_BOX_HALF_HEIGHT)


def _relative_box(width, height):
    """Fallback when no intrinsics are available: size/offset relative to the image."""
    x0 = width * (0.5 - 0.5 * VISION_BOX_HALF_WIDTH)
    x1 = width * (0.5 + 0.5 * VISION_BOX_HALF_WIDTH)
    y0 = height * (0.5 - 0.5 * (VISION_BOX_CENTER_DY + VISION_BOX_HALF_HEIGHT))
    y1 = height * (0.5 - 0.5 * (VISION_BOX_CENTER_DY - VISION_BOX_HALF_HEIGHT))
    return x0, y0, x1, y1


def sensor_pixel_box(cam_cfg, cropped=True):
    """Box in pixels on the processed sensor image (cropped image by default)."""
    width = float(cam_cfg["width"])
    height = float(cam_cfg["height"])
    sensor = cam_cfg.get("sensor", {})
    if not sensor.get("enabled"):
        return _relative_box(width, height)
    crop_width = int(sensor.get("crop_width", width)) if cropped else int(width)
    left = (int(width) - crop_width) // 2
    cx = float(sensor["cx"])
    cy = float(sensor["cy"])
    center = cy - VISION_BOX_CENTER_DY * 0.5 * height
    x0 = cx - VISION_BOX_HALF_WIDTH * 0.5 * width - left
    x1 = cx + VISION_BOX_HALF_WIDTH * 0.5 * width - left
    y0 = center - VISION_BOX_HALF_HEIGHT * 0.5 * height
    y1 = center + VISION_BOX_HALF_HEIGHT * 0.5 * height
    return x0, y0, x1, y1


def native_pixel_box(cam_cfg, display_width, display_height):
    """Box in pixels on a wide native camera view with the configured fovy_deg."""
    sensor = cam_cfg.get("sensor", {})
    width = float(cam_cfg["width"])
    height = float(cam_cfg["height"])
    if "fx" in sensor and "fy" in sensor:
        half_x_tan = VISION_BOX_HALF_WIDTH * 0.5 * width / float(sensor["fx"])
        half_y_tan = VISION_BOX_HALF_HEIGHT * 0.5 * height / float(sensor["fy"])
    else:  # no intrinsics: treat the native view as the vision view
        half_x_tan = VISION_BOX_HALF_WIDTH * 0.5
        half_y_tan = VISION_BOX_HALF_HEIGHT * 0.5
    t = math.tan(math.radians(float(cam_cfg["fovy_deg"])) / 2.0)
    cx, cy = display_width / 2.0, display_height / 2.0
    x_off = half_x_tan * display_height / (2.0 * t)
    y_off = half_y_tan * display_height / (2.0 * t)
    center_tan = VISION_BOX_CENTER_DY * 0.5 * height / float(sensor.get("fy", 1.0)) if "fy" in sensor else VISION_BOX_CENTER_DY * 0.5 * t
    y_center = cy - center_tan * display_height / (2.0 * t)
    return cx - x_off, y_center - y_off, cx + x_off, y_center + y_off


def draw_box(rgb, box=None, thickness=2, color=None):
    """Return a copy of an HxWx3 uint8 RGB image with the box outlined.

    ``box`` is (x0, y0, x1, y1) in the pixel coordinates of ``rgb``.  When it is
    omitted the relative middle-50% box is used.
    """
    out = rgb.copy()
    height, width = out.shape[:2]
    if box is None:
        box = _relative_box(width, height)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, x1 = sorted((max(0, min(width - 1, x0)), max(0, min(width - 1, x1))))
    y0, y1 = sorted((max(0, min(height - 1, y0)), max(0, min(height - 1, y1))))
    t = max(1, int(thickness))
    rgb_color = np.asarray(color if color is not None else VISION_BOX_COLOR, dtype=np.uint8)
    out[y0:min(height, y0 + t), x0:x1 + 1] = rgb_color
    out[max(0, y1 - t + 1):y1 + 1, x0:x1 + 1] = rgb_color
    out[y0:y1 + 1, x0:min(width, x0 + t)] = rgb_color
    out[y0:y1 + 1, max(0, x1 - t + 1):x1 + 1] = rgb_color
    return out
