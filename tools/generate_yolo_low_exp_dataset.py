"""Generate 1500us low-exposure synthetic YOLO dataset (1 composite class: dart_target).

Class 0: dart_target
  - Encloses the complete dart-detection head constellation:
    [green circular beacon (bottom) + 2 symmetric top-plate red/blue LED strips (top)].
  - Excludes lower body/armor LED strips (which stay glowing as realistic in-scene distractors!).
  - Distance & clarity gated: ONLY labels targets that are clearly visible (dist <= 14m,
    box >= 14px, green LED visible inside head ROI). Too-far tiny specks are NOT labeled.
  - Covers BOTH Blue-team and Red-team LED colors in a single unified dataset.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import math
from pathlib import Path
import re
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFilter
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import dart_base_scene as scene


def _build_low_exposure_scene_xml(exposure_scale: float = 1.0) -> str:
    with tempfile.TemporaryDirectory(prefix="yolo_lowexp_") as tmp:
        dart = scene.write_patched_dart(str(Path(tmp) / "dart.xml"))
        xml = scene.build_settling_scene_xml(dart)
    amb = 0.015 * exposure_scale
    dif = 0.030 * exposure_scale
    spc = 0.005 * exposure_scale
    xml = re.sub(
        r'<headlight[^>]*/>',
        f'<headlight ambient="{amb:.4f} {amb:.4f} {amb:.4f}" diffuse="{dif:.4f} {dif:.4f} {dif:.4f}" specular="{spc:.4f} {spc:.4f} {spc:.4f}"/>',
        xml,
    )
    xml = re.sub(
        r'<light name="sun"[^>]*/>',
        f'<light name="sun" pos="3 2 8" dir="-0.25 -0.35 -1" directional="true" castshadow="false" '
        f'diffuse="{dif*1.2:.4f} {dif*1.2:.4f} {dif*1.2:.4f}" specular="{spc:.4f} {spc:.4f} {spc:.4f}"/>',
        xml,
    )
    xml = re.sub(r'emission="[0-9.]+"', 'emission="1.15"', xml)
    xml = re.sub(r'rgb1="[^"]*"\s+rgb2="[^"]*"', 'rgb1="0.01 0.01 0.015" rgb2="0.005 0.005 0.008"', xml)
    cam_xml = (
        '    <body name="yolo_cam_body" mocap="true" pos="-6.6 0.0 2.0">\n'
        '      <camera name="yolo_cam" mode="fixed" fovy="80" pos="0 0 0" quat="1 0 0 0"/>\n'
        '    </body>\n'
    )
    xml = xml.replace("  </worldbody>", cam_xml + "  </worldbody>", 1)
    if "<global" in xml:
        xml = re.sub(r'<global[^>]*/>', '<global offwidth="1280" offheight="720"/>', xml)
    else:
        xml = xml.replace("<visual>", '<visual>\n    <global offwidth="1280" offheight="720"/>', 1)
    return xml


def _look_at_quat(cam_pos: np.ndarray, target_pos: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    fwd = target_pos - cam_pos
    fwd = fwd / max(1e-6, np.linalg.norm(fwd))
    up_ref = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up_ref)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= max(1e-6, np.linalg.norm(up))
    if abs(roll_deg) > 1e-6:
        r = math.radians(roll_deg)
        c, s = math.cos(r), math.sin(r)
        right, up = c * right + s * up, -s * right + c * up
    R = np.column_stack([right, up, -fwd])
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def _find_team_led_gids(m: mujoco.MjModel) -> list[int]:
    gids = []
    for g in range(m.ngeom):
        gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if gn.startswith(("field_base_slider_color_", "field_base_static_color_", "field_outpost_color_")):
            mid = int(m.geom_matid[g])
            rgba = m.mat_rgba[mid] if mid >= 0 else m.geom_rgba[g]
            if (rgba[2] > 0.7 and rgba[0] < 0.35 and rgba[1] < 0.65) or (rgba[0] > 0.7 and rgba[1] < 0.25 and rgba[2] < 0.25):
                gids.append(g)
    return gids


def _set_exposure_us(m: mujoco.MjModel, exposure_us: int):
    """Adjust scene ambient/sun lighting live to simulate 1500/2500/3500/4500 us exposure."""
    # Scale background/housing brightness proportionally to exposure_us (1500us -> 1.0x, 4500us -> 3.0x)
    s = float(exposure_us) / 1500.0
    m.vis.headlight.ambient[:] = [0.015 * s, 0.015 * s, 0.016 * s]
    m.vis.headlight.diffuse[:] = [0.032 * s, 0.032 * s, 0.034 * s]
    m.vis.headlight.specular[:] = [0.005 * s, 0.005 * s, 0.005 * s]
    if m.nlight > 0:
        m.light_diffuse[0, :] = [0.040 * s, 0.040 * s, 0.042 * s]
        m.light_specular[0, :] = [0.006 * s, 0.006 * s, 0.006 * s]


def _set_team_color(m: mujoco.MjModel, gids: list[int], is_blue: bool):
    # Pure saturated high-brightness blue/red (R/G/B never clip all 3 channels to white!)
    col = np.array([0.00, 0.18, 1.00, 1.0], dtype=np.float32) if is_blue else np.array([1.00, 0.03, 0.03, 1.0], dtype=np.float32)
    for g in gids:
        mid = int(m.geom_matid[g])
        if mid >= 0:
            m.mat_rgba[mid] = col
            m.mat_emission[mid] = 1.25
        else:
            m.geom_rgba[g] = col


def _project_point(p_w: np.ndarray, cam_pos: np.ndarray, R_cam: np.ndarray, w: int, h: int, fovy_deg: float = 80.0):
    rel = R_cam.T @ (p_w - cam_pos)
    depth = -rel[2]
    if depth <= 0.25:
        return None
    fy = 0.5 * h / math.tan(math.radians(fovy_deg) * 0.5)
    fx = fy
    u = 0.5 * w + fx * (rel[0] / depth)
    v = 0.5 * h - fy * (rel[1] / depth)
    return float(u), float(v), float(depth)


def _extract_composite_head_boxes(
    rgb_clean: np.ndarray,
    cam_pos: np.ndarray,
    R_cam: np.ndarray,
    heads: list[tuple[str, np.ndarray, np.ndarray]],
    is_blue: bool,
    max_dist_m: float = 14.0,
    min_box_px: int = 16,
) -> list[tuple[int, float, float, float, float]]:
    """Project each dart-detection head (green circle + 2 top strips), gate by clarity, and tighten to glowing LEDs."""
    h, w, _ = rgb_clean.shape
    r = rgb_clean[:, :, 0].astype(np.int16)
    g = rgb_clean[:, :, 1].astype(np.int16)
    b = rgb_clean[:, :, 2].astype(np.int16)

    g_mask = (g >= 55) & ((g - np.maximum(r, b)) >= 25)
    if is_blue:
        t_mask = (b >= 55) & ((b - r) >= 25)
    else:
        t_mask = (r >= 55) & ((r - np.maximum(g, b)) >= 25)
    led_mask = g_mask | t_mask

    labels: list[tuple[int, float, float, float, float]] = []
    for _name, green_pos, plate_pos in heads:
        dist = float(np.linalg.norm(green_pos - cam_pos))
        if dist > max_dist_m or dist < 0.8:
            continue
        # 3D bounding corners of the dart-detection head (green circle below + 2 top-plate strips above)
        # Strictly above the lower body/armor strips so only the scoring head is enclosed!
        cx_w = float(plate_pos[0])
        cy_g = float(green_pos[1])
        cy_p = float(plate_pos[1])
        cz_g = float(green_pos[2])
        cz_p = float(plate_pos[2])
        xs = [cx_w - 0.115, cx_w + 0.115]
        ys = [cy_g - 0.03, cy_p + 0.08]
        zs = [cz_g - 0.055, cz_p + 0.055]
        pts_2d = []
        for xx in xs:
            for yy in ys:
                for zz in zs:
                    pr = _project_point(np.array([xx, yy, zz]), cam_pos, R_cam, w, h)
                    if pr is not None:
                        pts_2d.append(pr)
        if len(pts_2d) < 4:
            continue
        us = [p[0] for p in pts_2d]
        vs = [p[1] for p in pts_2d]
        rx1 = max(0, int(math.floor(min(us))) - 4)
        ry1 = max(0, int(math.floor(min(vs))) - 4)
        rx2 = min(w - 1, int(math.ceil(max(us))) + 4)
        ry2 = min(h - 1, int(math.ceil(max(vs))) + 4)
        if rx2 <= rx1 or ry2 <= ry1:
            continue

        # Must actually see the glowing green beacon inside this ROI
        roi_g = g_mask[ry1:ry2 + 1, rx1:rx2 + 1]
        if int(roi_g.sum()) < 4:
            continue
        # Tighten box around all glowing LEDs (green circle + top red/blue strips) inside the head ROI
        roi_all = led_mask[ry1:ry2 + 1, rx1:rx2 + 1]
        ly, lx = np.nonzero(roi_all)
        if lx.size < 4:
            continue
        x1 = max(0, rx1 + int(lx.min()) - 4)
        y1 = max(0, ry1 + int(ly.min()) - 4)
        x2 = min(w - 1, rx1 + int(lx.max()) + 4)
        y2 = min(h - 1, ry1 + int(ly.max()) + 4)
        bw = x2 - x1
        bh = y2 - y1
        # Clarity gate: skip tiny far-away specks where head features aren't clear
        if max(bw, bh) < min_box_px:
            continue
        labels.append((0, (0.5 * (x1 + x2)) / w, (0.5 * (y1 + y2)) / h, bw / w, bh / h))
    return labels


def _apply_low_exp_sensor_fx(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = rgb.astype(np.float32)
    # Subtle color-preserving optical LED bloom
    bright = np.clip(img - 130.0, 0.0, 255.0).astype(np.uint8)
    if bright.max() > 10:
        halo = np.asarray(Image.fromarray(bright).filter(ImageFilter.GaussianBlur(radius=1.5)), dtype=np.float32)
        img = img + halo * float(rng.uniform(0.20, 0.40))
    gain = float(rng.uniform(0.90, 1.15))
    img = img * gain
    sigma = float(rng.uniform(1.0, 3.0))
    img += rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    img = np.clip(img, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.35:
        img = np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=0.55)))
    return img


def _draw_yolo_overlay(rgb: np.ndarray, labels: list[tuple[int, float, float, float, float]], title: str) -> np.ndarray:
    im = Image.fromarray(rgb.copy())
    dr = ImageDraw.Draw(im)
    w, h = im.size
    for _cls, cx, cy, nw, nh in labels:
        x1 = int(round((cx - 0.5 * nw) * w))
        y1 = int(round((cy - 0.5 * nh) * h))
        x2 = int(round((cx + 0.5 * nw) * w))
        y2 = int(round((cy + 0.5 * nh) * h))
        dr.rectangle([x1, y1, x2, y2], outline=(0, 255, 140), width=2)
        dr.text((x1, max(2, y1 - 13)), f"dart_target ({x2-x1}x{y2-y1}px)", fill=(0, 255, 140))
    dr.text((12, 10), f"{title} | boxes={len(labels)}", fill=(255, 255, 0))
    return np.asarray(im)


def main():
    p = argparse.ArgumentParser(description="Generate 1500us low-exposure YOLO dataset (1 class: dart_target, Red+Blue)")
    p.add_argument("--preview", type=int, default=0, help="Render N preview samples (5 Blue + 5 Red if N=10)")
    p.add_argument("--preview-dir", type=str, default=str(ROOT / "runs" / "yolo_preview_10"))
    p.add_argument("--out-dir", type=str, default=str(ROOT / "datasets" / "rm2027_yolo"))
    p.add_argument("--count", type=int, default=2500, help="Total synthetic frames to generate when --preview 0")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--max-dist-m", type=float, default=12.0, help="Only label clearly visible targets within this distance")
    p.add_argument("--min-box-px", type=int, default=12, help="Minimum box side length in pixels to label")
    p.add_argument("--width", type=int, default=1088)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    xml = _build_low_exposure_scene_xml(exposure_scale=1.0)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    team_gids = _find_team_led_gids(m)
    cam_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "yolo_cam_body")
    cam_mid = int(m.body_mocapid[cam_bid])
    slider_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "field_base_slider")
    slider_mid = int(m.body_mocapid[slider_bid]) if slider_bid >= 0 else -1
    slider_x0 = float(m.body_pos[slider_bid, 0]) if slider_bid >= 0 else 0.0

    base_green_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "base_green_light_center")
    base_plate_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "base_landing_plate")
    out_green_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "outpost_green_light")
    out_plate_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "outpost_landing_plate")

    rack_pos = np.array([-6.674, 0.0, 0.70], dtype=np.float64)
    out_green_pos = d.site_xpos[out_green_sid].copy()
    out_plate_pos = d.geom_xpos[out_plate_gid].copy()

    renderer = mujoco.Renderer(m, height=args.height, width=args.width)
    vis_opt = mujoco.MjvOption()
    vis_opt.geomgroup[:2] = 1
    vis_opt.geomgroup[2:] = 0
    rng = np.random.default_rng(args.seed)

    if args.preview > 0:
        out_p = Path(args.preview_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        # 10 diverse samples: 5 BLUE + 5 RED (close/mid/far-clarity-cutoff, Base + Outpost, ±28cm slider)
        presets = [
            ("01_BLUE_base_close_3.0m_sliderR", True,  "base",    0.88, +0.22, 2.6,  3.0),
            ("02_BLUE_base_mid_7.5m_sliderL",   True,  "base",    0.70, -0.24, 3.6, -2.5),
            ("03_BLUE_base_far_16m_nolabel",    True,  "base",    0.34, +0.10, 3.5,  1.0),
            ("04_BLUE_outpost_close_2.8m",      True,  "outpost", 0.82, -0.15, 2.5,  2.5),
            ("05_BLUE_outpost_mid_7.0m",        True,  "outpost", 0.54, +0.18, 3.2, -3.0),
            ("06_RED_base_close_2.8m_sliderL",  False, "base",    0.89, -0.25, 2.5, -3.5),
            ("07_RED_base_mid_8.5m_sliderR",    False, "base",    0.66, +0.20, 3.8,  2.0),
            ("08_RED_base_close_4.5m_center",   False, "base",    0.82,  0.00, 3.0, -1.5),
            ("09_RED_outpost_close_2.6m",       False, "outpost", 0.83, +0.12, 2.4,  4.0),
            ("10_RED_outpost_mid_6.5m",         False, "outpost", 0.58, -0.20, 3.1, -2.0),
        ]
        for idx in range(min(args.preview, len(presets))):
            name, is_blue, tgt_kind, frac, sx, z_arc, roll_deg = presets[idx]
            _set_team_color(m, team_gids, is_blue=is_blue)
            if slider_mid >= 0:
                d.mocap_pos[slider_mid, 0] = slider_x0 + sx
            mujoco.mj_forward(m, d)
            base_plate_pos = d.geom_xpos[base_plate_gid].copy()
            base_green_pos = d.site_xpos[base_green_sid].copy()
            base_green_pos[0] = base_plate_pos[0]  # follow live field_base_slider X offset!
            tgt = base_green_pos if tgt_kind == "base" else out_green_pos
            cam_pos = (1.0 - frac) * rack_pos + frac * tgt
            cam_pos[2] = z_arc
            aim = tgt + np.array([rng.uniform(-0.25, 0.25), 0.0, rng.uniform(-0.15, 0.15)])
            q_cam = _look_at_quat(cam_pos, aim, roll_deg=roll_deg)
            d.mocap_pos[cam_mid] = cam_pos
            d.mocap_quat[cam_mid] = q_cam
            mujoco.mj_forward(m, d)

            R_cam = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R_cam, q_cam)
            R_cam = R_cam.reshape(3, 3)

            renderer.update_scene(d, camera="yolo_cam", scene_option=vis_opt)
            rgb_clean = renderer.render()
            heads = [("base", base_green_pos, base_plate_pos), ("outpost", out_green_pos, out_plate_pos)]
            labels = _extract_composite_head_boxes(
                rgb_clean, cam_pos, R_cam, heads, is_blue=is_blue,
                max_dist_m=args.max_dist_m, min_box_px=args.min_box_px,
            )
            rgb_fx = _apply_low_exp_sensor_fx(rgb_clean, rng)
            vis = _draw_yolo_overlay(rgb_fx, labels, f"1500us | {name}")
            Image.fromarray(rgb_fx).save(str(out_p / f"{name}_raw.jpg"), quality=92)
            Image.fromarray(vis).save(str(out_p / f"{name}_vis.jpg"), quality=92)
            print(f"Saved {name}: dist={np.linalg.norm(tgt - cam_pos):.1f}m | boxes={len(labels)}")
        renderer.close()
        return

    # Full synthetic YOLO dataset generation (50% Blue + 50% Red, Base ±28cm slider + Outpost + hard negatives)
    out_root = Path(args.out_dir)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out_root / "real" / "images").mkdir(parents=True, exist_ok=True)
    (out_root / "real" / "labels").mkdir(parents=True, exist_ok=True)
    yaml_txt = (
        f"path: {out_root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: dart_target\n"
    )
    (out_root / "data.yaml").write_text(yaml_txt, encoding="utf-8")

    n_total = int(args.count)
    n_pos = 0
    n_neg = 0
    n_boxes = 0
    exp_levels = (1500, 2500, 3500, 4500)
    for idx in range(n_total):
        is_blue = (idx % 2 == 0)
        exp_us = exp_levels[(idx // 2) % len(exp_levels)]
        _set_exposure_us(m, exp_us)
        _set_team_color(m, team_gids, is_blue=is_blue)
        sx = float(rng.uniform(-0.28, 0.28))
        if slider_mid >= 0:
            d.mocap_pos[slider_mid, 0] = slider_x0 + sx
        mujoco.mj_forward(m, d)
        base_plate_pos = d.geom_xpos[base_plate_gid].copy()
        base_green_pos = d.site_xpos[base_green_sid].copy()
        base_green_pos[0] = base_plate_pos[0]

        u_mode = rng.random()
        if u_mode < 0.45:
            # Base flight corridor (dist 1.5m .. 13.5m, including close dive & mid-range)
            tgt = base_green_pos
            dist_des = float(rng.uniform(1.6, 13.5))
            frac = max(0.20, min(0.94, 1.0 - dist_des / 24.5))
            cam_pos = (1.0 - frac) * rack_pos + frac * tgt
            cam_pos[0] += float(rng.uniform(-1.2, 1.2))
            cam_pos[2] = float(rng.uniform(1.4, 4.6))
            aim = tgt + np.array([rng.uniform(-0.9, 0.9), 0.0, rng.uniform(-0.6, 0.6)])
        elif u_mode < 0.90:
            # Outpost flight corridor (dist 1.5m .. 13.0m)
            tgt = out_green_pos
            dist_des = float(rng.uniform(1.6, 13.0))
            frac = max(0.12, min(0.90, 1.0 - dist_des / 15.2))
            cam_pos = (1.0 - frac) * rack_pos + frac * tgt
            cam_pos[0] += float(rng.uniform(-1.0, 1.0))
            cam_pos[2] = float(rng.uniform(1.5, 4.4))
            aim = tgt + np.array([rng.uniform(-0.8, 0.8), 0.0, rng.uniform(-0.5, 0.5)])
        else:
            # 10% hard negatives: looking away / sky / floor / only lower body armor strips
            tgt = base_green_pos if rng.random() < 0.5 else out_green_pos
            cam_pos = tgt + np.array([rng.uniform(-4.0, 4.0), rng.uniform(-12.0, -2.5), rng.uniform(0.8, 4.5)])
            aim = cam_pos + np.array([rng.uniform(-3.0, 3.0), rng.uniform(2.0, 8.0), rng.uniform(-2.5, 2.5)])

        roll_deg = float(rng.uniform(-18.0, 18.0))
        q_cam = _look_at_quat(cam_pos, aim, roll_deg=roll_deg)
        d.mocap_pos[cam_mid] = cam_pos
        d.mocap_quat[cam_mid] = q_cam
        mujoco.mj_forward(m, d)

        R_cam = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_cam, q_cam)
        R_cam = R_cam.reshape(3, 3)

        renderer.update_scene(d, camera="yolo_cam", scene_option=vis_opt)
        rgb_clean = renderer.render()
        heads = [("base", base_green_pos, base_plate_pos), ("outpost", out_green_pos, out_plate_pos)]
        labels = _extract_composite_head_boxes(
            rgb_clean, cam_pos, R_cam, heads, is_blue=is_blue,
            max_dist_m=args.max_dist_m, min_box_px=args.min_box_px,
        )
        rgb_fx = _apply_low_exp_sensor_fx(rgb_clean, rng)

        split = "val" if (idx % 100) < int(round(args.val_ratio * 100)) else "train"
        camp = "blue" if is_blue else "red"
        stem = f"sim_{camp}_{idx:05d}"
        Image.fromarray(rgb_fx).save(str(out_root / "images" / split / f"{stem}.jpg"), quality=92)
        lbl_lines = [f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for (c, cx, cy, bw, bh) in labels]
        (out_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")

        if labels:
            n_pos += 1
            n_boxes += len(labels)
        else:
            n_neg += 1
        if (idx + 1) % 250 == 0 or (idx + 1) == n_total:
            print(f"[YOLO Dataset] {idx+1}/{n_total} | pos={n_pos}, neg={n_neg}, total_boxes={n_boxes}", flush=True)

    print(f"[DONE] Saved {n_total} images to {out_root} (pos={n_pos}, neg={n_neg}, boxes={n_boxes})", flush=True)
    renderer.close()


if __name__ == "__main__":
    main()
