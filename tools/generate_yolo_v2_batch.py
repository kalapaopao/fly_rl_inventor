"""Generate RM2027 YOLO v2 batch: 1,500 frames (continuous 1500-4500us exposure + hard distractors)
with automatic 2-class ground-truth labels (0: dart_target_blue, 1: dart_target_red)
and an `inspect/` folder of boxed review images for fast human verification.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
from pathlib import Path
import random
import sys

from PIL import Image, ImageDraw
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.generate_yolo_low_exp_dataset import (
    _apply_low_exp_sensor_fx,
    _build_low_exposure_scene_xml,
    _extract_composite_head_boxes,
    _find_team_led_gids,
    _look_at_quat,
    _set_exposure_us,
    _set_team_color,
)
from tools.augment_yolo_hard_negatives import _paint_distractors


def _draw_review_img(rgb: np.ndarray, labels: list[tuple[int, float, float, float, float]], header: str) -> Image.Image:
    im = Image.fromarray(rgb.copy())
    dr = ImageDraw.Draw(im)
    w, h = im.size
    for cls_id, cx, cy, nw, nh in labels:
        x1 = int(round((cx - 0.5 * nw) * w))
        y1 = int(round((cy - 0.5 * nh) * h))
        x2 = int(round((cx + 0.5 * nw) * w))
        y2 = int(round((cy + 0.5 * nh) * h))
        col = (60, 170, 255) if cls_id == 0 else (255, 80, 80)
        name = "blue_target" if cls_id == 0 else "red_target"
        dr.rectangle([x1, y1, x2, y2], outline=col, width=2)
        dr.text((x1, max(2, y1 - 13)), f"{name} ({x2-x1}x{y2-y1})", fill=col)
    dr.text((12, 10), header, fill=(255, 255, 0))
    return im


def main():
    p = argparse.ArgumentParser(description="Generate 1,500-image v2 YOLO batch (1500-4500us + hard distractors + inspect/)")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "datasets" / "rm2027_yolo_v2"))
    p.add_argument("--count", type=int, default=1500)
    p.add_argument("--inspect-count", type=int, default=120, help="Number of boxed review images saved to inspect/")
    p.add_argument("--seed", type=int, default=202702)
    args = p.parse_args()

    out_root = Path(args.out_dir)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    inspect_dir = out_root / "inspect"
    inspect_dir.mkdir(parents=True, exist_ok=True)
    (out_root / "data.yaml").write_text(
        f"path: {out_root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: dart_target_blue\n  1: dart_target_red\n",
        encoding="utf-8",
    )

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

    w, h = 1088, 720
    renderer = mujoco.Renderer(m, height=h, width=w)
    vis_opt = mujoco.MjvOption()
    vis_opt.geomgroup[:2] = 1
    vis_opt.geomgroup[2:] = 0

    np_rng = np.random.default_rng(args.seed)
    py_rng = random.Random(args.seed)

    n_total = int(args.count)
    inspect_stride = max(1, n_total // max(1, int(args.inspect_count)))
    n_pos = n_clutter = n_neg = n_boxes = 0

    for idx in range(n_total):
        is_blue = (idx % 2 == 0)
        cls_id = 0 if is_blue else 1
        exp_us = int(np_rng.integers(1500, 4501))
        split = "val" if (idx % 100) < 15 else "train"

        # 20% pure hard-negatives, 33% cluttered positives, 47% clean multi-exposure flight frames
        u_cat = idx % 15
        if u_cat < 3:
            # Pure hard-negative (isolated green, broken/upside-down pairs, arena lights)
            bg_lvl = int(round(6 + (exp_us - 1500) / 3000.0 * 28))
            bg = np.clip(np_rng.normal(bg_lvl, 3.0, size=(h, w, 3)), 0, 255).astype(np.uint8)
            bg[: h // 3] = (bg[: h // 3] * 0.45).astype(np.uint8)
            im = _paint_distractors(Image.fromarray(bg), py_rng, avoid_boxes=[], n_lights=py_rng.randint(6, 16), include_broken_pairs=True)
            rgb_final = np.asarray(im)
            labels = []
            tag = f"v2_hardneg_{idx:05d}"
            header = f"HARD_NEG | exp={exp_us}us | boxes=0"
            n_neg += 1
        else:
            _set_exposure_us(m, exp_us)
            _set_team_color(m, team_gids, is_blue=is_blue)
            sx = float(np_rng.uniform(-0.28, 0.28))
            if slider_mid >= 0:
                d.mocap_pos[slider_mid, 0] = slider_x0 + sx
            mujoco.mj_forward(m, d)
            base_plate_pos = d.geom_xpos[base_plate_gid].copy()
            base_green_pos = d.site_xpos[base_green_sid].copy()
            base_green_pos[0] = base_plate_pos[0]

            if np_rng.random() < 0.5:
                tgt = base_green_pos
                dist_des = float(np_rng.uniform(1.5, 13.0))
                frac = max(0.20, min(0.94, 1.0 - dist_des / 24.5))
                cam_pos = (1.0 - frac) * rack_pos + frac * tgt
                cam_pos[0] += float(np_rng.uniform(-1.3, 1.3))
                cam_pos[2] = float(np_rng.uniform(1.3, 4.8))
                aim = tgt + np.array([np_rng.uniform(-0.9, 0.9), 0.0, np_rng.uniform(-0.6, 0.6)])
            else:
                tgt = out_green_pos
                dist_des = float(np_rng.uniform(1.5, 12.5))
                frac = max(0.12, min(0.90, 1.0 - dist_des / 15.2))
                cam_pos = (1.0 - frac) * rack_pos + frac * tgt
                cam_pos[0] += float(np_rng.uniform(-1.1, 1.1))
                cam_pos[2] = float(np_rng.uniform(1.4, 4.5))
                aim = tgt + np.array([np_rng.uniform(-0.8, 0.8), 0.0, np_rng.uniform(-0.5, 0.5)])

            q_cam = _look_at_quat(cam_pos, aim, roll_deg=float(np_rng.uniform(-20.0, 20.0)))
            d.mocap_pos[cam_mid] = cam_pos
            d.mocap_quat[cam_mid] = q_cam
            mujoco.mj_forward(m, d)
            R_cam = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R_cam, q_cam)
            R_cam = R_cam.reshape(3, 3)

            renderer.update_scene(d, camera="yolo_cam", scene_option=vis_opt)
            rgb_clean = renderer.render()
            heads = [("base", base_green_pos, base_plate_pos), ("outpost", out_green_pos, out_plate_pos)]
            raw_labels = _extract_composite_head_boxes(rgb_clean, cam_pos, R_cam, heads, is_blue=is_blue, max_dist_m=12.0, min_box_px=12)
            labels = [(cls_id, cx, cy, bw, bh) for (_, cx, cy, bw, bh) in raw_labels]
            rgb_final = _apply_low_exp_sensor_fx(rgb_clean, np_rng)

            add_clutter = (u_cat < 8)
            if add_clutter:
                avoid = [(int((cx - 0.5 * bw) * w), int((cy - 0.5 * bh) * h),
                          int((cx + 0.5 * bw) * w), int((cy + 0.5 * bh) * h)) for (_, cx, cy, bw, bh) in labels]
                rgb_final = np.asarray(_paint_distractors(Image.fromarray(rgb_final), py_rng, avoid_boxes=avoid,
                                                          n_lights=py_rng.randint(5, 14), include_broken_pairs=True))
                n_clutter += 1
            else:
                n_pos += 1

            n_boxes += len(labels)
            camp = "BLUE" if is_blue else "RED"
            tag = f"v2_{camp.lower()}_{'clutter_' if add_clutter else ''}{idx:05d}"
            header = f"{camp} | {'CLUTTER' if add_clutter else 'CLEAN'} | exp={exp_us}us | dist={np.linalg.norm(tgt - cam_pos):.1f}m | boxes={len(labels)}"

        Image.fromarray(rgb_final).save(str(out_root / "images" / split / f"{tag}.jpg"), quality=92)
        lbl_lines = [f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for (c, cx, cy, bw, bh) in labels]
        (out_root / "labels" / split / f"{tag}.txt").write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")

        if idx % inspect_stride == 0:
            _draw_review_img(rgb_final, labels, header).save(str(inspect_dir / f"{tag}_box.jpg"), quality=92)

        if (idx + 1) % 300 == 0 or (idx + 1) == n_total:
            print(f"[YOLO v2] {idx+1}/{n_total} | clean={n_pos}, clutter={n_clutter}, hardneg={n_neg}, boxes={n_boxes}", flush=True)

    print(f"[DONE] Saved {n_total} frames to {out_root} + {len(list(inspect_dir.glob('*.jpg')))} boxed review images in {inspect_dir}", flush=True)
    renderer.close()


if __name__ == "__main__":
    main()
