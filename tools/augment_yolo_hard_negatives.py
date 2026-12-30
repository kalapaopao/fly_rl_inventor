"""Upgrade rm2027_yolo to 2 classes (0: dart_target_blue, 1: dart_target_red)
and synthesize 800 hard-negative + cluttered-distractor frames (1088x720).

Distractor types:
  1) 300 pure hard-negative frames (empty label):
     - Isolated green circles (no top strips)
     - Broken/upside-down/misaligned green circle + red/blue strips
     - Arena crowd/screen/armor/referee glowing red, blue, green, white LEDs & bars
  2) 500 cluttered-positive frames (real sim_blue/sim_red frames with random
     arena light distractors & opposite-color bars pasted OUTSIDE true target boxes).
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFilter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DS_ROOT = ROOT / "datasets" / "rm2027_yolo"


def _upgrade_existing_labels_to_2_classes():
    """Map sim_blue_*.txt -> class 0 (dart_target_blue), sim_red_*.txt -> class 1 (dart_target_red)."""
    n_blue = 0
    n_red = 0
    for split in ("train", "val"):
        lbl_dir = DS_ROOT / "labels" / split
        for p in sorted(lbl_dir.glob("sim_*.txt")):
            txt = p.read_text(encoding="utf-8").strip()
            if not txt:
                continue
            is_red = p.name.startswith("sim_red_")
            new_cls = "1" if is_red else "0"
            out_lines = []
            for line in txt.splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    parts[0] = new_cls
                    out_lines.append(" ".join(parts))
            p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            if is_red:
                n_red += 1
            else:
                n_blue += 1
    yaml_txt = (
        f"path: {DS_ROOT.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: dart_target_blue\n"
        "  1: dart_target_red\n"
    )
    (DS_ROOT / "data.yaml").write_text(yaml_txt, encoding="utf-8")
    print(f"[2-Class Upgrade] Updated {n_blue} blue + {n_red} red positive label files & data.yaml", flush=True)


def _draw_glow_circle(draw_layer: ImageDraw.ImageDraw, cx: int, cy: int, r: int, color: tuple[int, int, int]):
    draw_layer.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)


def _draw_glow_bar(draw_layer: ImageDraw.ImageDraw, cx: int, cy: int, bw: int, bh: int, color: tuple[int, int, int]):
    draw_layer.rectangle([cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2], fill=color)


def _paint_distractors(base_img: Image.Image, rng: random.Random, avoid_boxes: list[tuple[int, int, int, int]],
                       n_lights: int = 8, include_broken_pairs: bool = True) -> Image.Image:
    """Overlay realistic glowing arena LEDs, armor bars, and broken green+strip pairs outside avoid_boxes."""
    w, h = base_img.size
    led_layer = Image.new("RGB", (w, h), (0, 0, 0))
    dr = ImageDraw.Draw(led_layer)

    def _safe_xy(margin: int = 40):
        for _ in range(20):
            x = rng.randint(margin, w - margin)
            y = rng.randint(margin, h - margin)
            ok = True
            for (x1, y1, x2, y2) in avoid_boxes:
                if (x1 - 55) <= x <= (x2 + 55) and (y1 - 55) <= y <= (y2 + 55):
                    ok = False
                    break
            if ok:
                return x, y
        return None

    palette_bars = [
        (255, 18, 18),   # red armor / referee strip
        (18, 70, 255),   # blue armor / referee strip
        (235, 240, 255), # white arena / screen light
        (255, 180, 30),  # yellow/amber arena light
        (20, 245, 35),   # isolated green light
    ]

    # 1. Broken/decoy green+strip pairs (isolated green, upside-down strips, or far-separated strips)
    if include_broken_pairs:
        for _ in range(rng.randint(1, 3)):
            pt = _safe_xy(60)
            if pt is None:
                continue
            gx, gy = pt
            r = rng.randint(3, 12)
            _draw_glow_circle(dr, gx, gy, r, (20, rng.randint(200, 255), 25))
            mode = rng.choice(["isolated", "upside_down", "side_only", "single_bar_far"])
            col = rng.choice([(255, 20, 20), (20, 75, 255)])
            if mode == "upside_down":
                # Strips BELOW green circle (invalid geometry!)
                _draw_glow_bar(dr, gx - r * 2, gy + r * 3, max(2, r // 2), max(6, r * 2), col)
                _draw_glow_bar(dr, gx + r * 2, gy + r * 3, max(2, r // 2), max(6, r * 2), col)
            elif mode == "side_only":
                _draw_glow_bar(dr, gx + rng.choice([-1, 1]) * (r * 4 + 12), gy, max(3, r), max(8, r * 2), col)
            elif mode == "single_bar_far":
                _draw_glow_bar(dr, gx + rng.randint(-60, 60), gy - rng.randint(45, 95), max(3, r // 2), max(10, r * 3), col)

    # 2. Random arena crowd lights, screen strips, robot armor bars
    for _ in range(n_lights):
        pt = _safe_xy(30)
        if pt is None:
            continue
        x, y = pt
        col = rng.choice(palette_bars)
        kind = rng.choice(["bar_h", "bar_v", "dot", "cluster"])
        if kind == "bar_h":
            _draw_glow_bar(dr, x, y, rng.randint(14, 70), rng.randint(2, 7), col)
        elif kind == "bar_v":
            _draw_glow_bar(dr, x, y, rng.randint(2, 7), rng.randint(14, 65), col)
        elif kind == "dot":
            _draw_glow_circle(dr, x, y, rng.randint(2, 9), col)
        else:
            for _k in range(rng.randint(3, 6)):
                _draw_glow_circle(dr, x + rng.randint(-25, 25), y + rng.randint(-12, 12), rng.randint(2, 5), col)

    # Soft optical bloom on the distractor layer and additive blend
    bloom = led_layer.filter(ImageFilter.GaussianBlur(radius=rng.uniform(1.0, 2.2)))
    out = np.asarray(base_img, dtype=np.float32)
    out += np.asarray(led_layer, dtype=np.float32) * rng.uniform(0.75, 1.0)
    out += np.asarray(bloom, dtype=np.float32) * rng.uniform(0.25, 0.50)
    return Image.fromarray(np.clip(out, 0.0, 255.0).astype(np.uint8))


def main():
    _upgrade_existing_labels_to_2_classes()
    rng = random.Random(2027)
    np_rng = np.random.default_rng(2027)
    w, h = 1088, 720

    # 1) Generate 300 pure hard-negative frames (empty labels)
    n_hard_neg = 300
    for i in range(n_hard_neg):
        split = "val" if (i % 100) < 15 else "train"
        bg_lvl = rng.choice([6, 12, 20, 32])  # matches 1500/2500/3500/4500us dark arena background
        bg = np.clip(np_rng.normal(bg_lvl, 3.0, size=(h, w, 3)), 0, 255).astype(np.uint8)
        # Subtle horizon gradient (darker sky top, slightly lighter arena floor bottom)
        bg[: h // 3] = (bg[: h // 3] * 0.45).astype(np.uint8)
        im = _paint_distractors(Image.fromarray(bg), rng, avoid_boxes=[], n_lights=rng.randint(6, 16), include_broken_pairs=True)
        stem = f"hardneg_{i:04d}"
        im.save(str(DS_ROOT / "images" / split / f"{stem}.jpg"), quality=92)
        (DS_ROOT / "labels" / split / f"{stem}.txt").write_text("", encoding="utf-8")

    # 2) Generate 500 cluttered-positive frames (sim frames + arena distractors outside true target boxes)
    pos_train = [p for p in sorted((DS_ROOT / "images" / "train").glob("sim_*.jpg"))
                 if (DS_ROOT / "labels" / "train" / f"{p.stem}.txt").read_text(encoding="utf-8").strip()]
    pos_val = [p for p in sorted((DS_ROOT / "images" / "val").glob("sim_*.jpg"))
               if (DS_ROOT / "labels" / "val" / f"{p.stem}.txt").read_text(encoding="utf-8").strip()]

    n_clutter = 500
    for i in range(n_clutter):
        split = "val" if (i % 100) < 15 else "train"
        pool = pos_val if split == "val" else pos_train
        src_img = rng.choice(pool)
        src_lbl = DS_ROOT / "labels" / split / f"{src_img.stem}.txt"
        lbl_txt = src_lbl.read_text(encoding="utf-8").strip()
        avoid = []
        for line in lbl_txt.splitlines():
            parts = line.split()
            if len(parts) == 5:
                cx, cy, bw, bh = map(float, parts[1:])
                avoid.append((int((cx - 0.5 * bw) * w), int((cy - 0.5 * bh) * h),
                              int((cx + 0.5 * bw) * w), int((cy + 0.5 * bh) * h)))
        im = Image.open(src_img).convert("RGB")
        im_out = _paint_distractors(im, rng, avoid_boxes=avoid, n_lights=rng.randint(5, 14), include_broken_pairs=True)
        stem = f"clutter_{i:04d}"
        im_out.save(str(DS_ROOT / "images" / split / f"{stem}.jpg"), quality=92)
        (DS_ROOT / "labels" / split / f"{stem}.txt").write_text(lbl_txt + "\n", encoding="utf-8")

    tot_tr = len(list((DS_ROOT / "images" / "train").glob("*.jpg")))
    tot_va = len(list((DS_ROOT / "images" / "val").glob("*.jpg")))
    print(f"[DONE] Added {n_hard_neg} hard-negatives + {n_clutter} cluttered-positives.", flush=True)
    print(f"[DATASET TOTAL] train={tot_tr} images, val={tot_va} images, grand_total={tot_tr + tot_va} images", flush=True)


if __name__ == "__main__":
    main()
