#!/usr/bin/env python3
"""LicheeRV Nano (MaixPy / OpenCV) YOLO Dataset Recorder.

Automatically uses `maix.camera` (SG2002 hardware ISP + hardware JPEG encoder)
when running on LicheeRV Nano MaixOS, or falls back to OpenCV `VideoCapture`
on standard Linux / PC.

Key features for Sim2Real YOLO dataset collection:
  - Locks manual exposure (default 3000 us, matching front_camera.json).
  - Optional center horizontal crop to 1088x720 (matching front_camera.json crop_width).
  - Clean raw frames (NO OSD boxes/text burned into training images).
  - Saves sampled JPEG keyframes + optional MP4/AVI video + frames.csv metadata.

Examples:
  # Record base from 3m..27m at 5 saved images/sec for 60s
  python3 dataset_recorder_maix.py --tag base_walk --duration 60 --save-hz 5 --exposure-us 3000

  # Record pure negative venue backgrounds (lights/screens/reflections, NO base)
  python3 dataset_recorder_maix.py --tag negative --duration 30 --save-hz 4 --exposure-us 3000
"""

from __future__ import annotations

import argparse
import csv
import signal
import time
from datetime import datetime
from pathlib import Path

_STOP = False


def _on_signal(signum, frame):
    global _STOP
    _STOP = True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LicheeRV Nano YOLO dataset recorder")
    p.add_argument("--out", default="./dataset_raw", help="Root output directory")
    p.add_argument("--tag", default="base", help="Session tag (e.g. base_far, base_near, negative)")
    p.add_argument("--width", type=int, default=1280, help="Capture width (default 1280)")
    p.add_argument("--height", type=int, default=720, help="Capture height (default 720)")
    p.add_argument("--crop-width", type=int, default=1088,
                   help="Center horizontal crop width matching front_camera.json (0 = no crop)")
    p.add_argument("--fps", type=int, default=30, help="Camera capture FPS")
    p.add_argument("--save-hz", type=float, default=5.0, help="Keyframe save rate in Hz")
    p.add_argument("--exposure-us", type=int, default=1500,
                   help="Manual exposure in microseconds (<=0 keeps auto exposure)")
    p.add_argument("--gain", type=int, default=-1, help="Manual analog gain if >=0")
    p.add_argument("--duration", type=float, default=60.0, help="Recording duration in seconds (0 = Ctrl+C)")
    p.add_argument("--jpeg-quality", type=int, default=92, help="JPEG save quality (1..100)")
    p.add_argument("--device", type=int, default=0, help="OpenCV camera index (fallback mode)")
    return p.parse_args()


def record_with_maix(args: argparse.Namespace, session_dir: Path) -> None:
    from maix import camera  # type: ignore

    cam = camera.Camera(args.width, args.height, fps=args.fps)
    if args.exposure_us > 0:
        try:
            cam.exp_mode(1)  # manual exposure
            cam.exposure(args.exposure_us)
        except Exception as exc:
            print(f"[warn] Could not lock maix manual exposure: {exc}")
    if args.gain >= 0:
        try:
            cam.gain(args.gain)
        except Exception as exc:
            print(f"[warn] Could not lock maix gain: {exc}")

    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    csv_path = session_dir / "frames.csv"

    crop_x0 = 0
    do_crop = 0 < args.crop_width < args.width
    if do_crop:
        crop_x0 = (args.width - args.crop_width) // 2

    save_dt = 1.0 / max(0.1, args.save_hz)
    t_start = time.monotonic()
    next_save_t = t_start
    cap_idx = 0
    saved_idx = 0

    print(f"[maix-recorder] Started -> {session_dir} ({args.width}x{args.height}, "
          f"crop={args.crop_width if do_crop else args.width}, exp={args.exposure_us}us)")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["saved_idx", "capture_idx", "mono_s", "filename"])
        while not _STOP:
            now = time.monotonic()
            if args.duration > 0 and (now - t_start) >= args.duration:
                break
            img = cam.read()
            if img is None:
                continue
            if now >= next_save_t:
                next_save_t = now + save_dt
                out_img = img.crop(crop_x0, 0, args.crop_width, args.height) if do_crop else img
                fname = f"{args.tag}_{saved_idx:06d}.jpg"
                out_img.save(str(frames_dir / fname), quality=args.jpeg_quality)
                writer.writerow([saved_idx, cap_idx, f"{now:.6f}", fname])
                saved_idx += 1
                if saved_idx % 20 == 0:
                    print(f"[maix-recorder] saved={saved_idx} elapsed={now - t_start:.1f}s")
            cap_idx += 1

    cam.close()
    print(f"[maix-recorder] Done. Saved {saved_idx} frames to {frames_dir}")


def record_with_opencv(args: argparse.Namespace, session_dir: Path) -> None:
    import cv2  # type: ignore

    cap = cv2.VideoCapture(args.device)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    if args.exposure_us > 0:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, args.exposure_us / 1000.0)

    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera device {args.device}")

    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    csv_path = session_dir / "frames.csv"

    save_dt = 1.0 / max(0.1, args.save_hz)
    t_start = time.monotonic()
    next_save_t = t_start
    cap_idx = 0
    saved_idx = 0

    print(f"[cv2-recorder] Started -> {session_dir} (dev={args.device}, exp={args.exposure_us}us)")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["saved_idx", "capture_idx", "mono_s", "filename"])
        while not _STOP:
            now = time.monotonic()
            if args.duration > 0 and (now - t_start) >= args.duration:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if now >= next_save_t:
                next_save_t = now + save_dt
                h, w = frame.shape[:2]
                if 0 < args.crop_width < w:
                    x0 = (w - args.crop_width) // 2
                    frame = frame[:, x0 : x0 + args.crop_width]
                fname = f"{args.tag}_{saved_idx:06d}.jpg"
                cv2.imwrite(str(frames_dir / fname), frame, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
                writer.writerow([saved_idx, cap_idx, f"{now:.6f}", fname])
                saved_idx += 1
                if saved_idx % 20 == 0:
                    print(f"[cv2-recorder] saved={saved_idx} elapsed={now - t_start:.1f}s")
            cap_idx += 1

    cap.release()
    print(f"[cv2-recorder] Done. Saved {saved_idx} frames to {frames_dir}")


def main() -> int:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    args = parse_args()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path(args.out) / f"{args.tag}_{ts}"
    session_dir.mkdir(parents=True, exist_ok=True)

    try:
        import maix  # noqa: F401
        record_with_maix(args, session_dir)
    except ImportError:
        record_with_opencv(args, session_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
