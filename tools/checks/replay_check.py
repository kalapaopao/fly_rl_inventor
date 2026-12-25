#!/usr/bin/env python3
"""Offline replay check for a frame set produced by ``mujoco_desktop_scene.py``.

The replay reads ``run.json`` + ``manifest.jsonl`` + the PNG frames and verifies
that every image still matches the record describing it:

* frame numbers are contiguous and both cameras are present in every frame;
* each PNG exists, has the recorded size and the recorded SHA-256;
* recorded simulation times follow the model time step exactly;
* the fixed camera pose and image are unchanged over the whole sequence;
* the turntable camera pose follows the recorded hinge angle, and its images
  change as the turntable turns;
* optionally (``--verify-render``) each frame is re-rendered from the recorded
  state and compared pixel by pixel.

Exit codes: 0 = all checks passed, 1 = a check failed, 2 = data is incomplete
(missing frame record or missing image file), so a caller can distinguish a
broken recording from a mere mismatch.
"""

# Standalone tool: preserve project imports after directory organization.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_PROJECT_ROOT / "tools" / "model"))
_sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import json
import os
import sys

import numpy as np

import png_io

REQUIRED_RUN_KEYS = (
    "frames",
    "timestep",
    "steps_per_frame",
    "spin_rate_rad_s",
    "cameras",
    "fixed_camera",
    "moving_camera",
    "turntable_center_world",
    "turntable_axis_world",
    "initial_turntable_angle_rad",
)
REQUIRED_RECORD_KEYS = ("frame_id", "camera", "step", "sim_time", "image", "width", "height", "sha256",
                        "qpos", "turntable_angle_rad", "cam_xpos", "cam_xmat")


class Recorder:
    """Collect check results and decide the process exit code."""

    def __init__(self):
        self.rows = []
        self.missing = False

    def check(self, name, ok, detail):
        self.rows.append({"name": name, "ok": bool(ok), "detail": detail, "missing": False})
        return ok

    def incomplete(self, name, detail):
        self.missing = True
        self.rows.append({"name": name, "ok": False, "detail": detail, "missing": True})

    def report(self):
        for row in self.rows:
            marker = "MISSING" if row["missing"] else ("PASS" if row["ok"] else "FAIL")
            print(f"[{marker}] {row['name']}: {row['detail']}")
        passed = sum(1 for row in self.rows if row["ok"])
        print(f"summary: {passed}/{len(self.rows)} checks passed")
        if self.missing:
            return 2
        return 0 if passed == len(self.rows) else 1


def load_inputs(run_dir, recorder):
    run_path = os.path.join(run_dir, "run.json")
    manifest_path = os.path.join(run_dir, "manifest.jsonl")
    if not os.path.isfile(run_path) or not os.path.isfile(manifest_path):
        recorder.incomplete("inputs", f"run.json and manifest.jsonl required in {run_dir}")
        return None, None
    with open(run_path, "r", encoding="utf-8") as handle:
        run = json.load(handle)
    missing_keys = [key for key in REQUIRED_RUN_KEYS if key not in run]
    if missing_keys:
        recorder.incomplete("run_json", f"missing keys: {', '.join(missing_keys)}")
    records = []
    with open(manifest_path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                recorder.incomplete("manifest", f"line {line_number} is not JSON: {exc}")
                continue
            absent = [key for key in REQUIRED_RECORD_KEYS if key not in record]
            if absent:
                recorder.incomplete("manifest", f"line {line_number} missing {', '.join(absent)}")
                continue
            records.append(record)
    if not records:
        recorder.incomplete("manifest", "no usable records")
    return run, records


def group_frames(run, records, recorder):
    cameras = list(run["cameras"])
    frames = {}
    for record in records:
        frames.setdefault(int(record["frame_id"]), {})[record["camera"]] = record
    expected = set(range(int(run["frames"])))
    present = set(frames)
    missing = sorted(expected - present)
    if missing:
        recorder.incomplete("frame_sequence",
                            f"{len(missing)} frame(s) missing from manifest: {missing[:8]}"
                            + (" ..." if len(missing) > 8 else ""))
    extra = sorted(present - expected)
    if extra:
        recorder.check("frame_sequence_extra", False, f"unexpected frame ids {extra[:8]}")
    incomplete_frames = []
    for frame_id in sorted(present):
        absent = [camera for camera in cameras if camera not in frames[frame_id]]
        if absent:
            incomplete_frames.append((frame_id, absent))
    if incomplete_frames:
        recorder.incomplete("camera_coverage",
                            "frames without a record for every camera: "
                            + ", ".join(f"{fid}:{'+'.join(absent)}" for fid, absent in incomplete_frames[:8]))
    if not missing and not incomplete_frames:
        recorder.check("frame_sequence", True, f"{len(present)} frames x {len(cameras)} cameras, ids 0..{len(present) - 1}")
    return frames


def check_images(run_dir, run, frames, recorder):
    """Verify every PNG against its record; also return the decoded fixed frames."""
    width, height = int(run["width"]), int(run["height"])
    absent_files = []
    bad_hash = []
    bad_size = []
    cached = {}
    for frame_id in sorted(frames):
        for camera, record in sorted(frames[frame_id].items()):
            path = os.path.join(run_dir, record["image"])
            if not os.path.isfile(path):
                absent_files.append(record["image"])
                continue
            digest = png_io.sha256_file(path)
            if digest != record["sha256"]:
                bad_hash.append(record["image"])
            image = png_io.read_png(path)
            cached[(frame_id, camera)] = image
            if image.shape != (height, width, 3) or (record["width"], record["height"]) != (width, height):
                bad_size.append(f"{record['image']} {image.shape}")
    if absent_files:
        recorder.incomplete("image_files", f"{len(absent_files)} missing file(s): {absent_files[:4]}")
    else:
        recorder.check("image_files", True, f"{len(cached)} PNG files present")
    recorder.check("image_hash", not bad_hash,
                   "every file matches its recorded SHA-256" if not bad_hash else f"hash mismatch: {bad_hash[:4]}")
    recorder.check("image_size", not bad_size,
                   f"all frames are {width}x{height}x3" if not bad_size else f"unexpected sizes: {bad_size[:4]}")
    return cached


def check_timing(run, frames, recorder):
    timestep = float(run["timestep"])
    steps_per_frame = int(run["steps_per_frame"])
    times = []
    for frame_id in sorted(frames):
        records = frames[frame_id].values()
        stamps = {round(float(record["sim_time"]), 12) for record in records}
        if len(stamps) != 1:
            recorder.check("time_consistency", False, f"frame {frame_id} has differing sim_time values {sorted(stamps)}")
            return
        times.append(float(next(iter(stamps))))
    diffs = np.diff(times)
    monotonic = bool(np.all(diffs > 0))
    step_ok = all(abs(t - frame_id * steps_per_frame * timestep) < 1e-9 for frame_id, t in enumerate(times))
    span = f"min step {diffs.min():.4f}s" if len(diffs) else "single frame"
    recorder.check("sim_time_monotonic", monotonic,
                   f"{len(times)} timestamps {times[0]:.4f}..{times[-1]:.4f}s, {span}"
                   if monotonic else "simulation time is not strictly increasing")
    recorder.check("sim_time_matches_steps", step_ok,
                   f"every timestamp equals frame*{steps_per_frame}*{timestep}s" if step_ok
                   else f"timestamps disagree with frame*{steps_per_frame}*dt: {times[:6]}")


def check_fixed_camera(run, frames, images, recorder):
    camera = run["fixed_camera"]
    absent = [frame_id for frame_id in sorted(frames) if camera not in frames[frame_id]]
    if absent:
        recorder.incomplete("fixed_camera_records", f"no {camera} record for frame(s) {absent[:8]}")
        return
    poses = [np.array(frames[frame_id][camera]["cam_xpos"]) for frame_id in sorted(frames)]
    matrices = [np.array(frames[frame_id][camera]["cam_xmat"]) for frame_id in sorted(frames)]
    pos_drift = float(max(np.abs(pose - poses[0]).max() for pose in poses))
    mat_drift = float(max(np.abs(matrix - matrices[0]).max() for matrix in matrices))
    recorder.check("fixed_camera_pose", pos_drift < 1e-12 and mat_drift < 1e-12,
                   f"{camera} camera pose drift over {len(poses)} frames: position {pos_drift:.2e}, rotation {mat_drift:.2e}")

    stack = np.stack([images[(frame_id, camera)] for frame_id in sorted(frames) if (frame_id, camera) in images])
    diff = int(np.abs(stack.astype(np.int16) - stack[0].astype(np.int16)).max()) if len(stack) > 1 else 0
    recorder.check("fixed_camera_frames_identical", diff == 0,
                   f"max |pixel diff| over {len(stack)} frames = {diff}")

    region = run.get("reference_region")
    if not region:
        recorder.incomplete("reference_region", "run.json has no reference_region entry")
        return
    x0, y0, x1, y1 = region["bbox"]
    patch = stack[:, y0:y1, x0:x1].astype(np.int16)
    patch_diff = int(np.abs(patch - patch[0]).max()) if len(patch) > 1 else 0
    recorder.check("reference_region_static", patch_diff == 0,
                   f"plate window {region['bbox']} ({region['pixels']} px, "
                   f"{region['pixels'] / (stack.shape[1] * stack.shape[2]):.1%} of frame), "
                   f"max |pixel diff| in window = {patch_diff}")


def check_moving_camera(run, frames, images, recorder):
    camera = run["moving_camera"]
    absent = [frame_id for frame_id in sorted(frames) if camera not in frames[frame_id]]
    if absent:
        recorder.incomplete("moving_camera_records", f"no {camera} record for frame(s) {absent[:8]}")
        return
    center = np.array(run["turntable_center_world"], dtype=float)[:2]
    axis = np.array(run["turntable_axis_world"], dtype=float)
    radii = []
    azimuth_errors = []
    forward_dots = []
    for frame_id in sorted(frames):
        record = frames[frame_id][camera]
        position = np.array(record["cam_xpos"], dtype=float)
        matrix = np.array(record["cam_xmat"], dtype=float).reshape(3, 3)
        offset = position[:2] - center
        radii.append(float(np.linalg.norm(offset)))
        azimuth = float(np.arctan2(offset[1], offset[0]))
        expected = float(record["turntable_angle_rad"]) % (2.0 * np.pi)
        delta = (azimuth - expected + np.pi) % (2.0 * np.pi) - np.pi
        azimuth_errors.append(abs(delta))
        forward = -matrix[:, 2]
        radial = np.array([offset[0], offset[1], 0.0]) / max(np.linalg.norm(offset), 1e-12)
        forward_dots.append(float(forward @ radial))
    radius_spread = float(max(radii) - min(radii))
    recorder.check("moving_camera_azimuth", max(azimuth_errors) < 0.02,
                   f"max |azimuth - hinge angle| = {np.degrees(max(azimuth_errors)):.2f} deg")
    recorder.check("moving_camera_radius", radius_spread < 1e-6,
                   f"mount radius {radii[0]:.4f} m, spread {radius_spread:.2e} m")
    recorder.check("moving_camera_orientation", min(forward_dots) > 0.90,
                   f"camera axis vs radial direction: min dot = {min(forward_dots):.3f}")

    angles = [float(frames[frame_id][camera]["turntable_angle_rad"]) for frame_id in sorted(frames)]
    times = [float(frames[frame_id][camera]["sim_time"]) for frame_id in sorted(frames)]
    expected = [float(run["initial_turntable_angle_rad"]) + float(run["spin_rate_rad_s"]) * t for t in times]
    deviation = float(max(abs(a - e) for a, e in zip(angles, expected)))
    recorder.check("hinge_angle_follows_command", deviation < 0.02 and all(np.diff(angles) > 0),
                   f"max |angle - (start + rate*t)| = {deviation:.4f} rad, "
                   f"angle {np.degrees(angles[0]):.1f}->{np.degrees(angles[-1]):.1f} deg")

    stack = np.stack([images[(frame_id, camera)] for frame_id in sorted(frames) if (frame_id, camera) in images])
    diffs = [float(np.abs(stack[i + 1].astype(np.int16) - stack[i].astype(np.int16)).mean())
             for i in range(len(stack) - 1)]
    total = float(np.abs(stack[-1].astype(np.int16) - stack[0].astype(np.int16)).mean())
    if not diffs:
        recorder.check("moving_frames_change", False, "need at least two frames to compare images")
        return
    recorder.check("moving_frames_change",
                   total > 1.0 and all(value > 0.05 for value in diffs) and len(set(map(bytes, stack))) == len(stack),
                   f"mean |diff| first->last = {total:.2f}, min consecutive = {min(diffs):.2f}, "
                   f"distinct frames = {len(set(map(bytes, stack)))}/{len(stack)}")


def verify_render(run_dir, run, frames, images, recorder, gl_override):
    """Re-render every recorded state and compare it with the stored image."""
    scene_path = os.path.join(run_dir, "scene.xml")
    if not os.path.isfile(scene_path):
        recorder.incomplete("verify_render", f"{scene_path} is required for --verify-render")
        return
    os.environ["MUJOCO_GL"] = gl_override or run.get("gl_backend", "egl")
    try:
        import mujoco
    except ImportError as exc:
        recorder.check("verify_render", False, f"mujoco unavailable: {exc}")
        return
    with open(scene_path, "r", encoding="utf-8") as handle:
        xml = handle.read()
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, int(run["height"]), int(run["width"]))
    worst = 0
    mismatched = []
    try:
        for frame_id in sorted(frames):
            for camera in run["cameras"]:
                record = frames[frame_id].get(camera)
                if record is None or (frame_id, camera) not in images:
                    continue
                data.qpos[:] = np.array(record["qpos"], dtype=float)
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                rendered = np.array(renderer.render(), copy=True)
                stored = images[(frame_id, camera)]
                difference = int(np.abs(rendered.astype(np.int16) - stored.astype(np.int16)).max())
                worst = max(worst, difference)
                if difference > 2:
                    mismatched.append((frame_id, camera, difference))
    finally:
        renderer.close()
    recorder.check("verify_render", not mismatched,
                   f"re-rendered {len(images)} frames from recorded qpos, "
                   f"max |pixel diff| = {worst}" + (f", mismatches: {mismatched[:4]}" if mismatched else ""))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="directory written by mujoco_desktop_scene.py --out")
    parser.add_argument("--json", help="write the check report as JSON to this path")
    parser.add_argument("--verify-render", action="store_true", help="re-render each recorded state and compare")
    parser.add_argument("--gl", help="MuJoCo GL backend used by --verify-render (default: the capture backend)")
    args = parser.parse_args(argv)

    run_dir = os.path.abspath(args.run_dir)
    recorder = Recorder()
    run, records = load_inputs(run_dir, recorder)
    if run is None or not records:
        exit_code = recorder.report()
        if args.json:
            with open(args.json, "w", encoding="utf-8") as handle:
                json.dump({"run_dir": run_dir, "checks": recorder.rows}, handle, indent=2)
        return exit_code

    frames = group_frames(run, records, recorder)
    images = check_images(run_dir, run, frames, recorder)
    check_timing(run, frames, recorder)
    check_fixed_camera(run, frames, images, recorder)
    check_moving_camera(run, frames, images, recorder)
    if args.verify_render:
        verify_render(run_dir, run, frames, images, recorder, args.gl)

    exit_code = recorder.report()
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"run_dir": run_dir, "checks": recorder.rows, "exit_code": exit_code}, handle, indent=2)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
