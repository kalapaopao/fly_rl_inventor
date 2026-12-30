#!/usr/bin/env python3
"""Desktop MuJoCo bench: fixed-axis turntable, calibration plate, two 320x240 cameras.

The scene is deliberately small and static except for the turntable, so two
properties can be checked without a real robot:

* the fixed camera looks at a static calibration plate, so its "reference
  region" must stay pixel-identical from frame to frame;
* the turntable camera is rigidly mounted on the rotating body, so its image
  must change as the hinge angle changes.

Every frame is written as a PNG and described by one JSONL record holding the
frame number, camera id, simulation time and camera pose.  ``replay_check.py``
consumes that pair of files.  Nothing in this script talks to hardware.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import subprocess
import sys

import numpy as np

import png_io

PROJECT_ROOT = str(_REPO_ROOT)
RUNS_ROOT = os.path.join(PROJECT_ROOT, "runs")
MIN_FRAMES = 2  # two frames are needed to show that the turntable view changes

WIDTH = 320
HEIGHT = 240
TIMESTEP = 0.002
STEPS_PER_FRAME = 25
FRAMES = 12
SPIN_RATE = 1.0  # rad/s, turntable velocity command
FIXED_CAM = "fixed"
TURNTABLE_CAM = "turntable"
CAMERAS = (FIXED_CAM, TURNTABLE_CAM)
TURNTABLE_BODY = "turntable"
TURNTABLE_JOINT = "turntable_axis"
TURNTABLE_CENTER = np.array([-0.60, -0.16, 0.0])
PLATE_TILE_PREFIX = "plate_tile"
PLATE_COLUMNS = 8
PLATE_ROWS = 6
PLATE_WIDTH = 0.44
PLATE_HEIGHT = 0.28
PLATE_TILE_LIGHT = "0.93 0.93 0.91 1"
PLATE_TILE_DARK = "0.07 0.07 0.08 1"
MARKER_AZIMUTHS = (25.0, 130.0, 245.0)
MARKER_RADIUS = 0.40
FIXED_CAM_POS = (0.0, -0.14, 0.28)
FIXED_CAM_TARGET = (0.0, 0.55, 0.16)
MOVING_CAM_TARGET_LOCAL = (1.135, 0.0, 0.06)  # outward (+x) and slightly down
# Start the turntable with the calibration plate centred in its camera, so both
# views show the same static target on the first frame.
INITIAL_TURNTABLE_ANGLE = np.arctan2(0.55 - TURNTABLE_CENTER[1], 0.0 - TURNTABLE_CENTER[0])
PROBE_SOURCE = (
    "import mujoco\n"
    "xml = (\"<mujoco><visual><global offwidth='64' offheight='48'/></visual>\"\n"
    "       \"<worldbody><light pos='0 0 2'/>\"\n"
    "       \"<geom type='plane' size='1 1 .1' rgba='.7 .7 .7 1'/>\"\n"
    "       \"<camera name='c' pos='0 -0.7 0.3' xyaxes='1 0 0 0 0.6 0.8'/>\"\n"
    "       \"</worldbody></mujoco>\")\n"
    "model = mujoco.MjModel.from_xml_string(xml)\n"
    "data = mujoco.MjData(model)\n"
    "renderer = mujoco.Renderer(model, 48, 64)\n"
    "renderer.update_scene(data, camera='c')\n"
    "image = renderer.render()\n"
    "assert image.shape == (48, 64, 3), image.shape\n"
    "print('render ok', image.shape, int(image.sum()))\n"
)


def lookat_xyaxes(eye, target, up=(0.0, 0.0, 1.0)):
    """Return the MuJoCo ``xyaxes`` string for a camera at ``eye`` facing ``target``."""
    eye = np.asarray(eye, dtype=float)
    forward = np.asarray(target, dtype=float) - eye
    forward /= np.linalg.norm(forward)
    z_axis = -forward  # MuJoCo cameras look along -z
    up = np.asarray(up, dtype=float)
    x_axis = np.cross(up, z_axis)
    norm = np.linalg.norm(x_axis)
    if norm < 1e-9:  # degenerate: camera pointing straight up/down
        x_axis = np.array([1.0, 0.0, 0.0])
    else:
        x_axis = x_axis / norm
    y_axis = np.cross(z_axis, x_axis)
    values = np.concatenate((x_axis, y_axis))
    return " ".join(f"{value:.6f}" for value in values)


def plate_tiles():
    """Return MJCF for the checkerboard calibration target as flat tile geoms.

    Box faces in this MuJoCo build sample a textured material incorrectly along
    the thin axis, so the board is built from solid-colour tiles instead.
    """
    tile_width = PLATE_WIDTH / PLATE_COLUMNS
    tile_height = PLATE_HEIGHT / PLATE_ROWS
    half_thickness = 0.002
    lines = []
    for column in range(PLATE_COLUMNS):
        x = -PLATE_WIDTH / 2 + (column + 0.5) * tile_width
        for row in range(PLATE_ROWS):
            z = -PLATE_HEIGHT / 2 + (row + 0.5) * tile_height
            rgba = PLATE_TILE_LIGHT if (column + row) % 2 == 0 else PLATE_TILE_DARK
            lines.append(
                f'      <geom name="{PLATE_TILE_PREFIX}_{column}_{row}" type="box" '
                f'size="{tile_width / 2:.6f} {half_thickness:.6f} {tile_height / 2:.6f}" '
                f'pos="{x:.6f} 0.002000 {z:.6f}" rgba="{rgba}"/>'
            )
    return "\n".join(lines)


def build_scene_xml():
    """Return the MJCF document for the desktop bench."""
    markers = []
    palette = (("marker_red", "0.78 0.20 0.16 1"), ("marker_blue", "0.16 0.32 0.80 1"), ("marker_green", "0.18 0.62 0.28 1"))
    for index, (azimuth, (name, rgba)) in enumerate(zip(MARKER_AZIMUTHS, palette)):
        angle = np.radians(azimuth)
        x = TURNTABLE_CENTER[0] + MARKER_RADIUS * np.cos(angle)
        y = TURNTABLE_CENTER[1] + MARKER_RADIUS * np.sin(angle)
        markers.append(
            f'    <body name="{name}" pos="{x:.4f} {y:.4f} 0">\n'
            f'      <geom name="{name}_body" type="box" size="0.040 0.040 0.035" pos="0 0 0.035" rgba="{rgba}"/>\n'
            f'    </body>'
        )
    fixed_xyaxes = lookat_xyaxes(FIXED_CAM_POS, FIXED_CAM_TARGET)
    moving_xyaxes = lookat_xyaxes((0.145, 0.0, 0.22), MOVING_CAM_TARGET_LOCAL)
    return f"""<mujoco model="licheerv_nano_desktop_bench">
  <compiler angle="radian" autolimits="true" inertiafromgeom="true"/>
  <option timestep="{TIMESTEP}" integrator="implicitfast" gravity="0 0 -9.81">
    <flag contact="disable"/>
  </option>
  <visual>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}" fovy="45"/>
    <quality shadowsize="1024"/>
    <headlight ambient="0.30 0.30 0.32" diffuse="0.45 0.45 0.45" specular="0.05 0.05 0.05"/>
    <map znear="0.004" zfar="15"/>
  </visual>
  <asset>
    <texture name="floor_check" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.62 0.62 0.65" rgb2="0.33 0.33 0.36"/>
    <material name="floor_mat" texture="floor_check" texrepeat="12 12" reflectance="0.02"/>
    <material name="plate_frame" rgba="0.12 0.12 0.14 1"/>
    <material name="wall" rgba="0.58 0.59 0.62 1" specular="0.02" shininess="0.1"/>
    <material name="metal" rgba="0.62 0.64 0.67 1"/>
    <material name="dark" rgba="0.16 0.16 0.18 1"/>
    <material name="lens" rgba="0.05 0.06 0.12 1"/>
  </asset>
  <worldbody>
    <light name="desk_key" pos="0.6 0.2 1.8" dir="-0.30 0.10 -1" directional="true"
           castshadow="true" diffuse="0.40 0.40 0.40" specular="0.06 0.06 0.06"/>
    <geom name="desk" type="plane" size="1.2 1.2 0.02" material="floor_mat"/>

    <geom name="wall_back" type="box" size="1.60 0.02 0.60" pos="0 1.55 0.60" material="wall"/>
    <geom name="wall_left" type="box" size="0.02 1.65 0.60" pos="-1.35 0.10 0.60" material="wall"/>
    <geom name="wall_right" type="box" size="0.02 1.65 0.60" pos="1.35 0.10 0.60" material="wall"/>

    <body name="calib_stand" pos="0 0.55 0.16">
      <geom name="stand_base" type="cylinder" size="0.075 0.008" pos="0 0.030 -0.152" material="metal"/>
      <geom name="stand_post" type="box" size="0.014 0.014 0.075" pos="0 0.026 -0.075" material="metal"/>
      <geom name="stand_back" type="box" size="0.245 0.008 0.165" pos="0 0.010 0" material="plate_frame"/>
{plate_tiles()}
    </body>

    <body name="{TURNTABLE_BODY}" pos="{TURNTABLE_CENTER[0]:.4f} {TURNTABLE_CENTER[1]:.4f} {TURNTABLE_CENTER[2]:.4f}">
      <joint name="{TURNTABLE_JOINT}" type="hinge" axis="0 0 1" damping="0.02" armature="0.005"/>
      <geom name="platter" type="cylinder" size="0.110 0.008" pos="0 0 0.008" material="metal"/>
      <geom name="hub" type="cylinder" size="0.020 0.012" pos="0 0 0.028" material="dark"/>
      <geom name="mast" type="box" size="0.012 0.012 0.100" pos="0 0 0.120" material="dark"/>
      <geom name="arm" type="box" size="0.050 0.012 0.012" pos="0.055 0 0.220" material="dark"/>
      <geom name="cam_housing" type="box" size="0.022 0.028 0.022" pos="0.105 0 0.220" material="dark"/>
      <geom name="cam_lens" type="cylinder" size="0.014 0.006" pos="0.130 0 0.220"
            euler="0 90 0" material="lens"/>
      <camera name="{TURNTABLE_CAM}" pos="0.145 0 0.220" xyaxes="{moving_xyaxes}" fovy="55"/>
    </body>

{chr(10).join(markers)}

    <camera name="{FIXED_CAM}" pos="{FIXED_CAM_POS[0]:.4f} {FIXED_CAM_POS[1]:.4f} {FIXED_CAM_POS[2]:.4f}"
            xyaxes="{fixed_xyaxes}" fovy="45"/>
  </worldbody>
  <actuator>
    <velocity name="turntable_spin" joint="{TURNTABLE_JOINT}" kv="25" ctrllimited="true"
              ctrlrange="-2 2"/>
  </actuator>
</mujoco>
"""


def select_gl_backend(requested):
    """Pick a MuJoCo GL backend, probing candidates in a subprocess."""
    if requested != "auto":
        return requested, []
    candidates = ("glfw", "egl", "osmesa") if os.environ.get("DISPLAY") else ("egl", "glfw", "osmesa")
    attempts = []
    for backend in candidates:
        env = dict(os.environ, MUJOCO_GL=backend)
        try:
            proc = subprocess.run(
                [sys.executable, "-c", PROBE_SOURCE],
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )
        except subprocess.TimeoutExpired:
            attempts.append(f"{backend}: timeout")
            continue
        ok = proc.returncode == 0 and "render ok" in proc.stdout
        attempts.append(f"{backend}: {'ok' if ok else 'failed'}")
        if ok:
            return backend, attempts
    raise RuntimeError(f"no usable MuJoCo GL backend, tried: {', '.join(attempts)}")


def gl_strings():
    """Best-effort GL_RENDERER string; empty dict when no context is current."""
    try:
        from OpenGL import GL

        return {
            "vendor": GL.glGetString(GL.GL_VENDOR).decode(),
            "renderer": GL.glGetString(GL.GL_RENDERER).decode(),
            "version": GL.glGetString(GL.GL_VERSION).decode(),
        }
    except Exception:  # pragma: no cover - diagnostic only
        return {}


def board_region(model, data, renderer, geom_names):
    """Screen-space bounding box of the calibration board, via segmentation render."""
    import mujoco

    renderer.enable_segmentation_rendering()
    try:
        renderer.update_scene(data, camera=FIXED_CAM)
        segmentation = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    segmentation = np.asarray(segmentation)
    geom_ids = [int(model.geom(name).id) for name in geom_names]
    if segmentation.ndim == 3 and segmentation.shape[2] >= 2:
        ids = segmentation[:, :, 0]
        kinds = segmentation[:, :, 1]
        mask = np.isin(ids, geom_ids) & (kinds == int(mujoco.mjtObj.mjOBJ_GEOM))
    else:
        mask = np.isin(np.asarray(segmentation), geom_ids)
    if not mask.any():
        return None
    rows, columns = np.nonzero(mask)
    bbox = [int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1]
    return {"method": "segmentation", "geom": geom_names[0] + f" (+{len(geom_names) - 1} tiles)",
            "bbox": bbox, "pixels": int(mask.sum())}


def unique_run_dir(root, prefix):
    """Create and return a fresh directory under ``root``; an existing one is never reused."""
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = os.path.join(root, f"{prefix}_{stamp}")
    suffix = 0
    while True:
        try:
            os.makedirs(candidate, exist_ok=False)
            return candidate
        except FileExistsError:
            suffix += 1
            candidate = os.path.join(root, f"{prefix}_{stamp}_{suffix:02d}")


def existing_output_message(path):
    return (
        f"output path already exists: {path}\n"
        "refusing to write a new capture into an existing directory or file; "
        "pass a new --out path"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        default=None,
        help="output directory. A relative path is resolved against the current working directory, "
             "and the path must not exist yet (an existing directory is refused instead of overwritten). "
             f"Omitted: a new timestamped directory under {RUNS_ROOT} is created and printed.",
    )
    parser.add_argument("--frames", type=int, default=FRAMES, help="number of captured frames per camera")
    parser.add_argument("--steps-per-frame", type=int, default=STEPS_PER_FRAME,
                        help="positive number of physics steps between frames")
    parser.add_argument("--spin-rate", type=float, default=SPIN_RATE,
                        help="finite positive turntable velocity in rad/s")
    parser.add_argument("--gl", default=os.environ.get("MUJOCO_GL") or "auto",
                        help="MuJoCo GL backend: auto, egl, glfw, osmesa")
    parser.add_argument("--dump-xml", action="store_true", help="print the scene XML and exit")
    args = parser.parse_args(argv)

    xml = build_scene_xml()
    if args.dump_xml:
        sys.stdout.write(xml)
        return 0

    if args.frames < MIN_FRAMES:
        parser.error(f"--frames must be at least {MIN_FRAMES}; two frames are needed to compare images")
    if args.steps_per_frame < 1:
        parser.error("--steps-per-frame must be at least 1")
    if not math.isfinite(args.spin_rate) or args.spin_rate <= 0:
        parser.error("--spin-rate must be finite and greater than 0")

    requested_out = None
    if args.out is not None:
        requested_out = os.path.abspath(args.out)
        if os.path.exists(requested_out) or os.path.islink(requested_out):
            print(existing_output_message(requested_out), file=sys.stderr)
            return 2

    try:
        backend, attempts = select_gl_backend(args.gl)
        os.environ["MUJOCO_GL"] = backend
        import mujoco

        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        if model.camera(FIXED_CAM).id < 0 or model.camera(TURNTABLE_CAM).id < 0:
            raise RuntimeError("scene is missing one of the required cameras")
        renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        gl_info = gl_strings()  # the GL context is only current while the renderer is open
    except Exception as exc:  # backend, import or model setup problem
        print(f"[FAIL] setup: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("capture aborted before writing frames or a summary", file=sys.stderr)
        return 2

    print(f"mujoco {mujoco.__version__} backend={backend} (probe: {'; '.join(attempts) or 'explicit'})")

    try:
        out_dir = requested_out if requested_out is not None else unique_run_dir(RUNS_ROOT, "capture")
        if requested_out is not None:
            os.makedirs(out_dir, exist_ok=False)
    except FileExistsError:
        print(existing_output_message(out_dir), file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"[FAIL] output: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"output: {out_dir}")

    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir)
    with open(os.path.join(out_dir, "scene.xml"), "w", encoding="utf-8") as handle:
        handle.write(xml)

    # --- 1. physics clock ---------------------------------------------------
    mujoco.mj_resetData(model, data)
    times = [float(data.time)]
    for _ in range(20):
        mujoco.mj_step(model, data)
        times.append(float(data.time))
    steps = np.diff(times)
    clock_ok = bool(np.allclose(steps, TIMESTEP, atol=1e-12, rtol=0) and np.all(steps > 0))
    clock_detail = f"{len(times) - 1} steps, dt={steps.min():.6f}..{steps.max():.6f}, time 0->{times[-1]:.4f}"

    # --- 2. capture ---------------------------------------------------------
    mujoco.mj_resetData(model, data)
    joint_adr = int(model.joint(TURNTABLE_JOINT).qposadr[0])
    data.qpos[joint_adr] = INITIAL_TURNTABLE_ANGLE
    data.ctrl[0] = args.spin_rate

    records = []
    frames_meta = []
    images = {camera: [] for camera in CAMERAS}
    hashes = {camera: [] for camera in CAMERAS}
    step_count = 0
    for frame_id in range(args.frames):
        mujoco.mj_forward(model, data)
        for camera in CAMERAS:
            renderer.update_scene(data, camera=camera)
            image = np.array(renderer.render(), copy=True)
            images[camera].append(image)
            name = f"{frame_id:04d}_{camera}.png"
            digest = png_io.write_png(os.path.join(frames_dir, name), image)
            hashes[camera].append(digest)
            camera_id = int(model.camera(camera).id)
            records.append({
                "frame_id": frame_id,
                "camera": camera,
                "step": step_count,
                "sim_time": float(data.time),
                "image": f"frames/{name}",
                "width": int(image.shape[1]),
                "height": int(image.shape[0]),
                "sha256": digest,
                "qpos": [float(value) for value in data.qpos],
                "turntable_angle_rad": float(data.qpos[joint_adr]),
                "cam_xpos": [float(value) for value in data.cam_xpos[camera_id]],
                "cam_xmat": [float(value) for value in np.asarray(data.cam_xmat[camera_id]).ravel()],
            })
        frames_meta.append({
            "frame_id": frame_id,
            "step": step_count,
            "sim_time": float(data.time),
            "turntable_angle_rad": float(data.qpos[joint_adr]),
        })
        for _ in range(args.steps_per_frame):
            mujoco.mj_step(model, data)
        step_count += args.steps_per_frame

    tile_names = [f"{PLATE_TILE_PREFIX}_{c}_{r}" for c in range(PLATE_COLUMNS) for r in range(PLATE_ROWS)]
    region = board_region(model, data, renderer, tile_names)
    renderer.close()

    # --- 3. checks ----------------------------------------------------------
    checks = {}

    def check(name, ok, detail):
        checks[name] = {"ok": bool(ok), "detail": detail}

    check("physics_clock", clock_ok, clock_detail)

    shapes = {camera: sorted({img.shape for img in images[camera]}) for camera in CAMERAS}
    check("image_shape", all(shapes[c] == [(HEIGHT, WIDTH, 3)] for c in CAMERAS),
          f"expected {(HEIGHT, WIDTH, 3)} for both cameras, got {shapes}")

    stds = {camera: [round(float(img.std()), 2) for img in images[camera]] for camera in CAMERAS}
    check("image_content", all(s > 3.0 for camera in CAMERAS for s in stds[camera]),
          "per-frame pixel std " + ", ".join(f"{c}={stds[c][0]}..{stds[c][-1]}" for c in CAMERAS))

    fixed_stack = np.stack(images[FIXED_CAM])
    fixed_max_diff = int(np.abs(fixed_stack.astype(np.int16) - fixed_stack[0].astype(np.int16)).max())
    check("fixed_reference_static", fixed_max_diff == 0 and len(set(hashes[FIXED_CAM])) == 1,
          f"max |pixel diff| across {len(fixed_stack)} frames = {fixed_max_diff}, distinct frames = {len(set(hashes[FIXED_CAM]))}")

    if region is None:
        check("reference_region", False, "calibration plate not found in the fixed camera image")
    else:
        x0, y0, x1, y1 = region["bbox"]
        patch = fixed_stack[:, y0:y1, x0:x1].astype(np.int16)
        patch_diff = int(np.abs(patch - patch[0]).max())
        fraction = region["pixels"] / float(WIDTH * HEIGHT)
        check("reference_region", patch_diff == 0 and region["pixels"] > 500,
              f"plate bbox={region['bbox']} pixels={region['pixels']} ({fraction:.1%} of frame), "
              f"max |pixel diff| in region = {patch_diff}")

    moving = np.stack(images[TURNTABLE_CAM]).astype(np.int16)
    consecutive = [float(np.abs(moving[i + 1] - moving[i]).mean()) for i in range(len(moving) - 1)]
    total = float(np.abs(moving[-1] - moving[0]).mean())
    if not consecutive:
        check("moving_camera_tracks_turntable", False, "at least two frames are needed to compare images")
    else:
        check("moving_camera_tracks_turntable",
              total > 1.0 and all(value > 0.05 for value in consecutive),
              f"mean |diff| first->last = {total:.2f}, min consecutive = {min(consecutive):.2f}, "
              f"distinct frames = {len(set(hashes[TURNTABLE_CAM]))}/{len(moving)}")

    clock_series = [meta["sim_time"] for meta in frames_meta]
    expected_last = (args.frames - 1) * args.steps_per_frame * TIMESTEP
    check("capture_clock",
          all(abs(t - i * args.steps_per_frame * TIMESTEP) < 1e-9 for i, t in enumerate(clock_series)),
          f"frame times {clock_series[0]:.3f}..{clock_series[-1]:.3f}s, expected last {expected_last:.3f}s")

    angles = [meta["turntable_angle_rad"] for meta in frames_meta]
    expected_angles = [INITIAL_TURNTABLE_ANGLE + args.spin_rate * t for t in clock_series]
    deviation = max(abs(a - e) for a, e in zip(angles, expected_angles))
    check("turntable_tracks_command",
          deviation <= 0.02 and bool(np.all(np.diff(angles) > 0)),
          f"max |angle - (start + rate*t)| = {deviation:.4f} rad, "
          f"angle {np.degrees(angles[0]):.1f}->{np.degrees(angles[-1]):.1f} deg")

    manifest_path = os.path.join(out_dir, "manifest.jsonl")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    summary = {
        "generated_by": os.path.basename(__file__),
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "out_dir": out_dir,
        "mujoco_version": mujoco.__version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "gl_backend": backend,
        "gl_backend_probe": attempts,
        "gl_info": gl_info,
        "scene_xml_sha256": hashlib.sha256(xml.encode("utf-8")).hexdigest(),
        "width": WIDTH,
        "height": HEIGHT,
        "timestep": TIMESTEP,
        "steps_per_frame": args.steps_per_frame,
        "frames": args.frames,
        "spin_rate_rad_s": args.spin_rate,
        "cameras": list(CAMERAS),
        "fixed_camera": FIXED_CAM,
        "moving_camera": TURNTABLE_CAM,
        "turntable_body": TURNTABLE_BODY,
        "turntable_joint": TURNTABLE_JOINT,
        "turntable_center_world": [float(v) for v in TURNTABLE_CENTER],
        "turntable_axis_world": [0.0, 0.0, 1.0],
        "initial_turntable_angle_rad": float(INITIAL_TURNTABLE_ANGLE),
        "reference_region": region,
        "frames_meta": frames_meta,
        "image_std": stds,
        "moving_frame_diffs": {
            "first_to_last_mean_abs": round(total, 4),
            "consecutive_mean_abs": [round(value, 4) for value in consecutive],
        },
        "checks": checks,
        "manifest": "manifest.jsonl",
    }
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)

    print(f"frames: {args.frames} per camera -> {frames_dir}")
    for name, result in checks.items():
        print(f"[{'PASS' if result['ok'] else 'FAIL'}] {name}: {result['detail']}")
    failed = [name for name, result in checks.items() if not result["ok"]]
    print(f"summary: {len(checks) - len(failed)}/{len(checks)} checks passed -> {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
