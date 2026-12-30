#!/usr/bin/env python3
"""Render each converted base-target part on its own, for orientation checks.

The three STLs come from separate SolidWorks part files, so each one carries
its own coordinate frame and origin.  Before any of them can be assembled into
a scene we need to know which way each part faces and how big it is, which is
what this script produces.

For every part it renders two free-camera views (front and isometric) and
writes a report with the bounding box in millimetres and metres.

Outputs (under ``runs/base_target_preview_<timestamp>/``):
  frames/<part>_front.png, frames/<part>_iso.png
  base_target_preview.json    bbox, centre, size per part, plus render meta
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import os
import struct
import sys

import numpy as np

import mujoco

from mujoco_desktop_scene import select_gl_backend, unique_run_dir
import png_io

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS_ROOT = os.path.join(PROJECT_ROOT, "runs")
MESH_DIR = os.path.join(PROJECT_ROOT, "mod", "base_target_meshes")

WIDTH = 320
HEIGHT = 240

PARTS = (
    ("armor_plate", "armor_plate.stl", "base armour plate"),
    ("light_seat", "light_seat.stl", "guide-light seat"),
    ("light_ring", "light_ring.stl", "lamp retaining ring"),
)

VIEWS = (
    ("front", 180.0, -12.0),
    ("iso", 135.0, -22.0),
)

MM = 0.001


def read_stl_bbox(path):
    """Return (bbox_min, bbox_max, triangles) for a binary STL, in file units."""
    with open(path, "rb") as f:
        head = f.read(84)
        if len(head) < 84:
            raise ValueError(f"{path}: too short for a binary STL")
        n = struct.unpack("<I", head[80:84])[0]
        f.seek(84)
        data = f.read(n * 50)
    if len(data) != n * 50:
        raise ValueError(f"{path}: truncated STL ({len(data)} of {n * 50} bytes)")

    arr = np.frombuffer(data, dtype=np.uint8).reshape(n, 50)
    verts = arr[:, 12:48].copy().view("<f4").reshape(n, 3, 3).reshape(-1, 3)
    return verts.min(axis=0), verts.max(axis=0), n


def build_xml(mesh_abs, centre_mm, distance):
    """One static body, one mesh geom shifted so the part is centred on origin."""
    px, py, pz = (-centre_mm[0] * MM, -centre_mm[1] * MM, -centre_mm[2] * MM)
    return f"""<mujoco model="part_preview">
  <compiler angle="radian" autolimits="true" />
  <option timestep="0.002" gravity="0 0 0" />
  <visual>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}" />
    <headlight ambient="0.40 0.40 0.42" diffuse="0.6 0.6 0.6" specular="0.08 0.08 0.08"/>
    <map znear="0.005" zfar="50"/>
  </visual>
  <asset>
    <mesh name="part" file="{mesh_abs}" scale="0.001 0.001 0.001"/>
    <material name="part_mat" rgba="0.62 0.64 0.68 1" specular="0.10" shininess="0.30"/>
  </asset>
  <worldbody>
    <light name="key" pos="2 -2 3" dir="-0.5 0.5 -1" directional="true"/>
    <geom name="part_geom" type="mesh" mesh="part" pos="{px:.6f} {py:.6f} {pz:.6f}"
          material="part_mat"/>
  </worldbody>
</mujoco>
"""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=None,
                   help="output dir; must not exist. Omitted: runs/base_target_preview_<ts>")
    p.add_argument("--gl", default=os.environ.get("MUJOCO_GL") or "auto")
    args = p.parse_args(argv)

    out = os.path.abspath(args.out) if args.out else unique_run_dir(RUNS_ROOT, "base_target_preview")
    if args.out and os.path.exists(out):
        print(f"output path already exists: {out}", file=sys.stderr)
        return 2

    report = {"parts": [], "gl": None, "attempts": None}
    missing = []

    for name, fname, desc in PARTS:
        path = os.path.join(MESH_DIR, fname)
        if not os.path.isfile(path):
            missing.append(path)
            continue
        lo, hi, ntri = read_stl_bbox(path)
        centre = (lo + hi) / 2.0
        size = hi - lo
        report["parts"].append({
            "name": name,
            "description": desc,
            "mesh": os.path.relpath(path, PROJECT_ROOT).replace("\\", "/"),
            "triangles": int(ntri),
            "bbox_min_mm": [round(float(v), 3) for v in lo],
            "bbox_max_mm": [round(float(v), 3) for v in hi],
            "centre_mm": [round(float(v), 3) for v in centre],
            "size_mm": [round(float(v), 3) for v in size],
            "size_m": [round(float(v) * MM, 4) for v in size],
            "max_dim_m": round(float(size.max()) * MM, 4),
        })

    if missing:
        for m in missing:
            print(f"missing mesh: {m}", file=sys.stderr)
        print("run step_to_stl.py first", file=sys.stderr)
        return 2

    backend, attempts = select_gl_backend(args.gl)
    report["gl"] = backend
    report["attempts"] = attempts

    os.makedirs(os.path.join(out, "frames"), exist_ok=False)

    for part, (name, fname, _desc) in zip(report["parts"], PARTS):
        mesh_abs = os.path.join(MESH_DIR, fname).replace("\\", "/")
        centre = part["centre_mm"]
        distance = max(0.12, part["max_dim_m"] * 2.3)

        model = mujoco.MjModel.from_xml_string(
            build_xml(mesh_abs, centre, distance))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        renderer = mujoco.Renderer(model, HEIGHT, WIDTH)

        for view, azimuth, elevation in VIEWS:
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = (0.0, 0.0, 0.0)
            cam.distance = distance
            cam.azimuth = azimuth
            cam.elevation = elevation
            renderer.update_scene(data, camera=cam)
            img = np.asarray(renderer.render()).copy()
            png_io.write_png(os.path.join(out, "frames", f"{name}_{view}.png"), img)

        renderer.close()

    report["frames"] = sorted(os.listdir(os.path.join(out, "frames")))
    with open(os.path.join(out, "base_target_preview.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    for part in report["parts"]:
        print(f"{part['name']:12s} size_m={part['size_m']} tris={part['triangles']}")
    print("output:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
