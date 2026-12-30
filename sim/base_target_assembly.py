#!/usr/bin/env python3
"""Assemble the community base guide-light target from its three STEP parts.

Why this file exists
--------------------
The published model is three separate SolidWorks *part* files, each exported in
its own coordinate frame.  No assembly transform ships with them, so the
placement below is reconstructed, not authoritative:

* ``light_seat``  - the V-shaped front frame; its lamp bore is the aim point.
  The bore was measured from the mesh (see ``mod/base_target_meshes/*.json``
  and the circle probe): centre ``(0, -44.63, 1022.80) mm`` in part
  coordinates, axis tilted ``14.55 deg`` about +X away from -Y.
* ``light_ring``  - the bezel, 76 mm OD / ~66 mm bore, 9 mm thick, concentric
  with the seat bore and sitting on its front face.
* ``armor_plate`` - the armoured backing with the base number, behind the seat.

Every placement constant is declared in ``ASSEMBLY`` below and is echoed into
the run report, so an exact assembly STEP can replace these numbers later
without touching the code.

Outputs (``runs/base_target_assembly_<timestamp>/``):
  scene.xml, assembly.json, frames/*.png
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import math
import os
import sys

import numpy as np

import mujoco

from mujoco_desktop_scene import select_gl_backend, unique_run_dir
import png_io

PROJECT_ROOT = str(_REPO_ROOT)
RUNS_ROOT = os.path.join(PROJECT_ROOT, "runs")
MESH_DIR = os.path.join(PROJECT_ROOT, "mod", "base_target_meshes")

WIDTH = 480
HEIGHT = 360
MM = 0.001

# --- measured part geometry (part coordinates, millimetres) ---
SEAT_BORE_CENTRE = (0.0, -44.63, 1022.80)
SEAT_BORE_TILT_RAD = math.radians(-14.55)   # rotation about +X to face -Y
RING_CENTRE = (0.0, 4.5, 0.0)
ARMOR_CENTRE = (118.75, 29.03, -83.25)

# --- reconstructed relative placement (metres, target frame) ---
ASSEMBLY = {
    "seat": {"offset": (0.0, 0.0, 0.0), "note": "bore centre at target origin"},
    "ring": {"offset": (0.0, -0.004, 0.0), "note": "4 mm proud of the seat face"},
    "armor": {"offset": (0.0, 0.085, -0.035), "note": "backing plate behind the seat"},
}


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def seat_translation():
    """Body offset that brings the seat bore centre to the target origin."""
    c = np.array(SEAT_BORE_CENTRE) * MM
    return -rot_x(SEAT_BORE_TILT_RAD) @ c


def build_xml():
    seat_pos = seat_translation() + np.array(ASSEMBLY["seat"]["offset"])
    ring_pos = -np.array(RING_CENTRE) * MM + np.array(ASSEMBLY["ring"]["offset"])
    armor_pos = -np.array(ARMOR_CENTRE) * MM + np.array(ASSEMBLY["armor"]["offset"])

    def fmt(v):
        return " ".join(f"{x:.6f}" for x in v)

    meshes = "\n    ".join(
        f'<mesh name="{n}" file="{(os.path.join(MESH_DIR, f)).replace(os.sep, "/")}" '
        f'scale="0.001 0.001 0.001"/>'
        for n, f in (("seat", "light_seat.stl"),
                     ("ring", "light_ring.stl"),
                     ("armor", "armor_plate.stl"))
    )
    return f"""<mujoco model="base_target_assembly">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 0"/>
  <visual>
    <global offwidth="{WIDTH}" offheight="{HEIGHT}"/>
    <headlight ambient="0.55 0.55 0.58" diffuse="0.55 0.55 0.55" specular="0.08 0.08 0.08"/>
    <map znear="0.005" zfar="50"/>
  </visual>
  <asset>
    {meshes}
    <material name="seat_mat" rgba="0.24 0.25 0.27 1" specular="0.10" shininess="0.30"/>
    <material name="ring_mat" rgba="0.16 0.17 0.19 1" specular="0.35" shininess="0.60"/>
    <material name="armor_mat" rgba="0.29 0.30 0.32 1" specular="0.08" shininess="0.25"/>
    <material name="lamp_mat" rgba="0.66 0.68 0.71 1" specular="0.25" shininess="0.50"/>
  </asset>
  <worldbody>
    <light name="key" pos="1.5 -2.0 2.5" dir="-0.45 0.6 -1" directional="true"
           diffuse="0.7 0.7 0.7"/>
    <light name="fill" pos="-1.5 1.5 1.5" dir="0.5 -0.5 -1" directional="true"
           diffuse="0.35 0.35 0.38"/>
    <body name="base_target" pos="0 0 0">
      <geom name="seat" type="mesh" mesh="seat" pos="{fmt(seat_pos)}"
            euler="{SEAT_BORE_TILT_RAD:.6f} 0 0" material="seat_mat"/>
      <geom name="armor" type="mesh" mesh="armor" pos="{fmt(armor_pos)}"
            material="armor_mat"/>
      <geom name="ring" type="mesh" mesh="ring" pos="{fmt(ring_pos)}"
            material="ring_mat"/>
      <geom name="lamp" type="cylinder" size="0.020 0.004" euler="1.5708 0 0"
            pos="0 -0.006 0" material="lamp_mat"/>
      <site name="base_target" pos="0 0 0" size="0.01" rgba="1 0 0 0"/>
    </body>
  </worldbody>
</mujoco>
"""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=None,
                   help="output dir; must not exist. Omitted: runs/base_target_assembly_<ts>")
    p.add_argument("--gl", default=os.environ.get("MUJOCO_GL") or "auto")
    args = p.parse_args(argv)

    out = os.path.abspath(args.out) if args.out else unique_run_dir(RUNS_ROOT, "base_target_assembly")
    if args.out and os.path.exists(out):
        print(f"output path already exists: {out}", file=sys.stderr)
        return 2

    for _, f in (("seat", "light_seat.stl"), ("ring", "light_ring.stl"), ("armor", "armor_plate.stl")):
        path = os.path.join(MESH_DIR, f)
        if not os.path.isfile(path):
            print(f"missing mesh: {path}", file=sys.stderr)
            return 2

    backend, attempts = select_gl_backend(args.gl)

    os.makedirs(os.path.join(out, "frames"), exist_ok=False)
    scene_path = os.path.join(out, "scene.xml")
    xml = build_xml()
    with open(scene_path, "w", encoding="utf-8") as f:
        f.write(xml)

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    views = (("az000", 0.0, -8.0), ("az090", 90.0, -8.0),
             ("az180", 180.0, -8.0), ("az270", 270.0, -8.0),
             ("iso", 145.0, -22.0), ("top", 180.0, -70.0))
    for name, az, el in views:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = (0.0, 0.0, 0.0)
        cam.distance = 0.52
        cam.azimuth = az
        cam.elevation = el
        renderer.update_scene(data, camera=cam)
        png_io.write_png(os.path.join(out, "frames", f"{name}.png"),
                         np.asarray(renderer.render()).copy())
    renderer.close()

    report = {
        "gl": backend,
        "attempts": attempts,
        "units": "mm in source STL, scaled by 0.001 in MJCF",
        "part_geometry_mm": {
            "seat_bore_centre": SEAT_BORE_CENTRE,
            "seat_bore_tilt_deg": round(math.degrees(SEAT_BORE_TILT_RAD), 3),
            "ring_centre": RING_CENTRE,
            "armor_centre": ARMOR_CENTRE,
        },
        "placement_m": {k: {"offset": list(v["offset"]), "note": v["note"]}
                        for k, v in ASSEMBLY.items()},
        "frame": "target origin = lamp bore centre; target faces -Y",
        "provenance": "reconstructed placement, not from the SolidWorks assembly",
    }
    with open(os.path.join(out, "assembly.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("output:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
