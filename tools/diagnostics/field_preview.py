#!/usr/bin/env python3
"""Render each converted field installation on its own, from four sides.

The installations arrive as complete assemblies in their own SolidWorks frames,
so before placing them we need to see which face points where and how tall each
one really is.

Usage: python field_preview.py OUTDIR
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import os
import sys

import numpy as np

import mujoco

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import png_io

PROJECT = os.path.dirname(os.path.abspath(__file__))
MESH_DIR = os.path.join(PROJECT, "mod", "field_meshes")

VIEWS = (("front_negY", 270.0), ("back_posY", 90.0),
         ("right_posX", 0.0), ("left_negX", 180.0))

INSTALLATIONS = (
    ("field_base", "field_base_small.stl"),
    ("field_outpost", "field_outpost_small.stl"),
    ("field_rack", "field_rack_6.stl"),
)


def bbox_of(name):
    stem = os.path.splitext(name)[0]
    with open(os.path.join(MESH_DIR, stem + ".json"), encoding="utf-8") as f:
        meta = json.load(f)
    lo = np.array(meta["bbox_mm"]["min"], dtype=float) * 0.001
    hi = np.array(meta["bbox_mm"]["max"], dtype=float) * 0.001
    return lo, hi


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, fname in INSTALLATIONS:
        path = os.path.join(MESH_DIR, fname)
        if not os.path.isfile(path):
            print(f"missing: {path}")
            continue
        lo, hi = bbox_of(fname)
        size = hi - lo
        centre = (lo + hi) / 2.0
        dist = max(0.6, float(size.max()) * 2.0)

        xml = f"""<mujoco>
  <compiler angle="radian"/>
  <visual><global offwidth="320" offheight="240"/>
    <headlight ambient="0.55 0.55 0.58" diffuse="0.6 0.6 0.6"/></visual>
  <asset>
    <mesh name="m" file="{path}" scale="0.001 0.001 0.001"/>
    <material name="mat" rgba="0.62 0.66 0.72 1"/>
  </asset>
  <worldbody>
    <light name="key" pos="2 -2 3" dir="-0.5 0.5 -1" directional="true"/>
    <geom name="g" type="mesh" mesh="m" pos="{-centre[0]:.4f} {-centre[1]:.4f} {-centre[2]:.4f}"
          material="mat"/>
  </worldbody>
</mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        renderer = mujoco.Renderer(model, 240, 320)

        for view, az in VIEWS:
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = (0.0, 0.0, 0.0)
            cam.distance = dist
            cam.azimuth = az
            cam.elevation = -10.0
            renderer.update_scene(data, camera=cam)
            png_io.write_png(os.path.join(out, f"{name}_{view}.png"),
                             np.asarray(renderer.render()).copy())
        renderer.close()
        print(f"{name}: size_m {np.round(size,3)} centre {np.round(centre,3)}")
    print("out:", out)


if __name__ == "__main__":
    main()
