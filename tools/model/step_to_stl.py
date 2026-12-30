#!/usr/bin/env python3
"""Tessellate a STEP (AP203/AP214) solid into a binary STL for MuJoCo.

The CAD models used by this project are SolidWorks exports in millimetres.
MuJoCo works in metres, so the geometry is written with its native
millimetre coordinates and the caller is expected to apply
``scale="0.001 0.001 0.001"`` on the ``<mesh>`` element.  Keeping the
scale out of the mesh file makes the STL reusable and keeps the unit
conversion visible in the MJCF.

Requires ``gmsh`` (its bundled OpenCASCADE kernel reads STEP):

    ~/.venvs/licheerv-sim/bin/python -m pip install --no-cache-dir gmsh

Usage
-----
    python step_to_stl.py PART.STEP -o out/part.stl
    python step_to_stl.py PART.STEP -o out/part.stl --deflection 0.3 --json out/part.json

Exit codes: 0 success, 2 bad arguments or input, 3 tessellation produced no
triangles.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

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


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", help="input STEP file")
    p.add_argument("-o", "--out", required=True, help="output STL path")
    p.add_argument("--deflection", type=float, default=0.5,
                   help="max element size in model units (mm); default 0.5")
    p.add_argument("--deflection-angle", type=float, default=0.35,
                   help="curvature angle in radians; default 0.35")
    p.add_argument("--json", default=None, help="write a JSON report here")
    p.add_argument("--quiet", action="store_true", help="suppress gmsh logging")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if not os.path.isfile(args.step):
        print(f"input not found: {args.step}", file=sys.stderr)
        return 2
    if args.deflection <= 0 or args.deflection_angle <= 0:
        print("deflection and deflection-angle must be positive", file=sys.stderr)
        return 2

    import gmsh

    gmsh.initialize()
    try:
        if args.quiet:
            gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Geometry.OCCScaling", 1.0)

        gmsh.model.occ.importShapes(args.step)
        gmsh.model.occ.synchronize()

        volumes = gmsh.model.getEntities(3)
        surfaces = gmsh.model.getEntities(2)
        if not volumes and not surfaces:
            print("STEP contains no volumes or surfaces", file=sys.stderr)
            return 2

        entities = volumes if volumes else surfaces
        xmin = ymin = zmin = float("inf")
        xmax = ymax = zmax = float("-inf")
        for dim, tag in entities:
            bb = gmsh.model.getBoundingBox(dim, tag)
            xmin, ymin, zmin = min(xmin, bb[0]), min(ymin, bb[1]), min(zmin, bb[2])
            xmax, ymax, zmax = max(xmax, bb[3]), max(ymax, bb[4]), max(zmax, bb[5])

        gmsh.option.setNumber("Mesh.MeshSizeMax", args.deflection)
        gmsh.option.setNumber("Mesh.MeshSizeMin", args.deflection / 8.0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.Binary", 1)

        gmsh.model.mesh.generate(2)
        gmsh.write(args.out)
    finally:
        gmsh.finalize()

    if not os.path.isfile(args.out):
        print("gmsh did not produce an output file", file=sys.stderr)
        return 3

    size = os.path.getsize(args.out)
    triangles = (size - 84) // 50 if size >= 84 else 0
    if triangles <= 0:
        print("output STL has no triangles", file=sys.stderr)
        return 3

    report = {
        "source": os.path.basename(args.step),
        "output": os.path.basename(args.out),
        "units": "mm",
        "bbox_mm": {
            "min": [round(xmin, 4), round(ymin, 4), round(zmin, 4)],
            "max": [round(xmax, 4), round(ymax, 4), round(zmax, 4)],
        },
        "size_mm": [round(xmax - xmin, 4), round(ymax - ymin, 4), round(zmax - zmin, 4)],
        "triangles": triangles,
        "stl_bytes": size,
        "deflection_mm": args.deflection,
        "deflection_angle_rad": args.deflection_angle,
    }

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
