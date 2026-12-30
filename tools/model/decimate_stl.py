#!/usr/bin/env python3
"""Decimate a binary STL so MuJoCo will load it.

MuJoCo's STL decoder accepts at most 200 000 faces per mesh, and the field
installations come out of STEP tessellation an order of magnitude larger
(the arrow rack alone is ~14.7 M faces).  The installations are visual-only
props, so quadric edge collapse down to a fixed face budget costs nothing that
matters here.

Pipeline: read binary STL -> weld coincident vertices -> collapse -> write
binary STL.

Usage:
    python decimate_stl.py IN.stl -o OUT.stl --faces 150000
    python decimate_stl.py IN.stl -o OUT.stl --faces 150000 --tolerance-mm 0.02

Requires ``fast-simplification``:

    ~/.venvs/licheerv-sim/bin/python -m pip install --no-cache-dir fast-simplification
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
import struct
import sys

import numpy as np

MUJOCO_FACE_LIMIT = 200000


def read_stl(path):
    """Return (vertices float32 (n,3), faces int32 (m,3)) of a binary STL."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(84)
        if len(head) < 84:
            raise ValueError(f"{path}: too short to be a binary STL")
        n = struct.unpack("<I", head[80:84])[0]
        expected = 84 + n * 50
        if expected != size:
            raise ValueError(f"{path}: expected {expected} bytes for {n} faces, got {size}")
        raw = f.read(n * 50)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n, 50)
    verts = arr[:, 12:48].copy().view("<f4").reshape(-1, 3)
    faces = np.arange(n * 3, dtype=np.int64).reshape(-1, 3)
    return verts, faces


def weld(verts, faces, tol_mm):
    """Merge vertices closer than ``tol_mm`` and drop degenerate faces."""
    q = np.round(verts.astype(np.float64) / tol_mm).astype(np.int64)
    q -= q.min(axis=0)
    span = int(q.max()) + 1
    bits = max(1, int(np.ceil(np.log2(max(span, 2)))))
    if 3 * bits > 62:
        raise ValueError(f"tolerance {tol_mm} mm too fine for this model extent")
    keys = (q[:, 0] << (2 * bits)) | (q[:, 1] << bits) | q[:, 2]
    uniq, first_idx, inverse = np.unique(keys, return_index=True, return_inverse=True)
    points = verts[first_idx]
    remapped = inverse[faces]
    keep = ((remapped[:, 0] != remapped[:, 1])
            & (remapped[:, 1] != remapped[:, 2])
            & (remapped[:, 0] != remapped[:, 2]))
    return points, remapped[keep].astype(np.int32), int((~keep).sum())


def write_stl(path, points, faces):
    """Write a binary STL with per-face normals."""
    p = points.astype(np.float64)[faces]                    # (m, 3, 3)
    normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    normals = (normals / lengths[:, None]).astype("<f4")

    record = np.zeros(len(faces), dtype=[
        ("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    record["normal"] = normals
    record["v"] = p.astype("<f4")
    with open(path, "wb") as f:
        f.write(b"decimated by decimate_stl.py".ljust(80, b" "))
        f.write(struct.pack("<I", len(faces)))
        f.write(record.tobytes())


def cluster_vertices(points, faces, cell_mm):
    """Voxel-cluster vertices onto a ``cell_mm`` grid and rebuild the faces.

    Quadric edge collapse stalls on assemblies made of thousands of separate
    small parts (each shell has its own collapse floor).  Clustering works per
    vertex instead, so it keeps reducing no matter how fragmented the model is;
    the price is that features thinner than the cell disappear, which is fine
    for a distant visual prop.
    """
    q = np.round(points.astype(np.float64) / cell_mm).astype(np.int64)
    q -= q.min(axis=0)
    span = int(q.max()) + 1
    bits = max(1, int(np.ceil(np.log2(max(span, 2)))))
    if 3 * bits > 62:
        raise ValueError(f"cell {cell_mm} mm too fine for this model extent")
    keys = (q[:, 0] << (2 * bits)) | (q[:, 1] << bits) | q[:, 2]
    uniq, inverse = np.unique(keys, return_inverse=True)
    # representative point per cell: the cell centre
    cu = np.zeros((len(uniq), 3), dtype=np.float64)
    inv_flat = inverse
    np.add.at(cu, inv_flat, points)
    counts = np.bincount(inv_flat, minlength=len(uniq)).astype(np.float64)
    counts[counts == 0] = 1.0
    cu /= counts[:, None]

    remapped = inverse[faces]
    keep = ((remapped[:, 0] != remapped[:, 1])
            & (remapped[:, 1] != remapped[:, 2])
            & (remapped[:, 0] != remapped[:, 2]))
    return cu.astype(np.float32), remapped[keep].astype(np.int32), int((~keep).sum())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--faces", type=int, default=150000,
                   help=f"target face count (MuJoCo limit is {MUJOCO_FACE_LIMIT})")
    p.add_argument("--tolerance-mm", type=float, default=0.05,
                   help="vertex welding tolerance in model units; default 0.05 mm")
    p.add_argument("--cluster-mm", type=float, default=0.0,
                   help="voxel-cluster vertices on this grid before simplifying; "
                        "0 disables.  Use it for fragmented assemblies.")
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)

    if args.faces > MUJOCO_FACE_LIMIT:
        print(f"--faces must be <= {MUJOCO_FACE_LIMIT}", file=sys.stderr)
        return 2
    if not os.path.isfile(args.src):
        print(f"input not found: {args.src}", file=sys.stderr)
        return 2

    import fast_simplification

    verts, faces = read_stl(args.src)
    n_src = len(faces)
    print(f"read      : {n_src:,} faces, {len(verts):,} vertex refs")

    points, faces, dropped = weld(verts, faces, args.tolerance_mm)
    print(f"welded    : {len(points):,} vertices, {len(faces):,} faces "
          f"({dropped:,} degenerate dropped)")

    if args.cluster_mm > 0.0:
        points, faces, dropped2 = cluster_vertices(points, faces, args.cluster_mm)
        print(f"clustered : {len(points):,} vertices, {len(faces):,} faces "
              f"({dropped2:,} degenerate dropped, cell {args.cluster_mm} mm)")

    if len(faces) > args.faces:
        reduction = 1.0 - args.faces / len(faces)
        points, faces = fast_simplification.simplify(
            points.astype(np.float32), faces, target_reduction=float(reduction))
        print(f"simplified: {len(faces):,} faces (target {args.faces:,})")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_stl(args.out, points, faces)

    lo = points.min(axis=0)
    hi = points.max(axis=0)
    report = {
        "source": os.path.basename(args.src),
        "output": os.path.basename(args.out),
        "units": "mm",
        "faces_in": n_src,
        "faces_out": int(len(faces)),
        "vertices_out": int(len(points)),
        "bbox_mm": {"min": [round(float(v), 3) for v in lo],
                     "max": [round(float(v), 3) for v in hi]},
        "bytes_out": os.path.getsize(args.out),
        "weld_tolerance_mm": args.tolerance_mm,
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
