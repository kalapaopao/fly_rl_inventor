#!/usr/bin/env python3
"""Re-centre a binary STL so its bbox bottom sits at z=0 and its xy centre at the origin.

MuJoCo re-centres meshes on load, which makes "where does this geom end up"
depend on internals rather than on the file.  Pre-centring the file removes
that ambiguity: the geom ``pos`` is then simply the desired world position.

Usage: python recentre_stl.py IN.stl -o OUT.stl [--json OUT.json]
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)

    with open(args.src, "rb") as f:
        header = f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        raw = f.read(n * 50)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n, 50).copy()

    # arr[:, 12:48] is a non-contiguous view; .view() on it yields a copy, so
    # the shift has to be written back through the same slice.
    verts = arr[:, 12:48].copy().view("<f4").reshape(-1, 3)
    lo, hi = verts.min(0), verts.max(0)
    shift = np.array([-(lo[0] + hi[0]) / 2.0,
                      -(lo[1] + hi[1]) / 2.0,
                      -lo[2]], dtype=np.float32)
    verts = verts + shift
    arr[:, 12:48] = verts.view(np.uint8).reshape(n, 36)

    # recompute face normals after the shift (translation only, so unchanged,
    # but the file is rewritten and consistency is cheap)
    tri = verts.reshape(-1, 3, 3).astype(np.float64)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    ln[ln == 0] = 1.0
    normals = (nrm / ln[:, None]).astype("<f4")
    arr[:, 0:12] = normals.view(np.uint8).reshape(n, 12)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(b"recentred by recentre_stl.py".ljust(80, b" "))
        f.write(struct.pack("<I", n))
        f.write(arr.tobytes())

    new_lo, new_hi = verts.min(0), verts.max(0)
    report = {
        "source": os.path.basename(args.src),
        "output": os.path.basename(args.out),
        "units": "mm",
        "faces": int(n),
        "shift_mm": [round(float(v), 4) for v in shift],
        "bbox_mm": {"min": [round(float(v), 3) for v in new_lo],
                     "max": [round(float(v), 3) for v in new_hi]},
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
