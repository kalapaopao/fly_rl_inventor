"""Export STEP face colors as separate MuJoCo visual meshes."""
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
from collections import defaultdict
import json
from pathlib import Path

import gmsh
import numpy as np
import fast_simplification

from decimate_stl import write_stl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("--out", required=True)
    parser.add_argument("--placement", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    shift = np.array(json.loads(Path(args.placement).read_text())["shift_mm"])
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.importShapes(args.source)
        gmsh.model.occ.synchronize()
        surfaces = gmsh.model.getEntities(2)
        colors = {tag: gmsh.model.getColor(dim, tag) for dim, tag in surfaces}
        gmsh.option.setNumber("Mesh.MeshSizeMax", 6)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 1.5)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.model.mesh.generate(2)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(tags)
        sorted_tags = tags[order]
        points = np.asarray(coords).reshape(-1, 3)[order] + shift
        groups = defaultdict(list)
        for _, tag in surfaces:
            types, _, nodes = gmsh.model.mesh.getElements(2, tag)
            for kind, connectivity in zip(types, nodes):
                if kind != 2:
                    raise ValueError(f"unsupported surface element {kind}")
                groups[colors[tag]].append(np.searchsorted(sorted_tags, connectivity).reshape(-1, 3))
        report = {"source": str(Path(args.source).resolve()), "groups": []}
        for index, (color, triangles) in enumerate(sorted(groups.items())):
            faces = np.concatenate(triangles)
            used, inverse = np.unique(faces, return_inverse=True)
            vertices = points[used].astype(np.float32)
            faces = inverse.reshape(-1, 3).astype(np.int32)
            original_faces = len(faces)
            if len(faces) > 160000:
                vertices, faces = fast_simplification.simplify(
                    vertices, faces, target_count=160000)
            filename = f"color_{index:02d}.stl"
            write_stl(str(out / filename), vertices, faces)
            report["groups"].append({"file": filename, "rgba": [c / 255 for c in color],
                                      "faces": len(faces), "faces_before": original_faces})
        (out / "colors.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"exported {len(groups)} original colors to {out}", flush=True)
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    main()
