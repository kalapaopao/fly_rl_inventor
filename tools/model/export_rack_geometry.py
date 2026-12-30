"""Export separated rack components from the inspected STEP assembly."""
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

import json
from pathlib import Path
import re

import fast_simplification
import gmsh
import numpy as np

from decimate_stl import write_stl


def sample_periodic_face(face, orientation):
    """Tessellate a periodic CAD patch directly when Gmsh's mesher rejects it."""
    low, high = map(np.asarray, gmsh.model.getParametrizationBounds(2, face))
    if not np.all(np.isfinite([low, high])):
        raise ValueError(f"unbounded periodic face {face}")
    middle = (low + high) / 2
    counts = []
    for axis in (0, 1):
        probe = np.tile(middle, (33, 1))
        probe[:, axis] = np.linspace(low[axis], high[axis], len(probe))
        xyz = np.array(gmsh.model.getValue(2, face, probe.reshape(-1))).reshape(-1, 3)
        length = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
        counts.append(int(np.clip(np.ceil(length) + 1, 17, 257)))
    u, v = np.meshgrid(np.linspace(low[0], high[0], counts[0]),
                       np.linspace(low[1], high[1], counts[1]), indexing="ij")
    uv = np.column_stack((u.reshape(-1), v.reshape(-1)))
    points = np.array(gmsh.model.getValue(2, face, uv.reshape(-1))).reshape(-1, 3)
    indices = np.arange(len(uv)).reshape(counts)
    a, b = indices[:-1, :-1].reshape(-1), indices[1:, :-1].reshape(-1)
    c, d = indices[1:, 1:].reshape(-1), indices[:-1, 1:].reshape(-1)
    faces = np.concatenate((np.column_stack((a, b, c)), np.column_stack((a, c, d))))
    centers = uv[faces].mean(axis=1)
    inside = np.array([bool(gmsh.model.isInside(2, face, point.tolist(), parametric=True))
                       for point in centers])
    faces, centers = faces[inside], centers[inside]
    triangle = points[faces]
    normals = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    valid = np.linalg.norm(normals, axis=1) > 1e-12
    faces, centers, normals = faces[valid], centers[valid], normals[valid]
    expected = np.array(gmsh.model.getNormal(face, centers.reshape(-1))).reshape(-1, 3)
    reverse = np.sum(normals * expected * orientation, axis=1) < 0
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    if not len(faces) or not np.all(np.isfinite(points)):
        raise ValueError(f"failed to tessellate periodic face {face}")
    return points, faces.astype(np.int32)


def main():
    project = _PROJECT_ROOT
    inspection = project / "runs" / "rail_step_inspection"
    out = project / "mod" / "rack_mechanism"
    out.mkdir(exist_ok=True)
    groups = json.loads((inspection / "groups.json").read_text(encoding="utf-8"))
    by_name = {}
    for group in groups:
        by_name.setdefault(group["name"], []).extend(group["volumes"])
    moving = {part["tag"] for name in ("镖体转配", "减震装配部分") for part in by_name[name]}
    cache = out / "tessellation.npz"
    if not cache.exists():
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 1)
            gmsh.option.setNumber("Geometry.OCCImportLabels", 0)
            print("Loading cached geometry", flush=True)
            gmsh.model.occ.importShapes(str(inspection / "parts" / "rack_only.step"))
            gmsh.model.occ.synchronize()
            print("Selecting rack surfaces", flush=True)
            selected_solids = gmsh.model.getEntities(3)
            full_solids = json.loads((inspection / "fast_solids.json").read_text())
            full_centers = np.array([item["center"] for item in full_solids])
            owners = {}
            orientations = {}
            for dim, tag in selected_solids:
                center = np.array(gmsh.model.occ.getCenterOfMass(dim, tag))
                error = np.linalg.norm(full_centers - center, axis=1)
                index = int(np.argmin(error))
                if error[index] > 0.001:
                    raise ValueError(f"solid {tag} could not be matched to its assembly")
                for _, face in gmsh.model.getBoundary([(dim, tag)], oriented=True):
                    owners[abs(face)] = full_solids[index]["tag"]
                    orientations[abs(face)] = 1 if face > 0 else -1
            print(f"Meshing {len(selected_solids)} rack solids", flush=True)
            gmsh.option.setNumber("Mesh.MeshSizeMax", 6)
            gmsh.option.setNumber("Mesh.MeshSizeMin", 0.05)
            gmsh.option.setNumber("Mesh.Algorithm", 6)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh.option.setNumber("Mesh.MeshOnlyVisible", 1)
            gmsh.option.setNumber("Mesh.MeshOnlyEmpty", 1)
            warnings = []
            extra_faces = {}
            for attempt in range(65):
                try:
                    gmsh.model.mesh.generate(2)
                    break
                except Exception as error:
                    match = re.search(r"periodic surface (\d+)", str(error))
                    if not match:
                        raise
                    face = int(match[1])
                    area = gmsh.model.occ.getMass(2, face)
                    if face in extra_faces:
                        raise
                    extra_faces[face] = sample_periodic_face(face, orientations[face])
                    warnings.append({"face": face, "area_mm2": area,
                                     "recovery": "CAD parametric tessellation",
                                     "bbox_mm": list(gmsh.model.getBoundingBox(2, face))})
                    (out / "conversion_warnings.json").write_text(json.dumps(warnings, indent=2))
                    print(f"Parametric recovery for face {face}: {area:.6f} mm2", flush=True)
                    gmsh.model.setVisibility([(2, face)], 0)
            else:
                raise ValueError("Too many unmeshable CAD faces")
            tags, coords, _ = gmsh.model.mesh.getNodes()
            order = np.argsort(tags)
            sorted_tags = tags[order]
            points = np.asarray(coords).reshape(-1, 3)[order]
            faces, volume_tags = [], []
            for dim, tag in gmsh.model.getEntities(2):
                if tag in extra_faces:
                    continue
                types, _, nodes = gmsh.model.mesh.getElements(dim, tag)
                for kind, connectivity in zip(types, nodes):
                    if kind != 2:
                        raise ValueError(f"unsupported element {kind}")
                    triangles = np.searchsorted(sorted_tags, connectivity).reshape(-1, 3)
                    faces.append(triangles.astype(np.int32))
                    volume_tags.append(np.full(len(triangles), owners[tag], dtype=np.int32))
            for tag, (vertices, triangles) in extra_faces.items():
                faces.append(triangles + len(points))
                volume_tags.append(np.full(len(triangles), owners[tag], dtype=np.int32))
                points = np.concatenate((points, vertices))
            np.savez(cache, points=points, faces=np.concatenate(faces), owners=np.concatenate(volume_tags))
        finally:
            gmsh.finalize()
    data = np.load(cache)
    points, faces, owners = data["points"], data["faces"], data["owners"]
    shaft = by_name["固定轴"][0]
    beam = by_name["行程主铝管"][0]
    feet = by_name["脚垫"]
    floor_origin = np.mean([foot["center"] for foot in feet], axis=0)
    up = np.linalg.eigh(feet[0]["inertia"])[1][:, -1]
    if np.dot(up, np.array(shaft["center"]) - floor_origin) < 0:
        up = -up
    forward = np.linalg.eigh(beam["inertia"])[1][:, 0]
    if np.dot(up, forward) < 0:
        forward = -forward
    horizontal = forward - up * np.dot(forward, up)
    horizontal /= np.linalg.norm(horizontal)
    right = np.cross(horizontal, up)
    basis = np.vstack((right, horizontal, up))
    points = (points - floor_origin) @ basis.T
    floor_offset = points[faces].reshape(-1, 3)[:, 2].min()
    points[:, 2] -= floor_offset
    pivot = basis @ (np.array(shaft["center"]) - floor_origin)
    pivot[2] -= floor_offset
    pivot *= 0.001
    direction = basis @ forward
    axis = basis @ np.linalg.eigh(shaft["inertia"])[1][:, 0]
    if np.cross(axis, direction)[2] < 0:
        axis = -axis
    beam_points = points[np.unique(faces[owners == beam["tag"]])].astype(float) * 0.001
    center = basis @ (np.array(beam["center"]) - floor_origin)
    center[2] -= floor_offset
    center *= 0.001
    end = center + direction * ((beam_points - center) @ direction).max()
    beam_length = np.ptp(beam_points @ direction)
    control_pivot = end - direction * beam_length
    normal = np.cross(axis, direction)
    normal /= np.linalg.norm(normal)
    ship_center = end - direction * (0.09427448 + 0.03) + normal * 0.035
    config = {"source": "Arrow rack model.stp", "pivot_m": pivot.tolist(),
              "pitch_pivot_m": control_pivot.tolist(),
              "mechanism_mode": "fixed-base schematic yaw/pitch fixture",
              "pitch_axis": axis.tolist(), "forward": direction.tolist(),
              "ship_center_m": ship_center.tolist(),
              "reference_angle_deg": float(np.degrees(np.arcsin(direction[2]))), "meshes": []}
    mask = np.isin(owners, list(moving))
    for name, selected in [("base", ~mask), ("stage", mask)]:
        source_faces = faces[selected]
        used, inverse = np.unique(source_faces, return_inverse=True)
        vertices = points[used].astype(np.float32)
        if name == "stage":
            vertices -= pivot.astype(np.float32) * 1000
        triangles = inverse.reshape(-1, 3).astype(np.int32)
        if len(triangles) > 160000:
            vertices, triangles = fast_simplification.simplify(vertices, triangles, target_count=160000)
        filename = f"{name}.stl"
        write_stl(str(out / filename), vertices, triangles)
        for collision in (False, True):
            config["meshes"].append({"name": f"rail_{name}_{'collision' if collision else 'visual'}",
                                     "body": name, "file": filename, "rgba": [0.6, 0.62, 0.65, 1],
                                     "collision": collision})
        print(f"{name}: {len(triangles)} faces", flush=True)
    (out / "mechanism.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config), flush=True)


if __name__ == "__main__":
    main()
