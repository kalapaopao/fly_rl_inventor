#!/usr/bin/env python3
"""Dart flight scene: launch the guided dart at a stylized RM base.

Scene contents
--------------
* the exported four-fin guided dart (``mod/generated_robot-mjcf/robot.xml``,
  patched at load time with ``inertia="shell"`` because the exporter produces
  thin-shell meshes),
* a stylized RM base with a lit green target panel on the side facing the
  launcher, plus a ``site`` named ``base_target`` marking the panel centre,
* a simple visual launch stand at the origin of the flight,
* two cameras: ``overview`` (whole flight) and ``base`` (close-up of the
  target panel, so a hit is visible).

Physics behaviour in this scene: the dart is released from the stand with an
initial speed toward the base and flies ballistically (fins at neutral
control).  Contacts are ON, so the dart can actually hit the base and the
floor.  No reward, no training code - this is scene building only.

Outputs (under ``runs/dart_scene_<timestamp>/``):
  scene.xml          the exact MJCF used (mesh paths absolute)
  manifest.jsonl     one record per frame: sim time, dart pose, target distance
  run.json           parameters and check results
  frames/*.png       overview and base camera frames
"""

import argparse
import datetime
import json
import math
import os
import re
import struct
import sys

import numpy as np

import mujoco

from mujoco_desktop_scene import select_gl_backend, unique_run_dir  # reuse accepted tooling
import png_io

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS_ROOT = os.path.join(PROJECT_ROOT, "runs")
DART_XML = os.path.join(PROJECT_ROOT, "mod", "generated_robot-mjcf", "robot.xml")

WIDTH = 480
HEIGHT = 360

# --- flight geometry (all SI) ---
# Muzzle: measured from the rack mesh (mod/field_meshes/rack_muzzle.json) in the
# rack's own frame, then transformed by the rack's euler and world_pos below.
RACK_MUZZLE_MM = (-343.5, 38.4, 750.4)
RACK_RAIL_AXIS = (-0.946, -0.281, 0.165)     # rail direction in the mesh frame
LAUNCH_POS = (0.0, 0.0, 1.10)                 # replaced at import time, see below
# 25 m is out of reach at 15 m/s: a level shot tops out at v^2/g = 22.9 m, so
# there is no ballistic solution.  25 m/s needs only ~11.5 deg of elevation.
LAUNCH_SPEED = 25.0                 # m/s toward the base
BASE_Y = 23.514                     # RoboMaster 2027 field-aligned Base Y (Launcher at (-6.674, 0), dist=24.443 m)

TIMESTEP = 0.001
STEPS_PER_FRAME = 8                 # 0.008 s per frame
FRAMES = 150                        # 1.20 s, covers 25 m at 25 m/s

# Small random landing offset so a policy cannot memorise one exact shot.
AIM_JITTER = 0.12                   # metres, uniform inside a disc at the lamp

CAMERAS = ("overview", "base")


def ballistic_pitch(dist, speed, z0, z1):
    """Low-arc launch elevation that lands at height ``z1`` after ``dist``.

    Analytic solution of the ballistic problem, taking the flatter of the two
    roots:

        tan(a) = (v^2 - sqrt(v^4 - g*(g*dist^2 + 2*h*v^2))) / (g*dist)

    with h = z1 - z0.  Raises ValueError when the discriminant is negative,
    i.e. the point is out of range for that speed.
    """
    g = 9.81
    if dist <= 0.0 or speed <= 0.0:
        raise ValueError(f"dist and speed must be positive, got {dist}, {speed}")

    v2 = speed * speed
    h = z1 - z0
    disc = v2 * v2 - g * (g * dist * dist + 2.0 * h * v2)
    if disc < 0.0:
        raise ValueError(
            f"no ballistic solution: ({dist:.2f} m, dz {h:.3f} m) is out of range "
            f"at {speed:.2f} m/s")
    tan_a = (v2 - math.sqrt(disc)) / (g * dist)
    return math.atan(tan_a)


def rotation_between(a, b):
    """Rotation matrix taking unit-ish vector ``a`` onto vector ``b``."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.eye(3) if c > 0 else -np.eye(3)
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + k + k @ k * ((1.0 - c) / (s * s))


def aim_solution(aim_x, aim_z, speed, origin=None):
    """Velocity and nose direction that land the dart on (aim_x, *, aim_z).

    Returns (direction, pitch, horizontal_range).  ``origin`` defaults to
    LAUNCH_POS; pass the measured muzzle to solve from the real release point.
    """
    o = np.array(LAUNCH_POS if origin is None else origin, dtype=float)
    dx = aim_x - o[0]
    dy = BASE_Y - o[1]
    dist = math.hypot(dx, dy)
    pitch = ballistic_pitch(dist, speed, o[2], aim_z)
    horizontal = np.array([dx / dist, dy / dist, 0.0])
    direction = (horizontal * math.cos(pitch)
                 + np.array([0.0, 0.0, math.sin(pitch)]))
    direction /= np.linalg.norm(direction)
    return direction, pitch, dist


# --- RM field installations, converted from the user's three STEP files ---
# Each STL is a complete installation in its own SolidWorks frame, millimetre
# units, scaled to metres in the MJCF.  The bbox minima come from the
# conversion reports (mod/field_meshes/*.json).
FIELD_MESH_DIR = os.path.join(PROJECT_ROOT, "mod", "field_meshes")

# Placement of the three installations in world coordinates (metres).
#   field_base    - the base installation, 25 m down-range from the launcher
#   field_rack    - the arrow rack, at the launch point (origin of the shot)
#   field_outpost - the outpost, mid-field and off-axis (position is a
#                   placeholder chosen for framing; adjust freely)
# Each mesh is decimated to stay under MuJoCo's 200k-face-per-mesh limit; the
# bbox needed for floor placement is read from the matching .json report.
FIELD_PARTS = {
    "field_base": {
        "file": "field_base_153409.stl",
        "material": "landing_mat",
        "colors": "base_153409_red_strips",
        "world_pos": (0.0, BASE_Y, 0.0),
        "collision": True,
        # Replacement STL is already Z-up; front is local -Y.
        "front_axis": (0.0, -1.0, 0.0),
    },
    "field_rack": {
        "file": "field_rack_6_c.stl",
        "material": "rail_mat",
        "world_pos": (-6.674, 0.0, 0.0),
        "collision": False,
        # the exported STL is upright with its rail pointing along -X; the base
        # sits at +Y, so yaw the rack by -90 deg to aim the rail down-range
        "euler": (0.0, 0.0, -1.5707963),
    },
    "field_outpost": {
        "file": "field_outpost_small_c.stl",
        "material": "outpost_mat",
        "colors": "outpost_colors",
        # RoboMaster 2027 field-aligned blueprint: Base(0,23.514), Outpost(-3.900,14.949), Rack(-6.674,0)
        "world_pos": (-3.900, 14.949, 0.0),
        # Intrinsic xyz: Rx(+90)@Ry(-90) maps +Y(height)->+Z and +X(green light)->-Y (same facing as field_base)
        "euler": (1.5707963, -1.5707963, 0.0),
        "collision": True,
    },
}

TARGET_HEIGHT = 1.023
TARGET_CENTER = (0.0, BASE_Y, TARGET_HEIGHT)  # centre of the lit lamp bore

# nominal elevation for the un-jittered aim point (recorded, not used to fire)
# nominal elevation for the un-jittered aim point from the placeholder origin
# (recorded only; the real shot solves from the measured muzzle)
LAUNCH_PITCH = ballistic_pitch(BASE_Y, LAUNCH_SPEED, LAUNCH_POS[2], TARGET_CENTER[2])


def mat_to_quat(r):
    """Return the (w, x, y, z) quaternion of a rotation matrix."""
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return (0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s,
                (r[1, 0] - r[0, 1]) / s)
    if r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        return ((r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s,
                (r[0, 2] + r[2, 0]) / s)
    if r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        return ((r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s,
                (r[1, 2] + r[2, 1]) / s)
    s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
    return ((r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s,
            (r[1, 2] + r[2, 1]) / s, 0.25 * s)


def quat_str(q):
    return f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"


def strip_dart_skeleton(xml):
    """Drop the declaration and outer <mujoco> wrapper, keep the inner body."""
    xml = xml.replace("<?xml version='1.0' encoding='utf-8'?>", "", 1)
    inner = xml.split("<mujoco model=\"generated_robot\">", 1)[1]
    return inner.rsplit("</mujoco>", 1)[0]


def patch_dart_xml():
    """Return dart MJCF text with absolute mesh paths and shell inertia."""
    with open(DART_XML, "r", encoding="utf-8") as f:
        xml = f.read()
    mesh_dir = os.path.dirname(DART_XML)

    def fix(m):
        name, rel, scale = m.group(1), m.group(2), m.group(3)
        abs_path = os.path.join(mesh_dir, rel).replace("\\", "/")
        return f'<mesh name="{name}" file="{abs_path}" scale="{scale}" inertia="shell" />'

    from front_camera import add_camera
    xml = add_camera(re.sub(r'<mesh name="([^"]+)" file="([^"]+)" scale="([^"]+)" />', fix, xml))
    import xml.etree.ElementTree as ET
    from imu_sensor import load_config, add_imu
    config = load_config()
    if config['enabled'] and config['ship_install_enabled']:
        root = ET.fromstring(xml)
        add_imu(root, root.find(".//body[@name='base_link']"), config, ship=True)
        xml = ET.tostring(root, encoding='unicode')
    return xml


def dart_body_block(dart_xml_text):
    """Return the dart's inner MJCF (assets + worldbody contents) verbatim.

    The dart stays at its native origin; the launch position is applied at
    runtime via qpos (the root body has a freejoint), so no XML editing of
    the dart is needed beyond the mesh patch."""
    return strip_dart_skeleton(dart_xml_text)


def write_patched_dart(path):
    """Write the shell-inertia dart MJCF to ``path``; return the path."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(patch_dart_xml())
    return path


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def fmt3(v):
    return " ".join(f"{x:.6f}" for x in v)


# The STEP assemblies are already Z-up (the rack's feet sit at the bottom in
# the converter's default view), so they are placed without rotation.
FIELD_UP_ROT_DEG = 0.0
FIELD_UP_EULER = f"{math.radians(FIELD_UP_ROT_DEG):.6f} 0 0"


def field_up_matrix():
    """Rotation matrix applied to every installation (identity by default)."""
    return rot_x(math.radians(FIELD_UP_ROT_DEG))


def rotated_bbox(lo, hi):
    """bbox after the upright rotation; with 0 deg this is the raw bbox."""
    return np.array(lo, dtype=float), np.array(hi, dtype=float)


def load_meta(spec):
    """Conversion report of one installation (same stem as its mesh file)."""
    stem = os.path.splitext(spec["file"])[0]
    with open(os.path.join(FIELD_MESH_DIR, stem + ".json"), encoding="utf-8") as f:
        return json.load(f)


def load_raw_bbox(spec):
    """bbox (min_m, max_m) of a converted installation in its own mesh frame."""
    stem = os.path.splitext(spec["file"])[0]
    report = os.path.join(FIELD_MESH_DIR, stem + ".json")
    if not os.path.isfile(report):
        return None
    with open(report, "r", encoding="utf-8") as f:
        meta = json.load(f)
    lo = np.array(meta["bbox_mm"]["min"], dtype=float) * 0.001
    hi = np.array(meta["bbox_mm"]["max"], dtype=float) * 0.001
    return lo, hi


def load_bbox(spec):
    """bbox (min_m, max_m) after the upright rotation, from the json report."""
    raw = load_raw_bbox(spec)
    if raw is None:
        return None
    return rotated_bbox(*raw)


def field_assets():
    """<mesh> declarations for the three converted field installations."""
    from base_light import material_xml
    lines = [material_xml()]
    for name, spec in FIELD_PARTS.items():
        if name == "field_rack":
            continue
        path = os.path.join(FIELD_MESH_DIR, spec["file"]).replace(os.sep, "/")
        if os.path.isfile(path):
            lines.append(f'<mesh name="{name}" file="{path}" scale="0.001 0.001 0.001"/>')
        if name == "field_base" and os.path.isfile(os.path.join(FIELD_MESH_DIR, "base_153409_split", "slider_colors.json")):
            split_dir = os.path.join(FIELD_MESH_DIR, "base_153409_split")
            for sub_tag, jname in (("static", "static_colors.json"), ("slider", "slider_colors.json")):
                with open(os.path.join(split_dir, jname), encoding="utf-8") as sf:
                    sgroups = json.load(sf)
                for index, group in enumerate(sgroups):
                    color_path = os.path.join(split_dir, group["file"]).replace(os.sep, "/")
                    lines.append(f'<mesh name="{name}_{sub_tag}_color_{index}" file="{color_path}" '
                                 'scale="0.001 0.001 0.001" inertia="shell"/>')
                    if 'emission' in group:
                        rgba = ' '.join(map(str, group['rgba']))
                        lines.append(f'<material name="{name}_{sub_tag}_color_{index}_mat" rgba="{rgba}" '
                                     f'emission="{group["emission"]}" specular="0"/>')
            continue
        for index, group in enumerate(load_color_groups(spec)):
            color_path = os.path.join(FIELD_MESH_DIR, spec["colors"], group["file"]).replace(os.sep, "/")
            lines.append(f'<mesh name="{name}_color_{index}" file="{color_path}" '
                         'scale="0.001 0.001 0.001" inertia="shell"/>')
            if 'emission' in group:
                rgba = ' '.join(map(str, group['rgba']))
                lines.append(f'<material name="{name}_color_{index}_mat" rgba="{rgba}" '
                             f'emission="{group["emission"]}" specular="0"/>')
    return "\n    ".join(lines)


def load_color_groups(spec):
    if "colors" not in spec:
        return []
    path = os.path.join(FIELD_MESH_DIR, spec["colors"], "colors.json")
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)["groups"]


def euler_matrix(eul):
    """Rotation matrix for MuJoCo's default intrinsic xyz euler convention (Rx @ Ry @ Rz)."""
    cx, sx = math.cos(eul[0]), math.sin(eul[0])
    cy, sy = math.cos(eul[1]), math.sin(eul[1])
    cz, sz = math.cos(eul[2]), math.sin(eul[2])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ ry @ rz


def rotated_lowest_z(path, eul):
    """Lowest world z of a mesh after applying ``eul`` (xyz radians), in metres."""
    return float(rotated_points(path, eul)[:, 2].min())


def rotated_half_extents(path, eul):
    """Half-extents (x, y, z) of the rotated mesh bbox, in metres."""
    w = rotated_points(path, eul)
    return (w.max(0) - w.min(0)) / 2.0


def rotated_points(path, eul):
    """Mesh vertices rotated by ``eul``, in metres."""
    r = euler_matrix(eul)
    with open(path, "rb") as f:
        n = struct.unpack("<I", f.read(84)[80:84])[0]
        raw = f.read(n * 50)
    v = np.frombuffer(raw, dtype=np.uint8).reshape(n, 50)[:, 12:48] \
        .copy().view("<f4").reshape(-1, 3).astype(np.float64) * 0.001
    return v @ r.T


def rack_launch_geometry():
    """World-space muzzle position and rail direction of the placed rack.

    The rack body sits at FIELD_PARTS['field_rack']['world_pos'], lifted so the
    rotated mesh touches the floor.  Muzzle and rail axis come from the mesh
    measurement and are pushed through the same rotation + lift.
    """
    spec = FIELD_PARTS["field_rack"]
    eul = spec.get("euler", (0.0, 0.0, 0.0))
    r = euler_matrix(eul)
    path = os.path.join(FIELD_MESH_DIR, spec["file"])
    lift = -rotated_lowest_z(path, eul) if any(eul) else 0.0
    base = np.array(spec["world_pos"], dtype=float) + np.array([0.0, 0.0, lift])
    muzzle = base + r @ (np.array(RACK_MUZZLE_MM) * 0.001)
    rail = r @ np.array(RACK_RAIL_AXIS, dtype=float)
    rail /= np.linalg.norm(rail)
    return muzzle, rail


def field_installations_block():
    """Place the three complete installations in the field.

    Each mesh file is pre-centred (bbox bottom at z=0, xy centred), so the geom
    ``pos`` is simply the installation's world position.  This sidesteps
    MuJoCo's mesh re-centring entirely and keeps placement deterministic.
    Collision uses coarse box proxies in group 2 (hidden from render).
    """
    blocks = []
    for name, spec in FIELD_PARTS.items():
        if name == "field_rack":
            blocks.append(f'<body name="field_rack" pos="{fmt3(spec["world_pos"])}"/>')
            continue
        path = os.path.join(FIELD_MESH_DIR, spec["file"])
        if not os.path.isfile(path):
            continue
        meta = load_meta(spec)
        lo = np.array(meta["bbox_mm"]["min"], dtype=float) * 0.001
        hi = np.array(meta["bbox_mm"]["max"], dtype=float) * 0.001
        half = (hi - lo) / 2.0
        size_x, size_y, size_z = half

        wx, wy, wz = spec["world_pos"]
        eul = spec.get("euler")
        pos_attr = f'pos="{wx:.4f} {wy:.4f} {wz:.4f}"'
        euler_attr = ""
        if eul:
            euler_attr = f' euler="{eul[0]:.6f} {eul[1]:.6f} {eul[2]:.6f}"'
            # lift so the rotated mesh's lowest vertex sits on the floor
            lift = -rotated_lowest_z(path, eul)
            pos_attr = f'pos="{wx:.4f} {wy:.4f} {wz + lift:.4f}"'
            # collision proxy: rotated bbox half-extents
            half = rotated_half_extents(path, eul)
            size_x, size_y, size_z = half

        use_base_slider = (
            name == 'field_base'
            and spec['file'] == 'field_base_153409.stl'
            and os.path.isfile(os.path.join(FIELD_MESH_DIR, "base_153409_split", "slider_colors.json"))
        )
        proxy = ""
        if use_base_slider:
            from landing_collision import base_static_collision_xml, base_slider_collision_xml
            proxy = base_static_collision_xml()
            slider_proxy = base_slider_collision_xml()
        elif name == 'field_base' and spec['file'] == 'field_base_153409.stl':
            from landing_collision import collision_xml
            proxy = collision_xml()
            slider_proxy = ""
        elif name == 'field_outpost' and spec.get("collision", True):
            from landing_collision import outpost_collision_xml
            proxy = outpost_collision_xml()
            slider_proxy = ""
        elif spec.get("collision", True):
            points = rotated_points(path, eul or (0.0, 0.0, 0.0))
            proxy_center = (points.min(axis=0) + points.max(axis=0)) / 2.0
            proxy = (f'\n      <geom name="{name}_proxy" type="box" '
                     f'size="{size_x:.4f} {size_y:.4f} {size_z:.4f}" '
                     f'pos="{fmt3(proxy_center)}" material="base_mat" group="2"/>')
            slider_proxy = ""
        else:
            slider_proxy = ""

        color_geoms = []
        slider_color_geoms = []
        if use_base_slider:
            split_dir = os.path.join(FIELD_MESH_DIR, "base_153409_split")
            with open(os.path.join(split_dir, "static_colors.json"), encoding="utf-8") as sf:
                st_groups = json.load(sf)
            with open(os.path.join(split_dir, "slider_colors.json"), encoding="utf-8") as sf:
                sl_groups = json.load(sf)
            for index, group in enumerate(st_groups):
                rgba = " ".join(str(value) for value in group["rgba"])
                material_attr = f' material="{name}_static_color_{index}_mat"' if 'emission' in group else ''
                color_geoms.append(f'<geom name="{name}_static_color_{index}" type="mesh" '
                                   f'mesh="{name}_static_color_{index}"{euler_attr} rgba="{rgba}"{material_attr} '
                                   'contype="0" conaffinity="0" group="1"/>')
            for index, group in enumerate(sl_groups):
                rgba = " ".join(str(value) for value in group["rgba"])
                material_attr = f' material="{name}_slider_color_{index}_mat"' if 'emission' in group else ''
                slider_color_geoms.append(f'<geom name="{name}_slider_color_{index}" type="mesh" '
                                          f'mesh="{name}_slider_color_{index}"{euler_attr} rgba="{rgba}"{material_attr} '
                                          'contype="0" conaffinity="0" group="1"/>')
            groups = st_groups
        else:
            groups = load_color_groups(spec)
            for index, group in enumerate(groups):
                rgba = " ".join(str(value) for value in group["rgba"])
                material_attr = f' material="{name}_color_{index}_mat"' if 'emission' in group else ''
                color_geoms.append(f'<geom name="{name}_color_{index}" type="mesh" '
                                   f'mesh="{name}_color_{index}"{euler_attr} rgba="{rgba}"{material_attr} '
                                   'contype="0" conaffinity="0" group="1"/>')
        visual_material = "" if groups else f' material="{spec["material"]}"'
        visibility = ' rgba="0 0 0 0"' if groups else ""
        from base_light import lens_xml
        lens = lens_xml() if name == 'field_base' and spec['file'] == 'field_base_153409.stl' else ''
        outpost_extras = ''
        if name == 'field_outpost':
            outpost_extras = (
                '\n      <geom name="field_outpost_base_cover" type="cylinder" size="0.235 0.195" '
                'pos="-0.283 0.0 -0.535" rgba="0.16 0.16 0.17 1" contype="0" conaffinity="0" group="1"/>'
                '\n      <site name="outpost_green_light" pos="-0.283 -0.193 0.603" size="0.02" rgba="0 1 0 0"/>'
            )
        slider_body = ""
        rail_bridge = ""
        if use_base_slider:
            rail_bridge = (
                '\n      <geom name="field_base_rail_bridge" type="box" pos="0 -0.038 1.023" '
                'size="0.140 0.068 0.055" rgba="0.20 0.20 0.21 1" contype="0" conaffinity="0" group="1"/>'
            )
            slider_body = f"""
    <body name="field_base_slider" mocap="true" {pos_attr}>{slider_proxy}
      {chr(10).join(slider_color_geoms)}
      {lens}
    </body>"""
            lens = ""
        blocks.append(f"""<body name="{name}" {pos_attr}>
      <geom name="{name}_mesh" type="mesh" mesh="{name}"{euler_attr}
            {visual_material}{visibility} contype="0" conaffinity="0" group="1"/>{proxy}
      {chr(10).join(color_geoms)}
      {lens}{rail_bridge}{outpost_extras}
      {('<site name="field_base_front" pos="0 -0.1 0" size="0.001" rgba="0 0 0 0"/>') if name == 'field_base' and 'front_axis' in spec else ''}
    </body>{slider_body}""")

    # the aim marker rides on the base installation
    tx, ty, tz = TARGET_CENTER
    blocks.append(f"""<body name="base_target" pos="{tx:.4f} {ty:.4f} {tz:.4f}">
      <geom name="target_face" type="box" size="0.117 0.020 0.063"
            pos="0 -0.005 0" material="armor_mat" group="2" contype="0" conaffinity="0"/>
      <site name="base_target" pos="0 0 0" size="0.02" rgba="1 0 0 0"/>
    </body>""")
    return "\n\n    ".join(blocks)


def stylized_base_block():
    """The earlier placeholder base: boxes only.  Kept for A/B comparison."""
    return f"""<!-- stylized RM base: low platform (below the flight line) + tower + target panel -->
    <body name="base" pos="0 {BASE_Y + 0.8} 0">
      <geom name="base_platform" type="box" size="1.2 0.8 0.10" pos="0 0 0.10" material="base_mat"/>
      <geom name="base_tower" type="box" size="0.55 0.55 0.55" pos="0 0.25 0.85" material="base_mat"/>
      <geom name="base_roof" type="box" size="0.62 0.62 0.05" pos="0 0.25 1.43" material="armor_mat"/>
      <geom name="base_armor" type="box" size="0.45 0.04 0.55" pos="0 -0.52 0.85" material="armor_mat"/>
      <geom name="base_target_panel" type="box" size="0.16 0.02 0.16"
            pos="0 -0.555 0.85" material="target_mat"/>
      <geom name="base_target_ring" type="cylinder" size="0.185 0.015" euler="1.5708 0 0"
            pos="0 -0.555 0.85" rgba="0.15 0.2 0.15 1"/>
      <site name="base_target" pos="0 -0.555 0.85" size="0.02" rgba="1 0 0 0"/>
    </body>"""


def build_scene_xml(dart_file, base="mesh"):
    """Return the scene MJCF, including the patched dart model by file path."""
    from front_camera import settings
    camera_config = settings()
    offwidth = max(WIDTH, camera_config['width'])
    offheight = max(HEIGHT, camera_config['height'])
    # Millimetre-scale lens housing would be clipped by the field-scale near plane.
    camera_near = 0.00001 if camera_config['enabled'] else 0.01
    tx, ty, tz = TARGET_CENTER
    dart_include = os.path.abspath(dart_file).replace("\\", "/")

    if base == "mesh":
        base_block = field_installations_block()
        assets = field_assets()
        # side view down the flight corridor: rack at y=0, outpost mid-field,
        # base at y=25.  Aims at the corridor mid-point.
        overview = ('pos="18 12.5 6.5" xyaxes="0 1 0  -0.278 0 0.961" fovy="65"')
        # stand off the base front face so the whole 1.15 m tower is in frame
        base_cam = (f'pos="{tx + 1.60:.4f} {ty - 4.20:.4f} {tz + 0.88:.4f}" '
                    f'xyaxes="0.926 0.352 0  -0.088 0.231 0.964" fovy="45"')
    stand_block = ""
    if base != "mesh":
        base_block = stylized_base_block()
        assets = ""
        overview = 'pos="-4.2 -1.8 2.6" xyaxes="0.752 -0.658 0  0.160 0.183 0.966" fovy="50"'
        base_cam = (f'pos="{tx} {ty - 2.6} {tz + 0.9}" '
                    f'xyaxes="1 0 0  0 0.327 0.945" fovy="45"')
        stand_block = f"""<!-- placeholder stand for the stylized base -->
    <body name="launch_stand" pos="{LAUNCH_POS[0]} {LAUNCH_POS[1] - 0.35} {LAUNCH_POS[2] - 0.22}">
      <geom name="stand_post" type="cylinder" size="0.02 0.5" pos="0 0 -0.28" material="stand_mat"
            contype="0" conaffinity="0"/>
      <geom name="stand_foot" type="cylinder" size="0.16 0.02" pos="0 0 -0.76" material="stand_mat"
            contype="0" conaffinity="0"/>
      <geom name="stand_rail" type="box" size="0.03 0.20 0.03" pos="0 0.20 0.28" euler="0 0.06 0"
            material="stand_mat" contype="0" conaffinity="0"/>
    </body>"""

    return f"""<mujoco model="dart_base_scene">
  <compiler angle="radian" eulerseq="xyz" autolimits="true" inertiafromgeom="false" />
  <option timestep="{TIMESTEP}" integrator="implicitfast" gravity="0 0 -9.81" />

  <visual>
    <global offwidth="{offwidth}" offheight="{offheight}" />
    <headlight ambient="0.35 0.35 0.36" diffuse="0.5 0.5 0.5" specular="0.06 0.06 0.06" />
    <map znear="{camera_near}" zfar="60" />
  </visual>

  <asset>
    <material name="floor_mat" rgba="0.42 0.42 0.45 1" reflectance="0.02"/>
    <material name="base_mat" rgba="0.55 0.57 0.60 1" specular="0.03" shininess="0.15"/>
    <material name="armor_mat" rgba="0.24 0.26 0.30 1" specular="0.08" shininess="0.3"/>
    <material name="rail_mat" rgba="0.60 0.62 0.65 1" specular="0.25" shininess="0.35"/>
    <material name="landing_mat" rgba="0.16 0.48 0.86 1" specular="0.25" shininess="0.35"/>
    <material name="outpost_mat" rgba="0.12 0.66 0.48 1" specular="0.20" shininess="0.30"/>
    <material name="stand_mat" rgba="0.18 0.18 0.20 1"/>
    <material name="target_mat" rgba="0.1 0.9 0.25 1" emission="0.8"/>
    <material name="ring_mat" rgba="0.72 0.58 0.22 1" specular="0.35" shininess="0.6"/>
    {assets}
  </asset>

  <worldbody>
    <light name="sun" pos="3 2 8" dir="-0.25 -0.35 -1" directional="true" castshadow="true"
           diffuse="0.55 0.55 0.55" specular="0.08 0.08 0.08"/>

    <geom name="floor" type="plane" size="45 45 0.05" material="floor_mat"/>

    {base_block}

    {stand_block}

    <!-- cameras: overview frames the flight, base frames the target face.
         xyaxes is (x-axis) (y-axis); the camera looks along its -z. -->
    <camera name="overview" {overview}/>
    <camera name="base" {base_cam}/>
  </worldbody>

  <!-- the guided dart, verbatim except inertia="shell" on meshes -->
  <include file="{dart_include}"/>
</mujoco>
"""


def build_settling_scene_xml(dart_file):
    """Build the docked-ship preview with optional two-axis fixture assets.

    Fixture mode anchors the base and drives the upper assembly. The legacy
    merged-mesh fallback drops freely. Rail inertias are preview approximations.
    """
    import xml.etree.ElementTree as ET

    root = ET.fromstring(build_scene_xml(dart_file))
    root.remove(root.find("include"))
    root.find("compiler").set("inertiafromgeom", "auto")
    root.find("option").set("noslip_iterations", "10")
    root.find("option").set("cone", "elliptic")
    body = root.find("worldbody/body[@name='field_rack']")
    dock_ship(root, body)
    from rail_pitch import add_mechanism
    add_mechanism(root, body, np.eye(3), mat_to_quat, rotation_between,
                  launch_height=LAUNCH_POS[2])
    return ET.tostring(root, encoding="unicode")


def dock_ship(scene, rack):
    """Mount the exported ship at the measured rail exit, in the rack frame."""
    import xml.etree.ElementTree as ET

    ship = ET.fromstring(patch_dart_xml())
    scene.find("asset").extend(ship.find("asset"))
    body = ship.find("worldbody/body")
    body.remove(body.find("freejoint"))
    # Dominant long edges measured on the current rail STL. The older muzzle
    # report's shallow axis does not follow this mesh's inclined guide beam.
    rail_axis = np.array((-0.83, -0.04, 0.56), dtype=float)
    rail_axis /= np.linalg.norm(rail_axis)
    rack_rotation = euler_matrix(FIELD_PARTS["field_rack"]["euler"])
    # The measured nose is at local z=-94.27448 mm. Leave its tip 30 mm
    # behind the rail exit, rather than putting the model origin at the exit.
    center = np.array(RACK_MUZZLE_MM) * 0.001 - rail_axis * (0.09427448 + 0.03)
    body.set("pos", fmt3(rack_rotation @ center))
    body.set("quat", quat_str(mat_to_quat(
        rack_rotation @ rotation_between((0, 0, -1), rail_axis))))
    for geom in body.iter("geom"):
        if geom.get("group") == "2":
            geom.set("group", "1")
    rack.append(body)
    scene.append(ship.find("actuator"))
    if ship.find("sensor") is not None:
        scene.append(ship.find("sensor"))
    contact = ET.SubElement(scene, "contact")
    for part in body.iter("body"):
        ET.SubElement(contact, "exclude", body1="field_rack", body2=part.get("name"))


def sample_aim(seed, jitter):
    """Aim point: the lamp, or a point inside a disc of radius ``jitter`` around it."""
    if jitter <= 0.0:
        return np.array(TARGET_CENTER, dtype=float)
    rng = np.random.default_rng(seed)
    radius = jitter * math.sqrt(rng.random())
    angle = rng.random() * 2.0 * math.pi
    return np.array([TARGET_CENTER[0] + radius * math.cos(angle),
                     TARGET_CENTER[1],
                     TARGET_CENTER[2] + radius * math.sin(angle)])


def apply_launch_state(model, data, aim, speed):
    """Place the dart at the release point with the velocity that reaches ``aim``.

    The exporter writes the dart with its nose along +x (coordinate frame
    "z_up_x_forward"), so the launch rotation maps +x onto the aim direction.
    Returns (root_body_id, direction, pitch, horizontal_range).
    """
    root = model.body("base_link").id
    qadr = model.jnt_qposadr[model.joint("stackforce_free_root_0").id]
    vadr = model.jnt_dofadr[model.joint("stackforce_free_root_0").id]
    mujoco.mj_resetDataKeyframe(model, data, 0)

    muzzle, _rail = rack_launch_geometry()
    direction, pitch, dist = aim_solution(aim[0], aim[2], speed, origin=muzzle)
    data.qpos[qadr + 0:qadr + 3] = muzzle
    rot = rotation_between((1.0, 0.0, 0.0), direction)
    data.qpos[qadr + 3:qadr + 7] = mat_to_quat(rot)
    data.qvel[vadr + 0:vadr + 3] = speed * direction
    data.ctrl[:] = 0.0                      # neutral fins
    mujoco.mj_forward(model, data)
    return root, direction, pitch, dist


def run_viewer(model, data, aim, speed, seconds, fire=False, rail_angle=33.0, yaw_angle=0.0,
               angle_reference="world", pitch_reference=33.0, position_config=None, seed=None):
    """Interactive gravity preview, or flight replay with ``fire``."""
    import time
    from queue import SimpleQueue

    import mujoco.viewer
    from launcher_position import LauncherPositionRandomizer, DEFAULT_CONFIG

    positioner, position_info = None, None
    if not fire:
        positioner = LauncherPositionRandomizer(model, data, position_config or DEFAULT_CONFIG, seed)
        position_info = positioner.reset(model, data)
        print(f"initial launcher position: {position_info}; N samples the next position")

    flight_steps = int(round(seconds / TIMESTEP))
    per_sync = max(1, STEPS_PER_FRAME)
    if fire:
        print(f"viewer: {seconds:.2f} s flight replay; close the window to stop")
    else:
        print("viewer: docked ship and rail pose preview")
        rack_pos = data.xpos[model.body("field_rack").id].copy()
        base_pos = np.array(FIELD_PARTS["field_base"]["world_pos"])
        print(f"landing installation: {base_pos.tolist()} m; "
              f"horizontal distance from rail origin: "
              f"{np.linalg.norm((base_pos - rack_pos)[:2]):.3f} m")

    camera_requests = SimpleQueue()
    from rail_pitch import measured_angle, measured_yaw, set_target, aim_at_green, heading_at_green, draw_wireframe
    pitch_enabled = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,
                                     "rail_pitch_joint") >= 0
    baseline_pitch, baseline_yaw = 0.0, 0.0
    yaw_offset, pitch_offset = yaw_angle, rail_angle
    if pitch_enabled:
        print("launch direction: wireframe yaw/pitch triangles")
        mujoco.mj_forward(model, data)
        if angle_reference == "green_target":
            baseline_pitch, baseline_yaw, green_center = aim_at_green(model, data)
            print(f"green target center: {green_center.tolist()} m; "
                  f"zero-offset aim: pitch={baseline_pitch:.3f}, yaw={baseline_yaw:.3f} deg")
            print(f"sampled offsets: pitch={rail_angle:.3f}, yaw={yaw_angle:.3f} deg")
            rail_angle += baseline_pitch
            yaw_angle += baseline_yaw
        elif angle_reference == "green_heading":
            baseline_pitch = pitch_reference
            baseline_yaw, green_center = heading_at_green(model, data, baseline_pitch)
            yaw_angle += baseline_yaw
            print(f"green target horizontal heading: {baseline_yaw:.3f} deg; "
                  f"upward pitch target: {rail_angle:.3f} deg")
        set_target(model, data, rail_angle, initialize=True, yaw_degrees=yaw_angle)
        print(f"rail target: pitch={rail_angle:.2f}, yaw={yaw_angle:.2f} deg; "
              "[ / ] changes pitch, , / . changes yaw by 1 deg")

    def camera_key(key):
        if key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("H"), ord("["), ord("]"), ord(","), ord("."), ord("N")):
            camera_requests.put(chr(key))

    clean_mode = False
    saved_display = None

    def toggle_clean(viewer):
        nonlocal clean_mode, saved_display
        with viewer.lock():
            # MuJoCo 3.10 exposes runtime panel switches on its native simulate
            # object, but Handle has no public setter. Keep this access isolated.
            native = viewer._sim() if hasattr(viewer, "_sim") else None
            if not clean_mode:
                saved_display = (viewer.opt.sitegroup.copy(), viewer.opt.flags.copy(),
                                 viewer.opt.frame, viewer.opt.label,
                                 (native.ui0_enable, native.ui1_enable) if native is not None else None)
                viewer.opt.sitegroup[:] = 0
                viewer.opt.frame = mujoco.mjtFrame.mjFRAME_NONE
                viewer.opt.label = mujoco.mjtLabel.mjLABEL_NONE
                for name in ("mjVIS_JOINT", "mjVIS_CAMERA", "mjVIS_LIGHT", "mjVIS_CONTACTPOINT",
                             "mjVIS_CONTACTFORCE", "mjVIS_COM", "mjVIS_INERTIA", "mjVIS_PERTFORCE", "mjVIS_PERTOBJ"):
                    flag = getattr(mujoco.mjtVisFlag, name, None)
                    if flag is not None:
                        viewer.opt.flags[flag] = 0
                if native is not None:
                    native.ui0_enable = False
                    native.ui1_enable = False
                viewer.user_scn.ngeom = 0
            else:
                groups, flags, frame, label, panels = saved_display
                viewer.opt.sitegroup[:] = groups
                viewer.opt.flags[:] = flags
                viewer.opt.frame, viewer.opt.label = frame, label
                if viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED:
                    viewer.opt.sitegroup[4] = 0
                if native is not None and panels is not None:
                    native.ui0_enable, native.ui1_enable = panels
            clean_mode = not clean_mode
        if clean_mode:
            viewer.clear_texts()
        print(f"clean view: {'ON' if clean_mode else 'OFF'}; H toggles debug overlays and panels")

    def focus_camera(viewer, view):
        with viewer.lock():
            # Native MuJoCo number keys also toggle geom groups. Our 1..5 view
            # shortcuts must restore the visual meshes and hide contact proxies.
            viewer.opt.geomgroup[0:2] = 1
            viewer.opt.geomgroup[2:4] = 0
            if view == "5":
                camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "gc4653_front")
                if camera_id < 0:
                    print("front camera is disabled in front_camera.json")
                    return
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = camera_id
                viewer.opt.sitegroup[4] = 0
                return
            viewer.opt.sitegroup[4] = 0 if clean_mode else 1
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            if view == "3":
                rail = data.xpos[model.body("field_rack").id]
                base = data.xpos[model.body("field_base").id]
                viewer.cam.lookat[:] = base + (0, -14, 0.6)
                viewer.cam.distance = 60.0
                viewer.cam.azimuth = 90.0
            else:
                name = {"1": "field_rack", "2": "field_base", "4": "base_link"}[view]
                viewer.cam.lookat[:] = data.xpos[model.body(name).id]
                if view != "4":
                    viewer.cam.lookat[:] += (0, 0, 1.5 if view == "1" else 0.4)
                viewer.cam.distance = {"1": 8.0, "2": 2.5, "4": 0.5}[view]
                viewer.cam.azimuth = 90.0 if view == "2" else 30.0
            viewer.cam.elevation = -60.0 if view == "3" else -20.0

    print("camera shortcuts: 1 = launch rail, 2 = landing installation, "
          "3 = whole field, 4 = ship, 5 = GC4653 front camera; H = clean view")
    from front_camera_window import FrontCameraWindow
    with mujoco.viewer.launch_passive(model, data, key_callback=camera_key) as viewer, \
            FrontCameraWindow(model) as front_window:
        if positioner is not None:
            positioner.draw(viewer.user_scn)
        region_geoms = viewer.user_scn.ngeom
        if not fire:
            mujoco.mj_forward(model, data)
            focus_camera(viewer, "3")
            with viewer.lock():
                viewer.opt.geomgroup[2] = 0
                viewer.opt.geomgroup[3] = 0
        while viewer.is_running():
            if fire:
                apply_launch_state(model, data, aim, speed)
            steps = 0
            while viewer.is_running() and steps < flight_steps:
                while not camera_requests.empty():
                    request = camera_requests.get()
                    if request == "H":
                        toggle_clean(viewer)
                    elif request == "N":
                        if positioner is not None:
                            position_info = positioner.reset(model, data)
                            if angle_reference == "green_heading":
                                baseline_yaw, _ = heading_at_green(model, data, baseline_pitch)
                                yaw_angle = baseline_yaw + yaw_offset
                            elif angle_reference == "green_target":
                                baseline_pitch, baseline_yaw, _ = aim_at_green(model, data)
                                rail_angle, yaw_angle = baseline_pitch + pitch_offset, baseline_yaw + yaw_offset
                            if pitch_enabled:
                                set_target(model, data, rail_angle, initialize=True, yaw_degrees=yaw_angle)
                            focus_camera(viewer, "3")
                            print(f"initial launcher position: {position_info}")
                    elif request in ("[", "]", ",", "."):
                        if pitch_enabled:
                            candidate = float(np.clip(rail_angle + {"[": -1, "]": 1}.get(request, 0), -90, 90))
                            yaw_candidate = yaw_angle + {",": -1, ".": 1}.get(request, 0)
                            try:
                                set_target(model, data, candidate, yaw_degrees=yaw_candidate)
                            except ValueError as error:
                                print(f"rail angle: {error}")
                                continue
                            rail_angle = candidate
                            yaw_angle = yaw_candidate
                            yaw_offset = yaw_angle - baseline_yaw
                            pitch_offset = rail_angle - baseline_pitch
                            print(f"rail target: pitch={rail_angle:.1f}, yaw={yaw_angle:.1f} deg")
                    else:
                        focus_camera(viewer, request)
                if pitch_enabled:
                    set_target(model, data, rail_angle, yaw_degrees=yaw_angle)
                for _ in range(per_sync):
                    mujoco.mj_step(model, data)
                steps += per_sync
                if pitch_enabled:
                    with viewer.lock():
                        viewer.user_scn.ngeom = (0 if clean_mode or viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED else region_geoms)
                        if not clean_mode and viewer.cam.type != mujoco.mjtCamera.mjCAMERA_FIXED:
                            draw_wireframe(viewer.user_scn, model, data, baseline_pitch, baseline_yaw)
                    position_text = ""
                    if position_info is not None:
                        x, y = position_info["xy_m"]
                        position_text = (f"\nXY {x:.2f}, {y:.2f} m\n"
                                         f"Height {position_info['height_m']:.3f} m\n"
                                         f"Radius {position_info['radius_m']:.2f} m / "
                                         f"sector {position_info['sector_offset_deg']:.2f} deg\nN: next position\n"
                                         "Cyan: yaw / Orange: pitch\nGreen: target direction")
                    if clean_mode:
                        viewer.clear_texts()
                    else:
                        viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,
                                      mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      "Pitch target / actual\nYaw target / actual\nReference P / Y\nOffset P / Y\nAdjust pitch\nAdjust yaw",
                                      f"{rail_angle:.1f} / {measured_angle(model, data):.2f} deg\n"
                                      f"{yaw_angle:.1f} / {measured_yaw(model, data):.2f} deg\n"
                                      f"{baseline_pitch:.2f} / {baseline_yaw:.2f} deg\n"
                                      f"{rail_angle-baseline_pitch:.2f} / {yaw_angle-baseline_yaw:.2f} deg\n[ / ]\n, / .{position_text}"))
                viewer.sync()
                front_window.show(model, data)
                time.sleep(TIMESTEP * per_sync)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None,
                        help="output directory; must not exist. Omitted: new timestamped dir under runs/")
    parser.add_argument("--frames", type=int, default=FRAMES)
    parser.add_argument("--speed", type=float, default=LAUNCH_SPEED)
    parser.add_argument("--base", choices=("mesh", "stylized"), default="mesh",
                        help="mesh: real guide-light target from STEP; stylized: old box placeholder")
    parser.add_argument("--aim-jitter", type=float, default=AIM_JITTER,
                        help="radius in metres of the random landing offset (0 disables)")
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed for the landing jitter; recorded in run.json")
    parser.add_argument("--gl", default=os.environ.get("MUJOCO_GL") or "auto")
    parser.add_argument("--viewer", action="store_true",
                        help="open an interactive rail gravity/contact preview; see --fire")
    parser.add_argument("--fire", action="store_true",
                        help="in --viewer mode, also replay the shot every --viewer-seconds")
    parser.add_argument("--viewer-seconds", type=float, default=1.6,
                        help="flight time shown per replay with --fire")
    angle_options = parser.add_mutually_exclusive_group()
    angle_options.add_argument("--rail-angle", type=float, default=None,
                               help="rail elevation above ground in degrees (default 33); preview only")
    angle_options.add_argument("--random-rail-angle", type=float, nargs=2, metavar=("MIN", "MAX"),
                               help="sample one rail angle in degrees at startup; reproducible with --seed")
    parser.add_argument("--rail-config", default=None,
                        help="pitch/yaw randomization JSON; default: project rail_randomization.json")
    parser.add_argument("--position-config", default=None,
                        help="annular-sector position JSON; default: project position_randomization.json")
    args = parser.parse_args(argv)
    from rail_pitch import choose_angle, sample_pose
    if args.rail_angle is not None or args.random_rail_angle is not None or args.rail_config is not None or args.position_config is not None:
        if not args.viewer or args.fire:
            parser.error("rail angle options require --viewer without --fire")
    rail_angle, yaw_angle = 33.0, 0.0
    angle_reference = "world"
    pitch_reference = 33.0
    if args.viewer and not args.fire:
        config = args.rail_config or os.path.join(PROJECT_ROOT, "rail_randomization.json")
        try:
            rail_angle, yaw_angle = sample_pose(config, args.seed)
            with open(config, encoding="utf-8") as stream:
                settings = json.load(stream)
                angle_reference = settings.get("reference", "world")
                pitch_reference = float(settings["pitch"]["center_deg"])
            if args.rail_angle is not None or args.random_rail_angle is not None:
                rail_angle = choose_angle(args.rail_angle, args.random_rail_angle, args.seed)
                angle_reference = "world"
        except (OSError, ValueError, TypeError, KeyError) as error:
            parser.error(f"rail configuration: {error}")
        print(f"rail configuration: {config}")

    if args.viewer:
        # viewer mode writes nothing to runs/: build the scene in a temp dir
        import tempfile

        tmp = tempfile.mkdtemp(prefix="dart_viewer_")
        dart_file = write_patched_dart(os.path.join(tmp, "dart_patched.xml"))
        scene_path = os.path.join(tmp, "scene.xml")
        with open(scene_path, "w", encoding="utf-8") as f:
            f.write(build_scene_xml(dart_file) if args.fire
                    else build_settling_scene_xml(dart_file))
        model = mujoco.MjModel.from_xml_path(scene_path)
        data = mujoco.MjData(model)
        aim = sample_aim(args.seed, args.aim_jitter)
        try:
            return run_viewer(model, data, aim, args.speed, args.viewer_seconds, fire=args.fire,
                              rail_angle=rail_angle, yaw_angle=yaw_angle,
                              angle_reference=angle_reference, pitch_reference=pitch_reference,
                              position_config=args.position_config, seed=args.seed)
        except ValueError as error:
            print(f"viewer: {error}", file=sys.stderr)
            return 2

    out = os.path.abspath(args.out) if args.out else unique_run_dir(RUNS_ROOT, "dart_scene")
    if args.out and os.path.exists(out):
        print(m := f"output path already exists: {out}", file=sys.stderr)
        return 2
    if args.frames < 2:
        print("frames must be >= 2", file=sys.stderr)
        return 2
    os.makedirs(os.path.join(out, "frames"), exist_ok=False)

    backend, attempts = select_gl_backend(args.gl)

    # write the patched dart model next to the scene, then include it by path
    dart_file = write_patched_dart(os.path.join(out, "dart_patched.xml"))
    scene_xml = build_scene_xml(dart_file)
    scene_path = os.path.join(out, "scene.xml")
    with open(scene_path, "w", encoding="utf-8") as f:
        f.write(scene_xml)

    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    # launch state: aim point (optionally jittered) at the base target
    aim = sample_aim(args.seed, args.aim_jitter)
    speed = args.speed
    root, direction, pitch, dist = apply_launch_state(model, data, aim, speed)

    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)

    records = []
    min_dist = np.inf
    min_dist_t = None

    # group 2 holds the invisible contact proxies; keep them out of renders
    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[2] = 0

    # the installations are dark; lift them a little in the close-up so the
    # incoming dart reads against the target face
    for frame in range(args.frames):
        for cam in CAMERAS:
            renderer.update_scene(data, camera=cam, scene_option=scene_option)
            img = np.asarray(renderer.render()).copy()
            png_io.write_png(os.path.join(out, "frames", f"{frame:04d}_{cam}.png"), img)
        pos = np.array(data.xpos[root], dtype=float)
        dist = float(np.linalg.norm(pos - aim))
        if dist < min_dist:
            min_dist, min_dist_t = dist, data.time
        records.append({
            "frame": frame,
            "sim_time": round(float(data.time), 4),
            "dart_x": round(float(pos[0]), 4),
            "dart_y": round(float(pos[1]), 4),
            "dart_z": round(float(pos[2]), 4),
            "dist_to_target": round(dist, 4),
            "n_contacts": int(data.ncon),
        })
        for _ in range(STEPS_PER_FRAME):
            mujoco.mj_step(model, data)
    renderer.close()

    with open(os.path.join(out, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # checks: dart must actually fly toward the base and get close to it
    checks = {
        "model_loaded": True,
        "frames_written": args.frames * len(CAMERAS),
        "min_dist_to_target": round(float(min_dist), 4),
        "min_dist_time_s": round(float(min_dist_t), 4),
        "approached_base": bool(min_dist < 1.0),
        "dart_moved": bool(records[-1]["dart_y"] - records[0]["dart_y"] > 1.0),
        "gl_backend": backend,
        "gl_attempts": attempts,
    }
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"params": vars(args) | {
            "timestep": TIMESTEP, "steps_per_frame": STEPS_PER_FRAME,
            "launch_pos": LAUNCH_POS, "target_center": TARGET_CENTER,
            "base_y": BASE_Y, "speed": speed,
            "aim_point": [round(float(v), 4) for v in aim],
            "aim_offset": [round(float(aim[0] - TARGET_CENTER[0]), 4),
                           round(float(aim[2] - TARGET_CENTER[2]), 4)],
            "launch_pitch_rad": round(float(pitch), 6),
            "launch_pitch_deg": round(float(math.degrees(pitch)), 3),
            "horizontal_range_m": round(float(dist), 4),
            "launch_direction": [round(float(v), 6) for v in direction],
        }, "checks": checks}, f, indent=2, ensure_ascii=False)

    print(json.dumps(checks, indent=2))
    print("output:", out)
    return 0 if checks["approached_base"] and checks["dart_moved"] else 1


if __name__ == "__main__":
    sys.exit(main())
