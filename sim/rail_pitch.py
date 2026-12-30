"""Fixed-base yaw/pitch pose randomization with editable degree ranges."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def choose_angle(fixed=None, interval=None, seed=None):
    """Sample once at startup; the seed makes the selected angle reproducible."""
    if interval is None:
        angle = 33.0 if fixed is None else float(fixed)
        if not math.isfinite(angle) or not 0 <= angle <= 90:
            raise ValueError("rail elevation must be between 0 and 90 degrees")
        return angle
    low, high = map(float, interval)
    if not math.isfinite(low) or not math.isfinite(high) or not 0 <= low <= high <= 90:
        raise ValueError("random rail angle requires 0 <= MIN <= MAX <= 90 degrees")
    return float(np.random.default_rng(seed).uniform(low, high))


def sample_pose(config_path, seed=None):
    """Sample independent pitch/yaw offsets once, using editable degree ranges."""
    config = json.loads(json.dumps(config_path)) if isinstance(config_path,dict) else json.loads(Path(config_path).read_text(encoding="utf-8"))
    centers = np.array([float(config[axis]["center_deg"]) for axis in ("pitch", "yaw")])
    spans = np.array([float(config[axis]["half_range_deg"]) for axis in ("pitch", "yaw")])
    if not np.all(np.isfinite([centers, spans])) or np.any(spans < 0):
        raise ValueError("angle centers must be finite and half_range_deg must be non-negative")
    reference = config.get("reference", "world")
    if reference not in ("world", "green_target", "green_heading"):
        raise ValueError("reference must be world, green_heading or green_target")
    lower = -90 if reference == "green_target" else 0
    if centers[0] - spans[0] < lower or centers[0] + spans[0] > 90:
        raise ValueError(f"configured pitch range must stay between {lower} and 90 degrees")
    enabled = config["randomize_on_start"]
    if not isinstance(enabled, bool):
        raise ValueError("randomize_on_start must be true or false")
    seed = config["seed"] if seed is None else seed
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("seed must be a non-negative integer or null")
    offset = np.random.default_rng(seed).uniform(-spans, spans) if enabled else np.zeros(2)
    return tuple(float(value) for value in centers + offset)


def add_mechanism(scene, rack, rotation, quaternion_from_matrix, rotation_between, launch_height=1.1):
    """Build an invisible two-axis launch frame, with a docked projectile."""
    geom = rack.find("geom[@name='field_rack_mesh']")
    if geom is not None:
        rack.remove(geom)
    mesh = scene.find("asset/mesh[@name='field_rack']")
    if mesh is not None:
        scene.find("asset").remove(mesh)
    joint = rack.find("joint[@name='field_rack_free']")
    if joint is not None:
        rack.remove(joint)
    rack.set("pos", " ".join(map(str, [*np.fromstring(rack.get("pos"), sep=" ")[:2], 0.])))
    yaw_stage = ET.SubElement(rack, "body", name="rail_yaw_stage", pos=f"0 0 {launch_height}")
    ET.SubElement(yaw_stage, "inertial", pos="0 0 0", mass="0.01",
                  diaginertia="0.0001 0.0001 0.0001")
    ET.SubElement(yaw_stage, "joint", name="rail_yaw_joint", type="hinge",
                  axis="0 0 1", damping="2", armature="0.01")
    stage = ET.SubElement(yaw_stage, "body", name="rail_pitch_stage")
    ET.SubElement(stage, "inertial", pos="0 0 0", mass="0.01",
                  diaginertia="0.0001 0.0001 0.0001")
    ET.SubElement(stage, "joint", name="rail_pitch_joint", type="hinge",
                  axis="1 0 0", damping="2", armature="0.01")
    ship = rack.find("body[@name='base_link']")
    rack.remove(ship)
    ship.set("pos", " ".join(map(str, np.array([0., -0.09427448, 0.]))))
    ship_rotation = rotation_between((0, 0, -1), (0, 1, 0))
    ship.set("quat", " ".join(map(str, quaternion_from_matrix(ship_rotation))))
    stage.append(ship)
    ET.SubElement(stage, "site", name="rail_direction_origin", pos="0 0 0",
                  size="0.001", rgba="0 0 0 0")
    direction = np.array([0., 1., 0.])
    ET.SubElement(stage, "site", name="rail_direction_tip",
                  pos=" ".join(map(str, direction)), size="0.001", rgba="0 0 0 0")
    contact = scene.find("contact")
    ET.SubElement(contact, "exclude", body1="field_rack", body2="rail_pitch_stage")
    # The original support linkage is represented schematically in this preview.
    ET.SubElement(contact, "exclude", body1="world", body2="rail_pitch_stage")
    for part in ship.iter("body"):
        ET.SubElement(contact, "exclude", body1="rail_pitch_stage", body2=part.get("name"))
    ET.SubElement(scene.find("actuator"), "position", name="rail_pitch_control",
                  joint="rail_pitch_joint", kp="1000", kv="40")
    ET.SubElement(scene.find("actuator"), "position", name="rail_yaw_control",
                  joint="rail_yaw_joint", kp="1000", kv="40")


def measured_angle(model, data):
    origin = data.site_xpos[model.site("rail_direction_origin").id]
    tip = data.site_xpos[model.site("rail_direction_tip").id]
    direction = tip - origin
    return math.degrees(math.atan2(direction[2], np.linalg.norm(direction[:2])))


def measured_yaw(model, data):
    origin = data.site_xpos[model.site("rail_direction_origin").id]
    tip = data.site_xpos[model.site("rail_direction_tip").id]
    direction = tip - origin
    return math.degrees(math.atan2(-direction[0], direction[1]))


def append_line(scene, start, end, color, width=2):
    """Append a purely visual line to a MuJoCo scene."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    if np.linalg.norm(end - start) < 1e-10:
        return
    if scene.ngeom >= scene.maxgeom:
        raise ValueError("scene geometry capacity is too small for line overlays")
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                       np.eye(3).reshape(-1), np.array(color, dtype=np.float32))
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, start, end)
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def draw_wireframe(scene, model, data, reference_pitch, reference_yaw):
    """Draw yaw and pitch triangles, reference directions and the launch point."""
    origin = data.site_xpos[model.site("rail_direction_origin").id].copy()
    direction = data.site_xpos[model.site("rail_direction_tip").id] - origin
    yaw = math.radians(measured_yaw(model, data))
    baseline = math.radians(reference_yaw)
    horizontal = np.array([-math.sin(yaw), math.cos(yaw), 0.])
    reference = np.array([-math.sin(baseline), math.cos(baseline), 0.])
    length = 3.0
    yaw_zero, yaw_tip = origin + length * reference, origin + length * horizontal
    tip = origin + length * direction
    projection = tip.copy()
    projection[2] = origin[2]
    cyan, orange, green = [0.1, 0.85, 1, 1], [1, 0.5, 0.08, 1], [0.15, 0.85, 0.25, 1]
    for a, b in [(origin, yaw_zero), (origin, yaw_tip), (yaw_zero, yaw_tip)]:
        append_line(scene, a, b, cyan)
    for a, b in [(origin, projection), (projection, tip), (origin, tip)]:
        append_line(scene, a, b, orange, 3)
    append_line(scene, origin, green_center(model, data), green, 1)
    ref_pitch = math.radians(reference_pitch)
    reference_axis = reference * math.cos(ref_pitch) + np.array([0., 0., math.sin(ref_pitch)])
    append_line(scene, origin, origin + length * reference_axis, [0.7, 0.75, 0.85, 1], 1)
    append_line(scene, [origin[0], origin[1], 0], origin, [0.95, 0.95, 0.95, 1], 2)


def ship_nose(model, data):
    body = model.body("base_link").id
    return data.xpos[body] + data.xmat[body].reshape(3, 3) @ np.array([0, 0, -0.09427448])


def green_center(model, data):
    """Return the area-weighted center of the CAD green disk in world space."""
    light = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'base_green_light_center')
    if light >= 0:
        return data.site_xpos[light].copy()
    candidates = [index for index in range(model.ngeom)
                  if model.geom(index).name.startswith("field_base_color_")
                  and model.geom_rgba[index, 1] > 2 * model.geom_rgba[index, 0]
                  and model.geom_rgba[index, 1] > 2 * model.geom_rgba[index, 2]]
    if len(candidates) != 1:
        raise ValueError("expected one green CAD target surface on the base")
    geom = candidates[0]
    mesh = model.geom_dataid[geom]
    vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    faces = model.mesh_face[model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    center = np.average(triangles.mean(axis=1), axis=0, weights=areas)
    return data.geom_xpos[geom] + data.geom_xmat[geom].reshape(3, 3) @ center


def heading_at_green(model, data, pitch):
    """Align the horizontal heading while preserving upward pitch."""
    target = green_center(model, data)
    for _ in range(6):
        direction = target - ship_nose(model, data)
        yaw = math.degrees(math.atan2(-direction[0], direction[1]))
        set_target(model, data, pitch, initialize=True, yaw_degrees=yaw)
    return yaw, target


def aim_at_green(model, data):
    """Align the entire centerline for explicit direct-sight previews."""
    target = green_center(model, data)
    for _ in range(12):
        direction = target - ship_nose(model, data)
        pitch = math.degrees(math.atan2(direction[2], np.linalg.norm(direction[:2])))
        yaw = math.degrees(math.atan2(-direction[0], direction[1]))
        set_target(model, data, pitch, initialize=True, yaw_degrees=yaw)
    direction = target - ship_nose(model, data)
    nose_axis = -data.xmat[model.body("base_link").id].reshape(3, 3)[:, 2]
    miss = np.linalg.norm(np.cross(direction, nose_axis))
    if miss > 0.001 or np.dot(direction, nose_axis) <= 0:
        raise ValueError(f"green-target alignment failed: centerline miss {miss:.6f} m")
    return pitch, yaw, target


def set_target(model, data, degrees, initialize=False, yaw_degrees=0.0):
    """Drive both joints to a requested world-relative pitch and heading."""
    if not math.isfinite(degrees) or not -90 <= degrees <= 90:
        raise ValueError("rail elevation must be a finite angle between -90 and 90 degrees")
    if not math.isfinite(yaw_degrees):
        raise ValueError("rail yaw must be finite")
    parent = model.body("field_rack").id
    rotation = data.xmat[parent].reshape(3, 3)
    pitch, yaw = math.radians(degrees), math.radians(yaw_degrees)
    goal = np.array([-math.sin(yaw) * math.cos(pitch),
                      math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
    local = rotation.T @ goal
    site = model.site("rail_direction_tip").id
    forward = model.site_pos[site]
    reference = math.atan2(forward[2], forward[1])
    targets = {"pitch": math.atan2(local[2], np.linalg.norm(local[:2])) - reference,
               "yaw": math.atan2(-local[0], local[1])}
    for axis, target in targets.items():
        joint = model.joint(f"rail_{axis}_joint").id
        qadr = model.jnt_qposadr[joint]
        target += round((data.qpos[qadr] - target) / (2 * math.pi)) * (2 * math.pi)
        actuator = model.actuator(f"rail_{axis}_control").id
        dof = model.jnt_dofadr[joint]
        kp = model.actuator_gainprm[actuator, 0]
        data.ctrl[actuator] = target + data.qfrc_bias[dof] / kp
        if initialize:
            data.qpos[qadr] = target
            data.qvel[model.jnt_dofadr[joint]] = 0
    if initialize:
        mujoco.mj_forward(model, data)
