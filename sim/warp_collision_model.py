"""Warp-only simplified collision model for the dart flight environment.

The MuJoCo Warp backend runs rigid-body/contact/actuator dynamics. The original
MuJoCo model has 63 mesh collision geoms for the ship (59 on base_link + 1 per
fin), which makes Warp's contact/constraint buffers huge and slow. This module
builds an equivalent *collision* model from the compiled full model:

* all non-ship collision geoms (floor, 5 base boxes, outpost box) are copied
  verbatim (same size/pose/friction/condim);
* ship geoms are replaced by a small set of primitives:
    - base_link: 1 capsule (fuselage) + 2 crossed boxes (rear arms/fin mounts)
    - each fin: 1 oriented box fitted to the original fin collision mesh AABB
* every body keeps its original mass, COM, inertia and inertia orientation
  (explicit <inertial>);
* every joint and actuator keeps its original parameters;
* ship<->ship contacts are disabled with collision groups (ship=1, env=2);
* environment<->environment contacts are disabled too (they never matter for
  termination and would only consume contact slots).

The result is compiled with MuJoCo's XML compiler and can be passed to
mujoco_warp.put_model. It is deterministic from the full model and does not
require an external XML artifact.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
from typing import Iterable

import mujoco
import numpy as np

SHIP_BODIES = ("base_link", "link_001", "link_003", "link_004", "link_005")
SHIP_CONTYPE = 1
SHIP_CONAFFINITY = 2
ENV_CONTYPE = 2
ENV_CONAFFINITY = 1

# Fuselage capsule + rear cross boxes, fitted to the base_link collision mesh
# cross sections (AABB x/y +-0.0558, z [-0.0943, 0.0943]; main tube r~0.026,
# rear arms at z~0.04..0.094). The arm boxes are a conservative stand-in for
# the 4 fin mounts; fins themselves are separate bodies.
FUSELAGE_RADIUS = 0.026
FUSELAGE_CENTER_Z = -0.042
FUSELAGE_HALF_LEN = 0.026
ARM_BOX_CENTER_Z = 0.067
ARM_BOX_HALF_Z = 0.027
ARM_BOX_HALF_WIDTH = 0.0558
ARM_BOX_HALF_THICK = 0.012


def _f(values: Iterable[float], digits: int = 8) -> str:
    return " ".join(f"{float(v):.{digits}f}" for v in values)


def _geom_xml(name: str, gtype: str, size, pos, quat, contype: int, conaffinity: int,
              friction, condim: int, solref, solimp, priority: int, margin=0.0, gap=0.0) -> str:
    attrs = [
        f'name="{name}"',
        f'type="{gtype}"',
        f'size="{_f(size)}"',
        f'pos="{_f(pos)}"',
        f'quat="{_f(quat)}"',
        f'contype="{contype}"',
        f'conaffinity="{conaffinity}"',
        f'friction="{_f(friction)}"',
        f'condim="{int(condim)}"',
        f'solref="{_f(solref)}"',
        f'solimp="{_f(solimp)}"',
        f'priority="{int(priority)}"',
    ]
    if margin:
        attrs.append(f'margin="{float(margin):.8f}"')
    if gap:
        attrs.append(f'gap="{float(gap):.8f}"')
    return "      <geom " + " ".join(attrs) + "/>"


def _mesh_aabb_in_geom_frame(m: mujoco.MjModel, g: int) -> tuple[np.ndarray, np.ndarray]:
    """AABB of a mesh geom's vertices in its own geom frame (center, half-extents)."""
    mid = int(m.geom_dataid[g])
    va = int(m.mesh_vertadr[mid])
    vn = int(m.mesh_vertnum[mid])
    v = np.asarray(m.mesh_vert[va:va + vn], dtype=float)
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    return (lo + hi) * 0.5, (hi - lo) * 0.5


def _fin_boxes(m: mujoco.MjModel) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for bname in SHIP_BODIES[1:]:
        b = int(m.body(bname).id)
        prims = []
        for g in range(int(m.body_geomadr[b]), int(m.body_geomadr[b]) + int(m.body_geomnum[b])):
            if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            center, half = _mesh_aabb_in_geom_frame(m, g)
            # geom_pos/quat maps geom frame -> body frame. A box centered at
            # `center` in geom frame becomes pos = geom_pos + R_geom @ center.
            q = np.asarray(m.geom_quat[g], dtype=float)
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, q)
            R = R.reshape(3, 3)
            pos = np.asarray(m.geom_pos[g], dtype=float) + R @ center
            prims.append(dict(
                name=f"{bname}_collision",
                size=np.maximum(half, 0.001),
                pos=pos,
                quat=q,
            ))
            break  # exactly one collision mesh per fin
        if not prims:
            raise RuntimeError(f"No collision mesh found on {bname}")
        out[bname] = prims
    return out


def build_warp_collision_xml(full: mujoco.MjModel) -> str:
    """Create the Warp collision MJCF string from a compiled full model."""
    m = full
    name_to_gid = {m.geom(g).name: g for g in range(m.ngeom)}
    ship_bid = {int(m.body(n).id) for n in SHIP_BODIES}
    # Primitive list for base_link; fins are fitted from the original meshes.
    base_prims = [
        dict(name="base_link_fuselage", gtype="capsule",
             size=[FUSELAGE_RADIUS, FUSELAGE_HALF_LEN],
             pos=[0.0, 0.0, FUSELAGE_CENTER_Z], quat=[1.0, 0.0, 0.0, 0.0]),
        dict(name="base_link_arm_x", gtype="box",
             size=[ARM_BOX_HALF_WIDTH, ARM_BOX_HALF_THICK, ARM_BOX_HALF_Z],
             pos=[0.0, 0.0, ARM_BOX_CENTER_Z], quat=[1.0, 0.0, 0.0, 0.0]),
        dict(name="base_link_arm_y", gtype="box",
             size=[ARM_BOX_HALF_THICK, ARM_BOX_HALF_WIDTH, ARM_BOX_HALF_Z],
             pos=[0.0, 0.0, ARM_BOX_CENTER_Z], quat=[1.0, 0.0, 0.0, 0.0]),
    ]
    fin_boxes = _fin_boxes(m)

    lines: list[str] = []
    lines.append("<mujoco model=\"dart_warp_collision\">")
    lines.append("  <compiler angle=\"radian\" autolimits=\"true\"/>")
    lines.append(
        "  <option timestep=\"0.001\" gravity=\"0 0 -9.81\" integrator=\"implicitfast\" "
        "solver=\"Newton\" cone=\"elliptic\" impratio=\"1\" density=\"0\" viscosity=\"0\" "
        "noslip_iterations=\"0\" iterations=\"100\" ls_iterations=\"50\"/>"
    )
    lines.append("  <worldbody>")

    # World-body geoms (the floor plane) were not inside any child <body>; copy them.
    for g in range(int(m.body_geomadr[0]), int(m.body_geomadr[0]) + int(m.body_geomnum[0])):
        gt = int(m.geom_type[g])
        if gt == int(mujoco.mjtGeom.mjGEOM_PLANE):
            gtype = "plane"
        elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
            gtype = "box"
        else:
            raise NotImplementedError(f"world geom type {gt} not supported")
        lines.append(_geom_xml(
            m.geom(g).name, gtype, m.geom_size[g], m.geom_pos[g], m.geom_quat[g],
            ENV_CONTYPE, ENV_CONAFFINITY,
            m.geom_friction[g], int(m.geom_condim[g]),
            m.geom_solref[g], m.geom_solimp[g], int(m.geom_priority[g]),
            margin=float(m.geom_margin[g]), gap=float(m.geom_gap[g]),
        ))

    def emit_body(b: int, indent: str = "    ") -> None:
        bname = m.body(b).name
        pos = m.body_pos[b]
        quat = m.body_quat[b]
        mocap_attr = ' mocap="true"' if int(m.body_mocapid[b]) >= 0 else ""
        lines.append(f'{indent}<body name="{bname}"{mocap_attr} pos="{_f(pos)}" quat="{_f(quat)}">')
        # preserve inertial exactly (MuJoCo uses <inertial> instead of geom-derived inertia)
        mass = float(m.body_mass[b])
        inertia = np.asarray(m.body_inertia[b], dtype=float)
        if mass > 0.0 or float(inertia.max()) > 0.0:
            lines.append(
                f'{indent}  <inertial pos="{_f(m.body_ipos[b])}" mass="{mass:.8f}" '
                f'diaginertia="{_f(inertia)}" quat="{_f(m.body_iquat[b])}"/>'
            )
        # joints of this body (free joint on base_link, hinge on fins)
        for j in range(m.njnt):
            if int(m.jnt_bodyid[j]) != b:
                continue
            jname = m.joint(j).name
            jtype = int(m.jnt_type[j])
            if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
                lines.append(f'{indent}  <freejoint name="{jname}"/>')
            elif jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
                attrs = [f'name="{jname}"', 'type="hinge"',
                         f'pos="{_f(m.jnt_pos[j])}"', f'axis="{_f(m.jnt_axis[j])}"']
                if bool(m.jnt_limited[j]):
                    attrs.append('limited="true"')
                    attrs.append(f'range="{_f(m.jnt_range[j])}"')
                if float(m.jnt_stiffness[j]) != 0.0:
                    attrs.append(f'stiffness="{float(m.jnt_stiffness[j]):.8f}"')
                # per-dof damping/armature/frictionloss (copy if nonzero)
                d = int(m.jnt_dofadr[j])
                if float(m.dof_damping[d]) != 0.0:
                    attrs.append(f'damping="{float(m.dof_damping[d]):.8f}"')
                if float(m.dof_armature[d]) != 0.0:
                    attrs.append(f'armature="{float(m.dof_armature[d]):.8f}"')
                if float(m.dof_frictionloss[d]) != 0.0:
                    attrs.append(f'frictionloss="{float(m.dof_frictionloss[d]):.8f}"')
                lines.append(f'{indent}  <joint ' + " ".join(attrs) + "/>")
            else:
                raise NotImplementedError(f"joint type {jtype} on {bname} not supported")

        # geoms
        if b == int(m.body("base_link").id):
            for p in base_prims:
                lines.append(_geom_xml(
                    p["name"], p["gtype"], p["size"], p["pos"], p["quat"],
                    SHIP_CONTYPE, SHIP_CONAFFINITY,
                    [1.0, 0.005, 0.0001], 3, [0.02, 1.0], [0.9, 0.95, 0.001, 0.5], 0,
                ))
        elif bname in fin_boxes:
            for p in fin_boxes[bname]:
                lines.append(_geom_xml(
                    p["name"], "box", p["size"], p["pos"], p["quat"],
                    SHIP_CONTYPE, SHIP_CONAFFINITY,
                    [1.0, 0.005, 0.0001], 3, [0.02, 1.0], [0.9, 0.95, 0.001, 0.5], 0,
                ))
        else:
            # Copy original environment geoms verbatim (floor, 5 base boxes, outpost).
            for g in range(int(m.body_geomadr[b]), int(m.body_geomadr[b]) + int(m.body_geomnum[b])):
                if b in ship_bid:
                    continue
                gt = int(m.geom_type[g])
                if gt == int(mujoco.mjtGeom.mjGEOM_PLANE):
                    gtype = "plane"
                elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
                    gtype = "box"
                else:
                    raise NotImplementedError(f"env geom type {gt} on {bname} not supported")
                lines.append(_geom_xml(
                    m.geom(g).name, gtype, m.geom_size[g], m.geom_pos[g], m.geom_quat[g],
                    ENV_CONTYPE, ENV_CONAFFINITY,
                    m.geom_friction[g], int(m.geom_condim[g]),
                    m.geom_solref[g], m.geom_solimp[g], int(m.geom_priority[g]),
                    margin=float(m.geom_margin[g]), gap=float(m.geom_gap[g]),
                ))

        # child bodies in original order
        for c in range(1, m.nbody):
            if int(m.body_parentid[c]) == b:
                emit_body(c, indent + "  ")
        lines.append(f"{indent}</body>")

    # worldbody children (skip world itself = 0)
    for b in range(1, m.nbody):
        if int(m.body_parentid[b]) == 0:
            emit_body(b, "    ")
    lines.append("  </worldbody>")

    lines.append("  <actuator>")
    for a in range(m.nu):
        jid = int(m.actuator_trnid[a, 0])
        jname = m.joint(jid).name
        if int(m.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            raise NotImplementedError("only joint actuators supported")
        if int(m.actuator_biastype[a]) != int(mujoco.mjtBias.mjBIAS_AFFINE):
            raise NotImplementedError("only affine position servos supported")
        kp = float(m.actuator_gainprm[a, 0])
        kv = -float(m.actuator_biasprm[a, 2])
        attrs = [f'name="{m.actuator(a).name}"', f'joint="{jname}"',
                 f'kp="{kp:.8f}"', f'kv="{kv:.8f}"',
                 f'gear="{float(m.actuator_gear[a, 0]):.8f}"']
        if bool(m.actuator_ctrllimited[a]):
            attrs.append(f'ctrlrange="{_f(m.actuator_ctrlrange[a])}"')
        if bool(m.actuator_forcelimited[a]):
            attrs.append(f'forcerange="{_f(m.actuator_forcerange[a])}"')
        lines.append("    <position " + " ".join(attrs) + "/>")
    lines.append("  </actuator>")
    lines.append("</mujoco>")
    return "\n".join(lines) + "\n"


def build_warp_collision_model(full: mujoco.MjModel) -> mujoco.MjModel:
    xml = build_warp_collision_xml(full)
    return mujoco.MjModel.from_xml_string(xml)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default="runs/flight_vision_check/warp_artifacts/dart_use_rail_0.mjb")
    ap.add_argument("--out-xml", default="runs/flight_vision_check/warp_artifacts/dart_warp_collision.xml")
    ap.add_argument("--out-mjb", default="runs/flight_vision_check/warp_artifacts/dart_warp_collision.mjb")
    args = ap.parse_args()
    full = mujoco.MjModel.from_binary_path(args.full)
    xml = build_warp_collision_xml(full)
    open(args.out_xml, "w", encoding="utf-8").write(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    m.opt.noslip_iterations = 0
    m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    m.opt.density = 0.0
    m.opt.viscosity = 0.0
    mujoco.mj_saveModel(m, args.out_mjb, None)
    print("xml bytes", len(xml), "nbody", m.nbody, "ngeom", m.ngeom, "nq", m.nq, "nv", m.nv, "nu", m.nu)
    print("wrote", args.out_xml, args.out_mjb)
