"""Massively parallel PyTorch CUDA 6-DOF flight environment (1:1 twin of DartGlideEnv).

Runs 1,024~4,096 guided spacecraft flights simultaneously on RTX 5060 GPU at 20,000~50,000+ FPS:
- Extracts ALL mass/CoM/inertia, 32-element CAD panel_strip aerodynamics, 5 target collision boxes,
  ship hull collision points, and camera intrinsics directly from the compiled MuJoCo model once.
- Exact 1000 Hz semi-implicit Euler 6-DOF rigid body + 0.5 m inclined launch rail physics.
- Exact 32-element nonlinear pre/post-stall aerodynamics (8 hull + 12 X-wing + 12 moving fins,
  including Reynolds skin friction, crossflow, axial roll damping, wake shadowing, and downwash).
- Exact 330 Hz digital servo bank, 200 Hz IMU + 50 Hz DLPF + SPI/UART delay ring buffers,
  80 Hz 90°-portrait pinhole vision + delay/jitter/dropout ring buffer.
- Identical Asymmetric Actor-Critic obs (actor: 66-dim, critic: 78-dim), anti-saturation 4-DOF
  decoupled X-basis mixer, nose-tip 1 kHz CEP tracking, and v4 reward function.
"""

from __future__ import annotations

import math
import copy
from typing import Any

import mujoco
import numpy as np
import torch

from dart_rl_env import build_fast_scene_bundle
from flight_aerodynamics import FINS, _get_solver
from front_camera import settings as camera_settings
from imu_sensor import load_config as load_imu_config
from launch_rail import DEFAULT_HOOK_POS_BODY_M, SUPPORT_FOOT_Z_M, front_support_offset_body
from simulation_randomization import settings as rand_settings
from vision_zone import (VISION_REWARD as _VISION_REWARD,
                         VISION_OUTSIDE_PENALTY as _VISION_OUTSIDE_PENALTY,
                         VISION_BOX_CENTER_DY as _VISION_BOX_CENTER_DY,
                         VISION_BOX_HALF_WIDTH, VISION_BOX_HALF_HEIGHT)

G_RAIL = 9.80665


def _quat_mul_t(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product for quaternions [w, x, y, z] of shape (..., 4)."""
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack((
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ), dim=-1)


def _quat_to_mat_t(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternions [w, x, y, z] (..., 4) to rotation matrices (..., 3, 3)."""
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack((
        torch.stack((r00, r01, r02), dim=-1),
        torch.stack((r10, r11, r12), dim=-1),
        torch.stack((r20, r21, r22), dim=-1),
    ), dim=-2)


def _quat_from_rot_t(R: torch.Tensor) -> torch.Tensor:
    """Convert batch of 3x3 rotation matrices (B, 3, 3) to unit quaternions [w, x, y, z] (B, 4)."""
    r00, r01, r02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    r10, r11, r12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    r20, r21, r22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    tr = r00 + r11 + r22

    # 4-branch Shepperd's method for numerical stability across all orientations
    q0 = torch.stack((
        0.5 * torch.sqrt((1.0 + tr).clamp(min=1e-12)),
        (r21 - r12) / (2.0 * torch.sqrt((1.0 + tr).clamp(min=1e-12))),
        (r02 - r20) / (2.0 * torch.sqrt((1.0 + tr).clamp(min=1e-12))),
        (r10 - r01) / (2.0 * torch.sqrt((1.0 + tr).clamp(min=1e-12))),
    ), dim=-1)

    s1 = 2.0 * torch.sqrt((1.0 + r00 - r11 - r22).clamp(min=1e-12))
    q1 = torch.stack(((r21 - r12) / s1, 0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1), dim=-1)

    s2 = 2.0 * torch.sqrt((1.0 + r11 - r00 - r22).clamp(min=1e-12))
    q2 = torch.stack(((r02 - r20) / s2, (r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2), dim=-1)

    s3 = 2.0 * torch.sqrt((1.0 + r22 - r00 - r11).clamp(min=1e-12))
    q3 = torch.stack(((r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3), dim=-1)

    c0 = tr > 0.0
    c1 = (~c0) & (r00 >= r11) & (r00 >= r22)
    c2 = (~c0) & (~c1) & (r11 >= r22)
    q = torch.where(c0.unsqueeze(-1), q0, torch.where(c1.unsqueeze(-1), q1, torch.where(c2.unsqueeze(-1), q2, q3)))
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def _rodrigues_t(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Batch Rodrigues rotation matrix from unit axis (..., 3) and angle (...) -> (..., 3, 3)."""
    c = torch.cos(angle)
    s = torch.sin(angle)
    omc = 1.0 - c
    ux, uy, uz = axis.unbind(-1)
    r00 = c + ux * ux * omc
    r01 = ux * uy * omc - uz * s
    r02 = ux * uz * omc + uy * s
    r10 = uy * ux * omc + uz * s
    r11 = c + uy * uy * omc
    r12 = uy * uz * omc - ux * s
    r20 = uz * ux * omc - uy * s
    r21 = uz * uy * omc + ux * s
    r22 = c + uz * uz * omc
    return torch.stack((
        torch.stack((r00, r01, r02), dim=-1),
        torch.stack((r10, r11, r12), dim=-1),
        torch.stack((r20, r21, r22), dim=-1),
    ), dim=-2)


def _quat_exp_step_t(q: torch.Tensor, omega_b: torch.Tensor, dt: float) -> torch.Tensor:
    """Exact exponential-map body-frame angular velocity quaternion update."""
    dtheta = omega_b * dt
    ang = dtheta.norm(dim=-1, keepdim=True)
    half = 0.5 * ang
    # sin(half)/ang = 0.5 * sinc(half/pi); Taylor safe near 0
    scale = torch.where(ang > 1e-6, torch.sin(half) / ang.clamp(min=1e-6), 0.5 - (ang * ang) / 48.0)
    dq = torch.cat((torch.cos(half), dtheta * scale), dim=-1)
    q_new = _quat_mul_t(q, dq)
    return q_new / q_new.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def _ship_quat_batch_t(yaw_deg: torch.Tensor, pitch_deg: torch.Tensor, roll_deg: torch.Tensor, invert_180: bool) -> torch.Tensor:
    """Exact PyTorch equivalent of dart_rl_env._ship_quat_from_yaw_pitch_roll."""
    y = yaw_deg * (math.pi / 180.0)
    p = pitch_deg * (math.pi / 180.0)
    nose = torch.stack((-torch.sin(y) * torch.cos(p), torch.cos(y) * torch.cos(p), torch.sin(p)), dim=-1)
    nose = nose / nose.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    world_up = torch.tensor([0.0, 0.0, 1.0], device=yaw_deg.device, dtype=yaw_deg.dtype).expand_as(nose)
    right = torch.cross(nose, world_up, dim=-1)
    rn = right.norm(dim=-1, keepdim=True)
    fallback_r = torch.tensor([1.0, 0.0, 0.0], device=yaw_deg.device, dtype=yaw_deg.dtype).expand_as(nose)
    right = torch.where(rn > 1e-8, right / rn.clamp(min=1e-8), fallback_r)
    up = torch.cross(right, nose, dim=-1)
    R = torch.stack((right, up, -nose), dim=-1)  # columns: [right, up, -nose]
    q = _quat_from_rot_t(R)
    total_roll = roll_deg + (180.0 if invert_180 else 0.0)
    half = -0.5 * total_roll * (math.pi / 180.0)
    zeros = torch.zeros_like(half)
    q_roll = torch.stack((torch.cos(half), zeros, zeros, torch.sin(half)), dim=-1)
    return _quat_mul_t(q, q_roll)


def decoupled_action_to_fins_t(act: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch equivalent of dart_rl_env.decoupled_action_to_fins (v2 high-agility anti-saturation).
    Allows pitch/yaw up to 0.75 per axis and pitch+yaw L1 norm <= 0.85 while reserving
    0.18*roll damping headroom so lateral snap-turns never get starved."""
    a = act.clamp(-1.0, 1.0)
    p = 0.75 * a[:, 0]
    y = 0.75 * a[:, 1]
    py_l1 = p.abs() + y.abs()
    sc = torch.where(py_l1 > 0.85, 0.85 / py_l1.clamp(min=1e-8), torch.ones_like(py_l1))
    p = p * sc
    y = y * sc
    r = 0.18 * a[:, 2]
    w = 0.06 * a[:, 3]
    fins = torch.stack((
        p - y + r + w,
        -p - y + r - w,
        -p + y + r + w,
        p + y + r - w,
    ), dim=-1)
    return fins.clamp(-1.0, 1.0)


def _extract_reference_physics(use_rail: bool = True, scene_bundle: dict | None = None) -> dict[str, Any]:
    """Compile the reference MuJoCo model ONCE and extract exact physics, aero, and collision tensors."""
    prev_cb = mujoco.get_mjcb_control()
    bundle = scene_bundle if scene_bundle is not None else build_fast_scene_bundle(use_rail=use_rail)
    m = mujoco.MjModel.from_xml_string(bundle["xml_fast"], assets=bundle["assets"])
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    # Restore caller's global callback state so existing DartGlideEnv instances never double-apply aero
    mujoco.set_mjcb_control(prev_cb)

    solver = _get_solver(m)
    assert solver is not None, "PanelStripSolver failed to attach to reference model"

    base_id = m.body("base_link").id
    fin_body_ids = [m.body(name).id for name in FINS]
    fin_joint_ids = [m.joint(name + "_joint").id for name in FINS]
    fin_act_ids = [m.actuator(name + "_joint_position").id for name in FINS]

    # Put base_link at exact identity world pose and all fin joints at 0 to read exact local transforms
    free_jid = m.joint("trial_free").id
    qadr = int(m.jnt_qposadr[free_jid])
    d.qpos[:] = m.qpos0[:]
    d.qpos[qadr : qadr + 3] = [0.0, 0.0, 0.0]
    d.qpos[qadr + 3 : qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    for jid in fin_joint_ids:
        d.qpos[int(m.jnt_qposadr[jid])] = 0.0
    mujoco.mj_forward(m, d)

    # Extract base_link inertia and 4-fin composite inertia in base_link frame
    def _body_inertia_in_world(bid):
        R_i = d.ximat[bid].reshape(3, 3)
        return R_i @ np.diag(m.body_inertia[bid]) @ R_i.T

    m_base = float(m.body_mass[base_id])
    c_base = d.xipos[base_id].copy()  # equals m.body_ipos[base_id] at identity pose
    R_ib_base = d.ximat[base_id].reshape(3, 3).copy()
    I_diag_base = m.body_inertia[base_id].copy()
    I_base = _body_inertia_in_world(base_id)

    m_fins = sum(float(m.body_mass[b]) for b in fin_body_ids)
    c_fins = sum(float(m.body_mass[b]) * d.xipos[b] for b in fin_body_ids) / max(m_fins, 1e-12)
    I_fins = np.zeros((3, 3), dtype=float)
    fin_masses = np.array([float(m.body_mass[b]) for b in fin_body_ids], dtype=float)
    fin_ipos_in_fin = np.array([m.body_ipos[b].copy() for b in fin_body_ids], dtype=float)
    fin_R_inert_in_fin = np.zeros((4, 3, 3), dtype=float)
    fin_I_diag = np.array([m.body_inertia[b].copy() for b in fin_body_ids], dtype=float)
    for idx_f, b in enumerate(fin_body_ids):
        mb = float(m.body_mass[b])
        rb = d.xipos[b] - c_fins
        I_fins += _body_inertia_in_world(b) + mb * ((float(rb @ rb) * np.eye(3)) - np.outer(rb, rb))
        R_fi = np.empty(9, dtype=float)
        mujoco.mju_quat2Mat(R_fi, m.body_iquat[b])
        fin_R_inert_in_fin[idx_f] = R_fi.reshape(3, 3)

    # Precompute nominal MuJoCo inertia-box dimensions (lx, ly, lz) for base_link & 4 fins
    def _inertia_box_dims(mass_val, I_diag):
        Ix, Iy, Iz = float(I_diag[0]), float(I_diag[1]), float(I_diag[2])
        return np.array([
            math.sqrt(max(0.0, 6.0 / max(mass_val, 1e-12) * (Iy + Iz - Ix))),
            math.sqrt(max(0.0, 6.0 / max(mass_val, 1e-12) * (Ix + Iz - Iy))),
            math.sqrt(max(0.0, 6.0 / max(mass_val, 1e-12) * (Ix + Iy - Iz))),
        ], dtype=float)

    base_box_dims0 = _inertia_box_dims(m_base, I_diag_base)
    fin_box_dims0 = np.array([_inertia_box_dims(fin_masses[j], fin_I_diag[j]) for j in range(4)], dtype=float)

    # Moving fin hinge kinematics in base_link frame at q=0
    fin_pos0 = np.array([d.xpos[b].copy() for b in fin_body_ids], dtype=float)           # (4, 3)
    fin_R0 = np.array([d.xmat[b].reshape(3, 3).copy() for b in fin_body_ids], dtype=float)  # (4, 3, 3)
    fin_jnt_pos = np.array([m.jnt_pos[j].copy() for j in fin_joint_ids], dtype=float)    # (4, 3)
    fin_jnt_axis = np.array([m.jnt_axis[j].copy() for j in fin_joint_ids], dtype=float)  # (4, 3)
    fin_jnt_axis /= np.linalg.norm(fin_jnt_axis, axis=1, keepdims=True)
    fin_qpos0 = np.array([float(m.qpos0[int(m.jnt_qposadr[j])]) for j in fin_joint_ids], dtype=float)
    aero_res = bundle.get("base_aero_resolved", {})
    fin_neutral_mode = str(aero_res.get("fin_neutral_mode", "flow_aligned"))
    fin_neutral_base_rad = np.radians(aero_res.get("resolved_fin_neutral_deg", [0.0, 0.0, 0.0, 0.0])).astype(float)
    fin_act_kp = np.array([float(m.actuator_gainprm[a, 0]) for a in fin_act_ids], dtype=float)
    fin_act_kv = np.array([max(1e-6, -float(m.actuator_biasprm[a, 2]) + float(m.dof_damping[m.jnt_dofadr[j]])) for a, j in zip(fin_act_ids, fin_joint_ids)], dtype=float)

    # Extract ship collision sample points in base_link frame from all ship collision geoms
    ship_body_set = {base_id, *fin_body_ids}
    col_pts = []
    for gid in range(m.ngeom):
        if m.geom_bodyid[gid] not in ship_body_set or m.geom_contype[gid] == 0:
            continue
        gtype = int(m.geom_type[gid])
        gp = d.geom_xpos[gid].copy()
        gR = d.geom_xmat[gid].reshape(3, 3).copy()
        gs = m.geom_size[gid].copy()
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(m.geom_dataid[gid])
            verts = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            pts_b = verts @ gR.T + gp
            # Keep extreme hull points along 26 cardinal/diagonal directions to form tight convex hull sample
            dirs = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        v = np.array([dx, dy, dz], dtype=float)
                        dirs.append(v / np.linalg.norm(v))
            dirs = np.asarray(dirs)
            idx = np.unique(np.argmax(pts_b @ dirs.T, axis=0))
            for k in idx:
                col_pts.append(pts_b[k])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        col_pts.append(gp + gR @ np.array([sx * gs[0], sy * gs[1], sz * gs[2]]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            col_pts.append(gp + gR @ np.array([0.0, 0.0, gs[1] + gs[0]]))
            col_pts.append(gp + gR @ np.array([0.0, 0.0, -(gs[1] + gs[0])]))
        else:
            col_pts.append(gp)

    # Always include exact nose tip and wingtip markers
    col_pts.append(np.array([0.0, 0.0, -0.095], dtype=float))
    col_pts = np.asarray(col_pts, dtype=float)
    # Deduplicate close points (< 3.0 cm) -> compact ~24-32 point convex hull for ultra-fast GPU collision
    uniq_pts = [np.array([0.0, 0.0, -0.095], dtype=float)]
    for p in col_pts:
        if min(np.linalg.norm(p - u) for u in uniq_pts) > 0.030:
            uniq_pts.append(p)
    ship_col_pts = np.asarray(uniq_pts, dtype=float)

    # Extract target & base collision boxes in world frame (reset to default world pose)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)

    green_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "base_green_light_center")
    plate_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "base_landing_plate")
    green_world = d.site_xpos[green_sid].copy()
    plate_pos = d.geom_xpos[plate_gid].copy()
    landing_target_world = plate_pos.copy()
    target_world = plate_pos + np.array([0.0, 0.0, 0.08], dtype=float)

    # Collect plate (index 0) + all other base collision boxes (indices 1..)
    base_body_id = m.body("field_base").id
    box_pos_list = [d.geom_xpos[plate_gid].copy()]
    box_R_list = [d.geom_xmat[plate_gid].reshape(3, 3).copy()]
    box_half_list = [m.geom_size[plate_gid].copy()]
    box_names = ["base_landing_plate"]
    for gid in range(m.ngeom):
        if m.geom_bodyid[gid] == base_body_id and m.geom_contype[gid] != 0 and gid != plate_gid:
            if int(m.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_BOX):
                box_pos_list.append(d.geom_xpos[gid].copy())
                box_R_list.append(d.geom_xmat[gid].reshape(3, 3).copy())
                box_half_list.append(m.geom_size[gid].copy())
                box_names.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"base_box_{gid}")
    # Reward tier per base box: red-box geoms vs everything else. Keep identical
    # with dart_rl_env.py and ship_launch_trial.py.
    box_upper = np.asarray(
        [False] + [str(n).startswith(("base_upper_housing", "base_upper_wing")) for n in box_names[1:]],
        dtype=bool,
    )
    # World height of the real MuJoCo floor (plane). The GPU env must terminate
    # on any ship collision point touching this plane, not only on body-centre z.
    floor_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    floor_z = float(d.geom_xpos[floor_gid][2]) if floor_gid >= 0 else 0.0

    return dict(
        mj_model=m,
        gravity=m.opt.gravity.copy(),
        m_base=m_base,
        c_base=c_base,
        R_ib_base=R_ib_base,
        base_box_dims0=base_box_dims0,
        I_base=I_base,
        m_fins=m_fins,
        c_fins=c_fins,
        I_fins=I_fins,
        fin_ipos_in_fin=fin_ipos_in_fin,
        fin_R_inert_in_fin=fin_R_inert_in_fin,
        fin_box_dims0=fin_box_dims0,
        fin_pos0=fin_pos0,
        fin_R0=fin_R0,
        fin_jnt_pos=fin_jnt_pos,
        fin_jnt_axis=fin_jnt_axis,
        fin_qpos0=fin_qpos0,
        fin_neutral_base_rad=fin_neutral_base_rad,
        fin_neutral_mode=fin_neutral_mode,
        fin_act_kp=fin_act_kp,
        fin_act_kv=fin_act_kv,
        ship_col_pts=ship_col_pts,
        green_world=green_world,
        landing_target_world=landing_target_world,
        target_world=target_world,
        floor_z=floor_z,
        box_pos=np.asarray(box_pos_list, dtype=float),
        box_R=np.asarray(box_R_list, dtype=float),
        box_half=np.asarray(box_half_list, dtype=float),
        box_names=box_names,
        box_upper=box_upper,
        air_cfg=bundle["base_aero_resolved"],
        aero_cfg=bundle["base_aero_resolved"]["panel_strip"],
        invert_180=bundle["invert_180"],
        rand_cfg=copy.deepcopy(bundle.get("rand_cfg") or rand_settings()),
        solver_geom=dict(
            f_center=solver.f_center.copy(),
            f_area_x=solver.f_area_x.copy(),
            f_area_y=solver.f_area_y.copy(),
            f_area_wet=solver.f_area_wet.copy(),
            f_len=float(solver.f_len),
            f_sref=float(solver.f_sref),
            f_mean_radius=float(solver.f_mean_radius),
            w_arm_id=solver.w_arm_id.copy(),
            w_area=solver.w_area.copy(),
            w_normal=solver.w_normal.copy(),
            w_chord_dir=solver.w_chord_dir.copy(),
            w_le=solver.w_le.copy(),
            w_te=solver.w_te.copy(),
            w_mid=solver.w_mid.copy(),
            w_chord_len=solver.w_chord_len.copy(),
            arm_normals_base=solver.arm_normals_base.copy(),
            m_fin_idx=solver.m_fin_idx.copy(),
            m_up_arm=solver.m_up_arm.copy(),
            m_area=solver.m_area.copy(),
            m_normal=solver.m_normal.copy(),
            m_chord_dir=solver.m_chord_dir.copy(),
            m_le=solver.m_le.copy(),
            m_te=solver.m_te.copy(),
            m_mid=solver.m_mid.copy(),
            m_chord_len=solver.m_chord_len.copy(),
        ),
    )


class GpuDartVecEnv:
    """PyTorch CUDA vectorized 6-DOF environment running B flights in parallel on RTX 5060."""

    def __init__(
        self,
        num_envs: int = 1024,
        device: str = "cuda",
        control_hz: float = 50.0,
        physics_dt: float = 0.001,
        max_flight_s: float = 3.5,
        curriculum_level: float = 0.0,
        use_rail: bool = True,
        domain_randomization: bool = True,
        seed: int = 42,
        scene_bundle: dict | None = None,
        backend: str = "torch",
        warp_nconmax: int = 32,
        warp_njmax: int = 64,
        obs_stack: int = 10,
        target_mode: str = "base",
    ):
        self.num_envs = int(num_envs)
        self.device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.dtype = torch.float32
        self.control_hz = float(control_hz)
        self.control_dt = 1.0 / self.control_hz
        self.dt = float(physics_dt)
        self.n_substeps = max(1, int(round(self.control_dt / self.dt)))
        self.max_flight_s = float(max_flight_s)
        self._requested_curriculum_level = float(np.clip(curriculum_level, 0.0, 1.25))
        self.curriculum_level = min(self._requested_curriculum_level, 1.0)
        self.use_rail = bool(use_rail)
        self.domain_randomization = bool(domain_randomization)
        self.backend = str(backend).lower()
        self.warp_nconmax = int(warp_nconmax)
        self.warp_njmax = int(warp_njmax)
        if self.backend not in ("torch", "warp"):
            raise ValueError(f"Unknown backend: {backend!r} (expected 'torch' or 'warp')")
        if self.backend == "warp":
            if self.device.type != "cuda":
                raise ValueError("The Warp backend requires CUDA")
        self.obs_frame_dim = 22
        self.obs_stack = max(1, int(obs_stack))
        self.actor_dim = self.obs_frame_dim * self.obs_stack  # 220 when obs_stack=10
        self.critic_dim = self.actor_dim + 12                 # 232 when obs_stack=10

        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))

        # Extract exact MuJoCo reference geometry & physics once
        ref = _extract_reference_physics(use_rail=self.use_rail, scene_bundle=scene_bundle)
        self.ref = ref
        self.invert_180 = bool(ref["invert_180"])
        self.rand_cfg = ref["rand_cfg"]
        if self.backend == "warp":
            self.use_rail = bool(self.use_rail and self.rand_cfg.get("launch_rail",{}).get("enabled",True))
        self.cam_cfg = camera_settings()
        self.imu_cfg = load_imu_config()
        if self.backend == "warp":
            self.imu_cfg.update(self.rand_cfg.get("imu_noise", {}))
            # Reject unsupported non-default modes instead of silently ignoring JSON.
            if int(self.imu_cfg.get("sample_rate_hz", 200)) != 200:
                raise NotImplementedError("Warp IMU currently supports sample_rate_hz=200 only")
            if any(abs(float(v)) > 1e-12 for key in ("ship_mount_position_m", "ship_mount_rpy_deg") for v in self.imu_cfg.get(key, [0,0,0])):
                raise NotImplementedError("Warp IMU nonzero installation offsets/rotations need a sensor-frame model")
            from warp_link_settings import validate_warp_config, runtime_config
            validate_warp_config(self.rand_cfg)
            self.link_runtime = runtime_config(self.rand_cfg)
        self._imu_gyro_bias_t = torch.as_tensor(self.imu_cfg.get("gyro_bias_rad_s", [0.0, 0.0, 0.0]), device=self.device, dtype=self.dtype)
        self._imu_accel_bias_t = torch.as_tensor(self.imu_cfg.get("accel_bias_m_s2", [0.0, 0.0, 0.0]), device=self.device, dtype=self.dtype)
        self._imu_quantize_16bit = bool(self.imu_cfg.get("quantize_16bit", False))
        self.link_diagnostics = None

        def _t(arr, dtype=None):
            return torch.as_tensor(arr, device=self.device, dtype=dtype or self.dtype)

        # Constant world & rigid-body reference tensors
        self.gravity = _t(ref["gravity"])                      # (3,)
        self.m_base_0 = float(ref["m_base"])
        self.c_base_0 = _t(ref["c_base"])                      # (3,)
        self.R_ib_base = _t(ref["R_ib_base"])                  # (3, 3)
        self.base_box_dims0 = _t(ref["base_box_dims0"])        # (3,)
        self.I_base_0 = _t(ref["I_base"])                      # (3, 3)
        self.m_fins_0 = float(ref["m_fins"])
        self.c_fins_0 = _t(ref["c_fins"])                      # (3,)
        self.I_fins_0 = _t(ref["I_fins"])                      # (3, 3)
        self.fin_ipos_in_fin = _t(ref["fin_ipos_in_fin"])      # (4, 3)
        self.fin_R_inert_in_fin = _t(ref["fin_R_inert_in_fin"])# (4, 3, 3)
        self.fin_box_dims0 = _t(ref["fin_box_dims0"])          # (4, 3)
        self.eye3 = torch.eye(3, device=self.device, dtype=self.dtype)

        self.fin_pos0 = _t(ref["fin_pos0"])                    # (4, 3)
        self.fin_R0 = _t(ref["fin_R0"])                        # (4, 3, 3)
        self.fin_jnt_pos = _t(ref["fin_jnt_pos"])              # (4, 3)
        self.fin_jnt_axis = _t(ref["fin_jnt_axis"])            # (4, 3)
        self.fin_qpos0 = _t(ref["fin_qpos0"])                  # (4,)
        self.fin_neutral_base_rad = _t(ref["fin_neutral_base_rad"])  # (4,) flow_aligned zero-lift neutral
        self.fin_neutral_mode = str(ref.get("fin_neutral_mode", "flow_aligned"))
        self.fin_act_kp = _t(ref["fin_act_kp"])                # (4,)
        self.fin_act_kv = _t(ref["fin_act_kv"])                # (4,)
        self.dt_ms = max(1, int(round(self.dt * 1000.0)))

        self.ship_col_pts = _t(ref["ship_col_pts"])            # (N_p, 3)
        self.nose_offset_b = _t([0.0, 0.0, -0.095])            # (3,)
        self.target_mode = str(target_mode).strip().lower()
        self.base_anchor_world = _t(ref["target_world"])       # (3,) fixed base anchor for launch sector sampling
        self.green_world = _t(ref["green_world"])              # (3,) nominal target green LED
        self.landing_target_world = _t(ref["landing_target_world"])  # (3,) nominal target landing plate center
        self.target_world = _t(ref["target_world"])                  # (3,) nominal +8cm aim funnel above plate
        self.base_slider_x = torch.zeros(self.num_envs, device=self.device, dtype=self.dtype)    # per-world crossbar offset in [-limit_m, +limit_m]
        self.green_world_b = self.green_world.unsqueeze(0).expand(self.num_envs, 3).clone()
        self.landing_target_world_b = self.landing_target_world.unsqueeze(0).expand(self.num_envs, 3).clone()
        self.target_world_b = self.target_world.unsqueeze(0).expand(self.num_envs, 3).clone()
        self._warp_base_slider_mid = -1
        self._base_slider_x0 = 0.0
        self._wmocap_pos = None
        self.floor_z = float(ref.get("floor_z", 0.0))
        self.floor_contact_margin = 0.001

        # Target & base collision boxes (box 0 = base_landing_plate; boxes 1..K-1 = base body)
        self.box_pos = _t(ref["box_pos"])                      # (K, 3)
        self.box_R = _t(ref["box_R"])                          # (K, 3, 3)
        self.box_half = _t(ref["box_half"])                    # (K, 3)
        # Match MuJoCo's zero geom margin (the old 2mm/8mm margins made the GPU
        # contact tests systematically early by up to 8 mm).
        margins = [0.001] * len(ref["box_pos"])
        self.box_margins = _t(margins).view(1, -1, 1, 1)
        self.box_upper = _t(ref["box_upper"], torch.bool)

        # 32-element PanelStrip geometry tensors
        sg = ref["solver_geom"]
        self.f_center = _t(sg["f_center"])                     # (8, 3)
        self.f_area_x = _t(sg["f_area_x"])                     # (8,)
        self.f_area_y = _t(sg["f_area_y"])                     # (8,)
        self.f_area_wet = _t(sg["f_area_wet"])                 # (8,)
        self.f_len = float(sg["f_len"])
        self.f_sref = float(sg["f_sref"])
        self.f_mean_radius = float(sg["f_mean_radius"])
        self.f_s_wet_tot = float(sg["f_area_wet"].sum())

        self.w_arm_id = _t(sg["w_arm_id"], dtype=torch.long)   # (12,)
        self.w_area = _t(sg["w_area"])                         # (12,)
        self.w_normal = _t(sg["w_normal"])                     # (12, 3)
        self.w_chord_dir = _t(sg["w_chord_dir"])               # (12, 3)
        self.w_le = _t(sg["w_le"])                             # (12, 3)
        self.w_te = _t(sg["w_te"])                             # (12, 3)
        self.w_mid = _t(sg["w_mid"])                           # (12, 3)
        self.w_chord_len = _t(sg["w_chord_len"])               # (12,)
        self.arm_normals_base = _t(sg["arm_normals_base"])     # (4, 3)
        # Precompute normalized area weights (4, 12) for fast arm_alpha matmul
        arm_w = np.zeros((4, len(sg["w_area"])), dtype=np.float32)
        for k in range(4):
            mask = sg["w_arm_id"] == k
            arm_w[k, mask] = sg["w_area"][mask] / sg["w_area"][mask].sum()
        self.w_arm_weights = _t(arm_w)                         # (4, 12)

        self.m_fin_idx = _t(sg["m_fin_idx"], dtype=torch.long) # (12,)
        self.m_up_arm = _t(sg["m_up_arm"], dtype=torch.long)   # (12,)
        self.m_area = _t(sg["m_area"])                         # (12,)
        self.m_normal = _t(sg["m_normal"])                     # (12, 3)
        self.m_chord_dir = _t(sg["m_chord_dir"])               # (12, 3)
        self.m_le = _t(sg["m_le"])                             # (12, 3)
        self.m_te = _t(sg["m_te"])                             # (12, 3)
        self.m_mid = _t(sg["m_mid"])                           # (12, 3)
        self.m_chord_len = _t(sg["m_chord_len"])               # (12,)

        # Base aerodynamic coefficients
        ac = ref["aero_cfg"]
        self.fuse_cd_axial_0 = float(ac["fuselage"]["cd_axial_form"])
        self.fuse_cd_cross_0 = float(ac["fuselage"]["cd_crossflow"])
        self.fuse_skin_scale = float(ac["fuselage"]["skin_friction_scale"])
        self.fuse_roll_damp = float(ac["fuselage"]["roll_skin_damping"])

        self.fw_cl_0 = float(ac["fixed_wing"]["cl_alpha_per_rad"])
        self.fw_cd0_0 = float(ac["fixed_wing"]["cd0"])
        self.fw_cd90_0 = float(ac["fixed_wing"]["cd90"])
        self.fw_k_ind = 1.0 / (math.pi * float(ac["fixed_wing"]["oswald_efficiency"]) * float(ac["fixed_wing"]["aspect_ratio"]))
        self.fw_stall_0 = float(ac["fixed_wing"]["stall_angle_deg"])
        self.fw_sharp = float(ac["fixed_wing"]["stall_sharpness"])
        self.fw_cp_att_0 = float(ac["fixed_wing"]["cp_attached_fraction"])
        self.fw_cp_st = float(ac["fixed_wing"]["cp_stalled_fraction"])

        self.mf_cl_0 = float(ac["moving_fin"]["cl_alpha_per_rad"])
        self.mf_cd0_0 = float(ac["moving_fin"]["cd0"])
        self.mf_cd90_0 = float(ac["moving_fin"]["cd90"])
        self.mf_k_ind = 1.0 / (math.pi * float(ac["moving_fin"]["oswald_efficiency"]) * float(ac["moving_fin"]["aspect_ratio"]))
        self.mf_stall_0 = float(ac["moving_fin"]["stall_angle_deg"])
        self.mf_sharp = float(ac["moving_fin"]["stall_sharpness"])
        self.mf_cp_att_0 = float(ac["moving_fin"]["cp_attached_fraction"])
        self.mf_cp_st = float(ac["moving_fin"]["cp_stalled_fraction"])

        inter = ac["interaction"]
        self.wake_enabled = bool(inter["wake_shadowing_enabled"])
        self.wake_origin_z = float(inter["wake_origin_z_m"])
        self.wake_radius = float(inter["wake_radius_m"])
        self.wake_max_def = float(inter["wake_max_deficit"])
        self.downwash_factor = float(inter["forewing_downwash_factor"])

        # Camera intrinsics & extrinsics
        self.cam_w = float(self.cam_cfg["width"])
        self.cam_h = float(self.cam_cfg["height"])
        cs = self.cam_cfg["sensor"]
        self.cam_fx = float(cs["fx"])
        self.cam_fy = float(cs["fy"])
        self.cam_cx = float(cs["cx"])
        self.cam_cy = float(cs["cy"])
        self.cam_pos_b = _t(self.cam_cfg["position_m"])        # (3,)
        self.target_radius_m = 0.085

        # IMU sensor noise stds (ICM-42688-P)
        bw = math.sqrt(float(self.imu_cfg["noise_bandwidth_hz"]))
        self.imu_noise_enabled = bool(self.imu_cfg["noise_enabled"])
        self.imu_accel_sigma = float(self.imu_cfg["accel_noise_density_ug_sqrt_hz"]) * 1e-6 * G_RAIL * bw
        self.imu_gyro_sigma = math.radians(float(self.imu_cfg["gyro_noise_density_mdps_sqrt_hz"]) * 0.001) * bw
        self.imu_accel_lim = float(self.imu_cfg["accel_range_g"]) * G_RAIL
        self.imu_gyro_lim = math.radians(float(self.imu_cfg["gyro_range_dps"]))
        self.imu_dlpf_alpha = 0.005 / ((1.0 / (2.0 * math.pi * 50.0)) + 0.005)

        # Allocate per-env state buffers
        if self.backend == "warp":
            self._init_warp_backend()
        self._alloc_buffers()
        if self.backend == "warp":
            self._init_warp_fused_kernels()
        self.reset_all()

    def _alloc_buffers(self):
        B = self.num_envs
        dev, dt = self.device, self.dtype

        # Rigid body state
        self.x_com = torch.zeros((B, 3), device=dev, dtype=dt)
        self.q_bw = torch.zeros((B, 4), device=dev, dtype=dt)
        self.q_bw[:, 0] = 1.0
        self.v_com = torch.zeros((B, 3), device=dev, dtype=dt)
        self.omega_b = torch.zeros((B, 3), device=dev, dtype=dt)
        self.sim_time = torch.zeros(B, device=dev, dtype=dt)
        self.step_ms = torch.zeros(B, device=dev, dtype=torch.long)

        # Per-env randomized rigid body inertia
        self.m_tot = torch.full((B,), self.m_base_0 + self.m_fins_0, device=dev, dtype=dt)
        self.c_tot = torch.zeros((B, 3), device=dev, dtype=dt)
        self.c_base_cur = self.c_base_0.unsqueeze(0).repeat(B, 1)
        self.base_box_dims = self.base_box_dims0.unsqueeze(0).repeat(B, 1)
        self.I_com = torch.zeros((B, 3, 3), device=dev, dtype=dt)
        self.I_inv = torch.zeros((B, 3, 3), device=dev, dtype=dt)
        self.b_idx = torch.arange(B, device=dev, dtype=torch.long)
        self.g_unit_b = torch.tensor([0.0, 0.0, -1.0], device=dev, dtype=dt).view(1, 3, 1).expand(B, 3, 1)
        self.nose_off_exp = self.nose_offset_b.view(1, 3, 1).expand(B, 3, 1)
        self.cam_pos_exp = self.cam_pos_b.view(1, 3, 1).expand(B, 3, 1)
        self.wake_p0_b = torch.tensor([0.0, 0.0, self.wake_origin_z], device=dev, dtype=dt).view(1, 1, 3)
        self.w_ones_bn = torch.ones((B, 12), device=dev, dtype=dt)

        # Per-env launch rail state
        self.rail_on = torch.zeros(B, device=dev, dtype=torch.bool)
        self.rail_s = torch.zeros(B, device=dev, dtype=dt)
        self.rail_v = torch.zeros(B, device=dev, dtype=dt)
        self.rail_L = torch.full((B,), 0.50, device=dev, dtype=dt)
        self.rail_start_pos = torch.zeros((B, 3), device=dev, dtype=dt)
        self.rail_dir = torch.zeros((B, 3), device=dev, dtype=dt)
        self.rail_quat = torch.zeros((B, 4), device=dev, dtype=dt)
        self.rail_quat[:, 0] = 1.0
        self.rail_m_tot = torch.full((B,), self.m_base_0 + self.m_fins_0 + 0.045, device=dev, dtype=dt)
        self.rail_f_peak = torch.zeros(B, device=dev, dtype=dt)
        self.rail_f_resist = torch.zeros(B, device=dev, dtype=dt)
        self.rail_hook_gain = torch.full((B,), 0.08, device=dev, dtype=dt)
        self.tip_off_rad_s = torch.zeros((B, 3), device=dev, dtype=dt)

        # Per-env randomized aerodynamics & environment
        self.rho = torch.full((B,), 1.19, device=dev, dtype=dt)
        self.mu_air = torch.full((B,), 1.825e-5, device=dev, dtype=dt)
        self.temperature_C = torch.zeros(B, device=dev, dtype=dt)
        self.relative_humidity_pct = torch.zeros(B, device=dev, dtype=dt)
        self.pressure_Pa = torch.zeros(B, device=dev, dtype=dt)
        self.wind_mean = torch.zeros((B, 3), device=dev, dtype=dt)
        self.gust_amp = torch.zeros((B, 3), device=dev, dtype=dt)
        self.gust_freq = torch.zeros((B, 3), device=dev, dtype=dt)
        self.gust_phase = torch.zeros((B, 3), device=dev, dtype=dt)
        self.pulse_vec = torch.zeros((B, 3), device=dev, dtype=dt)
        self.pulse_start = torch.zeros(B, device=dev, dtype=dt)
        self.pulse_dur = torch.ones(B, device=dev, dtype=dt)

        self.aero_cl_scale = torch.ones(B, device=dev, dtype=dt)
        self.aero_cd_scale = torch.ones(B, device=dev, dtype=dt)
        self.aero_stall_off = torch.zeros(B, device=dev, dtype=dt)
        self.aero_cp_off = torch.zeros(B, device=dev, dtype=dt)
        self.fin_neutral_rad = self.fin_neutral_base_rad.unsqueeze(0).repeat(B, 1)

        # 330 Hz Digital Servo Bank + Downlink UART delay ring buffer (32 ms)
        self.servo_lim_deg = torch.full((B,), 30.0, device=dev, dtype=dt)
        self.servo_rate_deg_s = torch.full((B,), 180.0, device=dev, dtype=dt)
        self.servo_lag_alpha = torch.full((B,), 1.0 - math.exp(-self.dt / 0.04), device=dev, dtype=dt)
        self.servo_cmd_deg = torch.zeros((B, 4), device=dev, dtype=dt)
        self.servo_latched_deg = torch.zeros((B, 4), device=dev, dtype=dt)
        self.servo_rl_deg = torch.zeros((B, 4), device=dev, dtype=dt)
        self.servo_actual_deg = torch.zeros((B, 4), device=dev, dtype=dt)
        self.fin_q_rad = self.fin_neutral_base_rad.unsqueeze(0).repeat(B, 1)
        self.servo_next_pwm_t = torch.zeros(B, device=dev, dtype=dt)
        self.imu_next_t = torch.zeros(B, device=dev, dtype=dt)

        self.cmd_delay_ms = torch.full((B,), 3.0, device=dev, dtype=dt)
        self.cmd_jitter_ms = torch.zeros(B, device=dev, dtype=dt)
        self.cmd_drop_prob = torch.zeros(B, device=dev, dtype=dt)
        self.cmd_corrupt_prob = torch.zeros(B, device=dev, dtype=dt)
        self.cmd_watchdog_ms = torch.full((B,), 200., device=dev, dtype=dt)
        self.cmd_last_valid_ms = torch.zeros(B, device=dev, dtype=torch.long)
        self.cmd_watchdog_active = torch.zeros(B, device=dev, dtype=torch.bool)
        self.cmd_watchdog_trips = torch.zeros(B, device=dev, dtype=torch.long)
        self.fixed_wing_twist_rad = torch.zeros((B, 4), device=dev, dtype=dt)
        self.cmd_ring_len = 128 if self.backend == "warp" else 32
        self.cmd_ring_act = torch.zeros((B, self.cmd_ring_len, 4), device=dev, dtype=dt)
        self.cmd_ring_valid = torch.zeros((B, self.cmd_ring_len), device=dev, dtype=torch.bool)

        # 200 Hz IMU + 50 Hz DLPF + Uplink delay ring buffer (32 ms)
        self.imu_uplink_ms = torch.full((B,), 6.5, device=dev, dtype=dt)
        self.imu_ring_len = 128 if self.backend == "warp" else 32
        self.imu_ring_gyro = torch.zeros((B, self.imu_ring_len, 3), device=dev, dtype=dt)
        self.imu_ring_accel = torch.zeros((B, self.imu_ring_len, 3), device=dev, dtype=dt)
        self.imu_ring_gb = torch.zeros((B, self.imu_ring_len, 3), device=dev, dtype=dt)
        self.imu_ring_valid = torch.zeros((B, self.imu_ring_len), device=dev, dtype=torch.bool)
        self.imu_filt_gyro = torch.zeros((B, 3), device=dev, dtype=dt)
        self.imu_has_filt = torch.zeros(B, device=dev, dtype=torch.bool)
        self.last_gyro = torch.zeros((B, 3), device=dev, dtype=dt)
        self.last_accel = torch.zeros((B, 3), device=dev, dtype=dt)
        self.last_g_body = torch.zeros((B, 3), device=dev, dtype=dt)
        self.last_g_body[:, 2] = -1.0

        # 80 Hz Pinhole Vision + delay ring buffer (48 ms)
        self.R_cam_in_body = self.eye3.unsqueeze(0).repeat(B, 1, 1)
        self.vis_base_delay_ms = torch.full((B,), 12.0, device=dev, dtype=dt)
        self.vis_load_delay_ms = torch.zeros(B, device=dev, dtype=dt)
        self.vis_jitter_px = torch.zeros(B, device=dev, dtype=dt)
        self.vis_drop_prob = torch.zeros(B, device=dev, dtype=dt)
        self.vis_next_cap_t = torch.zeros(B, device=dev, dtype=dt)
        self.camera_period_s = 1./float(self.rand_cfg["camera_randomization"].get("capture_fps",80.)) if self.backend == "warp" else 1./80.
        self.vision_tx_period_s = 1./self.link_runtime["vision_tx_hz"] if self.backend == "warp" else 0.
        self.servo_pwm_period_s = 1./self.link_runtime["servo_pwm_hz"] if self.backend == "warp" else 1./330.
        self.vis_pending_row = torch.zeros((B,4),device=dev,dtype=dt)
        self.vis_pending_valid = torch.zeros(B,device=dev,dtype=torch.bool)
        self.vis_next_tx_t = torch.zeros(B,device=dev,dtype=dt)
        self.vis_ring_len = 128 if self.backend == "warp" else 48
        self.vis_ring_data = torch.zeros((B, self.vis_ring_len, 4), device=dev, dtype=dt)  # det, dx, dy, r_norm
        self.vis_ring_valid = torch.zeros((B, self.vis_ring_len), device=dev, dtype=torch.bool)
        self.vis_last_valid_t = torch.full((B,), -1.0, device=dev, dtype=dt)
        self.vis_prev_valid_t = torch.full((B,), -1.0, device=dev, dtype=dt)
        self.vis_prev_valid_dxy = torch.zeros((B, 2), device=dev, dtype=dt)
        self.vis_det = torch.zeros(B, device=dev, dtype=dt)
        self.vis_dx = torch.zeros(B, device=dev, dtype=dt)
        self.vis_dy = torch.zeros(B, device=dev, dtype=dt)
        self.vis_vdx = torch.zeros(B, device=dev, dtype=dt)
        self.vis_vdy = torch.zeros(B, device=dev, dtype=dt)
        self.vis_r_norm = torch.zeros(B, device=dev, dtype=dt)
        self.vis_age_norm = torch.ones(B, device=dev, dtype=dt)

        # Action & episode tracking
        self.prev_action = torch.zeros((B, 4), device=dev, dtype=dt)
        self.prev_dist = torch.zeros(B, device=dev, dtype=dt)
        self.min_dist = torch.full((B,), 99.0, device=dev, dtype=dt)
        self.closest_rel_xyz = torch.zeros((B, 3), device=dev, dtype=dt)
        self.entered_red_zone = torch.zeros(B, device=dev, dtype=torch.bool)
        self.obs_history = torch.zeros((B, self.obs_stack, self.obs_frame_dim), device=dev, dtype=dt)

        # Per-episode cumulative trackers (for training rollout stats)
        self.ep_rew_acc = torch.zeros(B, device=dev, dtype=dt)
        self.ep_len_acc = torch.zeros(B, device=dev, dtype=torch.long)

    # ------------------------------------------------------------------
    # Optional MuJoCo Warp backend (Phase 1-3 migration prototype)
    # ------------------------------------------------------------------
    def _init_warp_backend(self):
        """Create the Warp model/data for the same compiled dart model.

        The custom 32-panel aero is NOT run inside Warp. Instead, the existing
        PyTorch `_compute_aero_wrench` is evaluated at each 1 ms substep and its
        total base wrench + custom fin hinge torque are injected into Warp via
        xfrc_applied/qfrc_applied. Warp supplies the rigid-body/contact/servo
        dynamics; the existing GPU code continues to supply DR, sensors, vision,
        reward and termination.
        """
        import warp as wp
        import mujoco_warp as mjw

        self._wp = wp
        self._mjw = mjw
        wp.init()
        wp.set_device(str(self.device))
        full_mjm = self.ref.get("mj_model")
        if full_mjm is None:
            raise RuntimeError("Warp backend needs the compiled reference MJCF model")
        # Warp-only simplified collision model: primitive ship geoms, original
        # base boxes/floor, exact original inertial properties.
        from warp_collision_model import build_warp_collision_model
        if self.use_rail:
            # Keep only the free ship in Warp; the slider/tendon are handled by
            # the shared kinematic rail and must not enter the GPU solver.
            bundle = build_fast_scene_bundle(use_rail=False)
            free_model = mujoco.MjModel.from_xml_string(bundle["xml_fast"], assets=bundle["assets"])
            mjm = build_warp_collision_model(free_model)
        else:
            mjm = build_warp_collision_model(full_mjm)
        self._warp_full_mjm = full_mjm
        # Warp does not implement MuJoCo's noslip post-solver; use Newton in both.
        mjm.opt.noslip_iterations = 0
        mjm.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        mjm.opt.density = 0.0
        mjm.opt.viscosity = 0.0
        self._warp_mjm = mjm
        self._warp_base_id = int(mjm.body("base_link").id)
        self._warp_fin_dofs = [
            int(mjm.jnt_dofadr[mjm.joint(n + "_joint").id])
            for n in ("link_001", "link_003", "link_004", "link_005")
        ]
        # Collision categories for Warp-contact termination. The simplified
        # model keeps the original base/floor geom names, so CPU and Warp hit
        # classification use the same category names.
        ship_bids = {int(mjm.body(n).id) for n in ("base_link", "link_001", "link_003", "link_004", "link_005")}
        ngeom = int(mjm.ngeom)
        self._warp_geom_names = [mjm.geom(g).name for g in range(ngeom)]
        ship_mask = torch.zeros(ngeom, dtype=torch.bool, device=self.device)
        for g in range(ngeom):
            if int(mjm.geom_bodyid[g]) in ship_bids:
                ship_mask[g] = True
        self._warp_ship_mask = ship_mask
        self._warp_target_gid = int(mjm.geom("base_landing_plate").id)
        if self.target_mode == "outpost":
            ogid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "outpost_landing_plate")
            if ogid >= 0:
                self._warp_target_gid = int(ogid)
                mjd_tmp = mujoco.MjData(mjm)
                mujoco.mj_forward(mjm, mjd_tmp)
                p_out = np.array(mjd_tmp.geom_xpos[ogid], dtype=np.float32)
                self.landing_target_world = torch.as_tensor(p_out, device=self.device, dtype=self.dtype)
                self.target_world = torch.as_tensor(p_out + np.array([0.0, 0.0, 0.08], dtype=np.float32), device=self.device, dtype=self.dtype)
                osid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, "outpost_green_light")
                if osid >= 0:
                    g_out = np.array(mjd_tmp.site_xpos[osid], dtype=np.float32)
                else:
                    g_out = p_out + np.array([0.0, -0.0977, -0.0740], dtype=np.float32)
                self.green_world = torch.as_tensor(g_out, device=self.device, dtype=self.dtype)
        self.green_world_b.copy_(self.green_world.unsqueeze(0).expand(self.num_envs, 3))
        self.landing_target_world_b.copy_(self.landing_target_world.unsqueeze(0).expand(self.num_envs, 3))
        self.target_world_b.copy_(self.target_world.unsqueeze(0).expand(self.num_envs, 3))
        bs_bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "field_base_slider")
        self._warp_base_slider_mid = int(mjm.body_mocapid[bs_bid]) if bs_bid >= 0 else -1
        self._base_slider_x0 = float(mjm.body_pos[bs_bid, 0]) if bs_bid >= 0 else 0.0
        self._warp_floor_gid = int(mjm.geom("floor").id)
        upper_mask = torch.zeros(ngeom, dtype=torch.bool, device=self.device)
        for n in ("base_upper_housing", "base_upper_wing_left", "base_upper_wing_right", "outpost_upper_housing"):
            ugid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, n)
            if ugid >= 0:
                upper_mask[int(ugid)] = True
        self._warp_upper_mask = upper_mask
        # geom category: 0 ship, 1 target plate, 2 base (upper/lower/outpost), 3 ground
        cat = torch.zeros(ngeom, dtype=torch.long, device=self.device)
        for g in range(ngeom):
            if ship_mask[g]:
                cat[g] = 0
            elif g == self._warp_target_gid:
                cat[g] = 1
            elif g == self._warp_floor_gid:
                cat[g] = 3
            else:
                cat[g] = 2
        self._warp_geom_category = cat
        # Derived constants must also be per-world; four input fields alone
        # leave subtree COM and constraint inverse weights nominal.
        fields = ("body_mass", "body_inertia", "body_ipos", "body_iquat",
                  "body_subtreemass", "body_invweight0", "dof_invweight0", "actuator_acc0")
        self._warp_model = mjw.put_model(mjm, batch_sizes={f: self.num_envs for f in (*fields, "geom_friction")})
        self._warp_body_fields = {f: wp.to_torch(getattr(self._warp_model, f)) for f in fields[:4]}
        self._warp_geom_friction = wp.to_torch(self._warp_model.geom_friction)
        self._warp_step_graph = None
        self._warp_data = mjw.make_data(
            mjm, nworld=self.num_envs, nconmax=self.warp_nconmax, njmax=self.warp_njmax
        )
        wd = self._warp_data
        self._wq = wp.to_torch(wd.qpos)
        self._wv = wp.to_torch(wd.qvel)
        self._wctrl = wp.to_torch(wd.ctrl)
        self._wcvel = wp.to_torch(wd.cvel)
        self._wxfrc = wp.to_torch(wd.xfrc_applied)
        self._wqfrc = wp.to_torch(wd.qfrc_applied)
        self._wqaccw = wp.to_torch(wd.qacc_warmstart) if hasattr(wd, "qacc_warmstart") else None
        self._wcontact_geom = wp.to_torch(wd.contact.geom)
        self._wcontact_worldid = wp.to_torch(wd.contact.worldid)
        self._wnacon = wp.to_torch(wd.nacon)
        self._wmocap_pos = wp.to_torch(wd.mocap_pos) if (self._warp_base_slider_mid >= 0 and hasattr(wd, "mocap_pos")) else None
        # Persistent/kinematic state to restore for worlds already terminated
        # inside the current control step. Solver scratch/contact buffers are
        # batch-wide and are recomputed; their dead-world entries are not used.
        self._warp_freeze_views = {
            name: wp.to_torch(getattr(wd, name))
            for name in ("qpos", "qvel", "qacc", "qacc_warmstart", "act", "ctrl",
                         "time", "cvel", "xpos", "xquat", "xmat", "xipos", "ximat",
                         "xfrc_applied", "qfrc_applied")
            if hasattr(wd, name)
        }
        self._warp_prev_v_origin = torch.zeros((self.num_envs, 3), device=self.device, dtype=self.dtype)
        # Per-world diagnostic clock; like sim_time, it stops at termination.
        # Contacts after a fallback termination must not be counted as episode contacts.
        self._warp_clock = torch.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        # Debug/acceptance bookkeeping: first Warp ship-environment contact.
        self._warp_first_contact_time = torch.full((self.num_envs,), -1.0, device=self.device, dtype=self.dtype)
        self._warp_first_contact_code = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._warp_first_contact_other = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self._warp_substep_kernels = None
        # Reset writes sampled body parameters and recomputes derived constants.
        print(f"[Warp Backend] nworld={self.num_envs} nconmax={self.warp_nconmax} njmax={self.warp_njmax}; "
              f"geom={ngeom} (simplified collision); native per-world body_dynamics DR enabled", flush=True)

    def _init_warp_fused_kernels(self):
        try:
            from warp_aero_kernel import WarpAeroKernel
            from warp_substep_kernels import WarpSubstepKernels
            self._compute_aero_wrench = WarpAeroKernel(self)
            self._warp_substep_kernels = WarpSubstepKernels(self)
        except Exception as exc:
            import traceback
            print(f"[Warp Backend WARNING] Failed to init fused Warp kernels: {exc}", flush=True)
            traceback.print_exc()

    def _warp_reset_ids(self, env_ids: torch.Tensor):
        """Copy the parent env's freshly reset state into Warp for these env ids."""
        if env_ids.numel() == 0:
            return
        ids = env_ids.to(device=self.device, dtype=torch.long)
        R = _quat_to_mat_t(self.q_bw[ids])
        c_tot = self.c_tot[ids]
        x_base = self.x_com[ids] - torch.bmm(R, c_tot.unsqueeze(-1)).squeeze(-1)
        omega_w = torch.bmm(R, self.omega_b[ids].unsqueeze(-1)).squeeze(-1)
        v_base = self.v_com[ids] + torch.cross(omega_w, x_base - self.x_com[ids], dim=-1)
        qpos = torch.cat((x_base, self.q_bw[ids], self.fin_q_rad[ids]), dim=-1)
        qvel = torch.cat((v_base, self.omega_b[ids], torch.zeros((ids.numel(), 4), device=self.device, dtype=self.dtype)), dim=-1)
        self._wq[ids] = qpos
        self._wv[ids] = qvel
        self._wctrl[ids] = self.fin_neutral_rad[ids]
        self._wxfrc[ids] = 0.0
        self._wqfrc[ids] = 0.0
        if self._wqaccw is not None:
            self._wqaccw[ids] = 0.0
        self._warp_prev_v_origin[ids] = v_base
        self._warp_clock[ids] = 0.0
        self._warp_freeze_views["time"][ids] = 0.0
        self._warp_first_contact_time[ids] = -1.0
        self._warp_first_contact_code[ids] = 0
        self._warp_first_contact_other[ids] = -1
        if self._wmocap_pos is not None and self._warp_base_slider_mid >= 0:
            self._wmocap_pos[ids, self._warp_base_slider_mid, 0] = self._base_slider_x0 + self.base_slider_x[ids]

    @torch.no_grad()
    def _warp_sync_from_state(self):
        """Read Warp rigid-body state back into the parent GPU-env state tensors."""
        wp = self._wp
        wp.synchronize()
        qpos = self._wq
        qvel = self._wv
        cvel = self._wcvel
        R = _quat_to_mat_t(qpos[:, 3:7])
        x_base = qpos[:, :3]
        x_com = x_base + torch.bmm(R, self.c_tot.unsqueeze(-1)).squeeze(-1)
        x_base_com = x_base + torch.bmm(R, self.c_base_cur.unsqueeze(-1)).squeeze(-1)
        omega_w = cvel[:, self._warp_base_id, 0:3]
        v_base_com = cvel[:, self._warp_base_id, 3:6]
        v_com = v_base_com + torch.cross(omega_w, x_com - x_base_com, dim=-1)
        omega_b = torch.bmm(R.transpose(1, 2), omega_w.unsqueeze(-1)).squeeze(-1)
        self.x_com = x_com
        self.q_bw = qpos[:, 3:7]
        self.v_com = v_com
        self.omega_b = omega_b
        self.fin_q_rad = qpos[:, 7:11]
        # Proper acceleration at the base origin (IMU truth): finite difference of
        # the free-joint base-origin velocity minus gravity, expressed in base frame.
        v_origin = qvel[:, 0:3]
        a_world = (v_origin - self._warp_prev_v_origin) / self.dt
        self._warp_prev_v_origin = v_origin.clone()
        accel_b = torch.bmm(R.transpose(1, 2), (a_world - self.gravity.view(1, 3)).unsqueeze(-1)).squeeze(-1)
        return accel_b

    def _advance_rail_kinematics(self, on_r):
        """Shared Torch/Warp rail update, including release kick and IMU convention."""
        # Rail kinematics
        frac = (1.0 - self.rail_s / self.rail_L.clamp(min=1e-6)).clamp(min=0.0)
        f_band = self.rail_f_peak * frac
        f_drag = 0.5 * 1.2 * 0.0022 * (self.rail_v * self.rail_v)
        a_rail = (f_band - self.rail_f_resist - f_drag) / self.rail_m_tot
        v_next = (self.rail_v + a_rail * self.dt).clamp(min=0.0)
        s_next = self.rail_s + 0.5 * (self.rail_v + v_next) * self.dt
        released = on_r & (s_next >= self.rail_L)
        s_clamped = torch.minimum(s_next, self.rail_L)

        self.rail_s = torch.where(on_r, s_clamped, self.rail_s)
        self.rail_v = torch.where(on_r, v_next, self.rail_v)
        self.rail_on = torch.where(released, torch.zeros_like(self.rail_on), self.rail_on)

        bp_r = self.rail_start_pos + s_clamped[:, None] * self.rail_dir
        R_r = _quat_to_mat_t(self.rail_quat)
        xc_r = bp_r + torch.bmm(R_r, self.c_tot.unsqueeze(-1)).squeeze(-1)
        vc_r = v_next[:, None] * self.rail_dir
        hook_kick_deg = -self.rail_hook_gain * (v_next / 16.0) * 18.0
        w_rel = torch.stack((
            self.tip_off_rad_s[:, 0] + hook_kick_deg * (math.pi / 180.0),
            self.tip_off_rad_s[:, 1],
            self.tip_off_rad_s[:, 2],
        ), dim=-1)
        w_r = torch.where(released[:, None], w_rel, torch.zeros_like(w_rel))
        vc_r = torch.where(
            released[:, None],
            vc_r + torch.bmm(R_r, torch.cross(w_r, self.c_tot, dim=-1).unsqueeze(-1)).squeeze(-1),
            vc_r,
        )
        # On the launch rail, DartGlideEnv advances kinematically via mj_forward (qacc = gravity + aero_drag/m),
        # so icm42688_accel_truth reads only tiny axial air drag (+Z_body), NOT elastic band accel or -gravity.
        # Match MuJoCo's exact on-rail IMU accel to avoid 23x VecNormalize variance inflation & launch-unhook shock!
        a_rail_b = torch.stack((
            torch.zeros_like(self.rail_v),
            torch.zeros_like(self.rail_v),
            (0.5 * self.rho * 0.00455 * (self.rail_v * self.rail_v) / self.m_tot).clamp(max=15.0),
        ), dim=-1)

        return xc_r, vc_r, w_r, a_rail_b

    def _warp_commit_rail(self, on_r, xc_r, vc_r, w_r, rail_fin, fin_ctrl_rad):
        # The release substep is still kinematic, just like the Torch/CPU path.
        # Copy only rail worlds; free worlds retain the Warp integration result.
        self.x_com = torch.where(on_r[:, None], xc_r, self.x_com)
        self.q_bw = torch.where(on_r[:, None], self.rail_quat, self.q_bw)
        self.v_com = torch.where(on_r[:, None], vc_r, self.v_com)
        self.omega_b = torch.where(on_r[:, None], w_r, self.omega_b)
        kp, kv = self.fin_act_kp[None, :], self.fin_act_kv[None, :]
        q_fin = (rail_fin + (self.dt / kv) * kp * fin_ctrl_rad) / (1.0 + self.dt * kp / kv)
        self.fin_q_rad = torch.where(on_r[:, None], q_fin, self.fin_q_rad)
        R = _quat_to_mat_t(self.q_bw)
        offset = torch.bmm(R, self.c_tot.unsqueeze(-1)).squeeze(-1)
        omega_w = torch.bmm(R, self.omega_b.unsqueeze(-1)).squeeze(-1)
        origin_v = self.v_com - torch.cross(omega_w, offset, dim=-1)
        q = torch.cat((self.x_com - offset, self.q_bw, self.fin_q_rad), dim=-1)
        v = torch.cat((origin_v, self.omega_b, torch.zeros_like(self.fin_q_rad)), dim=-1)
        self._wq.copy_(torch.where(on_r[:, None], q, self._wq))
        self._wv.copy_(torch.where(on_r[:, None], v, self._wv))
        self._warp_prev_v_origin = torch.where(on_r[:, None], origin_v, self._warp_prev_v_origin)
        if self._wqaccw is not None:
            self._wqaccw.copy_(torch.where(on_r[:, None], torch.zeros_like(self._wqaccw), self._wqaccw))
        if self.num_envs <= 32 and bool((on_r & ~self.rail_on).any()):
            # Refresh derived velocities and contacts for small-batch/single-world diagnostic inspection
            self._mjw.forward(self._warp_model, self._warp_data)
            self._wp.synchronize()

    @torch.no_grad()
    def _warp_physics_substep(self, fin_ctrl_rad: torch.Tensor, alive: torch.Tensor):
        """Advance live worlds; branchlessly freeze terminated worlds with ZERO CUDA syncs."""
        if self.num_envs <= 32:
            if bool(alive.all()):
                return self._warp_integrate_substep(fin_ctrl_rad, alive)
            if not bool(alive.any()):
                return torch.zeros_like(self.v_com)
        # Branchless snapshot of Warp & parent state (zero .any()/.all()/nonzero CUDA syncs!)
        wq_old = self._wq.clone()
        wv_old = self._wv.clone()
        x_old = self.x_com.clone()
        v_old = self.v_com.clone()
        q_old = self.q_bw.clone()
        w_old = self.omega_b.clone()
        f_old = self.fin_q_rad.clone()
        pv_old = self._warp_prev_v_origin.clone()
        accel = self._warp_integrate_substep(fin_ctrl_rad, alive)
        a2 = alive[:, None]
        self._wq.copy_(torch.where(a2, self._wq, wq_old))
        self._wv.copy_(torch.where(a2, self._wv, wv_old))
        self.x_com = torch.where(a2, self.x_com, x_old)
        self.v_com = torch.where(a2, self.v_com, v_old)
        self.q_bw = torch.where(a2, self.q_bw, q_old)
        self.omega_b = torch.where(a2, self.omega_b, w_old)
        self.fin_q_rad = torch.where(a2, self.fin_q_rad, f_old)
        self._warp_prev_v_origin = torch.where(a2, self._warp_prev_v_origin, pv_old)
        return torch.where(a2, accel, torch.zeros_like(accel))

    @torch.no_grad()
    def _warp_integrate_substep(self, fin_ctrl_rad: torch.Tensor, alive: torch.Tensor):
        """Batched native solve; caller restores inactive worlds when necessary."""
        self._warp_clock = torch.where(alive, self._warp_clock + self.dt, self._warp_clock)
        on_r = alive & self.rail_on
        rail_fin = self.fin_q_rad.clone()
        xc_r, vc_r, w_r, a_rail_b = self._advance_rail_kinematics(on_r)
        if self.use_rail:
            # IMU truth at the zero-offset base-origin site comes from the
            # imposed rail motion, not the obsolete CPU mj_forward qacc proxy.
            old_R = _quat_to_mat_t(self.q_bw)
            old_omega_w = torch.bmm(old_R, self.omega_b.unsqueeze(-1)).squeeze(-1)
            old_offset = torch.bmm(old_R, self.c_tot.unsqueeze(-1)).squeeze(-1)
            old_origin_v = self.v_com - torch.cross(old_omega_w, old_offset, dim=-1)
            new_origin_v = self.rail_v[:,None] * self.rail_dir
            proper_w = (new_origin_v-old_origin_v)/self.dt - self.gravity[None,:]
            rail_R = _quat_to_mat_t(self.rail_quat)
            a_rail_b = torch.bmm(rail_R.transpose(1,2), proper_w.unsqueeze(-1)).squeeze(-1)
        if self.num_envs <= 32 and self.use_rail and bool(on_r.all()):
            self._warp_commit_rail(on_r, xc_r, vc_r, w_r, rail_fin, fin_ctrl_rad)
            self._warp_freeze_views["time"].copy_(self._warp_clock)
            return a_rail_b
        R_bw = _quat_to_mat_t(self.q_bw)
        x_base = self.x_com - torch.bmm(R_bw, self.c_tot.unsqueeze(-1)).squeeze(-1)
        x_base_com = x_base + torch.bmm(R_bw, self.c_base_cur.unsqueeze(-1)).squeeze(-1)
        omega_w = torch.bmm(R_bw, self.omega_b.unsqueeze(-1)).squeeze(-1)
        wind_w = self._wind_at(self.sim_time)
        F_tot_w, tau_com_w, tau_hinge = self._compute_aero_wrench(
            x_base, R_bw, self.x_com, self.v_com, omega_w, self.omega_b, wind_w, self.fin_q_rad
        )
        tau_base = tau_com_w + torch.cross(self.x_com - x_base_com, F_tot_w, dim=-1)
        self._wxfrc.zero_()
        self._wqfrc.zero_()
        self._wxfrc[:, self._warp_base_id, 0:3] = F_tot_w
        self._wxfrc[:, self._warp_base_id, 3:6] = tau_base
        self._wqfrc[:, self._warp_fin_dofs] = tau_hinge
        self._wctrl.copy_(fin_ctrl_rad)
        if self._warp_step_graph is None:
            # Capture only the native solver; Python sensors/aero remain outside.
            # All buffers stay at fixed addresses across resets and body DR.
            with self._wp.ScopedCapture(force_module_load=True) as capture:
                self._mjw.step(self._warp_model, self._warp_data)
            self._warp_step_graph = capture.graph
        self._wp.capture_launch(self._warp_step_graph)
        accel = self._warp_sync_from_state()
        if self.use_rail:
            self._warp_commit_rail(on_r, xc_r, vc_r, w_r, rail_fin, fin_ctrl_rad)
            accel = torch.where(on_r[:, None], a_rail_b, accel)
        self._warp_freeze_views["time"].copy_(self._warp_clock)
        return accel

    @torch.no_grad()
    def _warp_contact_termination(self, term_code: torch.Tensor, base_upper_hit: torch.Tensor,
                                  free_now: torch.Tensor, x_base_now: torch.Tensor,
                                  tgt_y: float):
        """Classify Warp contacts into hit_target / hit_base / hit_ground.

        Mirrors DartGlideEnv (CPU MuJoCo): only ship<->environment contacts count;
        priority is target plate > base > ground. Ground/overshoot fallbacks are
        kept exactly where CPU uses them (no contact required).
        """
        B = self.num_envs
        dev = self.device
        hit_t = torch.zeros(B, device=dev, dtype=torch.bool)
        hit_b = torch.zeros(B, device=dev, dtype=torch.bool)
        hit_g = torch.zeros(B, device=dev, dtype=torch.bool)
        hit_upper = torch.zeros(B, device=dev, dtype=torch.bool)
        rep = torch.full((B,), -1, device=dev, dtype=torch.long)
        any_contact = torch.zeros(B, device=dev, dtype=torch.bool)

        n = int(self._wnacon.item())
        if n > 0:
            pair = self._wcontact_geom[:n].long()          # (n, 2) geom ids
            world = self._wcontact_worldid[:n].long()      # (n,) world ids
            g1, g2 = pair[:, 0], pair[:, 1]
            s1 = self._warp_ship_mask[g1]
            s2 = self._warp_ship_mask[g2]
            valid = s1 ^ s2                                 # ship<->env only
            other = torch.where(s1, g2, g1)
            cat = self._warp_geom_category[other]           # 1 target, 2 base, 3 ground
            vt = valid & (cat == 1)
            vb = valid & (cat == 2)
            vg = valid & (cat == 3)
            vu = vb & self._warp_upper_mask[other]
            # Branchless index_put_ (ZERO inner .any() CUDA syncs!)
            hit_t.index_put_((world,), vt, accumulate=True)
            hit_b.index_put_((world,), vb, accumulate=True)
            hit_upper.index_put_((world,), vu, accumulate=True)
            hit_g.index_put_((world,), vg, accumulate=True)
            any_contact = hit_t | hit_b | hit_g
            if self.num_envs <= 32:
                if vt.any():
                    rep[world[vt]] = self._warp_target_gid
                if vu.any():
                    rep[world[vu]] = other[vu]
                for mask, vals in ((vb, other[vb]), (vg, other[vg])):
                    if mask.any():
                        idx = world[mask]
                        rem = rep[idx] < 0
                        if rem.any():
                            rep[idx[rem]] = vals[rem]

        # First contact bookkeeping (branchless for B>32 -> zero CUDA syncs)
        rep = torch.where(hit_t, torch.full_like(rep, self._warp_target_gid), rep)
        first = any_contact & free_now & (term_code == 0) & (self._warp_first_contact_time < 0)
        chosen = torch.full((B,), 3, device=dev, dtype=torch.long)
        chosen = torch.where(hit_b, torch.full_like(chosen, 2), chosen)
        chosen = torch.where(hit_t, torch.full_like(chosen, 1), chosen)
        self._warp_first_contact_time = torch.where(first, self.sim_time, self._warp_first_contact_time)
        self._warp_first_contact_code = torch.where(first, chosen, self._warp_first_contact_code)
        self._warp_first_contact_other = torch.where(first, rep, self._warp_first_contact_other)

        # CPU priority: target > base > ground, only if not already terminated.
        set_t = free_now & (term_code == 0) & hit_t
        term_code = torch.where(set_t, torch.ones_like(term_code), term_code)
        set_b = free_now & (term_code == 0) & hit_b
        base_upper_hit = base_upper_hit | (set_b & hit_upper)
        term_code = torch.where(set_b, torch.full_like(term_code, 2), term_code)
        set_g = free_now & (term_code == 0) & hit_g
        term_code = torch.where(set_g, torch.full_like(term_code, 3), term_code)

        # Same non-contact fallbacks as DartGlideEnv (CPU).
        fallback_ground = free_now & (term_code == 0) & (x_base_now[:, 2] <= 0.08)
        term_code = torch.where(fallback_ground, torch.full_like(term_code, 3), term_code)
        overshot = free_now & (term_code == 0) & (x_base_now[:, 1] > tgt_y + 2.5)
        term_code = torch.where(overshot, torch.full_like(term_code, 4), term_code)
        return term_code, base_upper_hit

    def set_curriculum_level(self, level: float):
        self._requested_curriculum_level = float(np.clip(level, 0.0, 1.25))
        self.curriculum_level = min(self._requested_curriculum_level, 1.0)

    def _u(self, n: int, lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, device=self.device, dtype=self.dtype, generator=self.gen)

    def _randn(self, shape) -> torch.Tensor:
        return torch.randn(shape, device=self.device, dtype=self.dtype, generator=self.gen)

    def _lerp_scale(self, nominal: float, sampled: torch.Tensor) -> torch.Tensor:
        return nominal + self.curriculum_level * (sampled - nominal)

    def reset_all(self) -> dict[str, torch.Tensor]:
        all_idx = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self.reset_idx(all_idx)
        return self._build_obs()

    def reset_idx(self, env_ids: torch.Tensor, _cur_override: float | None = None):
        n = int(env_ids.numel())
        if n == 0:
            return
        dev, dt = self.device, self.dtype
        if _cur_override is None and self._requested_curriculum_level > 1.05:
            # Stage 6 (Mixed 1-5 Fusion): distribute resets evenly across [0.0, 0.25, 0.50, 0.75, 1.0]
            stages = (0.0, 0.25, 0.50, 0.75, 1.0)
            if n < 5:
                st = stages[int(torch.randint(0, 5, (1,), device=dev, generator=self.gen).item())]
                self.reset_idx(env_ids, _cur_override=st)
            else:
                perm = env_ids[torch.randperm(n, device=dev, generator=self.gen)]
                for k, st in enumerate(stages):
                    s0 = (k * n) // 5
                    s1 = ((k + 1) * n) // 5
                    if s1 > s0:
                        self.reset_idx(perm[s0:s1], _cur_override=st)
            return
        cur = self.curriculum_level if _cur_override is None else float(_cur_override)
        saved_cur = self.curriculum_level
        self.curriculum_level = cur
        geom_scale = cur if self.domain_randomization else 0.0
        dr = self.domain_randomization

        # 1. Sample launch position & attitude matching DartGlideEnv.reset()
        pos_cfg = self.rand_cfg["position"]
        att_cfg = self.rand_cfg["attitude"]
        r_ref = float(pos_cfg["reference_radius_m"])
        r_lo, r_hi = float(pos_cfg["inner_radius_m"]), float(pos_cfg["outer_radius_m"])
        radius = r_ref + geom_scale * (self._u(n, r_lo, r_hi) - r_ref) if (pos_cfg["enabled"] and dr) else torch.full((n,), r_ref, device=dev, dtype=dt)
        sec_half = 0.5 * float(pos_cfg["sector_angle_deg"])
        sec_center = float(pos_cfg.get("sector_center_deg", 0.0))
        sec_deg = sec_center + (geom_scale * self._u(n, -sec_half, sec_half) if (pos_cfg["enabled"] and dr) else torch.zeros(n, device=dev, dtype=dt))
        h_lo, h_hi = float(pos_cfg["height"]["min_m"]), float(pos_cfg["height"]["max_m"])
        h_mid = 0.5 * (h_lo + h_hi)
        launch_h = h_mid + geom_scale * (self._u(n, h_lo, h_hi) - h_mid) if (pos_cfg["height"]["enabled"] and dr) else torch.full((n,), h_mid, device=dev, dtype=dt)

        sec_rad = sec_deg * (math.pi / 180.0)
        muzzle_x = self.base_anchor_world[0] + radius * torch.sin(sec_rad)
        muzzle_y = self.base_anchor_world[1] - radius * torch.cos(sec_rad)
        muzzle_pos = torch.stack((muzzle_x, muzzle_y, launch_h), dim=-1)

        dx_t = self.target_world[0] - muzzle_x
        dy_t = self.target_world[1] - muzzle_y
        ref_yaw_deg = torch.atan2(-dx_t, dy_t) * (180.0 / math.pi)
        pitch_c = float(att_cfg["pitch"]["center_deg"])
        pitch_h = float(att_cfg["pitch"]["half_range_deg"]) * geom_scale
        yaw_h = float(att_cfg["yaw"]["half_range_deg"]) * geom_scale
        pitch_deg = pitch_c + (self._u(n, -pitch_h, pitch_h) if (att_cfg["randomize_on_start"] and dr) else torch.zeros(n, device=dev, dtype=dt))
        yaw_deg = ref_yaw_deg + (float(att_cfg["yaw"]["center_deg"]) if self.backend == "warp" else 0.) + (self._u(n, -yaw_h, yaw_h) if (att_cfg["randomize_on_start"] and dr) else torch.zeros(n, device=dev, dtype=dt))

        # 2. Distance-matched launch speed v0(R)
        ls = self.rand_cfg["launch_speed"]
        if ls.get("distance_matched", False):
            if self.target_mode == "outpost":
                # Use true horizontal distance from muzzle to Outpost (not Base radius!)
                dist_tgt = torch.hypot(dx_t, dy_t)
                sec_c_rad = sec_center * (math.pi / 180.0)
                ref_mx = self.base_anchor_world[0] + r_ref * math.sin(sec_c_rad)
                ref_my = self.base_anchor_world[1] - r_ref * math.cos(sec_c_rad)
                ref_dist_out = torch.hypot(self.target_world[0] - ref_mx, self.target_world[1] - ref_my)
                v_nom = float(ls["ref_speed_m_s"]) + 0.55 * (dist_tgt - ref_dist_out)
            else:
                v_nom = float(ls["ref_speed_m_s"]) + float(ls["slope_m_s_per_m"]) * (radius - float(ls["ref_radius_m"]))
            scat = float(ls["scatter_m_s"]) * cur if (ls.get("randomization_enabled", True) and dr) else 0.0
            speed = (v_nom + self._u(n, -scat, scat)).clamp(float(ls["range_m_s"][0]), float(ls["range_m_s"][1]))
        else:
            speed = torch.full((n,), float(ls["value_m_s"]), device=dev, dtype=dt)

        if self.backend == "warp" and not ls.get("distance_matched",False) and ls.get("randomization_enabled",False) and dr:
            v_fixed = float(ls["value_m_s"])
            speed = v_fixed + cur * (self._u(n, *ls["range_m_s"]) - v_fixed)

        # 3. Body dynamics randomization -> exact composite mass, CoM, inertia
        bd = self.rand_cfg["body_dynamics"]
        if dr and bd.get("randomization_enabled", False):
            m_sc = self._lerp_scale(1.0, self._u(n, *bd["mass_scale"]["range"]))
            i_sc = self._lerp_scale(1.0, self._u(n, *bd["inertia_scale"]["range"]))
            c_off = cur * torch.stack((
                self._u(n, *bd["com_offset_x_m"]["range"]),
                self._u(n, *bd["com_offset_y_m"]["range"]),
                self._u(n, *bd["com_offset_z_m"]["range"]),
            ), dim=-1)
        else:
            m_sc = torch.ones(n, device=dev, dtype=dt)
            i_sc = torch.ones(n, device=dev, dtype=dt)
            c_off = torch.zeros((n, 3), device=dev, dtype=dt)

        if self.backend == "warp" and not (dr and bd.get("randomization_enabled",False)):
            m_sc[:] = float(bd["mass_scale"]["value"])
            i_sc[:] = float(bd["inertia_scale"]["value"])
            c_off[:] = torch.tensor([bd[k]["value"] for k in ("com_offset_x_m","com_offset_y_m","com_offset_z_m")],device=dev,dtype=dt)
        m_b = self.m_base_0 * m_sc                                       # (n,)
        c_b = self.c_base_0.unsqueeze(0) + c_off                         # (n, 3)
        I_b = self.I_base_0.unsqueeze(0) * i_sc[:, None, None]           # (n, 3, 3)
        m_tot = m_b + self.m_fins_0
        c_tot = (m_b[:, None] * c_b + self.m_fins_0 * self.c_fins_0.unsqueeze(0)) / m_tot[:, None]
        rb = c_b - c_tot
        rf = self.c_fins_0.unsqueeze(0) - c_tot
        eye_b = self.eye3.unsqueeze(0)
        I_tot = (
            I_b
            + m_b[:, None, None] * ((rb * rb).sum(-1, keepdim=True).unsqueeze(-1) * eye_b - rb[:, :, None] * rb[:, None, :])
            + self.I_fins_0.unsqueeze(0)
            + self.m_fins_0 * ((rf * rf).sum(-1, keepdim=True).unsqueeze(-1) * eye_b - rf[:, :, None] * rf[:, None, :])
        )
        self.m_tot[env_ids] = m_tot
        self.c_tot[env_ids] = c_tot
        self.c_base_cur[env_ids] = c_b
        self.base_box_dims[env_ids] = self.base_box_dims0.unsqueeze(0) * torch.sqrt((i_sc / m_sc).clamp(min=1e-6))[:, None]
        self.I_com[env_ids] = I_tot
        self.I_inv[env_ids] = torch.linalg.inv(I_tot)
        if self.backend == "warp":
            bid = self._warp_base_id
            fields = self._warp_body_fields
            fields["body_mass"][env_ids, bid] = m_b
            fields["body_ipos"][env_ids, bid] = c_b
            # DR scales the full nominal inertia uniformly. Keeping its original
            # principal frame preserves non-diagonal body-frame inertia exactly.
            nominal = torch.as_tensor(self._warp_mjm.body_inertia[bid].copy(), device=dev, dtype=dt)
            fields["body_inertia"][env_ids, bid] = nominal[None, :] * i_sc[:, None]
            quat = torch.as_tensor(self._warp_mjm.body_iquat[bid].copy(), device=dev, dtype=dt)
            fields["body_iquat"][env_ids, bid] = quat
            self._mjw.set_const(self._warp_model, self._warp_data)
            self._wp.synchronize()

        # 4. Launch tip-off & roll disturbance (including 25% strong roll disturbance at cur >= 0.4)
        tp = self.rand_cfg["launch_tip_off"]
        if dr and tp.get("randomization_enabled", False):
            init_roll_deg = cur * self._u(n, *tp["initial_roll_deg"]["range"]).clamp(-5.0, 5.0)
            tip_deg = cur * torch.stack((
                self._u(n, *tp["pitch_rate_deg_s"]["range"]),
                self._u(n, *tp["yaw_rate_deg_s"]["range"]),
                self._u(n, *tp["roll_rate_deg_s"]["range"]),
            ), dim=-1)
        else:
            init_roll_deg = torch.zeros(n, device=dev, dtype=dt)
            tip_deg = torch.zeros((n, 3), device=dev, dtype=dt)
        if self.backend == "warp":
            if not (dr and tp.get("randomization_enabled",False)):
                init_roll_deg[:] = float(tp["initial_roll_deg"]["value"])
                tip_deg[:] = torch.tensor([tp[k]["value"] for k in ("pitch_rate_deg_s","yaw_rate_deg_s","roll_rate_deg_s")],device=dev,dtype=dt)
            else:
                # Respect the configured range; do not silently clamp roll to +/-5 degrees.
                init_roll_deg = cur*self._u(n,*tp["initial_roll_deg"]["range"])
        self.tip_off_rad_s[env_ids] = tip_deg * (math.pi / 180.0)

        # 5. Aerodynamic uncertainty
        ae = self.rand_cfg["aero_uncertainty"]
        if dr and ae.get("randomization_enabled", False):
            self.aero_cl_scale[env_ids] = self._lerp_scale(1.0, self._u(n, *ae["cl_alpha_scale"]["range"]))
            self.aero_cd_scale[env_ids] = self._lerp_scale(1.0, self._u(n, *ae["drag_scale"]["range"]))
            self.aero_stall_off[env_ids] = cur * self._u(n, *ae["stall_angle_offset_deg"]["range"])
            self.aero_cp_off[env_ids] = cur * self._u(n, *ae["cp_offset_chord"]["range"])
            trim_h = self._u(n, *ae["fin_trim_half_range_deg"]["range"])
            trim_deg = cur * (2.0 * torch.rand((n, 4), device=dev, dtype=dt, generator=self.gen) - 1.0) * trim_h[:, None]
            self.fin_neutral_rad[env_ids] = self.fin_neutral_base_rad.unsqueeze(0) + trim_deg * (math.pi / 180.0)
        else:
            self.aero_cl_scale[env_ids] = 1.0
            self.aero_cd_scale[env_ids] = 1.0
            self.aero_stall_off[env_ids] = 0.0
            self.aero_cp_off[env_ids] = 0.0
            self.fin_neutral_rad[env_ids] = self.fin_neutral_base_rad.unsqueeze(0)

        if self.backend == "warp":
            if not (dr and ae.get("randomization_enabled",False)):
                self.aero_cl_scale[env_ids] = float(ae["cl_alpha_scale"]["value"])
                self.aero_cd_scale[env_ids] = float(ae["drag_scale"]["value"])
                self.aero_stall_off[env_ids] = float(ae["stall_angle_offset_deg"]["value"])
                self.aero_cp_off[env_ids] = float(ae["cp_offset_chord"]["value"])
            # fin_neutral_base_rad (resolved_fin_neutral_deg) is already absolute hinge angle matching launch_session.py
            if self.fin_neutral_mode != "flow_aligned":
                self.fin_neutral_rad[env_ids] += self.fin_qpos0
            twist = torch.zeros((n, 4), device=dev, dtype=dt)
            if dr and ae.get("randomization_enabled", False):
                half = self._u(n, *ae["fixed_wing_twist_half_range_deg"]["range"])
                twist = cur * (2*torch.rand((n,4), device=dev, dtype=dt, generator=self.gen)-1)*half[:,None]*(math.pi/180.)
            self.fixed_wing_twist_rad[env_ids] = twist
            self._reset_warp_weather(env_ids, cur, dr)
        else:
            # 6. Weather & wind (smooth scaling with curriculum_level, matching DartGlideEnv)
            wc = self.rand_cfg["weather"]
            t_nom = float(wc["temperature_C"]["value"])
            p_nom = float(wc["pressure_Pa"]["value"])
            if dr and wc.get("randomization_enabled", False) and cur > 1e-6:
                T_c = t_nom + cur * (self._u(n, *wc["temperature_C"]["range"]) - t_nom)
                P_pa = p_nom + cur * (self._u(n, *wc["pressure_Pa"]["range"]) - p_nom)
            else:
                T_c = torch.full((n,), t_nom, device=dev, dtype=dt)
                P_pa = torch.full((n,), p_nom, device=dev, dtype=dt)
            T_k = T_c + 273.15
            self.rho[env_ids] = P_pa / (287.058 * T_k)
            self.mu_air[env_ids] = 1.458e-6 * (T_k ** 1.5) / (T_k + 110.4)

            w_scale = cur if dr else 0.0
            if w_scale < 1e-6:
                self.wind_mean[env_ids] = 0.0
                self.gust_amp[env_ids] = 0.0
                self.pulse_vec[env_ids] = 0.0
                self.pulse_start[env_ids] = 0.0
                self.pulse_dur[env_ids] = 1.0
            else:
                w_spd = self._u(n, *wc["wind"]["mean_speed_m_s"]["range"]) * w_scale
                w_az = self._u(n, 0.0, 2.0 * math.pi)
                self.wind_mean[env_ids] = torch.stack((w_spd * torch.cos(w_az), w_spd * torch.sin(w_az), torch.zeros(n, device=dev, dtype=dt)), dim=-1)
                ga = torch.tensor(wc["wind"]["gust"]["amplitude_world_m_s"], device=dev, dtype=dt) * w_scale
                self.gust_amp[env_ids] = ga.unsqueeze(0).expand(n, 3)
                f_lo, f_hi = wc["wind"]["gust"]["frequency_hz_range"]
                self.gust_freq[env_ids] = f_lo + (f_hi - f_lo) * torch.rand((n, 3), device=dev, dtype=dt, generator=self.gen)
                self.gust_phase[env_ids] = (2.0 * math.pi) * torch.rand((n, 3), device=dev, dtype=dt, generator=self.gen)
                gp = wc["wind"]["gust_pulse"]
                p_spd = self._u(n, *gp["peak_speed_m_s"]["range"]) * w_scale
                p_az = self._u(n, 0.0, 2.0 * math.pi)
                self.pulse_vec[env_ids] = torch.stack((p_spd * torch.cos(p_az), p_spd * torch.sin(p_az), torch.zeros(n, device=dev, dtype=dt)), dim=-1)
                self.pulse_start[env_ids] = self._u(n, *gp["start_s_range"])
                self.pulse_dur[env_ids] = self._u(n, *gp["duration_s_range"])

        # 7. Servo link, delays, perception randomization
        sl = self.rand_cfg["servo_link"]
        if dr and sl.get("randomization_enabled", False):
            lim_deg = self._u(n, *sl["angle_limit_deg"]["range"])
            rate_ds = self._u(n, *sl["servo_rate_deg_s"]["range"])
            lag_ms = self._u(n, *sl["servo_lag_ms"]["range"])
            uart_ms = self._u(n, *sl["link_delay_ms"]["range"])
            jit_ms = self._u(n, *sl["link_jitter_ms"]["range"])
            drop_p = self._u(n, *sl["drop_probability"]["range"])
            imu_ms = self._u(n, *sl["imu_delay_ms"]["range"])
        else:
            lim_deg = torch.full((n,), float(sl["angle_limit_deg"]["value"]), device=dev, dtype=dt)
            rate_ds = torch.full((n,), float(sl["servo_rate_deg_s"]["value"]), device=dev, dtype=dt)
            lag_ms = torch.full((n,), float(sl["servo_lag_ms"]["value"]), device=dev, dtype=dt)
            uart_ms = torch.full((n,), float(sl["link_delay_ms"]["value"]), device=dev, dtype=dt)
            jit_ms = torch.full((n,), float(sl["link_jitter_ms"]["value"]), device=dev, dtype=dt)
            drop_p = torch.full((n,), float(sl["drop_probability"]["value"]), device=dev, dtype=dt)
            imu_ms = torch.full((n,), float(sl["imu_delay_ms"]["value"]), device=dev, dtype=dt)

        d_scale = max(0.2, cur)
        self.servo_lim_deg[env_ids] = lim_deg
        self.servo_rate_deg_s[env_ids] = rate_ds
        self.servo_lag_alpha[env_ids] = 1.0 - torch.exp(-self.dt / (lag_ms * 1e-3).clamp(min=1e-4))
        if self.backend == "warp":
            self.servo_lag_alpha[env_ids] = torch.where(lag_ms<=0,torch.ones_like(lag_ms),self.servo_lag_alpha[env_ids])
        self.cmd_delay_ms[env_ids] = uart_ms * d_scale
        self.cmd_jitter_ms[env_ids] = jit_ms * cur
        self.cmd_drop_prob[env_ids] = drop_p * cur
        if self.backend == "warp":
            random_link = dr and sl.get("randomization_enabled", False)
            corruption = self._u(n, *sl["corrupt_probability"]["range"]) if random_link else torch.full((n,),float(sl["corrupt_probability"]["value"]),device=dev,dtype=dt)
            watchdog = self._u(n, *sl["watchdog_ms"]["range"]) if random_link else torch.full((n,),float(sl["watchdog_ms"]["value"]),device=dev,dtype=dt)
            self.cmd_corrupt_prob[env_ids] = corruption * cur
            self.cmd_watchdog_ms[env_ids] = watchdog
            self.cmd_last_valid_ms[env_ids] = 0
            self.cmd_watchdog_active[env_ids] = False
            self.cmd_watchdog_trips[env_ids] = 0
        self.imu_uplink_ms[env_ids] = (imu_ms + uart_ms) * d_scale

        pc = self.rand_cfg["perception_and_contact"]
        cp_nom = float(pc["camera_pitch_offset_deg"]["value"])
        cy_nom = float(pc["camera_yaw_offset_deg"]["value"])
        if dr and pc.get("randomization_enabled", False):
            cp_deg = cp_nom + cur * (self._u(n, *pc["camera_pitch_offset_deg"]["range"]) - cp_nom)
            cy_deg = cy_nom + cur * (self._u(n, *pc["camera_yaw_offset_deg"]["range"]) - cy_nom)
            self.vis_jitter_px[env_ids] = cur * self._u(n, *pc["vision_pixel_jitter_px"]["range"])
            self.vis_drop_prob[env_ids] = cur * self._u(n, *pc["vision_dropout_prob"]["range"])
        else:
            cp_deg = torch.full((n,), cp_nom, device=dev, dtype=dt)
            cy_deg = torch.full((n,), cy_nom, device=dev, dtype=dt)
            self.vis_jitter_px[env_ids] = 0.0
            self.vis_drop_prob[env_ids] = 0.0

        if self.backend == "warp" and not (dr and pc.get("randomization_enabled",False)):
            cp_deg[:] = cp_nom
            cy_deg[:] = cy_nom
            self.vis_jitter_px[env_ids] = float(pc["vision_pixel_jitter_px"]["value"])
            self.vis_drop_prob[env_ids] = float(pc["vision_dropout_prob"]["value"])
        if self.backend == "warp":
            nominal_mu = float(self._warp_mjm.geom_friction[self._warp_target_gid, 0])
            mu = torch.full((n,), nominal_mu, device=dev, dtype=dt)
            if dr and pc.get("randomization_enabled", False):
                mu = nominal_mu + cur * (self._u(n, *pc["landing_plate_friction"]["range"]) - nominal_mu)
            else:
                mu[:] = float(pc["landing_plate_friction"]["value"])
            self._warp_geom_friction[env_ids, self._warp_target_gid, 0] = mu

        pr = cp_deg * (math.pi / 180.0)
        yr = cy_deg * (math.pi / 180.0)
        cp, sp = torch.cos(pr), torch.sin(pr)
        cy, sy = torch.cos(yr), torch.sin(yr)
        ones, zeros = torch.ones(n, device=dev, dtype=dt), torch.zeros(n, device=dev, dtype=dt)
        R_p = torch.stack((
            torch.stack((ones, zeros, zeros), dim=-1),
            torch.stack((zeros, cp, -sp), dim=-1),
            torch.stack((zeros, sp, cp), dim=-1),
        ), dim=-2)
        R_y = torch.stack((
            torch.stack((cy, zeros, sy), dim=-1),
            torch.stack((zeros, ones, zeros), dim=-1),
            torch.stack((-sy, zeros, cy), dim=-1),
        ), dim=-2)
        R_cb = torch.bmm(R_y, R_p)
        if self.invert_180:
            R_inv = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=dev, dtype=dt)).unsqueeze(0)
            R_cb = torch.bmm(R_inv.expand(n, 3, 3), R_cb)
        self.R_cam_in_body[env_ids] = R_cb
        self.vis_base_delay_ms[env_ids] = 12.0 * max(0.25, cur)
        self.vis_load_delay_ms[env_ids] = 6.0 * cur
        if self.backend == "warp":
            self.vis_base_delay_ms[env_ids] = self.link_runtime["vision_delay_ms"]*max(.25,cur)
            self.vis_load_delay_ms[env_ids] = self.link_runtime["detect_load_ms"]*cur

        # 8. Place ship on 0.5 m launch rail (or direct free release)
        muzzle_q = _ship_quat_batch_t(yaw_deg, pitch_deg, init_roll_deg, invert_180=self.invert_180)
        R_ship = _quat_to_mat_t(muzzle_q)
        direction = -R_ship[:, :, 2]
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        if self.use_rail:
            rc = self.rand_cfg.get("launch_rail", {})
            L = float(rc.get("rail_length_m", 0.50))
            if pos_cfg["height"]["enabled"]:
                support_offset = torch.as_tensor(
                    front_support_offset_body(rc.get("hook_pos_body_m", DEFAULT_HOOK_POS_BODY_M), self.invert_180),
                    device=dev, dtype=dt,
                )
                muzzle_pos[:, 2] = SUPPORT_FOOT_Z_M + launch_h - R_ship[:, 2, :] @ support_offset
            slider_m = float(rc.get("slider_mass_kg", 0.045))
            mu_spec = rc.get("rail_friction_mu", 0.06)
            mu_fixed = float(mu_spec.get("value", 0.06)) if isinstance(mu_spec, dict) else float(mu_spec)
            if isinstance(mu_spec, dict) and dr and cur > 1e-6:
                mu_r = mu_fixed + cur * (self._u(n, *mu_spec["range"]) - mu_fixed)
            else:
                mu_r = torch.full((n,), mu_fixed if self.backend == "warp" else 0.06, device=dev, dtype=dt)
            start_pos = muzzle_pos - L * direction
            m_rail = m_tot + slider_m
            sin_p = direction[:, 2]
            cos_p = torch.sqrt((1.0 - sin_p * sin_p).clamp(min=0.0))
            f_res = m_rail * G_RAIL * (sin_p + mu_r * cos_p)
            work = 0.5 * m_rail * (speed * speed) * 1.012 + f_res * L
            f_peak = 2.0 * work / max(L, 1e-6)

            self.rail_on[env_ids] = True
            self.rail_s[env_ids] = 0.0
            self.rail_v[env_ids] = 0.0
            self.rail_L[env_ids] = L
            self.rail_start_pos[env_ids] = start_pos
            self.rail_dir[env_ids] = direction
            self.rail_quat[env_ids] = muzzle_q
            self.rail_m_tot[env_ids] = m_rail
            self.rail_f_peak[env_ids] = f_peak
            self.rail_f_resist[env_ids] = f_res
            self.rail_hook_gain[env_ids] = float(rc.get("hook_tip_off_gain", 0.08))

            base_pos0 = start_pos
            v0 = torch.zeros((n, 3), device=dev, dtype=dt)
            w0 = torch.zeros((n, 3), device=dev, dtype=dt)
        else:
            self.rail_on[env_ids] = False
            base_pos0 = muzzle_pos
            v0 = speed[:, None] * direction
            w0 = self.tip_off_rad_s[env_ids]

        x_com0 = base_pos0 + torch.bmm(R_ship, c_tot.unsqueeze(-1)).squeeze(-1)
        v_com0 = v0 + torch.bmm(R_ship, torch.cross(w0, c_tot, dim=-1).unsqueeze(-1)).squeeze(-1)

        self.x_com[env_ids] = x_com0
        self.q_bw[env_ids] = muzzle_q
        self.v_com[env_ids] = v_com0
        self.omega_b[env_ids] = w0
        self.sim_time[env_ids] = 0.0
        self.step_ms[env_ids] = 0

        # Reset servos, queues, sensors, history, and distance trackers
        self.servo_cmd_deg[env_ids] = 0.0
        self.servo_latched_deg[env_ids] = 0.0
        self.servo_rl_deg[env_ids] = 0.0
        self.servo_actual_deg[env_ids] = 0.0
        self.fin_q_rad[env_ids] = self.fin_neutral_rad[env_ids]
        self.servo_next_pwm_t[env_ids] = 0.0
        self.imu_next_t[env_ids] = 0.0
        self.cmd_ring_valid[env_ids] = False
        self.imu_ring_valid[env_ids] = False
        self.imu_has_filt[env_ids] = False
        self.imu_filt_gyro[env_ids] = 0.0
        self.last_gyro[env_ids] = 0.0
        self.last_accel[env_ids] = 0.0
        g_unit = torch.tensor([0.0, 0.0, -1.0], device=dev, dtype=dt).view(1, 3, 1).expand(n, 3, 1)
        self.last_g_body[env_ids] = torch.bmm(R_ship.transpose(1, 2), g_unit).squeeze(-1)

        self.vis_pending_valid[env_ids] = False
        self.vis_next_tx_t[env_ids] = 0.0
        self.vis_next_cap_t[env_ids] = 0.0
        self.vis_ring_valid[env_ids] = False
        self.vis_last_valid_t[env_ids] = -1.0
        self.vis_prev_valid_t[env_ids] = -1.0
        self.vis_prev_valid_dxy[env_ids] = 0.0
        self.vis_det[env_ids] = 0.0
        self.vis_dx[env_ids] = 0.0
        self.vis_dy[env_ids] = 0.0
        self.vis_vdx[env_ids] = 0.0
        self.vis_vdy[env_ids] = 0.0
        self.vis_r_norm[env_ids] = 0.0
        self.vis_age_norm[env_ids] = 1.0

        # Per-world Enemy Base crossbar slider fixed position (RM2027 rule: random in [-limit_m, +limit_m])
        bs_cfg = self.rand_cfg.get("base_slider", {})
        if self.target_mode == "base" and bool(bs_cfg.get("randomize_on_reset", True)) and dr and cur > 0.0:
            bs_lim = float(bs_cfg.get("limit_m", 0.28)) * cur
            dx_slider = (2.0 * torch.rand((n,), device=dev, dtype=dt, generator=self.gen) - 1.0) * bs_lim
        else:
            dx_slider = torch.zeros(n, device=dev, dtype=dt)
        self.base_slider_x[env_ids] = dx_slider
        self.green_world_b[env_ids] = self.green_world.unsqueeze(0)
        self.green_world_b[env_ids, 0] = self.green_world[0] + dx_slider
        self.landing_target_world_b[env_ids] = self.landing_target_world.unsqueeze(0)
        self.landing_target_world_b[env_ids, 0] = self.landing_target_world[0] + dx_slider
        self.target_world_b[env_ids] = self.target_world.unsqueeze(0)
        self.target_world_b[env_ids, 0] = self.target_world[0] + dx_slider

        self.prev_action[env_ids] = 0.0
        nose_pos0 = base_pos0 + torch.bmm(R_ship, self.nose_offset_b.view(1, 3, 1).expand(n, 3, 1)).squeeze(-1)
        rel0 = nose_pos0 - self.landing_target_world_b[env_ids]
        d0 = rel0.norm(dim=-1)
        self.prev_dist[env_ids] = d0
        self.min_dist[env_ids] = d0
        self.closest_rel_xyz[env_ids] = rel0
        self.entered_red_zone[env_ids] = False
        self.ep_rew_acc[env_ids] = 0.0
        self.ep_len_acc[env_ids] = 0

        # Initial t=0 vision capture & 3-frame history fill
        self._step_vision_subset(env_ids, base_pos0, R_ship)
        f0 = self._build_actor_frame_subset(env_ids)
        self.obs_history[env_ids] = f0.unsqueeze(1).expand(n, self.obs_stack, self.obs_frame_dim)
        if getattr(self, "backend", "torch") == "warp":
            self._warp_reset_ids(env_ids)

    def _reset_warp_weather(self, ids, cur, dr):
        """SI moist-air properties; match flight_environment.air_properties, not dry-air rho."""
        from flight_environment import settings as validate_weather
        c = validate_weather(config=self.rand_cfg["weather"])
        n = ids.numel()
        def sample(node, random):
            return self._u(n, *node["range"]) if random else torch.full((n,), float(node["value"]), device=self.device, dtype=self.dtype)
        def sample_lerp(node, random):
            nom = torch.full((n,), float(node["value"]), device=self.device, dtype=self.dtype)
            if not random or cur <= 1e-6:
                return nom
            return nom + cur * (self._u(n, *node["range"]) - nom)
        random = bool(dr and c["randomization_enabled"])
        T = sample_lerp(c["temperature_C"], random)
        RH = sample_lerp(c["relative_humidity_pct"], random)
        P = sample_lerp(c["pressure_Pa"], random)
        self.temperature_C[ids], self.relative_humidity_pct[ids], self.pressure_Pa[ids] = T, RH, P
        kelvin = T + 273.15
        vapor = RH * .01 * 611.21 * torch.exp((18.678 - T / 234.5) * T / (257.14 + T))
        self.rho[ids] = (P-vapor)/(287.05*kelvin) + vapor/(461.495*kelvin)
        self.mu_air[ids] = 1.716e-5*(kelvin/273.)**1.5*(273.+111.)/(kelvin+111.)
        self.wind_mean[ids] = 0.; self.gust_amp[ids] = 0.; self.pulse_vec[ids] = 0.
        self.gust_phase[ids] = 0.; self.gust_freq[ids] = 0.
        self.pulse_start[ids] = 0.; self.pulse_dur[ids] = 1.
        if not c["enabled"]:
            base = self.ref["air_cfg"]
            self.rho[ids] = float(base["air_density_kg_m3"])
            self.mu_air[ids] = float(base["dynamic_viscosity_Pa_s"])
            self.wind_mean[ids] = torch.as_tensor(base["wind_world_m_s"], device=self.device, dtype=self.dtype)
            return
        scale = cur  # no-DR freezes nominal weather; it does not erase configured wind
        wind = c["wind"]
        speed = scale * sample(wind["mean_speed_m_s"], random)
        angle = sample(wind["direction_world_deg"], random)*(math.pi/180.)
        zero = torch.zeros_like(speed)
        self.wind_mean[ids] = torch.stack((speed*torch.cos(angle),speed*torch.sin(angle),zero),dim=-1)
        gust = wind["gust"]
        if gust["enabled"]:
            self.gust_amp[ids] = scale*torch.as_tensor(gust["amplitude_world_m_s"],device=self.device,dtype=self.dtype)
            lo, hi = gust["frequency_hz_range"]
            self.gust_freq[ids] = lo+(hi-lo)*torch.rand((n,3),device=self.device,generator=self.gen) if random else .5*(lo+hi)
            if random:self.gust_phase[ids] = 2*math.pi*torch.rand((n,3),device=self.device,generator=self.gen)
        pulse = wind.get("gust_pulse")
        if pulse and pulse["enabled"]:
            peak = scale*sample(pulse["peak_speed_m_s"],random)
            az = self._u(n,0.,2*math.pi) if random else zero
            self.pulse_vec[ids] = torch.stack((peak*torch.cos(az),peak*torch.sin(az),zero),dim=-1)
            for field,key in (("pulse_start","start_s_range"),("pulse_dur","duration_s_range")):
                lo,hi=pulse[key]
                getattr(self,field)[ids] = self._u(n,lo,hi) if random else .5*(lo+hi)

    def _wind_at(self, t: torch.Tensor) -> torch.Tensor:
        w = self.wind_mean + self.gust_amp * torch.sin(2.0 * math.pi * self.gust_freq * t[:, None] + self.gust_phase)
        in_p = (t >= self.pulse_start) & (t <= self.pulse_start + self.pulse_dur)
        tau = ((t - self.pulse_start) / self.pulse_dur.clamp(min=1e-6)).clamp(0.0, 1.0)
        p_mult = torch.where(in_p, 0.5 * (1.0 - torch.cos(2.0 * math.pi * tau)), torch.zeros_like(t))
        return w + self.pulse_vec * p_mult[:, None]

    def _strip_forces_t(
        self,
        u_w: torch.Tensor,         # (B, N, 3)
        n_w: torch.Tensor,         # (B, N, 3)
        c_w: torch.Tensor,         # (B, N, 3)
        le_w: torch.Tensor,        # (B, N, 3)
        te_w: torch.Tensor,        # (B, N, 3)
        area: torch.Tensor,        # (N,)
        q_scale: torch.Tensor,     # (B, N)
        chord_len: torch.Tensor,   # (N,)
        cl_0: float,
        cd0_0: float,
        cd90_0: float,
        k_ind: float,
        stall_0: float,
        sharp: float,
        cp_att_0: float,
        cp_st: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact batched PyTorch equivalent of PanelStripSolver._strip_forces."""
        v_tot = u_w.norm(dim=-1)                              # (B, N)
        u_c = (u_w * c_w).sum(dim=-1)                         # (B, N)
        u_n = (u_w * n_w).sum(dim=-1)                         # (B, N)
        v_perp = torch.hypot(u_c, u_n)

        active = v_tot > 1e-10
        safe_vtot = torch.where(active, v_tot, torch.ones_like(v_tot))
        safe_vperp = torch.where(v_perp > 1e-10, v_perp, torch.ones_like(v_perp))

        alpha = torch.atan2(u_n, u_c)
        alpha_abs = alpha.abs()
        stall_deg = (stall_0 + self.aero_stall_off).clamp(8.0, 35.0)[:, None]
        alpha_s = stall_deg * (math.pi / 180.0)

        exp_v = (sharp * (alpha_abs - alpha_s)).clamp(-40.0, 40.0)
        exp_0 = (-sharp * alpha_s).clamp(-40.0, 40.0)
        sig_raw = torch.sigmoid(exp_v)
        sig_0 = torch.sigmoid(exp_0)
        w_sep = ((sig_raw - sig_0) / (1.0 - sig_0).clamp(min=1e-9)).clamp(0.0, 1.0)
        w_sep = torch.where(u_c < 0.0, torch.ones_like(w_sep), w_sep)

        sin_a = u_n / safe_vperp
        cos_a = u_c / safe_vperp
        sin_cos = sin_a * cos_a

        cl_a = (cl_0 * self.aero_cl_scale)[:, None]
        cd0 = (cd0_0 * self.aero_cd_scale)[:, None]
        cd90 = (cd90_0 * self.aero_cd_scale)[:, None]

        cl_att = cl_a * sin_cos
        cd_att = cd0 + k_ind * (cl_att * cl_att)
        cl_sep = cd90 * sin_cos
        cd_sep = cd0 * (cos_a * cos_a) + cd90 * (sin_a * sin_a)

        cl = (1.0 - w_sep) * cl_att + w_sep * cl_sep
        cd = (1.0 - w_sep) * cd_att + w_sep * cd_sep

        rho_bn = self.rho[:, None]
        mu_bn = self.mu_air[:, None]
        q_perp = 0.5 * rho_bn * q_scale * (v_perp * v_perp)
        q_tot = 0.5 * rho_bn * q_scale * (v_tot * v_tot)

        u_hat = u_w / safe_vtot.unsqueeze(-1)
        l_hat = (u_c.unsqueeze(-1) * n_w - u_n.unsqueeze(-1) * c_w) / safe_vperp.unsqueeze(-1)
        l_hat = torch.where((v_perp > 1e-10).unsqueeze(-1), l_hat, torch.zeros_like(l_hat))

        area_n = area.unsqueeze(0)
        f_visc = (2.0 * mu_bn * area_n / chord_len.clamp(min=1e-3).unsqueeze(0)).unsqueeze(-1) * u_w
        f_lift = (q_perp * area_n * cl).unsqueeze(-1) * l_hat
        f_drag = (q_tot * area_n * cd).unsqueeze(-1) * u_hat + f_visc
        f_total = torch.where(active.unsqueeze(-1), f_lift + f_drag, torch.zeros_like(u_w))

        cp_att = (cp_att_0 + self.aero_cp_off).clamp(0.10, 0.45)[:, None]
        cp_frac = (1.0 - w_sep) * cp_att + w_sep * cp_st
        r_cp = le_w + cp_frac.unsqueeze(-1) * (te_w - le_w)
        return f_total, r_cp, alpha

    def _compute_aero_wrench(
        self,
        x_base: torch.Tensor,     # (B, 3)
        R_bw: torch.Tensor,       # (B, 3, 3)
        x_com: torch.Tensor,      # (B, 3)
        v_com: torch.Tensor,      # (B, 3)
        omega_w: torch.Tensor,    # (B, 3)
        omega_b: torch.Tensor,    # (B, 3)
        wind_w: torch.Tensor,     # (B, 3)
        fin_q_rad: torch.Tensor,  # (B, 4)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact 32-element PanelStrip aerodynamic force & torque about x_com."""
        B = x_base.shape[0]
        R_T = R_bw.transpose(1, 2)  # (B, 3, 3)

        # ---- 1. Fuselage 8 outer-hull axial segments ----
        # f_center: (8, 3) -> world offset from x_base: (B, 8, 3)
        f_off_w = torch.einsum("bij,nj->bni", R_bw, self.f_center)
        f_pos_w = x_base.unsqueeze(1) + f_off_w
        f_vel_w = v_com.unsqueeze(1) + torch.cross(omega_w.unsqueeze(1).expand_as(f_pos_w), f_pos_w - x_com.unsqueeze(1), dim=-1)
        u_f_w = wind_w.unsqueeze(1) - f_vel_w
        u_f_b = torch.einsum("bij,bnj->bni", R_T, u_f_w)

        vf_tot = u_f_b.norm(dim=-1)                           # (B, 8)
        f_active = vf_tot > 1e-10
        safe_vf = torch.where(f_active, vf_tot, torch.ones_like(vf_tot))
        rho_b = self.rho[:, None]
        mu_b = self.mu_air[:, None]
        re_L = rho_b * safe_vf * self.f_len / mu_b.clamp(min=1e-12)
        cf_turb = torch.where(re_L > 1.0, 0.074 / (re_L.clamp(min=100.0) ** 0.2), torch.zeros_like(re_L))
        cf_lam = torch.where(re_L > 1e-6, 1.328 / torch.sqrt(re_L.clamp(min=1.0)), torch.zeros_like(re_L))
        cf = self.fuse_skin_scale * torch.maximum(cf_turb, cf_lam.clamp(max=0.15))

        f_skin_b = (0.5 * rho_b * vf_tot * cf * self.f_area_wet.unsqueeze(0) + 2.0 * mu_b * self.f_area_wet.unsqueeze(0) / self.f_len).unsqueeze(-1) * u_f_b
        cd_ax = (self.fuse_cd_axial_0 * self.aero_cd_scale)[:, None]
        cd_cr = (self.fuse_cd_cross_0 * self.aero_cd_scale)[:, None]
        u_xy = torch.hypot(u_f_b[:, :, 0], u_f_b[:, :, 1])
        f_form_z = (0.5 * rho_b * (self.f_sref / 8.0) * cd_ax) * u_f_b[:, :, 2].abs() * u_f_b[:, :, 2]
        f_cross_x = 0.5 * rho_b * cd_cr * self.f_area_x.unsqueeze(0) * u_xy * u_f_b[:, :, 0]
        f_cross_y = 0.5 * rho_b * cd_cr * self.f_area_y.unsqueeze(0) * u_xy * u_f_b[:, :, 1]
        f_hull_b = f_skin_b + torch.stack((f_cross_x, f_cross_y, f_form_z), dim=-1)
        f_hull_w = torch.where(f_active.unsqueeze(-1), torch.einsum("bij,bnj->bni", R_bw, f_hull_b), torch.zeros_like(f_hull_b))

        # Axial spin skin-friction roll damping torque around base_link Z
        v_mean = vf_tot.mean(dim=-1)
        tau_roll_z = -(
            0.5 * self.rho * v_mean * self.fuse_roll_damp * self.f_s_wet_tot * (self.f_mean_radius ** 2)
            + 2.0 * self.mu_air * self.f_s_wet_tot * self.f_mean_radius
        ) * omega_b[:, 2]
        tau_extra_w = R_bw[:, :, 2] * tau_roll_z[:, None]

        # ---- 2. Fixed swept X-wing 12 strips ----
        w_mid_w = x_base.unsqueeze(1) + torch.einsum("bij,nj->bni", R_bw, self.w_mid)
        w_vel_w = v_com.unsqueeze(1) + torch.cross(omega_w.unsqueeze(1).expand_as(w_mid_w), w_mid_w - x_com.unsqueeze(1), dim=-1)
        u_w_w = wind_w.unsqueeze(1) - w_vel_w
        if self.backend == "warp":
            twist = self.fixed_wing_twist_rad[:, self.w_arm_id]
            ct, st = torch.cos(twist)[:,:,None], torch.sin(twist)[:,:,None]
            normal = ct*self.w_normal[None] + st*self.w_chord_dir[None]
            chord = -st*self.w_normal[None] + ct*self.w_chord_dir[None]
            n_w_w = torch.einsum("bij,bnj->bni", R_bw, normal)
            c_w_w = torch.einsum("bij,bnj->bni", R_bw, chord)
        else:
            n_w_w = torch.einsum("bij,nj->bni", R_bw, self.w_normal)
            c_w_w = torch.einsum("bij,nj->bni", R_bw, self.w_chord_dir)
        le_w_w = x_base.unsqueeze(1) + torch.einsum("bij,nj->bni", R_bw, self.w_le)
        te_w_w = x_base.unsqueeze(1) + torch.einsum("bij,nj->bni", R_bw, self.w_te)

        f_wing_w, r_wing_cp_w, alpha_wing = self._strip_forces_t(
            u_w_w, n_w_w, c_w_w, le_w_w, te_w_w,
            self.w_area, self.w_ones_bn, self.w_chord_len,
            self.fw_cl_0, self.fw_cd0_0, self.fw_cd90_0, self.fw_k_ind,
            self.fw_stall_0, self.fw_sharp, self.fw_cp_att_0, self.fw_cp_st,
        )
        arm_alpha = torch.matmul(alpha_wing, self.w_arm_weights.T)  # (B, 4)

        # ---- 3. Moving X-tail flap 12 strips (exact hinge kinematics + wake + downwash) ----
        dq = fin_q_rad - self.fin_qpos0.unsqueeze(0)          # (B, 4)
        R_rot = _rodrigues_t(self.fin_jnt_axis.unsqueeze(0).expand(B, 4, 3), dq)  # (B, 4, 3, 3)
        R_fin_b = torch.matmul(self.fin_R0.unsqueeze(0), R_rot)                    # (B, 4, 3, 3)
        jnt_rot = torch.einsum("bfij,fj->bfi", R_rot, self.fin_jnt_pos)            # (B, 4, 3)
        p_fin_b = self.fin_pos0.unsqueeze(0) + torch.einsum("fij,bfj->bfi", self.fin_R0, self.fin_jnt_pos.unsqueeze(0) - jnt_rot)  # (B, 4, 3)

        R_fin_w = torch.matmul(R_bw.unsqueeze(1), R_fin_b)    # (B, 4, 3, 3)
        x_fin_w = x_base.unsqueeze(1) + torch.einsum("bij,bfj->bfi", R_bw, p_fin_b)  # (B, 4, 3)

        # Gather per-strip (12) fin transforms
        R_st = R_fin_w[:, self.m_fin_idx]                     # (B, 12, 3, 3)
        x_st = x_fin_w[:, self.m_fin_idx]                     # (B, 12, 3)

        m_mid_w = x_st + torch.einsum("bnij,nj->bni", R_st, self.m_mid)
        m_le_w = x_st + torch.einsum("bnij,nj->bni", R_st, self.m_le)
        m_te_w = x_st + torch.einsum("bnij,nj->bni", R_st, self.m_te)
        n_m_w = torch.einsum("bnij,nj->bni", R_st, self.m_normal)
        c_m_w = torch.einsum("bnij,nj->bni", R_st, self.m_chord_dir)
        m_vel_w = v_com.unsqueeze(1) + torch.cross(omega_w.unsqueeze(1).expand_as(m_mid_w), m_mid_w - x_com.unsqueeze(1), dim=-1)
        u_m_w = wind_w.unsqueeze(1) - m_vel_w

        # Fuselage wake shadowing & forewing downwash
        v_base_origin_w = v_com + torch.cross(omega_w, x_base - x_com, dim=-1)
        u_base_b = torch.bmm(R_T, (wind_w - v_base_origin_w).unsqueeze(-1)).squeeze(-1)
        v_base_norm = u_base_b.norm(dim=-1)
        u_hat_b = u_base_b / v_base_norm.clamp(min=1e-6).unsqueeze(-1)
        fwd_gate = torch.where(v_base_norm > 1e-6, ((u_hat_b[:, 2] - 0.15) / 0.50).clamp(0.0, 1.0), torch.zeros_like(v_base_norm))

        eta_wake = torch.ones((B, 12), device=self.device, dtype=self.dtype)
        if self.wake_enabled:
            m_mid_b = torch.einsum("bij,bnj->bni", R_T, m_mid_w - x_base.unsqueeze(1))
            delta_b = m_mid_b - self.wake_p0_b
            tau = (delta_b * u_hat_b.unsqueeze(1)).sum(dim=-1)
            perp_b = delta_b - tau.unsqueeze(-1) * u_hat_b.unsqueeze(1)
            d_wake = perp_b.norm(dim=-1)
            d_ref = torch.hypot(m_mid_b[:, :, 0], m_mid_b[:, :, 1])
            g_cur = torch.exp(-0.5 * (d_wake / self.wake_radius) ** 2)
            g_ref = torch.exp(-0.5 * (d_ref / self.wake_radius) ** 2)
            deficit = self.wake_max_def * fwd_gate[:, None] * (g_cur - g_ref).clamp(min=0.0) / (1.0 - g_ref).clamp(min=1e-6)
            eta_wake = (1.0 - deficit).clamp(1.0 - self.wake_max_def, 1.0)

        if self.downwash_factor > 0.0:
            eps = self.downwash_factor * fwd_gate[:, None] * arm_alpha[:, self.m_up_arm]  # (B, 12)
            arm_n_w_all = torch.einsum("bij,aj->bai", R_bw, self.arm_normals_base)        # (B, 4, 3)
            arm_n_w = arm_n_w_all[:, self.m_up_arm]                                       # (B, 12, 3)
            z_base_w = R_bw[:, :, 2]                                                      # (B, 3)
            u_z_comp = (u_m_w * z_base_w.unsqueeze(1)).sum(dim=-1)                        # (B, 12)
            u_m_w = u_m_w - (u_z_comp.clamp(min=0.0) * torch.tan(eps)).unsqueeze(-1) * arm_n_w

        f_fin_w, r_fin_cp_w, _ = self._strip_forces_t(
            u_m_w, n_m_w, c_m_w, m_le_w, m_te_w,
            self.m_area, eta_wake, self.m_chord_len,
            self.mf_cl_0, self.mf_cd0_0, self.mf_cd90_0, self.mf_k_ind,
            self.mf_stall_0, self.mf_sharp, self.mf_cp_att_0, self.mf_cp_st,
        )

        # ---- 4. Exact MuJoCo built-in inertia-box passive fluid drag (base_link + 4 fins) ----
        # Base link inertia box
        R_ib_w = torch.matmul(R_bw, self.R_ib_base.unsqueeze(0))                              # (B, 3, 3)
        x_ib_w = x_base + torch.bmm(R_bw, self.c_base_cur.unsqueeze(-1)).squeeze(-1)          # (B, 3)
        v_ib_w = v_com + torch.cross(omega_w, x_ib_w - x_com, dim=-1)
        v_loc = torch.bmm(R_ib_w.transpose(1, 2), (v_ib_w - wind_w).unsqueeze(-1)).squeeze(-1)
        w_loc = torch.bmm(R_ib_w.transpose(1, 2), omega_w.unsqueeze(-1)).squeeze(-1)
        lx, ly, lz = self.base_box_dims.unbind(-1)
        diam = (lx + ly + lz) / 3.0
        visc_f_c = (3.0 * math.pi) * diam * self.mu_air
        visc_t_c = math.pi * (diam ** 3) * self.mu_air
        f_pb_loc = torch.stack((
            -0.5 * self.rho * ly * lz * v_loc[:, 0].abs() * v_loc[:, 0] - visc_f_c * v_loc[:, 0],
            -0.5 * self.rho * lx * lz * v_loc[:, 1].abs() * v_loc[:, 1] - visc_f_c * v_loc[:, 1],
            -0.5 * self.rho * lx * ly * v_loc[:, 2].abs() * v_loc[:, 2] - visc_f_c * v_loc[:, 2],
        ), dim=-1)
        t_pb_loc = torch.stack((
            -self.rho * lx * (ly ** 4 + lz ** 4) / 64.0 * w_loc[:, 0].abs() * w_loc[:, 0] - visc_t_c * w_loc[:, 0],
            -self.rho * ly * (lx ** 4 + lz ** 4) / 64.0 * w_loc[:, 1].abs() * w_loc[:, 1] - visc_t_c * w_loc[:, 1],
            -self.rho * lz * (lx ** 4 + ly ** 4) / 64.0 * w_loc[:, 2].abs() * w_loc[:, 2] - visc_t_c * w_loc[:, 2],
        ), dim=-1)
        F_pb_w = torch.bmm(R_ib_w, f_pb_loc.unsqueeze(-1)).squeeze(-1)
        T_pb_w = torch.bmm(R_ib_w, t_pb_loc.unsqueeze(-1)).squeeze(-1) + torch.cross(x_ib_w - x_com, F_pb_w, dim=-1)

        # 4 fin bodies inertia boxes
        R_if_w = torch.matmul(R_fin_w, self.fin_R_inert_in_fin.unsqueeze(0))                  # (B, 4, 3, 3)
        x_if_w = x_fin_w + torch.einsum("bfij,fj->bfi", R_fin_w, self.fin_ipos_in_fin)        # (B, 4, 3)
        v_if_w = v_com.unsqueeze(1) + torch.cross(omega_w.unsqueeze(1).expand_as(x_if_w), x_if_w - x_com.unsqueeze(1), dim=-1)
        vf_loc = torch.einsum("bfji,bfj->bfi", R_if_w, v_if_w - wind_w.unsqueeze(1))
        wf_loc = torch.einsum("bfji,bj->bfi", R_if_w, omega_w)
        flx, fly, flz = self.fin_box_dims0[:, 0].unsqueeze(0), self.fin_box_dims0[:, 1].unsqueeze(0), self.fin_box_dims0[:, 2].unsqueeze(0)
        fdiam = (flx + fly + flz) / 3.0
        rho_f = self.rho[:, None]
        mu_f = self.mu_air[:, None]
        fvisc_f = (3.0 * math.pi) * fdiam * mu_f
        fvisc_t = math.pi * (fdiam ** 3) * mu_f
        f_pf_loc = torch.stack((
            -0.5 * rho_f * fly * flz * vf_loc[:, :, 0].abs() * vf_loc[:, :, 0] - fvisc_f * vf_loc[:, :, 0],
            -0.5 * rho_f * flx * flz * vf_loc[:, :, 1].abs() * vf_loc[:, :, 1] - fvisc_f * vf_loc[:, :, 1],
            -0.5 * rho_f * flx * fly * vf_loc[:, :, 2].abs() * vf_loc[:, :, 2] - fvisc_f * vf_loc[:, :, 2],
        ), dim=-1)
        t_pf_loc = torch.stack((
            -rho_f * flx * (fly ** 4 + flz ** 4) / 64.0 * wf_loc[:, :, 0].abs() * wf_loc[:, :, 0] - fvisc_t * wf_loc[:, :, 0],
            -rho_f * fly * (flx ** 4 + flz ** 4) / 64.0 * wf_loc[:, :, 1].abs() * wf_loc[:, :, 1] - fvisc_t * wf_loc[:, :, 1],
            -rho_f * flz * (flx ** 4 + fly ** 4) / 64.0 * wf_loc[:, :, 2].abs() * wf_loc[:, :, 2] - fvisc_t * wf_loc[:, :, 2],
        ), dim=-1)
        F_pf_w = torch.einsum("bfij,bfj->bfi", R_if_w, f_pf_loc)
        T_pf_w = torch.einsum("bfij,bfj->bfi", R_if_w, t_pf_loc) + torch.cross(x_if_w - x_com.unsqueeze(1), F_pf_w, dim=-1)

        # Exact aerodynamic hinge torque around each fin's hinge axis (for MuJoCo position actuator compliance)
        jnt_w = x_fin_w + torch.einsum("bfij,fj->bfi", R_fin_w, self.fin_jnt_pos)             # (B, 4, 3)
        axis_w = torch.einsum("bfij,fj->bfi", R_fin_w, self.fin_jnt_axis)                     # (B, 4, 3)
        # Reshape 12 fin strips as (B, 4 fins, 3 strips_per_fin, 3)
        r_cp_4 = r_fin_cp_w.view(B, 4, 3, 3)
        f_fin_4 = f_fin_w.view(B, 4, 3, 3)
        tau_jnt_w = torch.cross(r_cp_4 - jnt_w.unsqueeze(2), f_fin_4, dim=-1).sum(dim=2)      # (B, 4, 3)
        tau_hinge = (tau_jnt_w * axis_w).sum(dim=-1)                                          # (B, 4)

        F_tot_w = f_hull_w.sum(dim=1) + f_wing_w.sum(dim=1) + f_fin_w.sum(dim=1) + F_pb_w + F_pf_w.sum(dim=1)
        tau_com_w = (
            tau_extra_w
            + T_pb_w
            + T_pf_w.sum(dim=1)
            + torch.cross(f_pos_w - x_com.unsqueeze(1), f_hull_w, dim=-1).sum(dim=1)
            + torch.cross(r_wing_cp_w - x_com.unsqueeze(1), f_wing_w, dim=-1).sum(dim=1)
            + torch.cross(r_fin_cp_w - x_com.unsqueeze(1), f_fin_w, dim=-1).sum(dim=1)
        )
        return F_tot_w, tau_com_w, tau_hinge

    def _step_vision_subset(self, env_ids: torch.Tensor, base_pos: torch.Tensor, R_bw: torch.Tensor):
        """Capture & deliver initial t=0 vision frame for newly reset env_ids."""
        n = int(env_ids.numel())
        cam_pos_w = base_pos + torch.bmm(R_bw, self.cam_pos_b.view(1, 3, 1).expand(n, 3, 1)).squeeze(-1)
        R_cam_w = torch.bmm(R_bw, self.R_cam_in_body[env_ids])
        rel_cam = torch.bmm(R_cam_w.transpose(1, 2), (self.green_world_b[env_ids] - cam_pos_w).unsqueeze(-1)).squeeze(-1)
        depth = -rel_cam[:, 2]
        in_front = depth > 0.3
        safe_d = depth.clamp(min=0.3)
        u = self.cam_cx + self.cam_fx * (rel_cam[:, 0] / safe_d)
        v = self.cam_cy - self.cam_fy * (rel_cam[:, 1] / safe_d)
        in_fov = in_front & (u >= 0.0) & (u < self.cam_w) & (v >= 0.0) & (v < self.cam_h)
        keep = torch.rand(n, device=self.device, dtype=self.dtype, generator=self.gen) >= self.vis_drop_prob[env_ids]
        det = in_fov & keep
        u = u + self._randn((n,)) * self.vis_jitter_px[env_ids]
        v = v + self._randn((n,)) * self.vis_jitter_px[env_ids]
        dx_n = ((u - self.cam_cx) / (0.5 * self.cam_w)).clamp(-1.5, 1.5)
        dy_n = ((self.cam_cy - v) / (0.5 * self.cam_h)).clamp(-1.5, 1.5)
        r_n = (self.cam_fx * self.target_radius_m / safe_d / 120.0).clamp(0.0, 1.0)

        proc_ms = self.vis_base_delay_ms[env_ids] + torch.where(det, self.vis_load_delay_ms[env_ids], torch.zeros(n, device=self.device, dtype=self.dtype))
        frame_dt = torch.maximum(torch.full_like(proc_ms, self.camera_period_s), proc_ms * 1e-3)
        self.vis_next_cap_t[env_ids] = frame_dt
        delay_i = torch.round(proc_ms / self.dt_ms).long().clamp(0, self.vis_ring_len - 1)
        slot = delay_i % self.vis_ring_len
        data_row = torch.stack((det.to(self.dtype), torch.where(det, dx_n, torch.zeros_like(dx_n)), torch.where(det, dy_n, torch.zeros_like(dy_n)), torch.where(det, r_n, torch.zeros_like(r_n))), dim=-1)
        self.vis_ring_data[env_ids, slot] = data_row
        self.vis_ring_valid[env_ids, slot] = True
        # Deliver slot 0 if delay==0
        zero_del = delay_i == 0
        if zero_del.any():
            z_ids = env_ids[zero_del]
            z_det = det[zero_del]
            self.vis_det[z_ids] = z_det.to(self.dtype)
            self.vis_dx[z_ids] = torch.where(z_det, dx_n[zero_del], self.vis_dx[z_ids])
            self.vis_dy[z_ids] = torch.where(z_det, dy_n[zero_del], self.vis_dy[z_ids])
            self.vis_r_norm[z_ids] = torch.where(z_det, r_n[zero_del], self.vis_r_norm[z_ids])
            self.vis_last_valid_t[z_ids] = torch.where(z_det, torch.zeros_like(self.vis_last_valid_t[z_ids]), self.vis_last_valid_t[z_ids])
            self.vis_ring_valid[z_ids, 0] = False

    def _step_vision_all(self, t_s: torch.Tensor, t_ms: torch.Tensor, base_pos: torch.Tensor, R_bw: torch.Tensor,
                         active: torch.Tensor | None = None):
        """100% branchless zero-CUDA-sync batched 80 Hz pinhole vision + delay ring buffer."""
        B = self.num_envs
        b_idx = self.b_idx
        cap_mask = (t_s + 1e-9) >= self.vis_next_cap_t
        if active is not None:
            cap_mask = cap_mask & active

        cam_pos_w = base_pos + torch.bmm(R_bw, self.cam_pos_exp).squeeze(-1)
        R_cam_w = torch.bmm(R_bw, self.R_cam_in_body)
        rel_cam = torch.bmm(R_cam_w.transpose(1, 2), (self.green_world_b - cam_pos_w).unsqueeze(-1)).squeeze(-1)
        depth = -rel_cam[:, 2]
        in_front = depth > 0.3
        safe_d = depth.clamp(min=0.3)
        u = self.cam_cx + self.cam_fx * (rel_cam[:, 0] / safe_d)
        v = self.cam_cy - self.cam_fy * (rel_cam[:, 1] / safe_d)
        in_fov = in_front & (u >= 0.0) & (u < self.cam_w) & (v >= 0.0) & (v < self.cam_h)
        keep = torch.rand(B, device=self.device, dtype=self.dtype, generator=self.gen) >= self.vis_drop_prob
        det = in_fov & keep
        u = u + self._randn((B,)) * self.vis_jitter_px
        v = v + self._randn((B,)) * self.vis_jitter_px
        dx_n = ((u - self.cam_cx) / (0.5 * self.cam_w)).clamp(-1.5, 1.5)
        dy_n = ((self.cam_cy - v) / (0.5 * self.cam_h)).clamp(-1.5, 1.5)
        r_n = (self.cam_fx * self.target_radius_m / safe_d / 120.0).clamp(0.0, 1.0)

        proc_ms = self.vis_base_delay_ms + torch.where(det, self.vis_load_delay_ms, torch.zeros_like(self.vis_load_delay_ms))
        frame_dt = torch.clamp(proc_ms * 1e-3, min=self.camera_period_s)
        self.vis_next_cap_t = torch.where(cap_mask, (self.vis_next_cap_t + frame_dt) if self.backend == "warp" else (t_s + frame_dt), self.vis_next_cap_t)

        delay_i = torch.round(proc_ms / self.dt_ms).long().clamp(0, self.vis_ring_len - 1)
        w_slot = (t_ms + delay_i) % self.vis_ring_len
        z0 = torch.zeros_like(dx_n)
        new_row = torch.stack((det.to(self.dtype), torch.where(det, dx_n, z0), torch.where(det, dy_n, z0), torch.where(det, r_n, z0)), dim=-1)
        old_row = self.vis_ring_data[b_idx, w_slot]
        self.vis_ring_data[b_idx, w_slot] = torch.where(cap_mask[:, None], new_row, old_row)
        self.vis_ring_valid[b_idx, w_slot] = self.vis_ring_valid[b_idx, w_slot] | cap_mask

        # Deliver frames arriving at current t_ms (100% branchless)
        cur_slot = t_ms % self.vis_ring_len
        arr = self.vis_ring_valid[b_idx, cur_slot]
        if active is not None:
            arr = arr & active
        row = self.vis_ring_data[b_idx, cur_slot]
        self.vis_ring_valid[b_idx, cur_slot] = self.vis_ring_valid[b_idx, cur_slot] & (~arr)
        if self.backend == "warp":
            self.vis_pending_row = torch.where(arr[:,None],row,self.vis_pending_row)
            self.vis_pending_valid |= arr
            tx_tick = t_s+1e-9 >= self.vis_next_tx_t
            if active is not None: tx_tick &= active
            self.vis_next_tx_t = torch.where(tx_tick,self.vis_next_tx_t+self.vision_tx_period_s,self.vis_next_tx_t)
            arr = tx_tick & self.vis_pending_valid
            row = self.vis_pending_row
            self.vis_pending_valid &= ~arr
            if self.link_diagnostics is not None:
                self.link_diagnostics["capture"] += cap_mask.long()
                self.link_diagnostics["vision_delivered"] += arr.long()
        is_det = arr & (row[:, 0] > 0.5)
        dx_a, dy_a, r_a = row[:, 1], row[:, 2], row[:, 3]
        dt_v = t_s - self.vis_prev_valid_t
        has_prev = is_det & (self.vis_prev_valid_t >= 0.0) & (dt_v > 1e-4)
        safe_dt = dt_v.clamp(min=1e-4)
        vdx_new = ((dx_a - self.vis_prev_valid_dxy[:, 0]) / safe_dt).clamp(-5.0, 5.0) / 5.0
        vdy_new = ((dy_a - self.vis_prev_valid_dxy[:, 1]) / safe_dt).clamp(-5.0, 5.0) / 5.0

        self.vis_det = torch.where(arr, (row[:, 0] > 0.5).to(self.dtype), self.vis_det)
        self.vis_dx = torch.where(is_det, dx_a, self.vis_dx)
        self.vis_dy = torch.where(is_det, dy_a, self.vis_dy)
        self.vis_r_norm = torch.where(is_det, r_a, self.vis_r_norm)
        self.vis_vdx = torch.where(arr, torch.where(has_prev, vdx_new, z0), self.vis_vdx)
        self.vis_vdy = torch.where(arr, torch.where(has_prev, vdy_new, z0), self.vis_vdy)
        self.vis_last_valid_t = torch.where(is_det, t_s, self.vis_last_valid_t)
        self.vis_prev_valid_t = torch.where(is_det, t_s, self.vis_prev_valid_t)
        self.vis_prev_valid_dxy = torch.where(is_det[:, None], torch.stack((dx_a, dy_a), dim=-1), self.vis_prev_valid_dxy)

        age_s = torch.where(self.vis_last_valid_t >= 0.0, t_s - self.vis_last_valid_t, torch.ones_like(t_s))
        age = (age_s / 0.5).clamp(0.0, 1.0)
        self.vis_age_norm = age if active is None else torch.where(active, age, self.vis_age_norm)

    def _build_actor_frame_subset(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.stack((
            (self.last_gyro[ids, 0] / 5.0).clamp(-5.0, 5.0),
            (self.last_gyro[ids, 1] / 5.0).clamp(-5.0, 5.0),
            (self.last_gyro[ids, 2] / 5.0).clamp(-5.0, 5.0),
            (self.last_accel[ids, 0] / 30.0).clamp(-5.0, 5.0),
            (self.last_accel[ids, 1] / 30.0).clamp(-5.0, 5.0),
            (self.last_accel[ids, 2] / 30.0).clamp(-5.0, 5.0),
            self.last_g_body[ids, 0], self.last_g_body[ids, 1], self.last_g_body[ids, 2],
            self.vis_det[ids],
            self.vis_dx[ids], self.vis_dy[ids],
            self.vis_vdx[ids], self.vis_vdy[ids],
            self.vis_r_norm[ids],
            self.vis_age_norm[ids],
            self.prev_action[ids, 0], self.prev_action[ids, 1], self.prev_action[ids, 2], self.prev_action[ids, 3],
            (self.sim_time[ids] / self.max_flight_s).clamp(0.0, 1.5),
            self.rail_on[ids].to(self.dtype),
        ), dim=-1)

    def _build_obs(self) -> dict[str, torch.Tensor]:
        B = self.num_envs
        actor_obs = self.obs_history.reshape(B, self.actor_dim)

        R_bw = _quat_to_mat_t(self.q_bw)
        x_base = self.x_com - torch.bmm(R_bw, self.c_tot.unsqueeze(-1)).squeeze(-1)
        omega_w = torch.bmm(R_bw, self.omega_b.unsqueeze(-1)).squeeze(-1)
        vel = self.v_com + torch.cross(omega_w, x_base - self.x_com, dim=-1)
        rel = self.landing_target_world_b - x_base
        dist = rel.norm(dim=-1)
        spd = vel.norm(dim=-1)
        cos_align = torch.where(spd > 0.5, (vel * rel).sum(dim=-1) / (spd.clamp(min=1e-6) * dist.clamp(min=1e-6)), torch.zeros_like(spd))

        wind_w = self._wind_at(self.sim_time)
        v_air_b = torch.bmm(R_bw.transpose(1, 2), (vel - wind_w).unsqueeze(-1)).squeeze(-1)
        v_fwd = (-v_air_b[:, 2]).clamp(min=1.0)
        aoa = torch.atan2(-v_air_b[:, 1], v_fwd)
        beta = torch.atan2(v_air_b[:, 0], v_fwd)

        priv = torch.stack((
            (rel[:, 0] / 25.0).clamp(-5.0, 5.0),
            (rel[:, 1] / 25.0).clamp(-5.0, 5.0),
            (rel[:, 2] / 25.0).clamp(-5.0, 5.0),
            (vel[:, 0] / 25.0).clamp(-5.0, 5.0),
            (vel[:, 1] / 25.0).clamp(-5.0, 5.0),
            (vel[:, 2] / 25.0).clamp(-5.0, 5.0),
            (dist / 25.0).clamp(0.0, 5.0),
            cos_align.clamp(-1.0, 1.0),
            (aoa / 0.5).clamp(-5.0, 5.0),
            (beta / 0.5).clamp(-5.0, 5.0),
            (wind_w[:, 0] / 3.0).clamp(-5.0, 5.0),
            (wind_w[:, 1] / 3.0).clamp(-5.0, 5.0),
        ), dim=-1)
        critic_obs = torch.cat((actor_obs, priv), dim=-1)
        return {"actor": actor_obs, "critic": critic_obs}

    def enable_fast_compile(self):
        """No-op when fused Warp @wp.kernel substep kernels are active (zero Dynamo graph breaks)."""
        return

    @torch.no_grad()
    def _substep_servo_1ms(self, alive: torch.Tensor) -> torch.Tensor:
        """1ms downlink command delivery + 330 Hz PWM + slew rate + 1st-order servo lag."""
        t_s = self.sim_time
        t_ms = self.step_ms
        b_idx = self.b_idx
        dt_t = self.dtype
        pwm_dt = self.servo_pwm_period_s

        cur_c_slot = t_ms % self.cmd_ring_len
        c_arr = alive & self.cmd_ring_valid[b_idx, cur_c_slot]
        arr_act = self.cmd_ring_act[b_idx, cur_c_slot]
        fin_norm = decoupled_action_to_fins_t(arr_act)
        target_deg = torch.where(self.rail_on[:, None], torch.zeros_like(fin_norm), fin_norm * self.servo_lim_deg[:, None])
        self.servo_cmd_deg = torch.where(c_arr[:, None], target_deg.clamp(-self.servo_lim_deg[:, None], self.servo_lim_deg[:, None]), self.servo_cmd_deg)
        self.cmd_ring_valid[b_idx, cur_c_slot] = torch.where(c_arr, torch.zeros_like(c_arr), self.cmd_ring_valid[b_idx, cur_c_slot])

        if self.backend == "warp":
            if self.link_diagnostics is not None:
                self.link_diagnostics["command_rx"] += c_arr.long()
            self.cmd_last_valid_ms = torch.where(c_arr, t_ms, self.cmd_last_valid_ms)
            expired = alive & ((t_ms - self.cmd_last_valid_ms).to(dt_t) >= self.cmd_watchdog_ms)
            self.cmd_watchdog_trips += (expired & ~self.cmd_watchdog_active).long()
            self.cmd_watchdog_active = torch.where(alive, expired, self.cmd_watchdog_active)
            self.servo_cmd_deg = torch.where(expired[:, None], torch.zeros_like(self.servo_cmd_deg), self.servo_cmd_deg)

        pwm_hit = alive & ((t_s + 1e-9) >= self.servo_next_pwm_t)
        if self.link_diagnostics is not None:
            self.link_diagnostics["pwm"] += pwm_hit.long()
        db_ok = (self.servo_cmd_deg - self.servo_latched_deg).abs() >= 0.15
        self.servo_latched_deg = torch.where(pwm_hit[:, None] & db_ok, self.servo_cmd_deg, self.servo_latched_deg)
        self.servo_next_pwm_t = torch.where(pwm_hit, self.servo_next_pwm_t + pwm_dt, self.servo_next_pwm_t)
        max_step = (self.servo_rate_deg_s * self.dt)[:, None]
        diff = (self.servo_latched_deg - self.servo_rl_deg).clamp(-max_step, max_step)
        self.servo_rl_deg = torch.where(alive[:, None], self.servo_rl_deg + diff, self.servo_rl_deg)
        new_act_deg = (self.servo_actual_deg + self.servo_lag_alpha[:, None] * (self.servo_rl_deg - self.servo_actual_deg)).clamp(-self.servo_lim_deg[:, None], self.servo_lim_deg[:, None])
        self.servo_actual_deg = torch.where(alive[:, None], new_act_deg, self.servo_actual_deg)
        return self.fin_neutral_rad + self.servo_actual_deg * (math.pi / 180.0)

    @torch.no_grad()
    def _substep_sensors_1ms(self, alive: torch.Tensor, accel_b_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """1ms 200Hz IMU + 80Hz pinhole vision + 1kHz nose-tip closest approach & red-zone."""
        B = self.num_envs
        dev, dt_t = self.device, self.dtype
        b_idx = self.b_idx

        R_now = _quat_to_mat_t(self.q_bw)
        x_base_now = self.x_com - torch.bmm(R_now, self.c_tot.unsqueeze(-1)).squeeze(-1)

        imu_tick = alive & ((self.sim_time + 1e-9) >= self.imu_next_t)
        self.imu_next_t = torch.where(imu_tick, self.imu_next_t + 0.005, self.imu_next_t)
        if self.link_diagnostics is not None:
            self.link_diagnostics["imu"] += imu_tick.long()
        g_meas = self.omega_b
        a_meas = accel_b_true
        if self.imu_noise_enabled:
            g_meas = g_meas + self._randn((B, 3)) * self.imu_gyro_sigma
            a_meas = a_meas + self._randn((B, 3)) * self.imu_accel_sigma
        if self.backend == "warp":
            g_meas = g_meas + self._imu_gyro_bias_t
            a_meas = a_meas + self._imu_accel_bias_t
        g_meas = g_meas.clamp(-self.imu_gyro_lim, self.imu_gyro_lim)
        a_meas = a_meas.clamp(-self.imu_accel_lim, self.imu_accel_lim)
        if self.backend == "warp" and self._imu_quantize_16bit:
            g_lsb, a_lsb = self.imu_gyro_lim / 32768.0, self.imu_accel_lim / 32768.0
            g_meas = torch.round(g_meas / g_lsb).clamp(-32768, 32767) * g_lsb
            a_meas = torch.round(a_meas / a_lsb).clamp(-32768, 32767) * a_lsb

        g_filt_new = torch.where(
            self.imu_has_filt[:, None],
            self.imu_filt_gyro + self.imu_dlpf_alpha * (g_meas - self.imu_filt_gyro),
            g_meas,
        )
        self.imu_filt_gyro = torch.where(imu_tick[:, None], g_filt_new, self.imu_filt_gyro)
        self.imu_has_filt = self.imu_has_filt | imu_tick

        g_b = torch.bmm(R_now.transpose(1, 2), self.g_unit_b).squeeze(-1)
        if self.domain_randomization and self.curriculum_level > 0.0:
            g_b = g_b + self._randn((B, 3)) * (0.008 * self.curriculum_level)
            g_b = g_b / g_b.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        jit_u = (2.0 * torch.rand(B, device=dev, dtype=dt_t, generator=self.gen) - 1.0) * self.cmd_jitter_ms
        del_u = torch.round((self.imu_uplink_ms + jit_u).clamp(min=0.0) / self.dt_ms).long().clamp(0, self.imu_ring_len - 1)
        u_slot = (self.step_ms + del_u) % self.imu_ring_len
        self.imu_ring_gyro[b_idx, u_slot] = torch.where(imu_tick[:, None], self.imu_filt_gyro, self.imu_ring_gyro[b_idx, u_slot])
        self.imu_ring_accel[b_idx, u_slot] = torch.where(imu_tick[:, None], a_meas, self.imu_ring_accel[b_idx, u_slot])
        self.imu_ring_gb[b_idx, u_slot] = torch.where(imu_tick[:, None], g_b, self.imu_ring_gb[b_idx, u_slot])
        self.imu_ring_valid[b_idx, u_slot] = self.imu_ring_valid[b_idx, u_slot] | imu_tick

        cur_u_slot = self.step_ms % self.imu_ring_len
        u_arr = alive & self.imu_ring_valid[b_idx, cur_u_slot]
        self.last_gyro = torch.where(u_arr[:, None], self.imu_ring_gyro[b_idx, cur_u_slot], self.last_gyro)
        self.last_accel = torch.where(u_arr[:, None], self.imu_ring_accel[b_idx, cur_u_slot], self.last_accel)
        self.last_g_body = torch.where(u_arr[:, None], self.imu_ring_gb[b_idx, cur_u_slot], self.last_g_body)
        self.imu_ring_valid[b_idx, cur_u_slot] = torch.where(u_arr, torch.zeros_like(u_arr), self.imu_ring_valid[b_idx, cur_u_slot])

        if self.backend == "warp":
            self._step_vision_all(self.sim_time, self.step_ms, x_base_now, R_now, active=alive)
        else:
            self._step_vision_all(self.sim_time, self.step_ms, x_base_now, R_now)

        free_now = alive & (~self.rail_on)
        nose_sub = x_base_now + torch.bmm(R_now, self.nose_off_exp).squeeze(-1)
        rel_sub = nose_sub - self.landing_target_world_b
        d_sub = rel_sub.norm(dim=-1)
        better = free_now & (d_sub < self.min_dist)
        self.min_dist = torch.where(better, d_sub, self.min_dist)
        self.closest_rel_xyz = torch.where(better[:, None], rel_sub, self.closest_rel_xyz)
        pz = self.landing_target_world[2]
        in_red = (
            free_now
            & ((nose_sub[:, 0] - self.landing_target_world_b[:, 0]).abs() <= 0.48)
            & ((nose_sub[:, 1] - (self.landing_target_world[1] + 0.03)).abs() <= 0.16)
            & (nose_sub[:, 2] >= (pz - 0.25))
            & (nose_sub[:, 2] <= (pz + 0.13))
        )
        self.entered_red_zone = self.entered_red_zone | in_red
        return x_base_now, free_now

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Advance all B environments by 1 control step (20 ms = 20 x 1 ms physics substeps).

        Auto-resets finished episodes and returns:
            obs_dict, rewards (B,), dones (B,), info_dict (including finished episode summaries).
        """
        B = self.num_envs
        dev, dt_t = self.device, self.dtype
        b_idx = self.b_idx

        act = actions.to(device=dev, dtype=dt_t).clamp(-1.0, 1.0)
        # Queue 4-fin command through Nano -> STM32 Downlink UART delay ring buffer (branchless!)
        keep_cmd = torch.rand(B, device=dev, dtype=dt_t, generator=self.gen) >= self.cmd_drop_prob
        if self.backend == "warp":
            # Damaged frames fail CRC and are discarded; no invented corrupted deflection.
            uncorrupted = torch.rand(B,device=dev,dtype=dt_t,generator=self.gen) >= self.cmd_corrupt_prob
            if self.link_diagnostics is not None:
                self.link_diagnostics["command_tx"] += 1
                self.link_diagnostics["drop"] += (~keep_cmd).long()
                self.link_diagnostics["crc_reject"] += (keep_cmd & ~uncorrupted).long()
            keep_cmd = keep_cmd & uncorrupted
        jit_c = (2.0 * torch.rand(B, device=dev, dtype=dt_t, generator=self.gen) - 1.0) * self.cmd_jitter_ms
        del_c_ms = torch.round((self.cmd_delay_ms + jit_c).clamp(min=0.0) / self.dt_ms).long().clamp(0, self.cmd_ring_len - 1)
        c_slot = (self.step_ms + del_c_ms) % self.cmd_ring_len
        self.cmd_ring_act[b_idx, c_slot] = torch.where(keep_cmd[:, None], act, self.cmd_ring_act[b_idx, c_slot])
        self.cmd_ring_valid[b_idx, c_slot] = self.cmd_ring_valid[b_idx, c_slot] | keep_cmd

        # Termination codes: 0=none, 1=hit_target, 2=hit_base, 3=hit_ground, 4=overshot, 5=timeout
        term_code = torch.zeros(B, device=dev, dtype=torch.long)
        base_upper_hit = torch.zeros(B, device=dev, dtype=torch.bool)
        alive = torch.ones(B, device=dev, dtype=torch.bool)
        pwm_dt = self.servo_pwm_period_s
        tgt_y = float(self.target_world[1])

        # ZERO CPU-GPU syncs inside the 20-substep physics loop!
        use_wp_sub = (self.backend == "warp") and (self._warp_substep_kernels is not None) and (self.link_diagnostics is None)
        for _ in range(self.n_substeps):
            if use_wp_sub:
                fin_ctrl_rad = self._warp_substep_kernels.step_servo(alive)
            else:
                fin_ctrl_rad = self._substep_servo_1ms(alive)

            if self.backend == "warp":
                accel_b_true = self._warp_physics_substep(fin_ctrl_rad, alive)
                self.sim_time = torch.where(alive, self.sim_time + self.dt, self.sim_time)
                self.step_ms = torch.where(alive, self.step_ms + 1, self.step_ms)
            else:
                # 2. Physics step: branchless on_rail & free_flight
                on_r = alive & self.rail_on
                free = alive & (~self.rail_on)

                R_bw = _quat_to_mat_t(self.q_bw)
                x_base = self.x_com - torch.bmm(R_bw, self.c_tot.unsqueeze(-1)).squeeze(-1)
                omega_w = torch.bmm(R_bw, self.omega_b.unsqueeze(-1)).squeeze(-1)

                xc_r, vc_r, w_r, a_rail_b = self._advance_rail_kinematics(on_r)

                # Free-flight 6-DOF aerodynamics + semi-implicit Euler + exact fin hinge compliance
                wind_w = self._wind_at(self.sim_time)
                F_tot_w, tau_com_w, tau_hinge = self._compute_aero_wrench(
                    x_base, R_bw, self.x_com, self.v_com, omega_w, self.omega_b, wind_w, self.fin_q_rad
                )
                # Implicit Euler update of physical fin joint angle under MuJoCo actuator (kp, kv) + aero hinge load
                kp_f = self.fin_act_kp.unsqueeze(0)
                kv_f = self.fin_act_kv.unsqueeze(0)
                q_fin_free = (self.fin_q_rad + (self.dt / kv_f) * (kp_f * fin_ctrl_rad + tau_hinge)) / (1.0 + self.dt * kp_f / kv_f)
                q_fin_rail = (self.fin_q_rad + (self.dt / kv_f) * (kp_f * fin_ctrl_rad)) / (1.0 + self.dt * kp_f / kv_f)
                self.fin_q_rad = torch.where(on_r[:, None], q_fin_rail, torch.where(free[:, None], q_fin_free, self.fin_q_rad))
                a_aero_w = F_tot_w / self.m_tot[:, None]
                a_com_w = a_aero_w + self.gravity.unsqueeze(0)
                tau_b = torch.bmm(R_bw.transpose(1, 2), tau_com_w.unsqueeze(-1)).squeeze(-1)
                Iw = torch.bmm(self.I_com, self.omega_b.unsqueeze(-1)).squeeze(-1)
                alpha_b = torch.bmm(self.I_inv, (tau_b - torch.cross(self.omega_b, Iw, dim=-1)).unsqueeze(-1)).squeeze(-1)

                v_new = self.v_com + a_com_w * self.dt
                x_new = self.x_com + v_new * self.dt
                w_new = self.omega_b + alpha_b * self.dt
                q_new = _quat_exp_step_t(self.q_bw, w_new, self.dt)

                r_site = -self.c_tot
                a_aero_b = torch.bmm(R_bw.transpose(1, 2), a_aero_w.unsqueeze(-1)).squeeze(-1)
                a_site_b = a_aero_b + torch.cross(alpha_b, r_site, dim=-1) + torch.cross(w_new, torch.cross(w_new, r_site, dim=-1), dim=-1)

                # Commit state updates branchlessly
                self.x_com = torch.where(on_r[:, None], xc_r, torch.where(free[:, None], x_new, self.x_com))
                self.q_bw = torch.where(on_r[:, None], self.rail_quat, torch.where(free[:, None], q_new, self.q_bw))
                self.v_com = torch.where(on_r[:, None], vc_r, torch.where(free[:, None], v_new, self.v_com))
                self.omega_b = torch.where(on_r[:, None], w_r, torch.where(free[:, None], w_new, self.omega_b))
                accel_b_true = torch.where(on_r[:, None], a_rail_b, a_site_b)

                self.sim_time = torch.where(alive, self.sim_time + self.dt, self.sim_time)
                self.step_ms = torch.where(alive, self.step_ms + 1, self.step_ms)

            if use_wp_sub:
                x_base_now, free_now = self._warp_substep_kernels.step_sensors(alive, accel_b_true)
            else:
                x_base_now, free_now = self._substep_sensors_1ms(alive, accel_b_true)

            if self.backend == "warp":
                term_code, base_upper_hit = self._warp_contact_termination(
                    term_code, base_upper_hit, free_now, x_base_now, tgt_y
                )
            else:
                close_box = free_now & (x_base_now[:, 1] > tgt_y - 1.5) & (x_base_now[:, 1] < tgt_y + 1.5)
                pts_w = x_base_now.unsqueeze(1) + torch.einsum("bij,pj->bpi", R_now, self.ship_col_pts)
                diff_b = pts_w.unsqueeze(1) - self.box_pos.view(1, -1, 1, 3)
                local_b = torch.einsum("kji,bkpj->bkpi", self.box_R, diff_b)
                inside = (local_b.abs() <= (self.box_half.view(1, -1, 1, 3) + self.box_margins)).all(dim=-1)
                hit_box = inside.any(dim=-1)
                hit_plate = close_box & hit_box[:, 0]
                hit_body = close_box & (~hit_plate) & hit_box[:, 1:].any(dim=-1)
                new_body = hit_body & (term_code == 0)
                base_upper_hit = base_upper_hit | (new_body & (hit_box[:, 1:] & self.box_upper[1:]).any(dim=-1))
                term_code = torch.where(hit_plate & (term_code == 0), torch.ones_like(term_code), term_code)
                term_code = torch.where(new_body, torch.full_like(term_code, 2), term_code)

                hit_floor = (
                    free_now
                    & (term_code == 0)
                    & (
                        (x_base_now[:, 2] <= 0.08)
                        | (pts_w[..., 2] <= self.floor_z + self.floor_contact_margin).any(dim=1)
                    )
                )
                term_code = torch.where(hit_floor, torch.full_like(term_code, 3), term_code)
                overshot = free_now & (term_code == 0) & (x_base_now[:, 1] > tgt_y + 2.5)
                term_code = torch.where(overshot, torch.full_like(term_code, 4), term_code)

            alive = alive & (term_code == 0)

        # Post-substep state & nose-tip distance
        R_end = _quat_to_mat_t(self.q_bw)
        x_base_end = self.x_com - torch.bmm(R_end, self.c_tot.unsqueeze(-1)).squeeze(-1)
        nose_end = x_base_end + torch.bmm(R_end, self.nose_offset_b.view(1, 3, 1).expand(B, 3, 1)).squeeze(-1)
        rel_end = nose_end - self.landing_target_world_b
        d_plate_end = rel_end.norm(dim=-1)
        better_end = d_plate_end < self.min_dist
        if self.backend == "warp":
            # A terminating substep already contributed its last valid sample.
            # Never replace it with any post-termination endpoint.
            better_end = better_end & alive
        self.min_dist = torch.where(better_end, d_plate_end, self.min_dist)
        self.closest_rel_xyz = torch.where(better_end[:, None], rel_end, self.closest_rel_xyz)
        dist_end = (nose_end - self.target_world_b).norm(dim=-1)

        terminated = term_code > 0
        truncated = (~terminated) & (self.sim_time >= self.max_flight_s)
        term_code = torch.where(truncated, torch.full_like(term_code, 5), term_code)
        dones = terminated | truncated

        # ---- Exact v4 compute_reward (vectorized across all B envs) ----
        omega_w_end = torch.bmm(R_end, self.omega_b.unsqueeze(-1)).squeeze(-1)
        vel_end = self.v_com + torch.cross(omega_w_end, x_base_end - self.x_com, dim=-1)
        spd = vel_end.norm(dim=-1)
        rel_tgt = self.target_world_b - nose_end
        v_hat = vel_end / spd.clamp(min=1e-6).unsqueeze(-1)
        # Modest gravity-drop lead for descent aiming (~15-20 cm lift without inducing drag/stall)
        t_go = (dist_end / spd.clamp(min=4.0)).clamp(0.0, 0.35)
        z_lead = torch.where(vel_end[:, 2] <= 0.0, (0.5 * 4.5 * t_go * t_go).clamp(0.0, 0.28), torch.zeros_like(t_go))
        rel_aim = rel_tgt.clone()
        rel_aim[:, 2] = rel_aim[:, 2] + z_lead
        proj = (rel_aim * v_hat).sum(dim=-1).clamp(min=0.0)
        d_perp = torch.where(spd > 0.5, (rel_aim - proj.unsqueeze(-1) * v_hat).norm(dim=-1), dist_end)
        v_xy = torch.hypot(vel_end[:, 0], vel_end[:, 1])
        d_lat = torch.where(v_xy > 0.5, (rel_tgt[:, 0] * vel_end[:, 1] - rel_tgt[:, 1] * vel_end[:, 0]).abs() / v_xy.clamp(min=1e-6), dist_end)

        wind_end = self._wind_at(self.sim_time)
        v_air_b = torch.bmm(R_end.transpose(1, 2), (vel_end - wind_end).unsqueeze(-1)).squeeze(-1)
        aoa_deg = torch.atan2(-v_air_b[:, 1], (-v_air_b[:, 2]).clamp(min=1.0)).abs() * (180.0 / math.pi)
        stall_pen = -0.04 * (aoa_deg - 14.0).clamp(min=0.0) / 10.0

        r_prog = 0.8 * (self.prev_dist - dist_end)
        vis_ok = self.vis_det > 0.5
        is_asc = vel_end[:, 2] > 0.0
        near_w = 1.0 + 1.5 * torch.exp(-dist_end / 5.0)
        r_align = torch.where(
            is_asc,
            0.65 * torch.exp(-d_lat / 0.35) + 0.35 * torch.exp(-d_lat / 0.15),
            near_w * (
                0.55 * torch.exp(-d_perp / 0.30)
                + 0.75 * torch.exp(-d_lat / 0.55)
                + 1.35 * torch.exp(-d_lat / 0.14)
            ),
        )
        # Sim2Real terminal vision reward (DESCENT ONLY, bounded weight 0.35/step so the policy
        # can NEVER farm vision points by nosing down early during ascent and crashing short):
        # With -5 deg downward camera tilt, dead-center plate trajectories sit around vis_dy ~ [-0.38, +0.38].
        dy_err = self.vis_dy.abs().sub(0.38).clamp(min=0.0)
        r_vis = torch.where(
            vis_ok & (~is_asc),
            0.35
            * torch.exp(-10.0 * (self.vis_dx * self.vis_dx) - 8.0 * (dy_err * dy_err))
            * torch.exp(-1.5 * (self.vis_vdx * self.vis_vdx) - 0.5 * (self.vis_vdy * self.vis_vdy)),
            torch.zeros_like(self.vis_dx),
        )

        w_roll = self.last_gyro[:, 2].abs()
        w_norm = self.last_gyro.norm(dim=-1)
        bank_pen = -0.10 * (self.last_g_body[:, 0] ** 2)
        da2 = ((act - self.prev_action) ** 2).sum(dim=-1)
        a2 = (act ** 2).sum(dim=-1)
        r_stab = torch.where(
            is_asc,
            -0.095 * w_roll - 0.025 * (w_roll * w_roll).clamp(max=25.0) - 0.018 * w_norm + bank_pen + stall_pen,
            -0.095 * w_roll - 0.025 * (w_roll * w_roll).clamp(max=25.0) - 0.006 * w_norm + bank_pen + stall_pen,
        )
        r_smooth = torch.where(
            is_asc,
            -0.045 * da2 - 0.045 * a2,
            -0.022 * da2 - 0.008 * a2,
        )

        # Terminal rewards: strict hierarchy Plate (800~1240) >> Base (100~260) >> Ground/Miss (-40~-190)
        d_m = self.min_dist
        r_prox = (
            80.0 * torch.exp(-0.5 * (d_m / 0.80) ** 2)
            + 160.0 * torch.exp(-0.5 * (d_m / 0.30) ** 2)
            + 200.0 * torch.exp(-0.5 * (d_m / 0.12) ** 2)
        )
        r_term = torch.zeros(B, device=dev, dtype=dt_t)
        r_term = torch.where(term_code == 1, 800.0 + r_prox, r_term)
        r_close = (
            180.0 * torch.exp(-0.5 * (d_m / 0.20) ** 2)
            + 60.0 * torch.exp(-0.5 * (d_m / 0.50) ** 2)
        )
        base_upper = 20.0 + r_close
        base_lower = -5.0 + r_close
        closest_nose_z = self.landing_target_world[2] + self.closest_rel_xyz[:, 2]
        plate_z = self.landing_target_world[2]
        red_impact = (base_upper_hit
                      | self.entered_red_zone
                      | (closest_nose_z >= (plate_z - 0.25)))
        base_rew = torch.where(red_impact, base_upper, base_lower)
        r_term = torch.where(term_code == 2, base_rew, r_term)
        # Smooth the over-plate cliff: if the nose skimmed right over the top plate
        # (min_dist < 0.22m and closest_nose_z >= plate_z - 0.02m) before landing behind target,
        # award symmetric upper near-miss credit instead of a harsh -40 ground penalty
        # so the policy aims dead-center at the plate instead of systematically aiming low!
        over_plate_skim = (term_code >= 3) & (d_m < 0.22) & (closest_nose_z >= (plate_z - 0.02))
        ground_rew = torch.where(over_plate_skim, base_upper, -40.0 - 30.0 * d_m.clamp(max=5.0))
        r_term = torch.where(term_code >= 3, ground_rew, r_term)

        shaping = r_prog + r_align + r_vis + r_stab + r_smooth
        # Terminal step carries only the terminal score; never score post-impact
        # stability/smoothness/progress/alignment/vision.
        shaping = torch.where(term_code > 0, torch.zeros_like(shaping), shaping)
        rewards = torch.where(self.rail_on, torch.zeros_like(r_prog), shaping + r_term)

        self.prev_dist = dist_end
        self.prev_action = act
        self.ep_rew_acc = self.ep_rew_acc + rewards
        self.ep_len_acc = self.ep_len_acc + 1

        # Push new actor frame into 3-frame history
        new_frame = self._build_actor_frame_subset(b_idx)
        self.obs_history = torch.cat((self.obs_history[:, 1:, :], new_frame.unsqueeze(1)), dim=1)

        # Capture finished episode diagnostics before auto-reset
        info: dict[str, Any] = {}
        if dones.any():
            d_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            info["finished_count"] = int(d_ids.numel())
            info["ep_rewards"] = self.ep_rew_acc[d_ids].detach().cpu().numpy()
            info["ep_lengths"] = self.ep_len_acc[d_ids].detach().cpu().numpy()
            info["ep_term_codes"] = term_code[d_ids].detach().cpu().numpy()
            info["ep_min_dists"] = self.min_dist[d_ids].detach().cpu().numpy()
            info["ep_is_success"] = (term_code[d_ids] == 1).detach().cpu().numpy()
            info["ep_is_base_hit"] = ((term_code[d_ids] == 1) | (term_code[d_ids] == 2)).detach().cpu().numpy()
            info["ep_base_upper"] = red_impact[d_ids].detach().cpu().numpy()
            if self.backend == "warp":
                if self.link_diagnostics is not None and hasattr(self,"_link_terminal_snapshot"):
                    info["ep_terminal_link"] = self._link_terminal_snapshot()
                info["ep_term_time"] = self.sim_time[d_ids].detach().cpu().numpy()
                info["ep_terminal_qpos"] = self._wq[d_ids].detach().cpu().numpy().copy()
                info["ep_terminal_qvel"] = self._wv[d_ids].detach().cpu().numpy().copy()
                info["ep_terminal_nose_rel_xyz_m"] = rel_end[d_ids].detach().cpu().numpy().copy()
                info["ep_closest_rel_xyz_m"] = self.closest_rel_xyz[d_ids].detach().cpu().numpy().copy()
                info["ep_first_contact_time"] = self._warp_first_contact_time[d_ids].detach().cpu().numpy()
                info["ep_first_contact_code"] = self._warp_first_contact_code[d_ids].detach().cpu().numpy()
                info["ep_first_contact_other_geom"] = self._warp_first_contact_other[d_ids].detach().cpu().numpy()
            # Keep terminal obs for time-limit bootstrap if needed
            obs_after = self._build_obs()
            if truncated.any():
                t_ids = torch.nonzero(truncated, as_tuple=False).squeeze(-1)
                info["trunc_ids"] = t_ids
                info["trunc_critic_obs"] = obs_after["critic"][t_ids].clone()
            self.reset_idx(d_ids)

        obs_next = self._build_obs()
        return obs_next, rewards, dones, info
