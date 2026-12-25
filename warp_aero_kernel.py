"""Standalone fused MuJoCo Warp @wp.kernel for the 32-panel nonlinear aerodynamics model.

Zero-interference module: does NOT modify any existing training file until explicitly integrated.
Computes exact 32-element PanelStrip aerodynamic force, torque about x_com, and 4-fin hinge
torques (fuselage 8 segments + fixed X-wing 12 strips + moving X-tail 12 strips + wake/downwash
+ MuJoCo built-in inertia-box passive fluid drag) in a single fused GPU kernel (1 thread/world).

Run standalone verification (uses ~200 MB VRAM, safe while training is running):
    python -B warp_aero_kernel.py --verify
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch
import warp as wp


@wp.func
def _rodrigues_mat(axis: wp.vec3, angle: float) -> wp.mat33:
    c = wp.cos(angle)
    s = wp.sin(angle)
    omc = 1.0 - c
    x = axis[0]
    y = axis[1]
    z = axis[2]
    return wp.mat33(
        c + x * x * omc,     x * y * omc - z * s, x * z * omc + y * s,
        y * x * omc + z * s, c + y * y * omc,     y * z * omc - x * s,
        z * x * omc - y * s, z * y * omc + x * s, c + z * z * omc,
    )


@wp.func
def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + wp.exp(-x))


@wp.func
def _strip_force_cp_alpha(
    u_w: wp.vec3,
    n_w: wp.vec3,
    c_w: wp.vec3,
    le_w: wp.vec3,
    te_w: wp.vec3,
    area: float,
    q_scale: float,
    chord_len: float,
    rho: float,
    mu_air: float,
    cl_scale: float,
    cd_scale: float,
    stall_off: float,
    cp_off: float,
    cl_0: float,
    cd0_0: float,
    cd90_0: float,
    k_ind: float,
    stall_0: float,
    sharp: float,
    cp_att_0: float,
    cp_st: float,
):
    v_tot = wp.length(u_w)
    u_c = wp.dot(u_w, c_w)
    u_n = wp.dot(u_w, n_w)
    v_perp = wp.sqrt(u_c * u_c + u_n * u_n)

    alpha = wp.atan2(u_n, u_c)
    if v_tot <= 1.0e-10:
        return wp.vec3(0.0, 0.0, 0.0), le_w, alpha

    safe_vperp = wp.where(v_perp > 1.0e-10, v_perp, 1.0)
    alpha_abs = wp.abs(alpha)
    stall_deg = wp.clamp(stall_0 + stall_off, 8.0, 35.0)
    alpha_s = stall_deg * (3.141592653589793 / 180.0)

    exp_v = wp.clamp(sharp * (alpha_abs - alpha_s), -40.0, 40.0)
    exp_0 = wp.clamp(-sharp * alpha_s, -40.0, 40.0)
    sig_raw = _sigmoid(exp_v)
    sig_0 = _sigmoid(exp_0)
    w_sep = wp.clamp((sig_raw - sig_0) / wp.max(1.0 - sig_0, 1.0e-9), 0.0, 1.0)
    if u_c < 0.0:
        w_sep = 1.0

    sin_a = u_n / safe_vperp
    cos_a = u_c / safe_vperp
    sin_cos = sin_a * cos_a

    cl_a = cl_0 * cl_scale
    cd0 = cd0_0 * cd_scale
    cd90 = cd90_0 * cd_scale

    cl_att = cl_a * sin_cos
    cd_att = cd0 + k_ind * (cl_att * cl_att)
    cl_sep = cd90 * sin_cos
    cd_sep = cd0 * (cos_a * cos_a) + cd90 * (sin_a * sin_a)

    cl = (1.0 - w_sep) * cl_att + w_sep * cl_sep
    cd = (1.0 - w_sep) * cd_att + w_sep * cd_sep

    q_perp = 0.5 * rho * q_scale * (v_perp * v_perp)
    q_tot = 0.5 * rho * q_scale * (v_tot * v_tot)

    u_hat = u_w / v_tot
    if v_perp > 1.0e-10:
        l_hat = (u_c * n_w - u_n * c_w) / safe_vperp
    else:
        l_hat = wp.vec3(0.0, 0.0, 0.0)

    f_visc = (2.0 * mu_air * area / wp.max(chord_len, 1.0e-3)) * u_w
    f_lift = (q_perp * area * cl) * l_hat
    f_drag = (q_tot * area * cd) * u_hat + f_visc
    f_total = f_lift + f_drag

    cp_att = wp.clamp(cp_att_0 + cp_off, 0.10, 0.45)
    cp_frac = (1.0 - w_sep) * cp_att + w_sep * cp_st
    r_cp = le_w + cp_frac * (te_w - le_w)
    return f_total, r_cp, alpha


@wp.kernel
def _aero_32panel_kernel(
    # Per-world dynamic inputs (B,)
    x_base_arr: wp.array(dtype=wp.vec3),
    R_bw_arr: wp.array(dtype=wp.mat33),
    x_com_arr: wp.array(dtype=wp.vec3),
    v_com_arr: wp.array(dtype=wp.vec3),
    omega_w_arr: wp.array(dtype=wp.vec3),
    omega_b_arr: wp.array(dtype=wp.vec3),
    wind_w_arr: wp.array(dtype=wp.vec3),
    fin_q_arr: wp.array2d(dtype=float),          # (B, 4)
    # Per-world DR / environment parameters
    rho_arr: wp.array(dtype=float),
    mu_arr: wp.array(dtype=float),
    cl_scale_arr: wp.array(dtype=float),
    cd_scale_arr: wp.array(dtype=float),
    stall_off_arr: wp.array(dtype=float),
    cp_off_arr: wp.array(dtype=float),
    wing_twist_arr: wp.array2d(dtype=float),     # (B, 4)
    c_base_cur_arr: wp.array(dtype=wp.vec3),     # (B,)
    base_box_dims_arr: wp.array(dtype=wp.vec3),  # (B,)
    # Static fuselage geometry (8,)
    f_center: wp.array(dtype=wp.vec3),
    f_area_wet: wp.array(dtype=float),
    f_area_x: wp.array(dtype=float),
    f_area_y: wp.array(dtype=float),
    f_len: float,
    f_sref: float,
    f_s_wet_tot: float,
    f_mean_radius: float,
    fuse_skin_scale: float,
    fuse_cd_axial_0: float,
    fuse_cd_cross_0: float,
    fuse_roll_damp: float,
    # Static fixed X-wing geometry (12,)
    w_mid: wp.array(dtype=wp.vec3),
    w_le: wp.array(dtype=wp.vec3),
    w_te: wp.array(dtype=wp.vec3),
    w_normal: wp.array(dtype=wp.vec3),
    w_chord_dir: wp.array(dtype=wp.vec3),
    w_area: wp.array(dtype=float),
    w_chord_len: wp.array(dtype=float),
    w_arm_id: wp.array(dtype=int),
    w_arm_weights: wp.array2d(dtype=float),      # (4, 12)
    arm_normals_base: wp.array(dtype=wp.vec3),   # (4,)
    fw_cl_0: float,
    fw_cd0_0: float,
    fw_cd90_0: float,
    fw_k_ind: float,
    fw_stall_0: float,
    fw_sharp: float,
    fw_cp_att_0: float,
    fw_cp_st: float,
    # Static moving fin kinematics (4,) & strips (12,)
    fin_qpos0: wp.array(dtype=float),
    fin_jnt_axis: wp.array(dtype=wp.vec3),
    fin_jnt_pos: wp.array(dtype=wp.vec3),
    fin_pos0: wp.array(dtype=wp.vec3),
    fin_R0: wp.array(dtype=wp.mat33),
    m_fin_idx: wp.array(dtype=int),
    m_up_arm: wp.array(dtype=int),
    m_mid: wp.array(dtype=wp.vec3),
    m_le: wp.array(dtype=wp.vec3),
    m_te: wp.array(dtype=wp.vec3),
    m_normal: wp.array(dtype=wp.vec3),
    m_chord_dir: wp.array(dtype=wp.vec3),
    m_area: wp.array(dtype=float),
    m_chord_len: wp.array(dtype=float),
    mf_cl_0: float,
    mf_cd0_0: float,
    mf_cd90_0: float,
    mf_k_ind: float,
    mf_stall_0: float,
    mf_sharp: float,
    mf_cp_att_0: float,
    mf_cp_st: float,
    # Wake & downwash
    wake_enabled: int,
    wake_p0_b: wp.vec3,
    wake_radius: float,
    wake_max_def: float,
    downwash_factor: float,
    # Passive inertia-box parameters
    R_ib_base: wp.mat33,
    fin_R_inert_in_fin: wp.array(dtype=wp.mat33),  # (4,)
    fin_ipos_in_fin: wp.array(dtype=wp.vec3),      # (4,)
    fin_box_dims0: wp.array(dtype=wp.vec3),        # (4,)
    # Outputs (B,)
    out_F: wp.array(dtype=wp.vec3),
    out_tau_com: wp.array(dtype=wp.vec3),
    out_tau_hinge: wp.array2d(dtype=float),        # (B, 4)
):
    b = wp.tid()
    x_base = x_base_arr[b]
    R_bw = R_bw_arr[b]
    R_T = wp.transpose(R_bw)
    x_com = x_com_arr[b]
    v_com = v_com_arr[b]
    omega_w = omega_w_arr[b]
    omega_b = omega_b_arr[b]
    wind_w = wind_w_arr[b]

    rho = rho_arr[b]
    mu_air = mu_arr[b]
    cl_s = cl_scale_arr[b]
    cd_s = cd_scale_arr[b]
    st_off = stall_off_arr[b]
    cp_off = cp_off_arr[b]

    F_tot = wp.vec3(0.0, 0.0, 0.0)
    T_com = wp.vec3(0.0, 0.0, 0.0)

    # ---- 1. Fuselage 8 outer-hull axial segments ----
    cd_ax = fuse_cd_axial_0 * cd_s
    cd_cr = fuse_cd_cross_0 * cd_s
    vf_sum = float(0.0)
    for i in range(8):
        f_pos_w = x_base + R_bw * f_center[i]
        f_vel_w = v_com + wp.cross(omega_w, f_pos_w - x_com)
        u_f_w = wind_w - f_vel_w
        u_f_b = R_T * u_f_w
        vf_tot = wp.length(u_f_b)
        vf_sum += vf_tot
        if vf_tot > 1.0e-10:
            re_L = rho * vf_tot * f_len / wp.max(mu_air, 1.0e-12)
            cf_turb = wp.where(re_L > 1.0, 0.074 / wp.pow(wp.max(re_L, 100.0), 0.2), 0.0)
            cf_lam = wp.where(re_L > 1.0e-6, 1.328 / wp.sqrt(wp.max(re_L, 1.0)), 0.0)
            cf = fuse_skin_scale * wp.max(cf_turb, wp.min(cf_lam, 0.15))

            aw = f_area_wet[i]
            skin_c = 0.5 * rho * vf_tot * cf * aw + 2.0 * mu_air * aw / f_len
            u_xy = wp.sqrt(u_f_b[0] * u_f_b[0] + u_f_b[1] * u_f_b[1])
            fx = skin_c * u_f_b[0] + 0.5 * rho * cd_cr * f_area_x[i] * u_xy * u_f_b[0]
            fy = skin_c * u_f_b[1] + 0.5 * rho * cd_cr * f_area_y[i] * u_xy * u_f_b[1]
            fz = skin_c * u_f_b[2] + 0.5 * rho * (f_sref / 8.0) * cd_ax * wp.abs(u_f_b[2]) * u_f_b[2]
            f_hull_w = R_bw * wp.vec3(fx, fy, fz)
            F_tot += f_hull_w
            T_com += wp.cross(f_pos_w - x_com, f_hull_w)

    v_mean = vf_sum * 0.125
    tau_roll_z = -(
        0.5 * rho * v_mean * fuse_roll_damp * f_s_wet_tot * (f_mean_radius * f_mean_radius)
        + 2.0 * mu_air * f_s_wet_tot * f_mean_radius
    ) * omega_b[2]
    z_base_w = wp.vec3(R_bw[0, 2], R_bw[1, 2], R_bw[2, 2])
    T_com += z_base_w * tau_roll_z

    # ---- 2. Fixed swept X-wing 12 strips ----
    arm_a0 = float(0.0)
    arm_a1 = float(0.0)
    arm_a2 = float(0.0)
    arm_a3 = float(0.0)
    for i in range(12):
        w_mid_w = x_base + R_bw * w_mid[i]
        w_vel_w = v_com + wp.cross(omega_w, w_mid_w - x_com)
        u_w_w = wind_w - w_vel_w

        aid = w_arm_id[i]
        tw = wing_twist_arr[b, aid]
        ct = wp.cos(tw)
        st = wp.sin(tw)
        wn0 = w_normal[i]
        wc0 = w_chord_dir[i]
        n_w_w = R_bw * (ct * wn0 + st * wc0)
        c_w_w = R_bw * (-st * wn0 + ct * wc0)
        le_w_w = x_base + R_bw * w_le[i]
        te_w_w = x_base + R_bw * w_te[i]

        fw, rcp, alpha = _strip_force_cp_alpha(
            u_w_w, n_w_w, c_w_w, le_w_w, te_w_w,
            w_area[i], 1.0, w_chord_len[i],
            rho, mu_air, cl_s, cd_s, st_off, cp_off,
            fw_cl_0, fw_cd0_0, fw_cd90_0, fw_k_ind,
            fw_stall_0, fw_sharp, fw_cp_att_0, fw_cp_st,
        )
        F_tot += fw
        T_com += wp.cross(rcp - x_com, fw)
        arm_a0 += alpha * w_arm_weights[0, i]
        arm_a1 += alpha * w_arm_weights[1, i]
        arm_a2 += alpha * w_arm_weights[2, i]
        arm_a3 += alpha * w_arm_weights[3, i]

    # ---- 3. Moving X-tail flap 12 strips + 4 fin passive inertia boxes ----
    v_base_origin_w = v_com + wp.cross(omega_w, x_base - x_com)
    u_base_b = R_T * (wind_w - v_base_origin_w)
    v_base_norm = wp.length(u_base_b)
    if v_base_norm > 1.0e-6:
        u_hat_b = u_base_b / v_base_norm
        fwd_gate = wp.clamp((u_hat_b[2] - 0.15) / 0.50, 0.0, 1.0)
    else:
        u_hat_b = wp.vec3(0.0, 0.0, 1.0)
        fwd_gate = 0.0

    # Loop over 4 fins (each owns 3 consecutive strips: 3*f + 0..2)
    for f in range(4):
        dq = fin_q_arr[b, f] - fin_qpos0[f]
        R_rot = _rodrigues_mat(fin_jnt_axis[f], dq)
        R_fin_b = fin_R0[f] * R_rot
        jnt_rot = R_rot * fin_jnt_pos[f]
        p_fin_b = fin_pos0[f] + fin_R0[f] * (fin_jnt_pos[f] - jnt_rot)
        R_fin_w = R_bw * R_fin_b
        x_fin_w = x_base + R_bw * p_fin_b

        jnt_w = x_fin_w + R_fin_w * fin_jnt_pos[f]
        axis_w = R_fin_w * fin_jnt_axis[f]
        tau_jnt_w = wp.vec3(0.0, 0.0, 0.0)

        # 3 strips per fin
        for s in range(3):
            idx = f * 3 + s
            m_mid_w = x_fin_w + R_fin_w * m_mid[idx]
            m_le_w = x_fin_w + R_fin_w * m_le[idx]
            m_te_w = x_fin_w + R_fin_w * m_te[idx]
            n_m_w = R_fin_w * m_normal[idx]
            c_m_w = R_fin_w * m_chord_dir[idx]
            m_vel_w = v_com + wp.cross(omega_w, m_mid_w - x_com)
            u_m_w = wind_w - m_vel_w

            eta_wake = float(1.0)
            if wake_enabled != 0:
                m_mid_b = R_T * (m_mid_w - x_base)
                delta_b = m_mid_b - wake_p0_b
                tau_proj = wp.dot(delta_b, u_hat_b)
                perp_b = delta_b - tau_proj * u_hat_b
                d_wake = wp.length(perp_b)
                d_ref = wp.sqrt(m_mid_b[0] * m_mid_b[0] + m_mid_b[1] * m_mid_b[1])
                g_cur = wp.exp(-0.5 * (d_wake / wake_radius) * (d_wake / wake_radius))
                g_ref = wp.exp(-0.5 * (d_ref / wake_radius) * (d_ref / wake_radius))
                deficit = wake_max_def * fwd_gate * wp.max(g_cur - g_ref, 0.0) / wp.max(1.0 - g_ref, 1.0e-6)
                eta_wake = wp.clamp(1.0 - deficit, 1.0 - wake_max_def, 1.0)

            if downwash_factor > 0.0:
                ua = m_up_arm[idx]
                a_up = arm_a0
                if ua == 1:
                    a_up = arm_a1
                elif ua == 2:
                    a_up = arm_a2
                elif ua == 3:
                    a_up = arm_a3
                eps = downwash_factor * fwd_gate * a_up
                arm_n_w = R_bw * arm_normals_base[ua]
                u_z_comp = wp.dot(u_m_w, z_base_w)
                u_m_w = u_m_w - (wp.max(u_z_comp, 0.0) * wp.tan(eps)) * arm_n_w

            ff, rcp_f, _ = _strip_force_cp_alpha(
                u_m_w, n_m_w, c_m_w, m_le_w, m_te_w,
                m_area[idx], eta_wake, m_chord_len[idx],
                rho, mu_air, cl_s, cd_s, st_off, cp_off,
                mf_cl_0, mf_cd0_0, mf_cd90_0, mf_k_ind,
                mf_stall_0, mf_sharp, mf_cp_att_0, mf_cp_st,
            )
            F_tot += ff
            T_com += wp.cross(rcp_f - x_com, ff)
            tau_jnt_w += wp.cross(rcp_f - jnt_w, ff)

        out_tau_hinge[b, f] = wp.dot(tau_jnt_w, axis_w)

        # Fin passive inertia-box fluid drag
        R_if_w = R_fin_w * fin_R_inert_in_fin[f]
        R_if_T = wp.transpose(R_if_w)
        x_if_w = x_fin_w + R_fin_w * fin_ipos_in_fin[f]
        v_if_w = v_com + wp.cross(omega_w, x_if_w - x_com)
        vf_loc = R_if_T * (v_if_w - wind_w)
        wf_loc = R_if_T * omega_w
        fb = fin_box_dims0[f]
        flx = fb[0]
        fly = fb[1]
        flz = fb[2]
        fdiam = (flx + fly + flz) / 3.0
        fvisc_f = (3.0 * 3.141592653589793) * fdiam * mu_air
        fvisc_t = 3.141592653589793 * (fdiam * fdiam * fdiam) * mu_air
        f_pf_loc = wp.vec3(
            -0.5 * rho * fly * flz * wp.abs(vf_loc[0]) * vf_loc[0] - fvisc_f * vf_loc[0],
            -0.5 * rho * flx * flz * wp.abs(vf_loc[1]) * vf_loc[1] - fvisc_f * vf_loc[1],
            -0.5 * rho * flx * fly * wp.abs(vf_loc[2]) * vf_loc[2] - fvisc_f * vf_loc[2],
        )
        t_pf_loc = wp.vec3(
            -rho * flx * (fly * fly * fly * fly + flz * flz * flz * flz) / 64.0 * wp.abs(wf_loc[0]) * wf_loc[0] - fvisc_t * wf_loc[0],
            -rho * fly * (flx * flx * flx * flx + flz * flz * flz * flz) / 64.0 * wp.abs(wf_loc[1]) * wf_loc[1] - fvisc_t * wf_loc[1],
            -rho * flz * (flx * flx * flx * flx + fly * fly * fly * fly) / 64.0 * wp.abs(wf_loc[2]) * wf_loc[2] - fvisc_t * wf_loc[2],
        )
        F_pf_w = R_if_w * f_pf_loc
        T_pf_w = R_if_w * t_pf_loc + wp.cross(x_if_w - x_com, F_pf_w)
        F_tot += F_pf_w
        T_com += T_pf_w

    # ---- 4. Base link passive inertia-box fluid drag ----
    R_ib_w = R_bw * R_ib_base
    R_ib_T = wp.transpose(R_ib_w)
    x_ib_w = x_base + R_bw * c_base_cur_arr[b]
    v_ib_w = v_com + wp.cross(omega_w, x_ib_w - x_com)
    v_loc = R_ib_T * (v_ib_w - wind_w)
    w_loc = R_ib_T * omega_w
    bd = base_box_dims_arr[b]
    lx = bd[0]
    ly = bd[1]
    lz = bd[2]
    diam = (lx + ly + lz) / 3.0
    visc_f_c = (3.0 * 3.141592653589793) * diam * mu_air
    visc_t_c = 3.141592653589793 * (diam * diam * diam) * mu_air
    f_pb_loc = wp.vec3(
        -0.5 * rho * ly * lz * wp.abs(v_loc[0]) * v_loc[0] - visc_f_c * v_loc[0],
        -0.5 * rho * lx * lz * wp.abs(v_loc[1]) * v_loc[1] - visc_f_c * v_loc[1],
        -0.5 * rho * lx * ly * wp.abs(v_loc[2]) * v_loc[2] - visc_f_c * v_loc[2],
    )
    t_pb_loc = wp.vec3(
        -rho * lx * (ly * ly * ly * ly + lz * lz * lz * lz) / 64.0 * wp.abs(w_loc[0]) * w_loc[0] - visc_t_c * w_loc[0],
        -rho * ly * (lx * lx * lx * lx + lz * lz * lz * lz) / 64.0 * wp.abs(w_loc[1]) * w_loc[1] - visc_t_c * w_loc[1],
        -rho * lz * (lx * lx * lx * lx + ly * ly * ly * ly) / 64.0 * wp.abs(w_loc[2]) * w_loc[2] - visc_t_c * w_loc[2],
    )
    F_pb_w = R_ib_w * f_pb_loc
    T_pb_w = R_ib_w * t_pb_loc + wp.cross(x_ib_w - x_com, F_pb_w)
    F_tot += F_pb_w
    T_com += T_pb_w

    out_F[b] = F_tot
    out_tau_com[b] = T_com


class WarpAeroKernel:
    """Zero-copy wrapper launching _aero_32panel_kernel directly on GpuDartVecEnv CUDA tensors."""

    def __init__(self, env):
        self.env = env
        self.B = int(env.num_envs)
        dev = "cuda:0"
        self.wp_dev = dev

        def _v3(t: torch.Tensor):
            return wp.from_torch(t.contiguous().to(torch.float32), dtype=wp.vec3)

        def _m33(t: torch.Tensor):
            return wp.from_torch(t.contiguous().to(torch.float32), dtype=wp.mat33)

        def _f1(t: torch.Tensor):
            return wp.from_torch(t.contiguous().to(torch.float32), dtype=wp.float32)

        def _i1(t: torch.Tensor):
            return wp.from_torch(t.contiguous().to(torch.int32), dtype=wp.int32)

        # Static geometry views (zero-copy on CUDA)
        self.f_center = _v3(env.f_center)
        self.f_area_wet = _f1(env.f_area_wet)
        self.f_area_x = _f1(env.f_area_x)
        self.f_area_y = _f1(env.f_area_y)

        self.w_mid = _v3(env.w_mid)
        self.w_le = _v3(env.w_le)
        self.w_te = _v3(env.w_te)
        self.w_normal = _v3(env.w_normal)
        self.w_chord_dir = _v3(env.w_chord_dir)
        self.w_area = _f1(env.w_area)
        self.w_chord_len = _f1(env.w_chord_len)
        self.w_arm_id = _i1(env.w_arm_id)
        self.w_arm_weights = wp.from_torch(env.w_arm_weights.contiguous().to(torch.float32), dtype=wp.float32)
        self.arm_normals_base = _v3(env.arm_normals_base)

        self.fin_qpos0 = _f1(env.fin_qpos0)
        self.fin_jnt_axis = _v3(env.fin_jnt_axis)
        self.fin_jnt_pos = _v3(env.fin_jnt_pos)
        self.fin_pos0 = _v3(env.fin_pos0)
        self.fin_R0 = _m33(env.fin_R0)

        self.m_fin_idx = _i1(env.m_fin_idx)
        self.m_up_arm = _i1(env.m_up_arm)
        self.m_mid = _v3(env.m_mid)
        self.m_le = _v3(env.m_le)
        self.m_te = _v3(env.m_te)
        self.m_normal = _v3(env.m_normal)
        self.m_chord_dir = _v3(env.m_chord_dir)
        self.m_area = _f1(env.m_area)
        self.m_chord_len = _f1(env.m_chord_len)

        p0 = env.wake_p0_b.detach().cpu().reshape(-1).tolist()
        self.wake_p0_b = wp.vec3(float(p0[0]), float(p0[1]), float(p0[2]))
        rib = env.R_ib_base.detach().cpu().numpy().astype(np.float32)
        self.R_ib_base = wp.mat33(*rib.reshape(-1).tolist())

        self.fin_R_inert_in_fin = _m33(env.fin_R_inert_in_fin)
        self.fin_ipos_in_fin = _v3(env.fin_ipos_in_fin)
        self.fin_box_dims0 = _v3(env.fin_box_dims0)

        # Per-world DR views (cached once: tensors are updated in-place on reset_idx)
        self._wp_rho = _f1(env.rho)
        self._wp_mu = _f1(env.mu_air)
        self._wp_cl = _f1(env.aero_cl_scale)
        self._wp_cd = _f1(env.aero_cd_scale)
        self._wp_st = _f1(env.aero_stall_off)
        self._wp_cp = _f1(env.aero_cp_off)
        self._wp_tw = wp.from_torch(env.fixed_wing_twist_rad.contiguous().to(torch.float32), dtype=wp.float32)
        self._wp_cb = _v3(env.c_base_cur)
        self._wp_bd = _v3(env.base_box_dims)

        # Preallocated output buffers (zero per-step allocation)
        self.out_F_t = torch.empty((self.B, 3), device=env.device, dtype=torch.float32)
        self.out_tau_com_t = torch.empty((self.B, 3), device=env.device, dtype=torch.float32)
        self.out_tau_hinge_t = torch.empty((self.B, 4), device=env.device, dtype=torch.float32)
        self.out_F_wp = wp.from_torch(self.out_F_t, dtype=wp.vec3)
        self.out_tau_com_wp = wp.from_torch(self.out_tau_com_t, dtype=wp.vec3)
        self.out_tau_hinge_wp = wp.from_torch(self.out_tau_hinge_t, dtype=wp.float32)

    def __call__(
        self,
        x_base: torch.Tensor,
        R_bw: torch.Tensor,
        x_com: torch.Tensor,
        v_com: torch.Tensor,
        omega_w: torch.Tensor,
        omega_b: torch.Tensor,
        wind_w: torch.Tensor,
        fin_q_rad: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = self.env
        wp.launch(
            _aero_32panel_kernel,
            dim=self.B,
            inputs=[
                wp.from_torch(x_base.contiguous(), dtype=wp.vec3),
                wp.from_torch(R_bw.contiguous(), dtype=wp.mat33),
                wp.from_torch(x_com.contiguous(), dtype=wp.vec3),
                wp.from_torch(v_com.contiguous(), dtype=wp.vec3),
                wp.from_torch(omega_w.contiguous(), dtype=wp.vec3),
                wp.from_torch(omega_b.contiguous(), dtype=wp.vec3),
                wp.from_torch(wind_w.contiguous(), dtype=wp.vec3),
                wp.from_torch(fin_q_rad.contiguous(), dtype=wp.float32),
                self._wp_rho,
                self._wp_mu,
                self._wp_cl,
                self._wp_cd,
                self._wp_st,
                self._wp_cp,
                self._wp_tw,
                self._wp_cb,
                self._wp_bd,
                self.f_center, self.f_area_wet, self.f_area_x, self.f_area_y,
                float(e.f_len), float(e.f_sref), float(e.f_s_wet_tot), float(e.f_mean_radius),
                float(e.fuse_skin_scale), float(e.fuse_cd_axial_0), float(e.fuse_cd_cross_0), float(e.fuse_roll_damp),
                self.w_mid, self.w_le, self.w_te, self.w_normal, self.w_chord_dir,
                self.w_area, self.w_chord_len, self.w_arm_id, self.w_arm_weights, self.arm_normals_base,
                float(e.fw_cl_0), float(e.fw_cd0_0), float(e.fw_cd90_0), float(e.fw_k_ind),
                float(e.fw_stall_0), float(e.fw_sharp), float(e.fw_cp_att_0), float(e.fw_cp_st),
                self.fin_qpos0, self.fin_jnt_axis, self.fin_jnt_pos, self.fin_pos0, self.fin_R0,
                self.m_fin_idx, self.m_up_arm, self.m_mid, self.m_le, self.m_te,
                self.m_normal, self.m_chord_dir, self.m_area, self.m_chord_len,
                float(e.mf_cl_0), float(e.mf_cd0_0), float(e.mf_cd90_0), float(e.mf_k_ind),
                float(e.mf_stall_0), float(e.mf_sharp), float(e.mf_cp_att_0), float(e.mf_cp_st),
                1 if e.wake_enabled else 0, self.wake_p0_b, float(e.wake_radius), float(e.wake_max_def),
                float(e.downwash_factor),
                self.R_ib_base, self.fin_R_inert_in_fin, self.fin_ipos_in_fin, self.fin_box_dims0,
                self.out_F_wp, self.out_tau_com_wp, self.out_tau_hinge_wp,
            ],
            device=self.wp_dev,
        )
        return self.out_F_t, self.out_tau_com_t, self.out_tau_hinge_t


def verify(batch_size: int = 256):
    import gpu_dart_env
    wp.init()
    env = gpu_dart_env.GpuDartVecEnv(
        num_envs=batch_size,
        device="cuda",
        backend="warp",
        use_rail=True,
        domain_randomization=True,
        curriculum_level=1.0,
        seed=2026,
    )
    env.reset_all()
    # Step 10 control steps so ships are in free flight with non-zero velocities, rotations, wind, and fin deflections
    rng_act = torch.empty((batch_size, 4), device="cuda").uniform_(-0.7, 0.7)
    for _ in range(10):
        env.step(rng_act)

    R_bw = gpu_dart_env._quat_to_mat_t(env.q_bw)
    x_base = env.x_com - torch.bmm(R_bw, env.c_tot.unsqueeze(-1)).squeeze(-1)
    omega_w = torch.bmm(R_bw, env.omega_b.unsqueeze(-1)).squeeze(-1)
    wind_w = env._wind_at(env.sim_time)

    # Reference PyTorch 32-panel aero
    F_ref, T_ref, H_ref = env._compute_aero_wrench(
        x_base, R_bw, env.x_com, env.v_com, omega_w, env.omega_b, wind_w, env.fin_q_rad
    )

    # Fused Warp @wp.kernel aero
    wk = WarpAeroKernel(env)
    F_wp, T_wp, H_wp = wk(
        x_base, R_bw, env.x_com, env.v_com, omega_w, env.omega_b, wind_w, env.fin_q_rad
    )
    torch.cuda.synchronize()

    err_F = float((F_wp - F_ref).abs().max().item())
    err_T = float((T_wp - T_ref).abs().max().item())
    err_H = float((H_wp - H_ref).abs().max().item())
    print(f"[Parity B={batch_size} full-DR] max |dF|={err_F:.3e} N | max |dTau|={err_T:.3e} N*m | max |dHinge|={err_H:.3e} N*m")

    # Speed comparison (20 substeps)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        env._compute_aero_wrench(x_base, R_bw, env.x_com, env.v_com, omega_w, env.omega_b, wind_w, env.fin_q_rad)
    torch.cuda.synchronize()
    t_pt = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    for _ in range(20):
        wk(x_base, R_bw, env.x_com, env.v_com, omega_w, env.omega_b, wind_w, env.fin_q_rad)
    torch.cuda.synchronize()
    t_wp = (time.perf_counter() - t1) * 1000.0
    print(f"[Speed 20 substeps @ B={batch_size}] PyTorch eager: {t_pt:.2f} ms | Warp kernel: {t_wp:.2f} ms ({t_pt/max(t_wp,1e-6):.1f}x faster!)")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    p.add_argument("--batch", type=int, default=256)
    a = p.parse_args()
    if a.verify:
        verify(a.batch)
