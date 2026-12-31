"""Fused MuJoCo Warp @wp.kernel implementations for the 1ms inner loop:
  1. _servo_1ms_kernel:   downlink ring + decoupled X-mixer + watchdog + 330Hz PWM + slew + 1st-order lag
  2. _sensors_1ms_kernel: 200Hz IMU (noise/bias/16-bit/50Hz DLPF/ring) + 80Hz pinhole vision (ring/TX)
                          + 1kHz nose-tip closest approach & red-zone entry

Replaces ~100 eager PyTorch kernels/ms (~250 ms/step) with 2 fused Warp kernels (~3 ms/step).
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
import torch
import warp as wp


@wp.func
def _quat_to_mat33(q: wp.vec4) -> wp.mat33:
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    return wp.mat33(
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y),
    )


@wp.kernel
def _servo_1ms_kernel(
    alive: wp.array(dtype=wp.uint8),
    rail_on: wp.array(dtype=wp.uint8),
    sim_time: wp.array(dtype=float),
    step_ms: wp.array(dtype=wp.int64),
    cmd_ring_len: int,
    cmd_ring_act: wp.array3d(dtype=float),       # (B, L, 4)
    cmd_ring_valid: wp.array2d(dtype=wp.uint8),  # (B, L)
    cmd_last_valid_ms: wp.array(dtype=wp.int64),
    cmd_watchdog_ms: wp.array(dtype=float),
    cmd_watchdog_trips: wp.array(dtype=wp.int64),
    cmd_watchdog_active: wp.array(dtype=wp.uint8),
    servo_lim_deg: wp.array(dtype=float),
    servo_rate_deg_s: wp.array(dtype=float),
    servo_lag_alpha: wp.array(dtype=float),
    servo_next_pwm_t: wp.array(dtype=float),
    servo_cmd_deg: wp.array2d(dtype=float),      # (B, 4)
    servo_latched_deg: wp.array2d(dtype=float),  # (B, 4)
    servo_rl_deg: wp.array2d(dtype=float),       # (B, 4)
    servo_actual_deg: wp.array2d(dtype=float),   # (B, 4)
    fin_neutral_rad: wp.array2d(dtype=float),    # (B, 4)
    dt: float,
    pwm_dt: float,
    out_fin_ctrl_rad: wp.array2d(dtype=float),   # (B, 4)
):
    b = wp.tid()
    is_alive = alive[b] != wp.uint8(0)
    t_s = sim_time[b]
    t_ms = step_ms[b]
    slot = int(t_ms % wp.int64(cmd_ring_len))
    lim = servo_lim_deg[b]

    c_arr = is_alive and (cmd_ring_valid[b, slot] != wp.uint8(0))
    if c_arr:
        cmd_ring_valid[b, slot] = wp.uint8(0)
        cmd_last_valid_ms[b] = t_ms
        if rail_on[b] != wp.uint8(0):
            for k in range(4):
                servo_cmd_deg[b, k] = 0.0
        else:
            p = 0.75 * wp.clamp(cmd_ring_act[b, slot, 0], -1.0, 1.0)
            y = 0.75 * wp.clamp(cmd_ring_act[b, slot, 1], -1.0, 1.0)
            r = 0.18 * wp.clamp(cmd_ring_act[b, slot, 2], -1.0, 1.0)
            w = 0.06 * wp.clamp(cmd_ring_act[b, slot, 3], -1.0, 1.0)
            py_sum = wp.abs(p) + wp.abs(y)
            if py_sum > 0.85:
                sc = 0.85 / py_sum
                p = p * sc
                y = y * sc
            f0 = wp.clamp(p - y + r + w, -1.0, 1.0) * lim
            f1 = wp.clamp(-p - y + r - w, -1.0, 1.0) * lim
            f2 = wp.clamp(-p + y + r + w, -1.0, 1.0) * lim
            f3 = wp.clamp(p + y + r - w, -1.0, 1.0) * lim
            servo_cmd_deg[b, 0] = wp.clamp(f0, -lim, lim)
            servo_cmd_deg[b, 1] = wp.clamp(f1, -lim, lim)
            servo_cmd_deg[b, 2] = wp.clamp(f2, -lim, lim)
            servo_cmd_deg[b, 3] = wp.clamp(f3, -lim, lim)

    if is_alive:
        expired = float(t_ms - cmd_last_valid_ms[b]) >= cmd_watchdog_ms[b]
        if expired:
            if cmd_watchdog_active[b] == wp.uint8(0):
                cmd_watchdog_trips[b] = cmd_watchdog_trips[b] + wp.int64(1)
            cmd_watchdog_active[b] = wp.uint8(1)
            for k in range(4):
                servo_cmd_deg[b, k] = 0.0
        else:
            cmd_watchdog_active[b] = wp.uint8(0)

    pwm_hit = is_alive and ((t_s + 1.0e-9) >= servo_next_pwm_t[b])
    if pwm_hit:
        servo_next_pwm_t[b] = servo_next_pwm_t[b] + pwm_dt

    max_step = servo_rate_deg_s[b] * dt
    alpha = servo_lag_alpha[b]
    d2r = 3.141592653589793 / 180.0
    for k in range(4):
        cmd_k = servo_cmd_deg[b, k]
        lat_k = servo_latched_deg[b, k]
        if pwm_hit and wp.abs(cmd_k - lat_k) >= 0.15:
            lat_k = cmd_k
            servo_latched_deg[b, k] = lat_k
        if is_alive:
            rl_k = servo_rl_deg[b, k] + wp.clamp(lat_k - servo_rl_deg[b, k], -max_step, max_step)
            servo_rl_deg[b, k] = rl_k
            act_k = wp.clamp(servo_actual_deg[b, k] + alpha * (rl_k - servo_actual_deg[b, k]), -lim, lim)
            servo_actual_deg[b, k] = act_k
        out_fin_ctrl_rad[b, k] = fin_neutral_rad[b, k] + servo_actual_deg[b, k] * d2r


@wp.kernel
def _sensors_1ms_kernel(
    alive: wp.array(dtype=wp.uint8),
    rail_on: wp.array(dtype=wp.uint8),
    sim_time: wp.array(dtype=float),
    step_ms: wp.array(dtype=wp.int64),
    x_com: wp.array(dtype=wp.vec3),
    q_bw: wp.array(dtype=wp.vec4),
    omega_b: wp.array(dtype=wp.vec3),
    accel_b_true: wp.array(dtype=wp.vec3),
    c_tot: wp.array(dtype=wp.vec3),
    # IMU params & state
    imu_next_t: wp.array(dtype=float),
    imu_noise_enabled: int,
    imu_gyro_sigma: float,
    imu_accel_sigma: float,
    imu_gyro_bias: wp.vec3,
    imu_accel_bias: wp.vec3,
    imu_gyro_lim: float,
    imu_accel_lim: float,
    imu_quantize_16bit: int,
    imu_dlpf_alpha: float,
    imu_has_filt: wp.array(dtype=wp.uint8),
    imu_filt_gyro: wp.array(dtype=wp.vec3),
    dr_g_sigma: float,
    imu_uplink_ms: wp.array(dtype=float),
    cmd_jitter_ms: wp.array(dtype=float),
    dt_ms: float,
    imu_ring_len: int,
    imu_ring_gyro: wp.array2d(dtype=wp.vec3),
    imu_ring_accel: wp.array2d(dtype=wp.vec3),
    imu_ring_gb: wp.array2d(dtype=wp.vec3),
    imu_ring_valid: wp.array2d(dtype=wp.uint8),
    last_gyro: wp.array(dtype=wp.vec3),
    last_accel: wp.array(dtype=wp.vec3),
    last_g_body: wp.array(dtype=wp.vec3),
    # Vision params & state
    cam_pos_b: wp.vec3,
    R_cam_in_body: wp.array(dtype=wp.mat33),
    green_world_b: wp.array(dtype=wp.vec3),
    cam_cx: float,
    cam_cy: float,
    cam_fx: float,
    cam_fy: float,
    cam_w: float,
    cam_h: float,
    target_radius_m: float,
    camera_period_s: float,
    vision_tx_period_s: float,
    vis_drop_prob: wp.array(dtype=float),
    vis_jitter_px: wp.array(dtype=float),
    vis_base_delay_ms: wp.array(dtype=float),
    vis_load_delay_ms: wp.array(dtype=float),
    vis_next_cap_t: wp.array(dtype=float),
    vis_next_tx_t: wp.array(dtype=float),
    vis_ring_len: int,
    vis_ring_data: wp.array2d(dtype=wp.vec4),
    vis_ring_valid: wp.array2d(dtype=wp.uint8),
    vis_pending_row: wp.array(dtype=wp.vec4),
    vis_pending_valid: wp.array(dtype=wp.uint8),
    vis_det: wp.array(dtype=float),
    vis_dx: wp.array(dtype=float),
    vis_dy: wp.array(dtype=float),
    vis_r_norm: wp.array(dtype=float),
    vis_vdx: wp.array(dtype=float),
    vis_vdy: wp.array(dtype=float),
    vis_last_valid_t: wp.array(dtype=float),
    vis_prev_valid_t: wp.array(dtype=float),
    vis_prev_valid_dxy: wp.array(dtype=wp.vec2),
    vis_age_norm: wp.array(dtype=float),
    # Nose-tip & red-zone
    nose_off_b: wp.vec3,
    landing_target_world_b: wp.array(dtype=wp.vec3),
    min_dist: wp.array(dtype=float),
    closest_rel_xyz: wp.array(dtype=wp.vec3),
    entered_red_zone: wp.array(dtype=wp.uint8),
    # Outputs & RNG seed
    rng_step_seed: int,
    out_x_base_now: wp.array(dtype=wp.vec3),
    out_free_now: wp.array(dtype=wp.uint8),
):
    b = wp.tid()
    is_alive = alive[b] != wp.uint8(0)
    t_s = sim_time[b]
    t_ms = step_ms[b]

    R_now = _quat_to_mat33(q_bw[b])
    R_T = wp.transpose(R_now)
    x_base_now = x_com[b] - R_now * c_tot[b]
    out_x_base_now[b] = x_base_now
    is_free = is_alive and (rail_on[b] == wp.uint8(0))
    out_free_now[b] = wp.uint8(1) if is_free else wp.uint8(0)

    rng = wp.rand_init(rng_step_seed, b)

    # ---- 1. 200 Hz IMU sampling (only compute noise/DLPF when imu_tick is True!) ----
    imu_tick = is_alive and ((t_s + 1.0e-9) >= imu_next_t[b])
    if imu_tick:
        imu_next_t[b] = imu_next_t[b] + 0.005
        gm = omega_b[b] + imu_gyro_bias
        am = accel_b_true[b] + imu_accel_bias
        if imu_noise_enabled != 0:
            gm = gm + wp.vec3(wp.randn(rng), wp.randn(rng), wp.randn(rng)) * imu_gyro_sigma
            am = am + wp.vec3(wp.randn(rng), wp.randn(rng), wp.randn(rng)) * imu_accel_sigma
        gm = wp.vec3(
            wp.clamp(gm[0], -imu_gyro_lim, imu_gyro_lim),
            wp.clamp(gm[1], -imu_gyro_lim, imu_gyro_lim),
            wp.clamp(gm[2], -imu_gyro_lim, imu_gyro_lim),
        )
        am = wp.vec3(
            wp.clamp(am[0], -imu_accel_lim, imu_accel_lim),
            wp.clamp(am[1], -imu_accel_lim, imu_accel_lim),
            wp.clamp(am[2], -imu_accel_lim, imu_accel_lim),
        )
        if imu_quantize_16bit != 0:
            g_lsb = imu_gyro_lim / 32768.0
            a_lsb = imu_accel_lim / 32768.0
            gm = wp.vec3(
                wp.clamp(wp.round(gm[0] / g_lsb), -32768.0, 32767.0) * g_lsb,
                wp.clamp(wp.round(gm[1] / g_lsb), -32768.0, 32767.0) * g_lsb,
                wp.clamp(wp.round(gm[2] / g_lsb), -32768.0, 32767.0) * g_lsb,
            )
            am = wp.vec3(
                wp.clamp(wp.round(am[0] / a_lsb), -32768.0, 32767.0) * a_lsb,
                wp.clamp(wp.round(am[1] / a_lsb), -32768.0, 32767.0) * a_lsb,
                wp.clamp(wp.round(am[2] / a_lsb), -32768.0, 32767.0) * a_lsb,
            )

        if imu_has_filt[b] != wp.uint8(0):
            gf = imu_filt_gyro[b] + imu_dlpf_alpha * (gm - imu_filt_gyro[b])
        else:
            gf = gm
            imu_has_filt[b] = wp.uint8(1)
        imu_filt_gyro[b] = gf

        gb = R_T * wp.vec3(0.0, 0.0, -1.0)
        if dr_g_sigma > 0.0:
            gb = gb + wp.vec3(wp.randn(rng), wp.randn(rng), wp.randn(rng)) * dr_g_sigma
            gb = gb / wp.max(wp.length(gb), 1.0e-8)

        jit_u = (2.0 * wp.randf(rng) - 1.0) * cmd_jitter_ms[b]
        del_u = int(wp.clamp(wp.round(wp.max(imu_uplink_ms[b] + jit_u, 0.0) / dt_ms), 0.0, float(imu_ring_len - 1)))
        u_slot = int((t_ms + wp.int64(del_u)) % wp.int64(imu_ring_len))
        imu_ring_gyro[b, u_slot] = gf
        imu_ring_accel[b, u_slot] = am
        imu_ring_gb[b, u_slot] = gb
        imu_ring_valid[b, u_slot] = wp.uint8(1)

    cur_u_slot = int(t_ms % wp.int64(imu_ring_len))
    if is_alive and (imu_ring_valid[b, cur_u_slot] != wp.uint8(0)):
        last_gyro[b] = imu_ring_gyro[b, cur_u_slot]
        last_accel[b] = imu_ring_accel[b, cur_u_slot]
        last_g_body[b] = imu_ring_gb[b, cur_u_slot]
        imu_ring_valid[b, cur_u_slot] = wp.uint8(0)

    # ---- 2. 80 Hz Pinhole Vision (only project when cap_mask is True!) ----
    cap_mask = is_alive and ((t_s + 1.0e-9) >= vis_next_cap_t[b])
    if cap_mask:
        cam_pos_w = x_base_now + R_now * cam_pos_b
        R_cam_w = R_now * R_cam_in_body[b]
        rel_cam = wp.transpose(R_cam_w) * (green_world_b[b] - cam_pos_w)
        depth = -rel_cam[2]
        safe_d = wp.max(depth, 0.3)
        u = cam_cx + cam_fx * (rel_cam[0] / safe_d)
        v = cam_cy - cam_fy * (rel_cam[1] / safe_d)
        in_fov = (depth > 0.3) and (u >= 0.0) and (u < cam_w) and (v >= 0.0) and (v < cam_h)
        keep = wp.randf(rng) >= vis_drop_prob[b]
        det = in_fov and keep
        jpx = vis_jitter_px[b]
        u = u + wp.randn(rng) * jpx
        v = v + wp.randn(rng) * jpx
        dx_n = wp.clamp((u - cam_cx) / (0.5 * cam_w), -1.5, 1.5)
        dy_n = wp.clamp((cam_cy - v) / (0.5 * cam_h), -1.5, 1.5)
        r_n = wp.clamp(cam_fx * target_radius_m / safe_d / 120.0, 0.0, 1.0)

        proc_ms = vis_base_delay_ms[b] + (vis_load_delay_ms[b] if det else 0.0)
        frame_dt = wp.max(proc_ms * 1.0e-3, camera_period_s)
        vis_next_cap_t[b] = vis_next_cap_t[b] + frame_dt
        del_v = int(wp.clamp(wp.round(proc_ms / dt_ms), 0.0, float(vis_ring_len - 1)))
        w_slot = int((t_ms + wp.int64(del_v)) % wp.int64(vis_ring_len))
        if det:
            vis_ring_data[b, w_slot] = wp.vec4(1.0, dx_n, dy_n, r_n)
        else:
            vis_ring_data[b, w_slot] = wp.vec4(0.0, 0.0, 0.0, 0.0)
        vis_ring_valid[b, w_slot] = wp.uint8(1)

    cur_v_slot = int(t_ms % wp.int64(vis_ring_len))
    if is_alive and (vis_ring_valid[b, cur_v_slot] != wp.uint8(0)):
        vis_pending_row[b] = vis_ring_data[b, cur_v_slot]
        vis_pending_valid[b] = wp.uint8(1)
        vis_ring_valid[b, cur_v_slot] = wp.uint8(0)

    tx_tick = is_alive and ((t_s + 1.0e-9) >= vis_next_tx_t[b])
    if tx_tick:
        vis_next_tx_t[b] = vis_next_tx_t[b] + vision_tx_period_s
        if vis_pending_valid[b] != wp.uint8(0):
            vis_pending_valid[b] = wp.uint8(0)
            row = vis_pending_row[b]
            is_det = row[0] > 0.5
            vis_det[b] = 1.0 if is_det else 0.0
            if is_det:
                dx_a = row[1]
                dy_a = row[2]
                r_a = row[3]
                prev_t = vis_prev_valid_t[b]
                dt_v = t_s - prev_t
                if prev_t >= 0.0 and dt_v > 1.0e-4:
                    prev_dxy = vis_prev_valid_dxy[b]
                    vis_vdx[b] = wp.clamp((dx_a - prev_dxy[0]) / dt_v, -5.0, 5.0) / 5.0
                    vis_vdy[b] = wp.clamp((dy_a - prev_dxy[1]) / dt_v, -5.0, 5.0) / 5.0
                else:
                    vis_vdx[b] = 0.0
                    vis_vdy[b] = 0.0
                vis_dx[b] = dx_a
                vis_dy[b] = dy_a
                vis_r_norm[b] = r_a
                vis_last_valid_t[b] = t_s
                vis_prev_valid_t[b] = t_s
                vis_prev_valid_dxy[b] = wp.vec2(dx_a, dy_a)
            else:
                vis_vdx[b] = 0.0
                vis_vdy[b] = 0.0

    if is_alive:
        last_vt = vis_last_valid_t[b]
        age_s = (t_s - last_vt) if last_vt >= 0.0 else 1.0
        vis_age_norm[b] = wp.clamp(age_s / 0.5, 0.0, 1.0)

    # ---- 3. 1 kHz nose-tip closest approach & red-zone entry ----
    if is_free:
        lt_b = landing_target_world_b[b]
        nose_sub = x_base_now + R_now * nose_off_b
        rel_sub = nose_sub - lt_b
        d_sub = wp.length(rel_sub)
        if d_sub < min_dist[b]:
            min_dist[b] = d_sub
            closest_rel_xyz[b] = rel_sub
        if (
            wp.abs(nose_sub[0] - lt_b[0]) <= 0.48
            and wp.abs(nose_sub[1] - (lt_b[1] + 0.03)) <= 0.16
            and nose_sub[2] >= (lt_b[2] - 0.25)
            and nose_sub[2] <= (lt_b[2] + 0.13)
        ):
            entered_red_zone[b] = wp.uint8(1)


@wp.kernel
def _phys_pre_mjw_1ms_kernel(
    alive: wp.array(dtype=wp.uint8),
    rail_on: wp.array(dtype=wp.uint8),
    use_rail: int,
    dt: float,
    gravity: wp.vec3,
    sim_time: wp.array(dtype=float),
    warp_clock: wp.array(dtype=float),
    x_com: wp.array(dtype=wp.vec3),
    q_bw: wp.array(dtype=wp.vec4),
    v_com: wp.array(dtype=wp.vec3),
    omega_b: wp.array(dtype=wp.vec3),
    fin_q_rad: wp.array2d(dtype=float),
    c_tot: wp.array(dtype=wp.vec3),
    wq: wp.array2d(dtype=float),
    wv: wp.array2d(dtype=float),
    wctrl: wp.array2d(dtype=float),
    prev_v_origin: wp.array(dtype=wp.vec3),
    fin_ctrl_rad: wp.array2d(dtype=float),
    # Rail state & params
    rail_s: wp.array(dtype=float),
    rail_v: wp.array(dtype=float),
    rail_L: wp.array(dtype=float),
    rail_start_pos: wp.array(dtype=wp.vec3),
    rail_dir: wp.array(dtype=wp.vec3),
    rail_quat: wp.array(dtype=wp.vec4),
    rail_m_tot: wp.array(dtype=float),
    rail_f_peak: wp.array(dtype=float),
    rail_f_resist: wp.array(dtype=float),
    rail_hook_gain: wp.array(dtype=float),
    tip_off_rad_s: wp.array(dtype=wp.vec3),
    # Wind params
    wind_mean: wp.array(dtype=wp.vec3),
    gust_amp: wp.array(dtype=wp.vec3),
    gust_freq: wp.array(dtype=wp.vec3),
    gust_phase: wp.array(dtype=wp.vec3),
    pulse_vec: wp.array(dtype=wp.vec3),
    pulse_start: wp.array(dtype=float),
    pulse_dur: wp.array(dtype=float),
    # Snapshots & outputs
    wq_old: wp.array2d(dtype=float),
    wv_old: wp.array2d(dtype=float),
    x_old: wp.array(dtype=wp.vec3),
    v_old: wp.array(dtype=wp.vec3),
    q_old: wp.array(dtype=wp.vec4),
    w_old: wp.array(dtype=wp.vec3),
    f_old: wp.array2d(dtype=float),
    pv_old: wp.array(dtype=wp.vec3),
    out_on_r: wp.array(dtype=wp.uint8),
    out_xc_r: wp.array(dtype=wp.vec3),
    out_vc_r: wp.array(dtype=wp.vec3),
    out_w_r: wp.array(dtype=wp.vec3),
    out_a_rail_b: wp.array(dtype=wp.vec3),
    out_x_base: wp.array(dtype=wp.vec3),
    out_R_bw: wp.array(dtype=wp.mat33),
    out_omega_w: wp.array(dtype=wp.vec3),
    out_wind_w: wp.array(dtype=wp.vec3),
):
    b = wp.tid()
    is_alive = alive[b] != wp.uint8(0)

    # 1. Snapshot pre-substep state for branchless freeze of terminated worlds
    for k in range(11):
        wq_old[b, k] = wq[b, k]
    for k in range(10):
        wv_old[b, k] = wv[b, k]
    xc = x_com[b]
    vc = v_com[b]
    qb = q_bw[b]
    wb = omega_b[b]
    x_old[b] = xc
    v_old[b] = vc
    q_old[b] = qb
    w_old[b] = wb
    for k in range(4):
        f_old[b, k] = fin_q_rad[b, k]
        wctrl[b, k] = fin_ctrl_rad[b, k]
    pv_old[b] = prev_v_origin[b]

    if is_alive:
        warp_clock[b] = warp_clock[b] + dt

    # 2. Rail kinematics (exact match to _advance_rail_kinematics + Warp proper accel)
    on_r = is_alive and (rail_on[b] != wp.uint8(0))
    out_on_r[b] = wp.uint8(1) if on_r else wp.uint8(0)
    R_bw = _quat_to_mat33(qb)
    ct = c_tot[b]
    omega_w = R_bw * wb
    offset_old = R_bw * ct

    if on_r:
        rL = rail_L[b]
        rs = rail_s[b]
        rv = rail_v[b]
        frac = wp.max(0.0, 1.0 - rs / wp.max(rL, 1.0e-6))
        f_band = rail_f_peak[b] * frac
        f_drag = 0.5 * 1.2 * 0.0022 * (rv * rv)
        a_rail = (f_band - rail_f_resist[b] - f_drag) / rail_m_tot[b]
        v_next = wp.max(0.0, rv + a_rail * dt)
        s_next = rs + 0.5 * (rv + v_next) * dt
        released = s_next >= rL
        s_clamped = wp.min(s_next, rL)
        rail_s[b] = s_clamped
        rail_v[b] = v_next
        if released:
            rail_on[b] = wp.uint8(0)

        rq = rail_quat[b]
        R_r = _quat_to_mat33(rq)
        rd = rail_dir[b]
        bp_r = rail_start_pos[b] + s_clamped * rd
        out_xc_r[b] = bp_r + R_r * ct
        w_r = wp.vec3(0.0, 0.0, 0.0)
        vc_r = v_next * rd
        if released:
            hook_kick_rad = -rail_hook_gain[b] * (v_next / 16.0) * 18.0 * (3.141592653589793 / 180.0)
            to = tip_off_rad_s[b]
            w_r = wp.vec3(to[0] + hook_kick_rad, to[1], to[2])
            vc_r = vc_r + R_r * wp.cross(w_r, ct)
        out_w_r[b] = w_r
        out_vc_r[b] = vc_r
        if use_rail != 0:
            old_origin_v = vc - wp.cross(omega_w, offset_old)
            new_origin_v = v_next * rd
            proper_w = (new_origin_v - old_origin_v) / dt - gravity
            out_a_rail_b[b] = wp.transpose(R_r) * proper_w
        else:
            out_a_rail_b[b] = wp.vec3(0.0, 0.0, 0.0)
    else:
        out_xc_r[b] = xc
        out_vc_r[b] = vc
        out_w_r[b] = wb
        out_a_rail_b[b] = wp.vec3(0.0, 0.0, 0.0)

    # 3. Aero inputs + wind at sim_time
    out_x_base[b] = xc - offset_old
    out_R_bw[b] = R_bw
    out_omega_w[b] = omega_w

    t_s = sim_time[b]
    two_pi = 6.283185307179586
    ga = gust_amp[b]
    gf = gust_freq[b]
    gp = gust_phase[b]
    w_vec = wind_mean[b] + wp.vec3(
        ga[0] * wp.sin(two_pi * gf[0] * t_s + gp[0]),
        ga[1] * wp.sin(two_pi * gf[1] * t_s + gp[1]),
        ga[2] * wp.sin(two_pi * gf[2] * t_s + gp[2]),
    )
    ps = pulse_start[b]
    pd = pulse_dur[b]
    if t_s >= ps and t_s <= (ps + pd):
        tau = wp.clamp((t_s - ps) / wp.max(pd, 1.0e-6), 0.0, 1.0)
        pm = 0.5 * (1.0 - wp.cos(two_pi * tau))
        w_vec = w_vec + pulse_vec[b] * pm
    out_wind_w[b] = w_vec


@wp.kernel
def _apply_aero_wrench_kernel(
    base_id: int,
    nbody: int,
    nv: int,
    fd0: int, fd1: int, fd2: int, fd3: int,
    x_com: wp.array(dtype=wp.vec3),
    x_base: wp.array(dtype=wp.vec3),
    R_bw: wp.array(dtype=wp.mat33),
    c_base_cur: wp.array(dtype=wp.vec3),
    F_tot_w: wp.array(dtype=wp.vec3),
    tau_com_w: wp.array(dtype=wp.vec3),
    tau_hinge: wp.array2d(dtype=float),
    wxfrc: wp.array3d(dtype=float),
    wqfrc: wp.array2d(dtype=float),
):
    b = wp.tid()
    for j in range(nbody):
        for k in range(6):
            wxfrc[b, j, k] = 0.0
    for d in range(nv):
        wqfrc[b, d] = 0.0
    F = F_tot_w[b]
    x_base_com = x_base[b] + R_bw[b] * c_base_cur[b]
    tau_base = tau_com_w[b] + wp.cross(x_com[b] - x_base_com, F)
    wxfrc[b, base_id, 0] = F[0]
    wxfrc[b, base_id, 1] = F[1]
    wxfrc[b, base_id, 2] = F[2]
    wxfrc[b, base_id, 3] = tau_base[0]
    wxfrc[b, base_id, 4] = tau_base[1]
    wxfrc[b, base_id, 5] = tau_base[2]
    wqfrc[b, fd0] = tau_hinge[b, 0]
    wqfrc[b, fd1] = tau_hinge[b, 1]
    wqfrc[b, fd2] = tau_hinge[b, 2]
    wqfrc[b, fd3] = tau_hinge[b, 3]


@wp.kernel
def _phys_post_mjw_1ms_kernel(
    alive: wp.array(dtype=wp.uint8),
    on_r: wp.array(dtype=wp.uint8),
    use_rail: int,
    base_id: int,
    dt: float,
    gravity: wp.vec3,
    fin_act_kp: wp.vec4,
    fin_act_kv: wp.vec4,
    has_wqaccw: int,
    # Warp state
    wq: wp.array2d(dtype=float),
    wv: wp.array2d(dtype=float),
    wcvel: wp.array3d(dtype=float),
    wqaccw: wp.array2d(dtype=float),
    freeze_time: wp.array(dtype=float),
    warp_clock: wp.array(dtype=float),
    # Parent state (mutated in-place)
    x_com: wp.array(dtype=wp.vec3),
    q_bw: wp.array(dtype=wp.vec4),
    v_com: wp.array(dtype=wp.vec3),
    omega_b: wp.array(dtype=wp.vec3),
    fin_q_rad: wp.array2d(dtype=float),
    prev_v_origin: wp.array(dtype=wp.vec3),
    sim_time: wp.array(dtype=float),
    step_ms: wp.array(dtype=wp.int64),
    # Constants & rail/snapshot inputs
    c_tot: wp.array(dtype=wp.vec3),
    c_base_cur: wp.array(dtype=wp.vec3),
    rail_quat: wp.array(dtype=wp.vec4),
    xc_r: wp.array(dtype=wp.vec3),
    vc_r: wp.array(dtype=wp.vec3),
    w_r: wp.array(dtype=wp.vec3),
    a_rail_b: wp.array(dtype=wp.vec3),
    fin_ctrl_rad: wp.array2d(dtype=float),
    wq_old: wp.array2d(dtype=float),
    wv_old: wp.array2d(dtype=float),
    x_old: wp.array(dtype=wp.vec3),
    v_old: wp.array(dtype=wp.vec3),
    q_old: wp.array(dtype=wp.vec4),
    w_old: wp.array(dtype=wp.vec3),
    f_old: wp.array2d(dtype=float),
    pv_old: wp.array(dtype=wp.vec3),
    out_accel_b: wp.array(dtype=wp.vec3),
):
    b = wp.tid()
    freeze_time[b] = warp_clock[b]
    if alive[b] == wp.uint8(0):
        for k in range(11):
            wq[b, k] = wq_old[b, k]
        for k in range(10):
            wv[b, k] = wv_old[b, k]
        x_com[b] = x_old[b]
        v_com[b] = v_old[b]
        q_bw[b] = q_old[b]
        omega_b[b] = w_old[b]
        for k in range(4):
            fin_q_rad[b, k] = f_old[b, k]
        prev_v_origin[b] = pv_old[b]
        out_accel_b[b] = wp.vec3(0.0, 0.0, 0.0)
        return

    ct = c_tot[b]
    if use_rail != 0 and on_r[b] != wp.uint8(0):
        xcr = xc_r[b]
        vcr = vc_r[b]
        wr = w_r[b]
        rq = rail_quat[b]
        x_com[b] = xcr
        q_bw[b] = rq
        v_com[b] = vcr
        omega_b[b] = wr
        for k in range(4):
            kp_k = fin_act_kp[k]
            kv_k = fin_act_kv[k]
            qf = (f_old[b, k] + (dt / kv_k) * kp_k * fin_ctrl_rad[b, k]) / (1.0 + dt * kp_k / kv_k)
            fin_q_rad[b, k] = qf
            wq[b, 7 + k] = qf
        R_r = _quat_to_mat33(rq)
        off = R_r * ct
        ow = R_r * wr
        orig_v = vcr - wp.cross(ow, off)
        bp = xcr - off
        wq[b, 0] = bp[0]; wq[b, 1] = bp[1]; wq[b, 2] = bp[2]
        wq[b, 3] = rq[0]; wq[b, 4] = rq[1]; wq[b, 5] = rq[2]; wq[b, 6] = rq[3]
        wv[b, 0] = orig_v[0]; wv[b, 1] = orig_v[1]; wv[b, 2] = orig_v[2]
        wv[b, 3] = wr[0]; wv[b, 4] = wr[1]; wv[b, 5] = wr[2]
        wv[b, 6] = 0.0; wv[b, 7] = 0.0; wv[b, 8] = 0.0; wv[b, 9] = 0.0
        prev_v_origin[b] = orig_v
        if has_wqaccw != 0:
            for k in range(10):
                wqaccw[b, k] = 0.0
        out_accel_b[b] = a_rail_b[b]
    else:
        qb = wp.vec4(wq[b, 3], wq[b, 4], wq[b, 5], wq[b, 6])
        R = _quat_to_mat33(qb)
        xb = wp.vec3(wq[b, 0], wq[b, 1], wq[b, 2])
        xc = xb + R * ct
        xbc = xb + R * c_base_cur[b]
        ow = wp.vec3(wcvel[b, base_id, 0], wcvel[b, base_id, 1], wcvel[b, base_id, 2])
        vbc = wp.vec3(wcvel[b, base_id, 3], wcvel[b, base_id, 4], wcvel[b, base_id, 5])
        vc = vbc + wp.cross(ow, xc - xbc)
        R_T = wp.transpose(R)
        wb = R_T * ow
        x_com[b] = xc
        q_bw[b] = qb
        v_com[b] = vc
        omega_b[b] = wb
        for k in range(4):
            fin_q_rad[b, k] = wq[b, 7 + k]
        vo = wp.vec3(wv[b, 0], wv[b, 1], wv[b, 2])
        aw = (vo - pv_old[b]) / dt
        prev_v_origin[b] = vo
        out_accel_b[b] = R_T * (aw - gravity)

    sim_time[b] = sim_time[b] + dt
    step_ms[b] = step_ms[b] + wp.int64(1)


@wp.kernel
def _contact_clear_kernel(hit_mask: wp.array(dtype=wp.int32)):
    hit_mask[wp.tid()] = wp.int32(0)


@wp.kernel
def _contact_scatter_kernel(
    nacon: wp.array(dtype=wp.int32),
    contact_geom: wp.array2d(dtype=wp.int32),
    contact_worldid: wp.array(dtype=wp.int32),
    ship_mask: wp.array(dtype=wp.uint8),
    upper_mask: wp.array(dtype=wp.uint8),
    geom_category: wp.array(dtype=wp.int64),
    hit_mask: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if i >= nacon[0]:
        return
    g1 = contact_geom[i, 0]
    g2 = contact_geom[i, 1]
    s1 = ship_mask[g1] != wp.uint8(0)
    s2 = ship_mask[g2] != wp.uint8(0)
    if s1 == s2:
        return
    other = g2 if s1 else g1
    cat = geom_category[other]
    bit = wp.int32(0)
    if cat == wp.int64(1):
        bit = wp.int32(1)
    elif cat == wp.int64(2):
        bit = wp.int32(2)
        if upper_mask[other] != wp.uint8(0):
            bit = wp.int32(10)  # 2 | 8
    elif cat == wp.int64(3):
        bit = wp.int32(4)
    if bit != wp.int32(0):
        w = contact_worldid[i]
        wp.atomic_or(hit_mask, w, bit)


@wp.kernel
def _contact_finalize_kernel(
    hit_mask: wp.array(dtype=wp.int32),
    free_now: wp.array(dtype=wp.uint8),
    x_base_now: wp.array(dtype=wp.vec3),
    sim_time: wp.array(dtype=float),
    tgt_y: float,
    target_gid: int,
    first_contact_time: wp.array(dtype=float),
    first_contact_code: wp.array(dtype=wp.int64),
    first_contact_other: wp.array(dtype=wp.int64),
    term_code: wp.array(dtype=wp.int64),
    base_upper_hit: wp.array(dtype=wp.uint8),
    alive: wp.array(dtype=wp.uint8),
):
    b = wp.tid()
    if free_now[b] != wp.uint8(0) and term_code[b] == wp.int64(0):
        m = hit_mask[b]
        hit_t = (m & wp.int32(1)) != wp.int32(0)
        hit_b = (m & wp.int32(2)) != wp.int32(0)
        hit_g = (m & wp.int32(4)) != wp.int32(0)
        hit_u = (m & wp.int32(8)) != wp.int32(0)
        if (hit_t or hit_b or hit_g) and first_contact_time[b] < 0.0:
            first_contact_time[b] = sim_time[b]
            if hit_t:
                first_contact_code[b] = wp.int64(1)
                first_contact_other[b] = wp.int64(target_gid)
            elif hit_b:
                first_contact_code[b] = wp.int64(2)
                first_contact_other[b] = wp.int64(-1)
            else:
                first_contact_code[b] = wp.int64(3)
                first_contact_other[b] = wp.int64(-1)

        if hit_t:
            term_code[b] = wp.int64(1)
        elif hit_b:
            term_code[b] = wp.int64(2)
            if hit_u:
                base_upper_hit[b] = wp.uint8(1)
        elif hit_g:
            term_code[b] = wp.int64(3)
        else:
            xb = x_base_now[b]
            if xb[2] <= 0.08:
                term_code[b] = wp.int64(3)
            elif xb[1] > tgt_y + 2.5:
                term_code[b] = wp.int64(4)

    if term_code[b] != wp.int64(0):
        alive[b] = wp.uint8(0)


class WarpSubstepKernels:
    """Zero-copy launcher for fused 1ms servo + physics + sensors + contact Warp kernels."""

    def __init__(self, env):
        self.env = env
        self.B = int(env.num_envs)
        self.wp_dev = "cuda:0"
        self._rng_counter = 10007

        self.out_fin_ctrl_t = torch.empty((self.B, 4), device=env.device, dtype=torch.float32)
        self.out_x_base_t = torch.empty((self.B, 3), device=env.device, dtype=torch.float32)
        self.out_free_t = torch.empty((self.B,), device=env.device, dtype=torch.bool)

        self.out_fin_ctrl_wp = wp.from_torch(self.out_fin_ctrl_t, dtype=wp.float32)
        self.out_x_base_wp = wp.from_torch(self.out_x_base_t, dtype=wp.vec3)
        self.out_free_wp = wp.from_torch(self.out_free_t.view(torch.uint8), dtype=wp.uint8)

        # Pre-allocated scratch buffers for fused physics + contact kernels (zero per-substep alloc!)
        dev = env.device
        self._wq_old = torch.empty((self.B, 11), device=dev, dtype=torch.float32)
        self._wv_old = torch.empty((self.B, 10), device=dev, dtype=torch.float32)
        self._x_old = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._v_old = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._q_old = torch.empty((self.B, 4), device=dev, dtype=torch.float32)
        self._w_old = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._f_old = torch.empty((self.B, 4), device=dev, dtype=torch.float32)
        self._pv_old = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._on_r = torch.empty((self.B,), device=dev, dtype=torch.uint8)
        self._xc_r = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._vc_r = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._w_r = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._a_rail_b = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._aero_xb = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._aero_R = torch.empty((self.B, 3, 3), device=dev, dtype=torch.float32)
        self._aero_ow = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._aero_wind = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._out_accel_t = torch.empty((self.B, 3), device=dev, dtype=torch.float32)
        self._hit_mask_t = torch.zeros((self.B,), device=dev, dtype=torch.int32)
        self._dummy_wqaccw = torch.empty((self.B, 10), device=dev, dtype=torch.float32)

        self._wq_old_wp = wp.from_torch(self._wq_old, dtype=wp.float32)
        self._wv_old_wp = wp.from_torch(self._wv_old, dtype=wp.float32)
        self._x_old_wp = wp.from_torch(self._x_old, dtype=wp.vec3)
        self._v_old_wp = wp.from_torch(self._v_old, dtype=wp.vec3)
        self._q_old_wp = wp.from_torch(self._q_old, dtype=wp.vec4)
        self._w_old_wp = wp.from_torch(self._w_old, dtype=wp.vec3)
        self._f_old_wp = wp.from_torch(self._f_old, dtype=wp.float32)
        self._pv_old_wp = wp.from_torch(self._pv_old, dtype=wp.vec3)
        self._on_r_wp = wp.from_torch(self._on_r, dtype=wp.uint8)
        self._xc_r_wp = wp.from_torch(self._xc_r, dtype=wp.vec3)
        self._vc_r_wp = wp.from_torch(self._vc_r, dtype=wp.vec3)
        self._w_r_wp = wp.from_torch(self._w_r, dtype=wp.vec3)
        self._a_rail_b_wp = wp.from_torch(self._a_rail_b, dtype=wp.vec3)
        self._aero_xb_wp = wp.from_torch(self._aero_xb, dtype=wp.vec3)
        self._aero_R_wp = wp.from_torch(self._aero_R, dtype=wp.mat33)
        self._aero_ow_wp = wp.from_torch(self._aero_ow, dtype=wp.vec3)
        self._aero_wind_wp = wp.from_torch(self._aero_wind, dtype=wp.vec3)
        self._out_accel_wp = wp.from_torch(self._out_accel_t, dtype=wp.vec3)
        self._hit_mask_wp = wp.from_torch(self._hit_mask_t, dtype=wp.int32)

        gv = env.gravity.detach().cpu().reshape(-1).tolist()
        self.gravity_v3 = wp.vec3(float(gv[0]), float(gv[1]), float(gv[2]))
        kp_l = env.fin_act_kp.detach().cpu().reshape(-1).tolist()
        kv_l = env.fin_act_kv.detach().cpu().reshape(-1).tolist()
        self.fin_act_kp_v4 = wp.vec4(float(kp_l[0]), float(kp_l[1]), float(kp_l[2]), float(kp_l[3]))
        self.fin_act_kv_v4 = wp.vec4(float(kv_l[0]), float(kv_l[1]), float(kv_l[2]), float(kv_l[3]))
        self.naconmax = int(env._wcontact_geom.shape[0])
        self.nbody = int(env._wxfrc.shape[1])
        self.nv = int(env._wqfrc.shape[1])
        self.fd = [int(x) for x in env._warp_fin_dofs]

        cp = env.cam_pos_b.detach().cpu().reshape(-1).tolist()
        self.cam_pos_b = wp.vec3(float(cp[0]), float(cp[1]), float(cp[2]))
        gw = env.green_world.detach().cpu().reshape(-1).tolist()
        self.green_world = wp.vec3(float(gw[0]), float(gw[1]), float(gw[2]))
        lt = env.landing_target_world.detach().cpu().reshape(-1).tolist()
        self.landing_target_world = wp.vec3(float(lt[0]), float(lt[1]), float(lt[2]))
        self.nose_off_b = wp.vec3(0.0, 0.0, -0.095)
        gb = env._imu_gyro_bias_t.detach().cpu().reshape(-1).tolist()
        ab = env._imu_accel_bias_t.detach().cpu().reshape(-1).tolist()
        self.imu_gyro_bias = wp.vec3(float(gb[0]), float(gb[1]), float(gb[2]))
        self.imu_accel_bias = wp.vec3(float(ab[0]), float(ab[1]), float(ab[2]))

    def step_physics_and_aero(self, alive: torch.Tensor, fin_ctrl_rad: torch.Tensor) -> torch.Tensor:
        """Full 1ms Warp physics substep (pre + aero + mjw.step graph + post) with ZERO CPU-GPU syncs."""
        e = self.env
        wp.launch(
            _phys_pre_mjw_1ms_kernel,
            dim=self.B,
            inputs=[
                wp.from_torch(alive.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e.rail_on.view(torch.uint8), dtype=wp.uint8),
                1 if e.use_rail else 0,
                float(e.dt),
                self.gravity_v3,
                wp.from_torch(e.sim_time, dtype=wp.float32),
                wp.from_torch(e._warp_clock, dtype=wp.float32),
                wp.from_torch(e.x_com, dtype=wp.vec3),
                wp.from_torch(e.q_bw, dtype=wp.vec4),
                wp.from_torch(e.v_com, dtype=wp.vec3),
                wp.from_torch(e.omega_b, dtype=wp.vec3),
                wp.from_torch(e.fin_q_rad, dtype=wp.float32),
                wp.from_torch(e.c_tot, dtype=wp.vec3),
                wp.from_torch(e._wq, dtype=wp.float32),
                wp.from_torch(e._wv, dtype=wp.float32),
                wp.from_torch(e._wctrl, dtype=wp.float32),
                wp.from_torch(e._warp_prev_v_origin, dtype=wp.vec3),
                wp.from_torch(fin_ctrl_rad, dtype=wp.float32),
                wp.from_torch(e.rail_s, dtype=wp.float32),
                wp.from_torch(e.rail_v, dtype=wp.float32),
                wp.from_torch(e.rail_L, dtype=wp.float32),
                wp.from_torch(e.rail_start_pos, dtype=wp.vec3),
                wp.from_torch(e.rail_dir, dtype=wp.vec3),
                wp.from_torch(e.rail_quat, dtype=wp.vec4),
                wp.from_torch(e.rail_m_tot, dtype=wp.float32),
                wp.from_torch(e.rail_f_peak, dtype=wp.float32),
                wp.from_torch(e.rail_f_resist, dtype=wp.float32),
                wp.from_torch(e.rail_hook_gain, dtype=wp.float32),
                wp.from_torch(e.tip_off_rad_s, dtype=wp.vec3),
                wp.from_torch(e.wind_mean, dtype=wp.vec3),
                wp.from_torch(e.gust_amp, dtype=wp.vec3),
                wp.from_torch(e.gust_freq, dtype=wp.vec3),
                wp.from_torch(e.gust_phase, dtype=wp.vec3),
                wp.from_torch(e.pulse_vec, dtype=wp.vec3),
                wp.from_torch(e.pulse_start, dtype=wp.float32),
                wp.from_torch(e.pulse_dur, dtype=wp.float32),
                self._wq_old_wp, self._wv_old_wp,
                self._x_old_wp, self._v_old_wp, self._q_old_wp, self._w_old_wp,
                self._f_old_wp, self._pv_old_wp,
                self._on_r_wp, self._xc_r_wp, self._vc_r_wp, self._w_r_wp, self._a_rail_b_wp,
                self._aero_xb_wp, self._aero_R_wp, self._aero_ow_wp, self._aero_wind_wp,
            ],
            device=self.wp_dev,
        )

        F_tot_w, tau_com_w, tau_hinge = e._compute_aero_wrench(
            self._aero_xb, self._aero_R, e.x_com, e.v_com, self._aero_ow, e.omega_b, self._aero_wind, e.fin_q_rad
        )

        wp.launch(
            _apply_aero_wrench_kernel,
            dim=self.B,
            inputs=[
                int(e._warp_base_id), self.nbody, self.nv,
                self.fd[0], self.fd[1], self.fd[2], self.fd[3],
                wp.from_torch(e.x_com, dtype=wp.vec3),
                self._aero_xb_wp,
                self._aero_R_wp,
                wp.from_torch(e.c_base_cur, dtype=wp.vec3),
                wp.from_torch(F_tot_w, dtype=wp.vec3),
                wp.from_torch(tau_com_w, dtype=wp.vec3),
                wp.from_torch(tau_hinge, dtype=wp.float32),
                wp.from_torch(e._wxfrc, dtype=wp.float32),
                wp.from_torch(e._wqfrc, dtype=wp.float32),
            ],
            device=self.wp_dev,
        )

        if e._warp_step_graph is None:
            with wp.ScopedCapture(force_module_load=True) as capture:
                e._mjw.step(e._warp_model, e._warp_data)
            e._warp_step_graph = capture.graph
        wp.capture_launch(e._warp_step_graph)

        has_wqaccw = 1 if (e._wqaccw is not None) else 0
        wqaccw_t = e._wqaccw if has_wqaccw else self._dummy_wqaccw
        wp.launch(
            _phys_post_mjw_1ms_kernel,
            dim=self.B,
            inputs=[
                wp.from_torch(alive.view(torch.uint8), dtype=wp.uint8),
                self._on_r_wp,
                1 if e.use_rail else 0,
                int(e._warp_base_id),
                float(e.dt),
                self.gravity_v3,
                self.fin_act_kp_v4,
                self.fin_act_kv_v4,
                has_wqaccw,
                wp.from_torch(e._wq, dtype=wp.float32),
                wp.from_torch(e._wv, dtype=wp.float32),
                wp.from_torch(e._wcvel, dtype=wp.float32),
                wp.from_torch(wqaccw_t, dtype=wp.float32),
                wp.from_torch(e._warp_freeze_views["time"], dtype=wp.float32),
                wp.from_torch(e._warp_clock, dtype=wp.float32),
                wp.from_torch(e.x_com, dtype=wp.vec3),
                wp.from_torch(e.q_bw, dtype=wp.vec4),
                wp.from_torch(e.v_com, dtype=wp.vec3),
                wp.from_torch(e.omega_b, dtype=wp.vec3),
                wp.from_torch(e.fin_q_rad, dtype=wp.float32),
                wp.from_torch(e._warp_prev_v_origin, dtype=wp.vec3),
                wp.from_torch(e.sim_time, dtype=wp.float32),
                wp.from_torch(e.step_ms, dtype=wp.int64),
                wp.from_torch(e.c_tot, dtype=wp.vec3),
                wp.from_torch(e.c_base_cur, dtype=wp.vec3),
                wp.from_torch(e.rail_quat, dtype=wp.vec4),
                self._xc_r_wp, self._vc_r_wp, self._w_r_wp, self._a_rail_b_wp,
                wp.from_torch(fin_ctrl_rad, dtype=wp.float32),
                self._wq_old_wp, self._wv_old_wp,
                self._x_old_wp, self._v_old_wp, self._q_old_wp, self._w_old_wp,
                self._f_old_wp, self._pv_old_wp,
                self._out_accel_wp,
            ],
            device=self.wp_dev,
        )
        return self._out_accel_t

    def step_contact_termination(
        self,
        term_code: torch.Tensor,
        base_upper_hit: torch.Tensor,
        free_now: torch.Tensor,
        x_base_now: torch.Tensor,
        tgt_y: float,
        alive: torch.Tensor,
    ):
        """Zero-sync GPU contact classification + fallback ground/overshoot + alive update."""
        e = self.env
        wp.launch(_contact_clear_kernel, dim=self.B, inputs=[self._hit_mask_wp], device=self.wp_dev)
        wp.launch(
            _contact_scatter_kernel,
            dim=self.naconmax,
            inputs=[
                wp.from_torch(e._wnacon, dtype=wp.int32),
                wp.from_torch(e._wcontact_geom, dtype=wp.int32),
                wp.from_torch(e._wcontact_worldid, dtype=wp.int32),
                wp.from_torch(e._warp_ship_mask.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e._warp_upper_mask.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e._warp_geom_category, dtype=wp.int64),
                self._hit_mask_wp,
            ],
            device=self.wp_dev,
        )
        wp.launch(
            _contact_finalize_kernel,
            dim=self.B,
            inputs=[
                self._hit_mask_wp,
                wp.from_torch(free_now.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(x_base_now, dtype=wp.vec3),
                wp.from_torch(e.sim_time, dtype=wp.float32),
                float(tgt_y),
                int(e._warp_target_gid),
                wp.from_torch(e._warp_first_contact_time, dtype=wp.float32),
                wp.from_torch(e._warp_first_contact_code, dtype=wp.int64),
                wp.from_torch(e._warp_first_contact_other, dtype=wp.int64),
                wp.from_torch(term_code, dtype=wp.int64),
                wp.from_torch(base_upper_hit.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(alive.view(torch.uint8), dtype=wp.uint8),
            ],
            device=self.wp_dev,
        )

    def sync_torch_to_warp(self):
        """GPU-only stream wait: Warp waits for preceding PyTorch ops with ZERO CPU stall."""
        wp_s = wp.get_stream(self.wp_dev)
        pt_s = wp.stream_from_torch(torch.cuda.current_stream())
        wp_s.wait_stream(pt_s)

    def sync_warp_to_torch(self):
        """GPU-only stream wait: PyTorch waits for preceding Warp ops with ZERO CPU stall."""
        wp_s = wp.get_stream(self.wp_dev)
        torch.cuda.current_stream().wait_stream(wp.stream_to_torch(wp_s))

    def step_servo(self, alive: torch.Tensor) -> torch.Tensor:
        e = self.env
        wp.launch(
            _servo_1ms_kernel,
            dim=self.B,
            inputs=[
                wp.from_torch(alive.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e.rail_on.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e.sim_time, dtype=wp.float32),
                wp.from_torch(e.step_ms, dtype=wp.int64),
                int(e.cmd_ring_len),
                wp.from_torch(e.cmd_ring_act, dtype=wp.float32),
                wp.from_torch(e.cmd_ring_valid.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e.cmd_last_valid_ms, dtype=wp.int64),
                wp.from_torch(e.cmd_watchdog_ms, dtype=wp.float32),
                wp.from_torch(e.cmd_watchdog_trips, dtype=wp.int64),
                wp.from_torch(e.cmd_watchdog_active.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e.servo_lim_deg, dtype=wp.float32),
                wp.from_torch(e.servo_rate_deg_s, dtype=wp.float32),
                wp.from_torch(e.servo_lag_alpha, dtype=wp.float32),
                wp.from_torch(e.servo_next_pwm_t, dtype=wp.float32),
                wp.from_torch(e.servo_cmd_deg, dtype=wp.float32),
                wp.from_torch(e.servo_latched_deg, dtype=wp.float32),
                wp.from_torch(e.servo_rl_deg, dtype=wp.float32),
                wp.from_torch(e.servo_actual_deg, dtype=wp.float32),
                wp.from_torch(e.fin_neutral_rad, dtype=wp.float32),
                float(e.dt),
                float(e.servo_pwm_period_s),
                self.out_fin_ctrl_wp,
            ],
            device=self.wp_dev,
        )
        return self.out_fin_ctrl_t

    def step_sensors(self, alive: torch.Tensor, accel_b_true: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.env
        self._rng_counter = (self._rng_counter + 7919) & 0x7FFFFFFF
        dr_g_sigma = (0.008 * float(e.curriculum_level)) if (e.domain_randomization and e.curriculum_level > 0.0) else 0.0
        wp.launch(
            _sensors_1ms_kernel,
            dim=self.B,
            inputs=[
                wp.from_torch(alive.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e.rail_on.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e.sim_time, dtype=wp.float32),
                wp.from_torch(e.step_ms, dtype=wp.int64),
                wp.from_torch(e.x_com.contiguous(), dtype=wp.vec3),
                wp.from_torch(e.q_bw.contiguous(), dtype=wp.vec4),
                wp.from_torch(e.omega_b.contiguous(), dtype=wp.vec3),
                wp.from_torch(accel_b_true.contiguous(), dtype=wp.vec3),
                wp.from_torch(e.c_tot.contiguous(), dtype=wp.vec3),
                wp.from_torch(e.imu_next_t, dtype=wp.float32),
                1 if e.imu_noise_enabled else 0,
                float(e.imu_gyro_sigma),
                float(e.imu_accel_sigma),
                self.imu_gyro_bias,
                self.imu_accel_bias,
                float(e.imu_gyro_lim),
                float(e.imu_accel_lim),
                1 if e._imu_quantize_16bit else 0,
                float(e.imu_dlpf_alpha),
                wp.from_torch(e.imu_has_filt.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e.imu_filt_gyro, dtype=wp.vec3),
                float(dr_g_sigma),
                wp.from_torch(e.imu_uplink_ms, dtype=wp.float32),
                wp.from_torch(e.cmd_jitter_ms, dtype=wp.float32),
                float(e.dt_ms),
                int(e.imu_ring_len),
                wp.from_torch(e.imu_ring_gyro, dtype=wp.vec3),
                wp.from_torch(e.imu_ring_accel, dtype=wp.vec3),
                wp.from_torch(e.imu_ring_gb, dtype=wp.vec3),
                wp.from_torch(e.imu_ring_valid.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e.last_gyro, dtype=wp.vec3),
                wp.from_torch(e.last_accel, dtype=wp.vec3),
                wp.from_torch(e.last_g_body, dtype=wp.vec3),
                self.cam_pos_b,
                wp.from_torch(e.R_cam_in_body, dtype=wp.mat33),
                wp.from_torch(e.green_world_b, dtype=wp.vec3),
                float(e.cam_cx), float(e.cam_cy), float(e.cam_fx), float(e.cam_fy),
                float(e.cam_w), float(e.cam_h), float(e.target_radius_m),
                float(e.camera_period_s), float(e.vision_tx_period_s),
                wp.from_torch(e.vis_drop_prob, dtype=wp.float32),
                wp.from_torch(e.vis_jitter_px, dtype=wp.float32),
                wp.from_torch(e.vis_base_delay_ms, dtype=wp.float32),
                wp.from_torch(e.vis_load_delay_ms, dtype=wp.float32),
                wp.from_torch(e.vis_next_cap_t, dtype=wp.float32),
                wp.from_torch(e.vis_next_tx_t, dtype=wp.float32),
                int(e.vis_ring_len),
                wp.from_torch(e.vis_ring_data, dtype=wp.vec4),
                wp.from_torch(e.vis_ring_valid.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e.vis_pending_row, dtype=wp.vec4),
                wp.from_torch(e.vis_pending_valid.view(torch.uint8), dtype=wp.uint8),
                wp.from_torch(e.vis_det, dtype=wp.float32),
                wp.from_torch(e.vis_dx, dtype=wp.float32),
                wp.from_torch(e.vis_dy, dtype=wp.float32),
                wp.from_torch(e.vis_r_norm, dtype=wp.float32),
                wp.from_torch(e.vis_vdx, dtype=wp.float32),
                wp.from_torch(e.vis_vdy, dtype=wp.float32),
                wp.from_torch(e.vis_last_valid_t, dtype=wp.float32),
                wp.from_torch(e.vis_prev_valid_t, dtype=wp.float32),
                wp.from_torch(e.vis_prev_valid_dxy, dtype=wp.vec2),
                wp.from_torch(e.vis_age_norm, dtype=wp.float32),
                self.nose_off_b,
                wp.from_torch(e.landing_target_world_b, dtype=wp.vec3),
                wp.from_torch(e.min_dist, dtype=wp.float32),
                wp.from_torch(e.closest_rel_xyz, dtype=wp.vec3),
                wp.from_torch(e.entered_red_zone.view(torch.uint8), dtype=wp.uint8),
                int(self._rng_counter),
                self.out_x_base_wp,
                self.out_free_wp,
            ],
            device=self.wp_dev,
        )
        return self.out_x_base_t, self.out_free_t
