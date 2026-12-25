"""Fused MuJoCo Warp @wp.kernel implementations for the 1ms inner loop:
  1. _servo_1ms_kernel:   downlink ring + decoupled X-mixer + watchdog + 330Hz PWM + slew + 1st-order lag
  2. _sensors_1ms_kernel: 200Hz IMU (noise/bias/16-bit/50Hz DLPF/ring) + 80Hz pinhole vision (ring/TX)
                          + 1kHz nose-tip closest approach & red-zone entry

Replaces ~100 eager PyTorch kernels/ms (~250 ms/step) with 2 fused Warp kernels (~3 ms/step).
"""
from __future__ import annotations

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


class WarpSubstepKernels:
    """Zero-copy launcher for fused 1ms servo + sensors Warp kernels."""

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
