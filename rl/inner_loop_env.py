"""Stage 1 Inner-Loop Aerodynamic Overload (Specific Force) Tracking Env on MuJoCo Warp GPU.

Reuses 100% of GpuDartVecEnv's exact 1000 Hz MuJoCo Warp rigid-body physics,
32-panel nonlinear Warp aerodynamics, 330 Hz servo lag/slew/deadband, 200 Hz IMU
(noise/bias/16-bit/50Hz DLPF/delay), and full physical Domain Randomization.

Task:
  Track symmetric body-frame aerodynamic overload (specific force = F_aero / m) commands:
    cmd = [a_x_cmd (lateral), a_y_cmd (normal/lift)] in [-3.5, +3.5] m/s^2  (+-0.35g)
  while holding roll rate = 0 and wings upright, using ONLY onboard IMU + prev_action.
  Because the IMU accelerometer directly measures specific force (gravity excluded),
  this command space is 100% symmetric around 0, physically achievable across the entire
  10.5~19 m/s glide envelope, and directly matches Proportional Navigation / Stage 2 output.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
from typing import Any

import torch

from gpu_dart_env import GpuDartVecEnv, _quat_to_mat_t, _ship_quat_batch_t


class InnerLoopOverloadEnv(GpuDartVecEnv):
    """Vectorized MuJoCo Warp GPU environment for Stage 1 inner-loop overload control."""

    def __init__(
        self,
        num_envs: int = 4096,
        device: str = "cuda",
        curriculum_level: float = 1.0,
        domain_randomization: bool = True,
        seed: int = 42,
        scene_bundle: dict | None = None,
        obs_stack: int = 6,
        max_flight_s: float = 2.0,
        cmd_accel_max_m_s2: float = 6.0,
    ):
        self._inner_obs_stack = max(1, int(obs_stack))
        self.cmd_accel_max = float(cmd_accel_max_m_s2)
        super().__init__(
            num_envs=num_envs,
            device=device,
            control_hz=50.0,
            physics_dt=0.001,
            max_flight_s=max_flight_s,
            curriculum_level=curriculum_level,
            use_rail=False,
            domain_randomization=domain_randomization,
            seed=seed,
            scene_bundle=scene_bundle,
            backend="warp",
            warp_nconmax=32,
            warp_njmax=64,
            obs_stack=self._inner_obs_stack,
        )

    def _alloc_buffers(self):
        super()._alloc_buffers()
        B = self.num_envs
        dev, dt = self.device, self.dtype
        # 15-dim onboard frame: gyro(3) + accel(3) + g_body(3) + prev_action(4) + cmd_accel_xy(2)
        self.obs_frame_dim = 15
        self.obs_stack = self._inner_obs_stack
        self.actor_dim = self.obs_frame_dim * self.obs_stack  # 90 when obs_stack=6
        self.critic_dim = self.actor_dim + 14                 # 104 when obs_stack=6
        self.obs_history = torch.zeros((B, self.obs_stack, self.obs_frame_dim), device=dev, dtype=dt)

        # Commanded body-frame specific force [a_x_cmd (lateral), a_y_cmd (normal/lift)] (m/s^2)
        self.cmd_accel_xy = torch.zeros((B, 2), device=dev, dtype=dt)
        self.cmd_timer_steps = torch.zeros(B, device=dev, dtype=torch.long)
        self.last_true_accel_b = torch.zeros((B, 3), device=dev, dtype=dt)

        # Per-episode tracking metrics
        self.ep_ax_err_acc = torch.zeros(B, device=dev, dtype=dt)
        self.ep_ay_err_acc = torch.zeros(B, device=dev, dtype=dt)
        self.ep_roll_acc = torch.zeros(B, device=dev, dtype=dt)

    def _sample_commands(self, env_ids: torch.Tensor):
        n = int(env_ids.numel())
        if n == 0:
            return
        dev, dt = self.device, self.dtype
        amax = self.cmd_accel_max
        r_diag_max = amax * 1.1333  # 6.8 m/s^2 disk cap -> 45-deg diag up to (+-4.81, +-4.81)
        u_mode = torch.rand(n, device=dev, dtype=dt, generator=self.gen)
        # v4-Max Symmetric 8-Dir Master (batch=4096 2x updates + high-G cardinal boost + exact L/R mirror pairing):
        #   12% pure zero-overload hold (0, 0)
        #   28% pure lateral (half uniform [0,6], half high-G [3.5,6] -> unlocks 2.75+ max lateral G!)
        #   22% pure vertical (half uniform [0,6], half high-G [3.5,6] -> unlocks +2.75 UP / -2.40 DOWN!)
        #   26% focused 4-quadrant 2D diagonals (UL/UR/DL/DR) inside circular disk ||cmd|| <= 6.8
        #   12% uniform polar disk 2D combinations (||cmd|| <= 6.8)
        hold = u_mode < 0.12
        pure_x = (u_mode >= 0.12) & (u_mode < 0.40)
        pure_y = (u_mode >= 0.40) & (u_mode < 0.62)
        diag_focus = (u_mode >= 0.62) & (u_mode < 0.88)

        # Default: uniform polar disk (12% bucket)
        theta_uni = self._u(n, 0.0, 2.0 * math.pi)
        r_uni = self._u(n, 0.10 * amax, r_diag_max)
        ax_cmd = r_uni * torch.cos(theta_uni)
        ay_cmd = r_uni * torch.sin(theta_uni)

        # Focused 4-quadrant 2D diagonals (26%, exact 50/50 across all 4 diagonal quadrants)
        if diag_focus.any():
            sx = torch.where(torch.rand(n, device=dev, generator=self.gen) < 0.5, -1.0, 1.0)
            sy = torch.where(torch.rand(n, device=dev, generator=self.gen) < 0.5, -1.0, 1.0)
            phi = self._u(n, math.radians(22.5), math.radians(67.5))
            r_diag = self._u(n, 0.45 * amax, r_diag_max)
            ax_cmd = torch.where(diag_focus, sx * r_diag * torch.cos(phi), ax_cmd)
            ay_cmd = torch.where(diag_focus, sy * r_diag * torch.sin(phi), ay_cmd)

        # Pure lateral (28%, 50% full-range [0, amax] + 50% high-G [3.5, amax])
        sx_p = torch.where(torch.rand(n, device=dev, generator=self.gen) < 0.5, -1.0, 1.0)
        hi_x = torch.rand(n, device=dev, generator=self.gen) < 0.5
        mag_x = torch.where(hi_x, self._u(n, 3.5, amax), self._u(n, 0.0, amax))
        ax_cmd = torch.where(pure_x, sx_p * mag_x, ax_cmd)
        ay_cmd = torch.where(pure_x, torch.zeros_like(ay_cmd), ay_cmd)

        # Pure vertical (22%, 50% full-range [0, amax] + 50% high-G [3.5, amax], strict 50/50 up/down)
        sy_p = torch.where(torch.rand(n, device=dev, generator=self.gen) < 0.5, -1.0, 1.0)
        hi_y = torch.rand(n, device=dev, generator=self.gen) < 0.5
        mag_y = torch.where(hi_y, self._u(n, 3.5, amax), self._u(n, 0.0, amax))
        ax_cmd = torch.where(pure_y, torch.zeros_like(ax_cmd), ax_cmd)
        ay_cmd = torch.where(pure_y, sy_p * mag_y, ay_cmd)

        # Pure hold (12%)
        ax_cmd = torch.where(hold, torch.zeros_like(ax_cmd), ax_cmd)
        ay_cmd = torch.where(hold, torch.zeros_like(ay_cmd), ay_cmd)

        # Exact antithetic Left-Right mirror pairing to mathematically guarantee zero L/R gain drift!
        half = n // 2
        if half > 0:
            ax_cmd[half : 2 * half] = -ax_cmd[:half]
            ay_cmd[half : 2 * half] = ay_cmd[:half]

        self.cmd_accel_xy[env_ids] = torch.stack((ax_cmd, ay_cmd), dim=-1)
        # Switch command every 0.30s ~ 0.60s (15 ~ 30 control steps) so sustained max-G turns build fully
        self.cmd_timer_steps[env_ids] = torch.randint(15, 31, (n,), device=dev, generator=self.gen)

    @torch.no_grad()
    def reset_idx(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return
        super().reset_idx(env_ids)

        n = int(env_ids.numel())
        dev, dt = self.device, self.dtype
        cur = self.curriculum_level if self.domain_randomization else 0.0

        # High-altitude free flight covering the entire real airspeed & attitude envelope
        z0 = self._u(n, 12.0, 18.0)
        x0 = torch.zeros(n, device=dev, dtype=dt)
        y0 = torch.zeros(n, device=dev, dtype=dt)
        pitch0 = self._u(n, -35.0, 35.0)
        yaw0 = torch.zeros(n, device=dev, dtype=dt)
        roll0 = self._u(n, -20.0 * max(0.25, cur), 20.0 * max(0.25, cur))
        # Cover both low-speed Outpost mid/terminal (9.5~13.5 m/s, 40% weight) and Base/mid-high (13.5~19.5 m/s, 60%)
        spd_lo = self._u(n, 9.5, 13.5)
        spd_hi = self._u(n, 13.5, 19.5)
        spd0 = torch.where(torch.rand(n, device=dev, generator=self.gen) < 0.40, spd_lo, spd_hi)

        q0 = _ship_quat_batch_t(yaw0, pitch0, roll0, invert_180=self.invert_180)
        R0 = _quat_to_mat_t(q0)
        nose_dir = -R0[:, :, 2]

        self.x_com[env_ids] = torch.stack((x0, y0, z0), dim=-1)
        self.q_bw[env_ids] = q0
        self.v_com[env_ids] = nose_dir * spd0.unsqueeze(-1)
        self.omega_b[env_ids] = self.tip_off_rad_s[env_ids]
        self.rail_on[env_ids] = False
        self.last_true_accel_b[env_ids] = 0.0

        self._warp_reset_ids(env_ids)
        self._mjw.forward(self._warp_model, self._warp_data)

        self._sample_commands(env_ids)
        self.ep_ax_err_acc[env_ids] = 0.0
        self.ep_ay_err_acc[env_ids] = 0.0
        self.ep_roll_acc[env_ids] = 0.0
        f0 = self._build_actor_frame_subset(env_ids)
        self.obs_history[env_ids] = f0.unsqueeze(1).expand(n, self.obs_stack, self.obs_frame_dim)

    def _build_actor_frame_subset(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.stack((
            (self.last_gyro[ids, 0] / 5.0).clamp(-5.0, 5.0),
            (self.last_gyro[ids, 1] / 5.0).clamp(-5.0, 5.0),
            (self.last_gyro[ids, 2] / 5.0).clamp(-5.0, 5.0),
            (self.last_accel[ids, 0] / 10.0).clamp(-5.0, 5.0),
            (self.last_accel[ids, 1] / 10.0).clamp(-5.0, 5.0),
            (self.last_accel[ids, 2] / 10.0).clamp(-5.0, 5.0),
            self.last_g_body[ids, 0],
            self.last_g_body[ids, 1],
            self.last_g_body[ids, 2],
            self.prev_action[ids, 0],
            self.prev_action[ids, 1],
            self.prev_action[ids, 2],
            self.prev_action[ids, 3],
            (self.cmd_accel_xy[ids, 0] / self.cmd_accel_max).clamp(-1.5, 1.5),
            (self.cmd_accel_xy[ids, 1] / self.cmd_accel_max).clamp(-1.5, 1.5),
        ), dim=-1)

    def _build_obs(self) -> dict[str, torch.Tensor]:
        B = self.num_envs
        actor_obs = self.obs_history.reshape(B, self.actor_dim)
        R_bw = _quat_to_mat_t(self.q_bw)
        wind_now = self._wind_at(self.sim_time)
        v_air_b = torch.bmm(R_bw.transpose(1, 2), (self.v_com - wind_now).unsqueeze(-1)).squeeze(-1)
        aoa_deg = torch.atan2(-v_air_b[:, 1], (-v_air_b[:, 2]).clamp(min=1.0)) * (180.0 / math.pi)
        beta_deg = torch.atan2(v_air_b[:, 0], (-v_air_b[:, 2]).clamp(min=1.0)) * (180.0 / math.pi)
        priv = torch.cat((
            (self.omega_b / 5.0).clamp(-5.0, 5.0),                 # 3
            (self.last_true_accel_b[:, :2] / 10.0).clamp(-5.0, 5.0),  # 2
            (v_air_b / 20.0).clamp(-3.0, 3.0),                     # 3
            (self.servo_actual_deg / 60.0).clamp(-1.5, 1.5),       # 4
            (aoa_deg / 20.0).clamp(-3.0, 3.0).unsqueeze(-1),       # 1
            (beta_deg / 20.0).clamp(-3.0, 3.0).unsqueeze(-1),      # 1
        ), dim=-1)
        critic_obs = torch.cat((actor_obs, priv), dim=-1)
        return {"actor": actor_obs, "critic": critic_obs}

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, Any]]:
        B = self.num_envs
        dev, dt_t = self.device, self.dtype
        b_idx = self.b_idx

        act = actions.to(device=dev, dtype=dt_t).clamp(-1.0, 1.0)

        # Schedule downlink command through exact real UART delay/jitter/drop ring
        jit = (2.0 * torch.rand(B, device=dev, dtype=dt_t, generator=self.gen) - 1.0) * self.cmd_jitter_ms
        del_ms = torch.round((self.cmd_delay_ms + jit).clamp(min=0.0) / self.dt_ms).long().clamp(0, self.cmd_ring_len - 1)
        c_slot = (self.step_ms + del_ms) % self.cmd_ring_len
        drop = torch.rand(B, device=dev, dtype=dt_t, generator=self.gen) < self.cmd_drop_prob
        corrupt = torch.rand(B, device=dev, dtype=dt_t, generator=self.gen) < self.cmd_corrupt_prob
        accept = (~drop) & (~corrupt)
        self.cmd_ring_act[b_idx, c_slot] = torch.where(accept[:, None], act, self.cmd_ring_act[b_idx, c_slot])
        self.cmd_ring_valid[b_idx, c_slot] = self.cmd_ring_valid[b_idx, c_slot] | accept

        alive = torch.ones(B, device=dev, dtype=torch.bool)
        use_wp_sub = self._warp_substep_kernels is not None
        accel_acc = torch.zeros((B, 3), device=dev, dtype=dt_t)
        for _ in range(self.n_substeps):
            if use_wp_sub:
                fin_ctrl_rad = self._warp_substep_kernels.step_servo(alive)
            else:
                fin_ctrl_rad = self._substep_servo_1ms(alive)
            accel_b_true = self._warp_physics_substep(fin_ctrl_rad, alive)
            accel_acc = accel_acc + accel_b_true
            self.sim_time = self.sim_time + self.dt
            self.step_ms = self.step_ms + 1
            if use_wp_sub:
                self._warp_substep_kernels.step_sensors(alive, accel_b_true)
            else:
                self._substep_sensors_1ms(alive, accel_b_true)

        # Average true body-frame aerodynamic specific force over the 20ms control step
        accel_mean = accel_acc / float(self.n_substeps)
        self.last_true_accel_b = accel_mean

        err_ax = (accel_mean[:, 0] - self.cmd_accel_xy[:, 0]).abs()
        err_ay = (accel_mean[:, 1] - self.cmd_accel_xy[:, 1]).abs()
        err_r = self.omega_b[:, 2].abs()

        # v4-Max Symmetric High-Authority 8-Dir Tracking (exact v2 roll sweet-spot + high-G cardinal & 8-dir mastery):
        r_ax = 2.75 * torch.exp(-((err_ax / 1.80) ** 2)) - 0.42 * err_ax.clamp(max=12.0)
        r_ay = 2.65 * torch.exp(-((err_ay / 1.80) ** 2)) - 0.40 * err_ay.clamp(max=12.0)
        # Proven v2 roll balance (0.85 / 0.30) -> keeps roll ~18 deg/s while unlocking 2.70+ max lateral G
        r_roll = 0.85 * torch.exp(-((err_r / 0.30) ** 2)) - 0.14 * err_r.clamp(max=4.0) - 0.15 * (self.last_g_body[:, 0] ** 2)

        da2 = ((act - self.prev_action) ** 2).sum(dim=-1)
        a2 = (act ** 2).sum(dim=-1)
        r_smooth = -0.009 * da2 - 0.0004 * a2

        R_end = _quat_to_mat_t(self.q_bw)
        wind_end = self._wind_at(self.sim_time)
        v_air_b = torch.bmm(R_end.transpose(1, 2), (self.v_com - wind_end).unsqueeze(-1)).squeeze(-1)
        aoa_deg = torch.atan2(-v_air_b[:, 1], (-v_air_b[:, 2]).clamp(min=1.0)).abs() * (180.0 / math.pi)
        beta_deg = torch.atan2(v_air_b[:, 0], (-v_air_b[:, 2]).clamp(min=1.0)).abs() * (180.0 / math.pi)
        total_ang = torch.hypot(aoa_deg, beta_deg)
        r_stall = -0.022 * (total_ang - 31.0).clamp(min=0.0)

        nonfinite = (
            (~torch.isfinite(self.x_com).all(dim=-1))
            | (~torch.isfinite(self.v_com).all(dim=-1))
            | (~torch.isfinite(self.omega_b).all(dim=-1))
            | (~torch.isfinite(self.q_bw).all(dim=-1))
            | (~torch.isfinite(accel_mean).all(dim=-1))
        )
        tumbled = nonfinite | (self.omega_b.norm(dim=-1) > 12.0) | (self.v_com.norm(dim=-1) < 3.0)
        hit_low = self.x_com[:, 2] < 1.5
        terminated = tumbled | hit_low
        truncated = (~terminated) & (self.sim_time >= self.max_flight_s)
        dones = terminated | truncated

        rewards = r_ax + r_ay + r_roll + r_smooth + r_stall
        rewards = torch.where(tumbled, rewards - 5.0, rewards)
        rewards = torch.where(nonfinite, torch.full_like(rewards, -5.0), rewards)
        rewards = torch.nan_to_num(rewards, nan=-5.0, posinf=0.0, neginf=-5.0)

        self.prev_action = act
        self.ep_rew_acc = self.ep_rew_acc + rewards
        self.ep_len_acc = self.ep_len_acc + 1
        self.ep_ax_err_acc = self.ep_ax_err_acc + err_ax
        self.ep_ay_err_acc = self.ep_ay_err_acc + err_ay
        self.ep_roll_acc = self.ep_roll_acc + err_r

        self.cmd_timer_steps = self.cmd_timer_steps - 1
        switch_mask = (self.cmd_timer_steps <= 0) & (~dones)
        if switch_mask.any():
            self._sample_commands(torch.nonzero(switch_mask, as_tuple=False).squeeze(-1))

        new_frame = self._build_actor_frame_subset(b_idx)
        self.obs_history = torch.cat((self.obs_history[:, 1:, :], new_frame.unsqueeze(1)), dim=1)

        info: dict[str, Any] = {}
        if dones.any():
            d_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            lens = self.ep_len_acc[d_ids].to(dt_t).clamp(min=1.0)
            info["finished_count"] = int(d_ids.numel())
            info["ep_rewards"] = self.ep_rew_acc[d_ids].detach().cpu().numpy()
            info["ep_lengths"] = self.ep_len_acc[d_ids].detach().cpu().numpy()
            info["ep_ax_err_ms2"] = (self.ep_ax_err_acc[d_ids] / lens).detach().cpu().numpy()
            info["ep_ay_err_ms2"] = (self.ep_ay_err_acc[d_ids] / lens).detach().cpu().numpy()
            info["ep_roll_dps"] = (self.ep_roll_acc[d_ids] / lens * (180.0 / math.pi)).detach().cpu().numpy()
            if truncated.any():
                obs_after = self._build_obs()
                t_ids = torch.nonzero(truncated, as_tuple=False).squeeze(-1)
                info["trunc_ids"] = t_ids
                info["trunc_critic_obs"] = obs_after["critic"][t_ids].clone()
            self.reset_idx(d_ids)

        return self._build_obs(), rewards, dones, info
