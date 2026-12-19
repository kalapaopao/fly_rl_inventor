"""Stage 2 Hierarchical Outer-Loop Visual Guidance Wrapper on MuJoCo Warp GPU.

Freezes a trained Stage 1 Inner-Loop Overload Controller (best_inner_loop.pt) inside
the full-mission GpuDartVecEnv (launch rail + base + 13.6x12.4cm top plate + 80Hz green
beacon vision + UART delay + full DR).

Outer-Loop Action Space: ONLY 2D!
  outer_act = [a_x_cmd_norm (left/right overload), a_y_cmd_norm (up/down lift overload)] in [-1, 1]^2
The frozen Stage 1 inner loop converts outer_act + 6-frame onboard IMU into 4-fin commands,
handling roll stabilization, bank recovery, servo lag, and wing-twist compensation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from gpu_dart_env import GpuDartVecEnv


class FrozenInnerLoopController(nn.Module):
    """Lightweight frozen GPU module for Stage 1 overload inner-loop inference."""

    def __init__(self, ckpt_path: str | Path, device: str | torch.device = "cuda"):
        super().__init__()
        ckpt = torch.load(str(ckpt_path), map_location=device)
        self.obs_stack = int(ckpt["obs_stack"])
        self.obs_frame_dim = int(ckpt["obs_frame_dim"])
        self.actor_dim = int(ckpt["actor_dim"])
        self.cmd_accel_max = float(ckpt.get("cmd_accel_max", 3.5))

        self.policy_net = nn.Sequential(
            nn.Linear(self.actor_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        ).to(device)
        self.action_net = nn.Linear(128, 4).to(device)
        self.policy_net.load_state_dict(ckpt["policy_net_state_dict"])
        self.action_net.load_state_dict(ckpt["action_net_state_dict"])
        self.register_buffer("actor_mean", ckpt["actor_mean"].to(device=device, dtype=torch.float32))
        self.register_buffer("actor_std", torch.sqrt(ckpt["actor_var"].to(device=device, dtype=torch.float32) + 1e-8))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, inner_obs_flat: torch.Tensor) -> torch.Tensor:
        norm = torch.clamp((inner_obs_flat - self.actor_mean) / self.actor_std, -10.0, 10.0)
        return torch.clamp(self.action_net(self.policy_net(norm)), -1.0, 1.0)


class OuterLoopGuidedEnv:
    """Wraps GpuDartVecEnv with a frozen Stage 1 inner-loop controller (2D action space)."""

    def __init__(
        self,
        inner_ckpt_path: str | Path,
        num_envs: int = 4096,
        device: str = "cuda",
        curriculum_level: float = 0.0,
        use_rail: bool = True,
        domain_randomization: bool = True,
        seed: int = 42,
        scene_bundle: dict | None = None,
        outer_obs_stack: int = 10,
    ):
        self.device = torch.device(device)
        self.inner = FrozenInnerLoopController(inner_ckpt_path, device=self.device)
        self.env = GpuDartVecEnv(
            num_envs=num_envs,
            device=str(self.device),
            control_hz=50.0,
            physics_dt=0.001,
            max_flight_s=3.5,
            curriculum_level=curriculum_level,
            use_rail=use_rail,
            domain_randomization=domain_randomization,
            seed=seed,
            scene_bundle=scene_bundle,
            backend="warp",
            warp_nconmax=32,
            warp_njmax=64,
            obs_stack=outer_obs_stack,
        )
        self.num_envs = self.env.num_envs
        self.actor_dim = self.env.actor_dim
        self.critic_dim = self.env.critic_dim
        self.action_dim = 2
        self.inner_history = torch.zeros(
            (self.num_envs, self.inner.obs_stack, self.inner.obs_frame_dim),
            device=self.device,
            dtype=torch.float32,
        )
        self.last_outer_cmd = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)

    def set_curriculum(self, level: float):
        self.env.set_curriculum_level(level)

    def _make_inner_frame(self, ids: torch.Tensor, cmd_norm: torch.Tensor) -> torch.Tensor:
        e = self.env
        return torch.stack((
            (e.last_gyro[ids, 0] / 5.0).clamp(-5.0, 5.0),
            (e.last_gyro[ids, 1] / 5.0).clamp(-5.0, 5.0),
            (e.last_gyro[ids, 2] / 5.0).clamp(-5.0, 5.0),
            (e.last_accel[ids, 0] / 10.0).clamp(-5.0, 5.0),
            (e.last_accel[ids, 1] / 10.0).clamp(-5.0, 5.0),
            (e.last_accel[ids, 2] / 10.0).clamp(-5.0, 5.0),
            e.last_g_body[ids, 0],
            e.last_g_body[ids, 1],
            e.last_g_body[ids, 2],
            e.prev_action[ids, 0],
            e.prev_action[ids, 1],
            e.prev_action[ids, 2],
            e.prev_action[ids, 3],
            cmd_norm[:, 0].clamp(-1.0, 1.0),
            cmd_norm[:, 1].clamp(-1.0, 1.0),
        ), dim=-1)

    @torch.no_grad()
    def reset_all(self) -> dict[str, torch.Tensor]:
        obs = self.env.reset_all()
        self.last_outer_cmd.zero_()
        f0 = self._make_inner_frame(self.env.b_idx, self.last_outer_cmd)
        self.inner_history[:] = f0.unsqueeze(1).expand(self.num_envs, self.inner.obs_stack, self.inner.obs_frame_dim)
        return obs

    @torch.no_grad()
    def reset_idx(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return
        self.env.reset_idx(env_ids)
        self.last_outer_cmd[env_ids] = 0.0
        f0 = self._make_inner_frame(env_ids, self.last_outer_cmd[env_ids])
        self.inner_history[env_ids] = f0.unsqueeze(1).expand(env_ids.numel(), self.inner.obs_stack, self.inner.obs_frame_dim)

    @torch.no_grad()
    def step(self, outer_actions: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, Any]]:
        cmd_norm = outer_actions.to(device=self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        # Zero outer command while on launch rail
        cmd_norm = torch.where(self.env.rail_on[:, None], torch.zeros_like(cmd_norm), cmd_norm)
        self.last_outer_cmd = cmd_norm

        # Inject current outer command into inner-loop observation & query frozen Stage 1 controller
        cur_frame = self._make_inner_frame(self.env.b_idx, cmd_norm)
        inner_in = torch.cat((self.inner_history[:, 1:, :], cur_frame.unsqueeze(1)), dim=1)
        fin_act = self.inner(inner_in.reshape(self.num_envs, self.inner.actor_dim))
        fin_act = torch.where(self.env.rail_on[:, None], torch.zeros_like(fin_act), fin_act)

        obs, rew, dones, info = self.env.step(fin_act)

        # Commit updated inner-loop history (reset finished worlds)
        self.inner_history = inner_in
        if dones.any():
            d_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            self.last_outer_cmd[d_ids] = 0.0
            f0 = self._make_inner_frame(d_ids, self.last_outer_cmd[d_ids])
            self.inner_history[d_ids] = f0.unsqueeze(1).expand(d_ids.numel(), self.inner.obs_stack, self.inner.obs_frame_dim)
        return obs, rew, dones, info
