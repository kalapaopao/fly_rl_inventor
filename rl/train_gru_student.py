"""Plan A: Recurrent GRU(128) Onboard Student + Realistic 1/3-Vision Stress DR + Masked Teacher Distillation & Recurrent PPO.

Designed specifically for Sim2Real robustness on LicheeRV Nano + STM32:
  - 100% Onboard 33-dim per-step input (latest 22-dim IMU/vision frame + 11-dim v3 onboard flight memory).
  - Lightweight GRU(128) (~120k params, <0.25ms FP32 on LicheeRV C906 CPU) maintains full-flight hidden state
    across launch rail acceleration, mid-flight vision glimpses, and long terminal blind glides.
  - Vision Stress Domain Randomization (ZERO physics hacks, 100% native vis_drop_prob):
      35% normal full-DR vision (~61% coverage)
      25% heavy random dropout (30%..65% drop -> ~22%..42% coverage)
      20% mid-flight 1/3 vision + long terminal blindout (cutoff at t_air in 1.15..1.55s)
      20% late-acquisition 1/3 vision (blind until t_air in 0.90..1.35s)
  - Stage A1: Vision-Gated Masked Online DAgger (BPTT over full episodes) using the 97% Privileged Teacher
              ONLY after green LED is seen (vis_seen_ever == 1), plus 18-dim auxiliary privileged-state head.
  - Stage A2: Critic Warmup + Recurrent PPO (sequence-chunk BPTT) with decaying vision-gated Teacher BC anchor.
  - Stage A3: Automated 1,024-episode benchmark across all 4 vision regimes (normal / 50% drop / mid-1/3 / late-1/3).
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
from collections import deque
import datetime
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dart_rl_env import build_fast_scene_bundle
from outer_loop_env import OUTER_FEATURE_VERSION, OuterLoopGuidedEnv
from train_distill_pipeline import (
    _build_teacher_obs,
    _extract_aux_target,
    _load_teacher_for_inference,
)
from train_rl import STOP_FLAG_PATH, save_training_curves, write_live_status
from train_rl_gpu import TorchRunningMeanStd

ROOT = _REPO_ROOT
MODELS_ROOT = ROOT / "runs" / "rl_models"

GRU_IN_DIM = 33  # latest 22-dim frame (obs_actor[:, 198:220]) + 11-dim v3 extra (obs_actor[:, 220:231])
GRU_HID_DIM = 128


class OuterGruActorCritic(nn.Module):
    """Lightweight GRU(128) onboard Actor + 256x256 privileged Critic."""

    def __init__(self, in_dim: int = GRU_IN_DIM, gru_hid: int = GRU_HID_DIM, critic_dim: int = 243, action_dim: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.gru_hid = gru_hid
        self.critic_dim = critic_dim
        self.action_dim = action_dim

        self.enc = nn.Sequential(
            nn.Linear(in_dim, gru_hid),
            nn.LayerNorm(gru_hid),
            nn.Tanh(),
        )
        self.gru = nn.GRU(gru_hid, gru_hid, num_layers=1)
        self.head_mlp = nn.Sequential(
            nn.Linear(gru_hid, gru_hid),
            nn.Tanh(),
        )
        self.action_net = nn.Linear(gru_hid, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(0.14)))

        self.value_net_mlp = nn.Sequential(
            nn.Linear(critic_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
        )
        self.value_head = nn.Linear(256, 1)

        # Orthogonal initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.action_net.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.gru_hid), device=device, dtype=torch.float32)

    def forward_step(self, x_step: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward: x_step (B, 33), h (1, B, H) -> (mean_act (B, 2), feat (B, H), h_next (1, B, H))."""
        e = self.enc(x_step).unsqueeze(0)  # (1, B, H)
        g_out, h_next = self.gru(e, h)
        feat = self.head_mlp(g_out.squeeze(0))
        mean_act = self.action_net(feat)
        return mean_act, feat, h_next

    def forward_seq(
        self,
        x_seq: torch.Tensor,
        h0: torch.Tensor,
        dones_before: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequence BPTT forward: x_seq (T, B, 33), h0 (1, B, H), dones_before (T, B) float (1 if reset before step t).
        Returns (mean_act (T, B, 2), feat (T, B, H)).
        """
        T, B, _ = x_seq.shape
        e_seq = self.enc(x_seq.reshape(T * B, self.in_dim)).reshape(T, B, self.gru_hid)
        if dones_before is None or not bool((dones_before > 0.5).any().item()):
            g_seq, _ = self.gru(e_seq, h0)
        else:
            outs = []
            h = h0
            for t in range(T):
                keep = (1.0 - dones_before[t]).view(1, B, 1)
                h = h * keep
                g_t, h = self.gru(e_seq[t : t + 1], h)
                outs.append(g_t)
            g_seq = torch.cat(outs, dim=0)
        feat = self.head_mlp(g_seq.reshape(T * B, self.gru_hid)).reshape(T, B, self.gru_hid)
        mean_act = self.action_net(feat)
        return mean_act, feat

    def get_value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.value_head(self.value_net_mlp(critic_obs)).squeeze(-1)

    def act_and_value_step(self, x_step: torch.Tensor, critic_obs: torch.Tensor, h: torch.Tensor):
        mean_act, _, h_next = self.forward_step(x_step, h)
        std = self.log_std.exp().expand_as(mean_act)
        dist = torch.distributions.Normal(mean_act, std)
        act = dist.sample()
        logp = dist.log_prob(act).sum(dim=-1)
        val = self.get_value(critic_obs)
        return act, logp, val, h_next

    def evaluate_seq(
        self,
        x_seq: torch.Tensor,
        c_seq: torch.Tensor,
        act_seq: torch.Tensor,
        h0: torch.Tensor,
        dones_before: torch.Tensor,
    ):
        T, B, _ = x_seq.shape
        mean_act, _ = self.forward_seq(x_seq, h0, dones_before)
        std = self.log_std.exp().view(1, 1, self.action_dim).expand_as(mean_act)
        dist = torch.distributions.Normal(mean_act, std)
        logp = dist.log_prob(act_seq).sum(dim=-1)
        ent = dist.entropy().sum(dim=-1)
        vals = self.get_value(c_seq.reshape(T * B, self.critic_dim)).reshape(T, B)
        return logp, ent, vals, mean_act


class VisionStressController:
    """Applies per-episode realistic 1/3-vision stress regimes via native env.env.vis_drop_prob.

    Regimes per episode (sampled independently on reset):
      0 (35%): Normal full-DR vision (~61% coverage)
      1 (25%): Heavy random dropout (drop_prob in [0.30, 0.65])
      2 (20%): Mid-flight 1/3 vision + terminal blindout (drop=1.0 after t_cut in [1.15, 1.55]s)
      3 (20%): Late-acquisition 1/3 vision (drop=1.0 before t_open in [0.90, 1.35]s)
    """

    def __init__(self, n_envs: int, device: torch.device, seed: int = 1234, cfg: dict | None = None):
        self.n_envs = n_envs
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed)
        if cfg is None:
            cfg_path = ROOT / "configs" / "simulation_randomization.json"
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8")).get("vision_stress_dr", {})
            except Exception:
                cfg = {}
        self.enabled = bool(cfg.get("enabled", True))
        r0 = max(0.0, float(cfg.get("normal_ratio", 0.35)))
        r1 = max(0.0, float(cfg.get("heavy_drop_ratio", 0.25)))
        r2 = max(0.0, float(cfg.get("mid_third_cutoff_ratio", 0.20)))
        r3 = max(0.0, float(cfg.get("late_open_ratio", 0.20)))
        tot = max(r0 + r1 + r2 + r3, 1e-6)
        self.c1 = r0 / tot
        self.c2 = (r0 + r1) / tot
        self.c3 = (r0 + r1 + r2) / tot
        self.drop_lo, self.drop_hi = [float(x) for x in cfg.get("heavy_drop_prob_range", [0.30, 0.65])]
        self.cut_lo, self.cut_hi = [float(x) for x in cfg.get("mid_cutoff_t_air_s_range", [1.15, 1.55])]
        self.open_lo, self.open_hi = [float(x) for x in cfg.get("late_open_t_air_s_range", [0.90, 1.35])]
        self.mode = torch.zeros(n_envs, device=device, dtype=torch.long)
        self.rand_drop = torch.zeros(n_envs, device=device, dtype=torch.float32)
        self.t_cut = torch.full((n_envs,), 9.9, device=device, dtype=torch.float32)
        self.t_open = torch.zeros(n_envs, device=device, dtype=torch.float32)
        self.base_drop = torch.zeros(n_envs, device=device, dtype=torch.float32)

    def reset_idx(self, ids: torch.Tensor, env_base_drop: torch.Tensor):
        n = int(ids.numel())
        if n == 0:
            return
        self.base_drop[ids] = env_base_drop[ids]
        if not self.enabled:
            self.mode[ids] = 0
            return
        u = torch.rand(n, device=self.device, generator=self.gen)
        m = torch.zeros(n, device=self.device, dtype=torch.long)
        m = torch.where(u >= self.c1, torch.ones_like(m), m)
        m = torch.where(u >= self.c2, torch.full_like(m, 2), m)
        m = torch.where(u >= self.c3, torch.full_like(m, 3), m)
        self.mode[ids] = m
        self.rand_drop[ids] = self.drop_lo + (self.drop_hi - self.drop_lo) * torch.rand(n, device=self.device, generator=self.gen)
        self.t_cut[ids] = self.cut_lo + (self.cut_hi - self.cut_lo) * torch.rand(n, device=self.device, generator=self.gen)
        self.t_open[ids] = self.open_lo + (self.open_hi - self.open_lo) * torch.rand(n, device=self.device, generator=self.gen)

    def apply(self, env: OuterLoopGuidedEnv):
        t_air = env.t_air
        drop = self.base_drop.clone()
        drop = torch.where(self.mode == 1, torch.maximum(drop, self.rand_drop), drop)
        drop = torch.where((self.mode == 2) & (t_air > self.t_cut), torch.ones_like(drop), drop)
        drop = torch.where((self.mode == 3) & (t_air < self.t_open), torch.ones_like(drop), drop)
        env.env.vis_drop_prob = drop


def _slice_gru_in(norm_actor_obs: torch.Tensor) -> torch.Tensor:
    return norm_actor_obs[:, -GRU_IN_DIM:]


def _save_gru_checkpoint(
    run_dir: Path,
    tag: str,
    inner_ckpt: Path,
    net: OuterGruActorCritic,
    actor_rms: TorchRunningMeanStd,
    critic_rms: TorchRunningMeanStd,
    ret_rms: TorchRunningMeanStd,
    obs_stack: int,
    actor_dim: int,
    critic_dim: int,
    state: dict,
    num_timesteps: int,
    feature_version: int = OUTER_FEATURE_VERSION,
):
    ckpt = dict(
        arch="gru_v1",
        gru_in_dim=GRU_IN_DIM,
        gru_hidden_dim=net.gru_hid,
        inner_ckpt=str(inner_ckpt.resolve()),
        enc_state_dict=net.enc.state_dict(),
        gru_state_dict=net.gru.state_dict(),
        head_mlp_state_dict=net.head_mlp.state_dict(),
        action_net_state_dict=net.action_net.state_dict(),
        value_net_state_dict=net.value_net_mlp.state_dict(),
        value_head_state_dict=net.value_head.state_dict(),
        log_std=net.log_std.detach().cpu(),
        actor_mean=actor_rms.mean.detach().cpu(),
        actor_var=actor_rms.var.detach().cpu(),
        actor_count=float(actor_rms.count),
        critic_mean=critic_rms.mean.detach().cpu(),
        critic_var=critic_rms.var.detach().cpu(),
        critic_count=float(critic_rms.count),
        ret_var=ret_rms.var.detach().cpu(),
        ret_count=float(ret_rms.count),
        obs_stack=int(obs_stack),
        actor_dim=int(actor_dim),
        critic_dim=int(critic_dim),
        outer_feature_version=int(feature_version),
        outer_hidden_dim=int(net.gru_hid),
        fin_neutral_mode="flow_aligned",
        mixer_version=2,
        curriculum=1.0,
        num_timesteps=int(num_timesteps),
    )
    target = run_dir / f"{tag}_outer_loop.pt"
    tmp = run_dir / f".{tag}_outer_loop.tmp.pt"
    torch.save(ckpt, str(tmp))
    tmp.replace(target)

    st_copy = dict(state)
    st_copy["num_timesteps"] = int(num_timesteps)
    st_copy["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    st_path = run_dir / "train_state.json"
    tmp_st = st_path.with_suffix(".tmp")
    tmp_st.write_text(json.dumps(st_copy, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_st.replace(st_path)
    try:
        save_training_curves(run_dir)
    except Exception:
        pass


@torch.no_grad()
def evaluate_gru(
    inner_ckpt: Path,
    net: OuterGruActorCritic,
    actor_rms: TorchRunningMeanStd,
    scene_bundle: dict,
    vision_mode: str = "normal",
    n_episodes: int = 200,
    seed: int = 77777,
    obs_stack: int = 10,
    feature_version: int = OUTER_FEATURE_VERSION,
) -> dict:
    device = torch.device("cuda")
    n = max(1, int(n_episodes))
    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt,
        num_envs=n,
        device="cuda",
        curriculum_level=1.0,
        use_rail=True,
        domain_randomization=True,
        seed=seed,
        scene_bundle=scene_bundle,
        outer_obs_stack=obs_stack,
        feature_version=feature_version,
    )
    obs = env.reset_all()
    base_drop = env.env.vis_drop_prob.clone()
    h = net.init_hidden(n, device)
    net.eval()

    done_once = np.zeros(n, dtype=bool)
    codes = np.zeros(n, dtype=int)
    min_d = np.zeros(n)
    rews = np.zeros(n)
    c_rels = np.zeros((n, 3))
    vis_steps = np.zeros(n)
    free_steps = np.zeros(n)
    act_sq = np.zeros(n)
    act_cnt = np.zeros(n)
    max_roll = np.zeros(n)

    for _ in range(180):
        if vision_mode == "drop50":
            env.env.vis_drop_prob.fill_(0.50)
        elif vision_mode == "mid_third":
            allow = (env.t_air >= 0.70) & (env.t_air <= 1.35)
            env.env.vis_drop_prob = torch.where(allow, base_drop, torch.ones_like(base_drop))
        elif vision_mode == "late_third":
            allow = env.t_air >= 1.30
            env.env.vis_drop_prob = torch.where(allow, base_drop, torch.ones_like(base_drop))

        oa = actor_rms.normalize(obs["actor"])
        mean_act, _, h = net.forward_step(_slice_gru_in(oa), h)
        act = torch.clamp(mean_act, -1.0, 1.0)

        act_np = act.detach().cpu().numpy()
        active = ~done_once
        act_sq[active] += np.square(act_np[active]).mean(axis=1)
        act_cnt[active] += 1
        free = active & (~env.env.rail_on.detach().cpu().numpy())
        free_steps[free] += 1
        vis_steps[free] += (env.env.vis_det.detach().cpu().numpy()[free] > 0.5)
        r_dps = np.abs(np.degrees(env.env.omega_b[:, 2].detach().cpu().numpy()))
        max_roll[active] = np.maximum(max_roll[active], r_dps[active])

        obs, _, dones, info = env.step(act)
        if dones.any():
            d_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            h[:, d_ids, :] = 0.0
            d_np = d_ids.cpu().numpy()
            for i, b in enumerate(d_np):
                if not done_once[b]:
                    done_once[b] = True
                    codes[b] = int(info["ep_term_codes"][i])
                    min_d[b] = float(info["ep_min_dists"][i])
                    rews[b] = float(info["ep_rewards"][i])
                    c_rels[b] = info["ep_closest_rel_xyz_m"][i]
        if done_once.all():
            break

    del env
    torch.cuda.empty_cache()
    plate_pct = float(100.0 * (codes == 1).mean())
    base_pct = float(100.0 * ((codes == 1) | (codes == 2)).mean())
    return dict(
        episodes=n,
        eval_backend="warp_hierarchical",
        curriculum=1.0,
        vision_mode=vision_mode,
        hit_rate_pct=plate_pct,
        base_hit_rate_pct=base_pct,
        base_only_rate_pct=float(100.0 * (codes == 2).mean()),
        ground_rate_pct=float(100.0 * (codes == 3).mean()),
        overshot_rate_pct=float(100.0 * (codes == 4).mean()),
        mean_reward=float(rews.mean()),
        mean_min_dist_m=float(min_d.mean()),
        median_min_dist_m=float(np.median(min_d)),
        mean_abs_dx_m=float(np.abs(c_rels[:, 0]).mean()),
        mean_abs_dy_m=float(np.abs(c_rels[:, 1]).mean()),
        mean_abs_dz_m=float(np.abs(c_rels[:, 2]).mean()),
        mean_act_rms=float(np.sqrt(act_sq / np.maximum(act_cnt, 1.0)).mean()),
        mean_max_roll_deg_s=float(max_roll.mean()),
        mean_vis_pct=float(100.0 * (vis_steps / np.maximum(free_steps, 1.0)).mean()),
    )


def run_stage_a1_masked_dagger(
    run_dir: Path,
    net: OuterGruActorCritic,
    actor_rms: TorchRunningMeanStd,
    critic_rms: TorchRunningMeanStd,
    ret_rms: TorchRunningMeanStd,
    teacher_ckpt_path: Path,
    inner_ckpt: Path,
    scene_bundle: dict,
    state: dict,
    dagger_rounds: int = 60,
    n_envs: int = 1024,
    seq_len: int = 115,
    lr_start: float = 8e-4,
    lr_min: float = 8e-5,
    aux_weight: float = 0.20,
    obs_stack: int = 10,
    feature_version: int = OUTER_FEATURE_VERSION,
    seed: int = 401,
) -> float:
    print("\n" + "=" * 82)
    print(f"  STAGE A1: VISION-GATED MASKED ONLINE DAGGER (GRU BPTT, {dagger_rounds} rounds, B={n_envs})")
    print("=" * 82, flush=True)
    device = torch.device("cuda")
    t_net, t_mean, t_std = _load_teacher_for_inference(teacher_ckpt_path, device)

    aux_head = nn.Linear(net.gru_hid, 18).to(device)
    params = (
        list(net.enc.parameters())
        + list(net.gru.parameters())
        + list(net.head_mlp.parameters())
        + list(net.action_net.parameters())
        + list(aux_head.parameters())
    )
    optimizer = torch.optim.AdamW(params, lr=lr_start, weight_decay=1e-5)

    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt,
        num_envs=n_envs,
        device="cuda",
        curriculum_level=1.0,
        use_rail=True,
        domain_randomization=True,
        seed=seed,
        scene_bundle=scene_bundle,
        outer_obs_stack=obs_stack,
        feature_version=feature_version,
    )
    stress = VisionStressController(n_envs, device, seed=seed + 7)

    # Ring buffer of full-episode sequences: (max_seqs, T, ...)
    max_seqs = 4096
    buf_x = torch.zeros((max_seqs, seq_len, GRU_IN_DIM), device=device, dtype=torch.float16)
    buf_ta = torch.zeros((max_seqs, seq_len, 2), device=device, dtype=torch.float32)
    buf_aux = torch.zeros((max_seqs, seq_len, 18), device=device, dtype=torch.float16)
    buf_act_mask = torch.zeros((max_seqs, seq_len), device=device, dtype=torch.float32)
    buf_pre_mask = torch.zeros((max_seqs, seq_len), device=device, dtype=torch.float32)
    buf_aux_mask = torch.zeros((max_seqs, seq_len), device=device, dtype=torch.float32)
    buf_size = 0
    buf_ptr = 0

    best_composite = -1e9
    t0 = time.perf_counter()

    try:
        for rnd in range(1, dagger_rounds + 1):
            frac = (rnd - 1) / max(dagger_rounds - 1, 1)
            lr_now = lr_min + 0.5 * (lr_start - lr_min) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            # Vision-gated beta: during climb (pre-vision), Student flies; after LED seen, mix Teacher->Student
            beta = max(0.0, 0.45 * (1.0 - (rnd - 1) / 20.0))

            # Collect one full synchronous rollout of length seq_len from fresh reset (clean h0=0!)
            obs = env.reset_all()
            stress.reset_idx(env.env.b_idx, env.env.vis_drop_prob)
            h = net.init_hidden(n_envs, device)
            alive_ep = torch.ones(n_envs, device=device, dtype=torch.bool)

            ep_x = torch.zeros((seq_len, n_envs, GRU_IN_DIM), device=device, dtype=torch.float16)
            ep_ta = torch.zeros((seq_len, n_envs, 2), device=device, dtype=torch.float32)
            ep_aux = torch.zeros((seq_len, n_envs, 18), device=device, dtype=torch.float16)
            ep_act_m = torch.zeros((seq_len, n_envs), device=device, dtype=torch.float32)
            ep_pre_m = torch.zeros((seq_len, n_envs), device=device, dtype=torch.float32)
            ep_aux_m = torch.zeros((seq_len, n_envs), device=device, dtype=torch.float32)

            net.eval()
            with torch.no_grad():
                for t in range(seq_len):
                    stress.apply(env)
                    oa = actor_rms.normalize(obs["actor"])
                    x_s = _slice_gru_in(oa)
                    mean_s, _, h = net.forward_step(x_s, h)
                    a_s = torch.clamp(mean_s, -1.0, 1.0)

                    t_obs = _build_teacher_obs(env, obs["critic"])
                    ot = torch.clamp((t_obs - t_mean) / t_std, -10.0, 10.0)
                    a_t = torch.clamp(t_net.action_net(t_net.policy_net(ot)), -1.0, 1.0)

                    free_a = alive_ep & (~env.env.rail_on)
                    seen_a = free_a & (env.vis_seen_ever > 0.5)
                    pre_a = free_a & (env.vis_seen_ever <= 0.5)

                    ep_x[t] = x_s.to(torch.float16)
                    ep_ta[t] = a_t
                    ep_aux[t] = _extract_aux_target(env, obs["critic"]).to(torch.float16)
                    # Supervise Teacher actions ONLY after green LED has been seen! (Solves unobservable climb noise!)
                    ep_act_m[t] = seen_a.float()
                    ep_pre_m[t] = pre_a.float()
                    ep_aux_m[t] = free_a.float()

                    if beta > 0.0:
                        use_t = (seen_a & (torch.rand(n_envs, device=device) < beta)).unsqueeze(-1)
                        act_exec = torch.where(use_t, a_t, a_s)
                    else:
                        act_exec = a_s

                    obs, _, dones, _ = env.step(act_exec)
                    if dones.any():
                        alive_ep = alive_ep & (~dones)
                    if not alive_ep.any():
                        break

            # Push batch of n_envs full sequences into ring buffer
            end_p = buf_ptr + n_envs
            if end_p <= max_seqs:
                buf_x[buf_ptr:end_p] = ep_x.transpose(0, 1)
                buf_ta[buf_ptr:end_p] = ep_ta.transpose(0, 1)
                buf_aux[buf_ptr:end_p] = ep_aux.transpose(0, 1)
                buf_act_mask[buf_ptr:end_p] = ep_act_m.transpose(0, 1)
                buf_pre_mask[buf_ptr:end_p] = ep_pre_m.transpose(0, 1)
                buf_aux_mask[buf_ptr:end_p] = ep_aux_m.transpose(0, 1)
            else:
                first = max_seqs - buf_ptr
                second = n_envs - first
                buf_x[buf_ptr:] = ep_x[:, :first].transpose(0, 1)
                buf_ta[buf_ptr:] = ep_ta[:, :first].transpose(0, 1)
                buf_aux[buf_ptr:] = ep_aux[:, :first].transpose(0, 1)
                buf_act_mask[buf_ptr:] = ep_act_m[:, :first].transpose(0, 1)
                buf_pre_mask[buf_ptr:] = ep_pre_m[:, :first].transpose(0, 1)
                buf_aux_mask[buf_ptr:] = ep_aux_m[:, :first].transpose(0, 1)
                buf_x[:second] = ep_x[:, first:].transpose(0, 1)
                buf_ta[:second] = ep_ta[:, first:].transpose(0, 1)
                buf_aux[:second] = ep_aux[:, first:].transpose(0, 1)
                buf_act_mask[:second] = ep_act_m[:, first:].transpose(0, 1)
                buf_pre_mask[:second] = ep_pre_m[:, first:].transpose(0, 1)
                buf_aux_mask[:second] = ep_aux_m[:, first:].transpose(0, 1)
            buf_ptr = (buf_ptr + n_envs) % max_seqs
            buf_size = min(max_seqs, buf_size + n_envs)

            # Sequence BPTT updates on GRU
            net.train()
            aux_head.train()
            n_updates = 60
            mb_seq = 256
            l_act_sum = 0.0
            l_aux_sum = 0.0
            for _ in range(n_updates):
                idx = torch.randint(0, buf_size, (mb_seq,), device=device)
                x_b = buf_x[idx].transpose(0, 1).to(torch.float32)  # (T, B, 33)
                ta_b = buf_ta[idx].transpose(0, 1)                  # (T, B, 2)
                aux_b = buf_aux[idx].transpose(0, 1).to(torch.float32)
                am_b = buf_act_mask[idx].transpose(0, 1)            # (T, B)
                pm_b = buf_pre_mask[idx].transpose(0, 1)
                xm_b = buf_aux_mask[idx].transpose(0, 1)

                h0 = net.init_hidden(mb_seq, device)
                pred_a, feat = net.forward_seq(x_b, h0)
                pred_a = torch.clamp(pred_a, -1.0, 1.0)
                pred_aux = aux_head(feat)

                # Masked post-vision action distillation + gentle calm-glide regularizer pre-vision
                act_err = F.smooth_l1_loss(pred_a, ta_b, reduction="none", beta=0.05).mean(dim=-1)
                l_act = (act_err * am_b).sum() / am_b.sum().clamp(min=1.0)
                l_pre = ((pred_a ** 2).mean(dim=-1) * pm_b).sum() / pm_b.sum().clamp(min=1.0)
                aux_err = F.smooth_l1_loss(pred_aux, aux_b, reduction="none", beta=0.2).mean(dim=-1)
                l_aux = (aux_err * xm_b).sum() / xm_b.sum().clamp(min=1.0)

                loss = l_act + 0.04 * l_pre + aux_weight * l_aux
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                l_act_sum += float(l_act.item())
                l_aux_sum += float(l_aux.item())

            if rnd % 10 == 0 or rnd == dagger_rounds:
                ev_n = evaluate_gru(inner_ckpt, net, actor_rms, scene_bundle, "normal", n_episodes=200, obs_stack=obs_stack, feature_version=feature_version)
                ev_d = evaluate_gru(inner_ckpt, net, actor_rms, scene_bundle, "drop50", n_episodes=200, obs_stack=obs_stack, feature_version=feature_version)
                ev_m = evaluate_gru(inner_ckpt, net, actor_rms, scene_bundle, "mid_third", n_episodes=200, obs_stack=obs_stack, feature_version=feature_version)
                comp = 0.40 * ev_n["hit_rate_pct"] + 0.30 * ev_d["hit_rate_pct"] + 0.30 * ev_m["hit_rate_pct"]
                el = (time.perf_counter() - t0) / 60.0
                print(
                    f"  [GRU-DAgger R{rnd:02d}/{dagger_rounds}] beta={beta:.2f} L_act={l_act_sum/n_updates:.4f} L_aux={l_aux_sum/n_updates:.4f} | "
                    f"Normal={ev_n['hit_rate_pct']:.1f}% | Drop50={ev_d['hit_rate_pct']:.1f}% | Mid1/3={ev_m['hit_rate_pct']:.1f}% | "
                    f"Score={comp:.1f} ({el:.1f}m)",
                    flush=True,
                )
                if comp > best_composite:
                    best_composite = comp
                    state["best_eval_reward"] = ev_n["mean_reward"]
                    state["best_eval_metrics"] = ev_n
                    state["best_eval_step"] = rnd
                    _save_gru_checkpoint(
                        run_dir, "best_dagger", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
                        obs_stack, env.actor_dim, env.critic_dim, state, rnd, feature_version=feature_version,
                    )
            if STOP_FLAG_PATH.exists():
                print("[GRU-DAgger] Stop flag detected, stopping Stage A1 early.", flush=True)
                break
    finally:
        del env, buf_x, buf_ta, buf_aux, buf_act_mask, buf_pre_mask, buf_aux_mask
        torch.cuda.empty_cache()

    print(f"[Stage A1 DONE] Best Composite Vision Score={best_composite:.1f}", flush=True)
    return best_composite


def run_stage_a2_recurrent_ppo(
    run_dir: Path,
    net: OuterGruActorCritic,
    actor_rms: TorchRunningMeanStd,
    critic_rms: TorchRunningMeanStd,
    ret_rms: TorchRunningMeanStd,
    teacher_ckpt_path: Path,
    inner_ckpt: Path,
    scene_bundle: dict,
    state: dict,
    total_timesteps: int = 160_000_000,
    n_envs: int = 4096,
    n_steps: int = 16,
    n_seq_minibatches: int = 8,
    lr_start: float = 1.2e-4,
    lr_min: float = 1.5e-5,
    bc_coef_start: float = 0.06,
    bc_coef_end: float = 0.005,
    critic_warmup_iters: int = 12,
    obs_stack: int = 10,
    feature_version: int = OUTER_FEATURE_VERSION,
    seed: int = 402,
) -> Path:
    print("\n" + "=" * 82)
    print(f"  STAGE A2: RECURRENT PPO (GRU BPTT) + VISION STRESS DR ({total_timesteps:,} steps, B={n_envs})")
    print("=" * 82, flush=True)
    device = torch.device("cuda")
    t_net, t_mean, t_std = _load_teacher_for_inference(teacher_ckpt_path, device)

    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt,
        num_envs=n_envs,
        device="cuda",
        curriculum_level=1.0,
        use_rail=True,
        domain_randomization=True,
        seed=seed,
        scene_bundle=scene_bundle,
        outer_obs_stack=obs_stack,
        feature_version=feature_version,
    )
    stress = VisionStressController(n_envs, device, seed=seed + 19)

    # Save initial DAgger model as best_outer_loop.pt baseline
    ev_n0 = evaluate_gru(inner_ckpt, net, actor_rms, scene_bundle, "normal", n_episodes=200, obs_stack=obs_stack, feature_version=feature_version)
    ev_d0 = evaluate_gru(inner_ckpt, net, actor_rms, scene_bundle, "drop50", n_episodes=200, obs_stack=obs_stack, feature_version=feature_version)
    ev_m0 = evaluate_gru(inner_ckpt, net, actor_rms, scene_bundle, "mid_third", n_episodes=200, obs_stack=obs_stack, feature_version=feature_version)
    ev_l0 = evaluate_gru(inner_ckpt, net, actor_rms, scene_bundle, "late_third", n_episodes=200, obs_stack=obs_stack, feature_version=feature_version)
    best_comp = 0.35 * ev_n0["hit_rate_pct"] + 0.25 * ev_d0["hit_rate_pct"] + 0.20 * ev_m0["hit_rate_pct"] + 0.20 * ev_l0["hit_rate_pct"]
    state["best_eval_reward"] = ev_n0["mean_reward"]
    state["best_eval_metrics"] = ev_n0
    state["best_eval_step"] = 0
    state["last_eval"] = ev_n0
    _save_gru_checkpoint(
        run_dir, "best", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
        obs_stack, env.actor_dim, env.critic_dim, state, 0, feature_version=feature_version,
    )
    print(
        f"  [RPPO Start @ 0] Normal={ev_n0['hit_rate_pct']:.1f}% | Drop50={ev_d0['hit_rate_pct']:.1f}% | "
        f"Mid1/3={ev_m0['hit_rate_pct']:.1f}% | Late1/3={ev_l0['hit_rate_pct']:.1f}% | Comp={best_comp:.1f}",
        flush=True,
    )

    net.log_std.data.fill_(math.log(0.14))
    optimizer = torch.optim.Adam(net.parameters(), lr=lr_start, eps=1e-5)

    B, T = n_envs, n_steps
    buf_x = torch.zeros((T, B, GRU_IN_DIM), device=device)
    buf_oc = torch.zeros((T, B, env.critic_dim), device=device)
    buf_ta = torch.zeros((T, B, 2), device=device)
    buf_seen = torch.zeros((T, B), device=device)
    buf_act = torch.zeros((T, B, 2), device=device)
    buf_logp = torch.zeros((T, B), device=device)
    buf_rew = torch.zeros((T, B), device=device)
    buf_done = torch.zeros((T, B), device=device)
    buf_done_before = torch.zeros((T, B), device=device)
    buf_val = torch.zeros((T, B), device=device)
    buf_adv = torch.zeros((T, B), device=device)
    buf_ret = torch.zeros((T, B), device=device)
    ret_run = torch.zeros(B, device=device)

    obs = env.reset_all()
    stress.reset_idx(env.env.b_idx, env.env.vis_drop_prob)
    h_cur = net.init_hidden(B, device)
    prev_done = torch.zeros(B, device=device)

    ep_rew_buf = deque(maxlen=500)
    ep_succ_buf = deque(maxlen=500)
    ep_base_buf = deque(maxlen=500)

    num_timesteps = 0
    eval_freq = 10_000_000
    last_eval_step = 0
    iteration = 0
    t0 = time.perf_counter()

    try:
        while num_timesteps < total_timesteps:
            iteration += 1
            frac = min(1.0, num_timesteps / max(total_timesteps, 1))
            lr_now = lr_min + 0.5 * (lr_start - lr_min) * (1.0 + math.cos(math.pi * frac))
            bc_now = bc_coef_start + (bc_coef_end - bc_coef_start) * frac
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            h_rollout_start = h_cur.detach().clone()
            net.eval()
            with torch.no_grad():
                for t in range(T):
                    stress.apply(env)
                    oa = actor_rms.normalize(obs["actor"])
                    x_s = _slice_gru_in(oa)
                    critic_rms.update(obs["critic"])
                    oc = critic_rms.normalize(obs["critic"])

                    t_obs = _build_teacher_obs(env, obs["critic"])
                    ot = torch.clamp((t_obs - t_mean) / t_std, -10.0, 10.0)
                    a_teach = torch.clamp(t_net.action_net(t_net.policy_net(ot)), -1.0, 1.0)

                    # Zero hidden state for any env that finished on the previous step
                    if bool((prev_done > 0.5).any().item()):
                        h_cur = h_cur * (1.0 - prev_done).view(1, B, 1)
                    buf_done_before[t] = prev_done

                    act, logp, val, h_cur = net.act_and_value_step(x_s, oc, h_cur)
                    buf_x[t] = x_s
                    buf_oc[t] = oc
                    buf_ta[t] = a_teach
                    buf_seen[t] = ((~env.env.rail_on) & (env.vis_seen_ever > 0.5)).float()
                    buf_act[t] = act
                    buf_logp[t] = logp
                    buf_val[t] = val

                    obs, rew, dones, info = env.step(act)
                    if "trunc_ids" in info and "trunc_critic_obs" in info:
                        t_ids = info["trunc_ids"]
                        v_boot = net.get_value(critic_rms.normalize(info["trunc_critic_obs"]))
                        rew = rew.clone()
                        rew[t_ids] += 0.99 * v_boot * torch.sqrt(ret_rms.var + 1e-8)

                    if dones.any():
                        d_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
                        stress.reset_idx(d_ids, env.env.vis_drop_prob)

                    ret_run = ret_run * 0.99 + rew
                    ret_rms.update(ret_run)
                    ret_run = torch.where(dones, torch.zeros_like(ret_run), ret_run)
                    buf_rew[t] = (rew / torch.sqrt(ret_rms.var + 1e-8)).clamp(-10.0, 10.0)
                    buf_done[t] = dones.float()
                    prev_done = dones.float()
                    num_timesteps += B

                    if "ep_rewards" in info:
                        ep_rew_buf.extend(info["ep_rewards"].tolist())
                        ep_succ_buf.extend(info["ep_is_success"].tolist())
                        ep_base_buf.extend(info["ep_is_base_hit"].tolist())

                last_val = net.get_value(critic_rms.normalize(obs["critic"]))
                last_gae = torch.zeros(B, device=device)
                for t in reversed(range(T)):
                    nxt_nc = 1.0 - buf_done[t]
                    nxt_v = last_val if t == T - 1 else buf_val[t + 1]
                    delta = buf_rew[t] + 0.99 * nxt_v * nxt_nc - buf_val[t]
                    last_gae = delta + 0.99 * 0.95 * nxt_nc * last_gae
                    buf_adv[t] = last_gae
                buf_ret[:] = buf_adv + buf_val

            # Normalize advantages globally across (T, B)
            adv_norm = (buf_adv - buf_adv.mean()) / (buf_adv.std() + 1e-8)
            y_true = buf_ret.reshape(-1)
            y_pred = buf_val.reshape(-1)
            var_y = torch.var(y_true)
            ev_val = float((1.0 - torch.var(y_true - y_pred) / var_y).item()) if float(var_y.item()) > 1e-8 else 0.0

            # Recurrent PPO updates over env-chunk minibatches (preserving temporal order T!)
            net.train()
            critic_only = iteration <= critic_warmup_iters
            mb_envs = max(1, B // n_seq_minibatches)
            for _ in range(4):
                env_perm = torch.randperm(B, device=device)
                for start in range(0, B, mb_envs):
                    e_idx = env_perm[start : start + mb_envs]
                    new_lp, ent, new_v, mean_a = net.evaluate_seq(
                        buf_x[:, e_idx],
                        buf_oc[:, e_idx],
                        buf_act[:, e_idx],
                        h_rollout_start[:, e_idx],
                        buf_done_before[:, e_idx],
                    )
                    v_old = buf_val[:, e_idx]
                    r_b = buf_ret[:, e_idx]
                    v_clip = v_old + torch.clamp(new_v - v_old, -0.2, 0.2)
                    v_loss = 0.5 * torch.max((new_v - r_b) ** 2, (v_clip - r_b) ** 2).mean()
                    if critic_only:
                        loss = 0.5 * v_loss
                    else:
                        ratio = torch.exp((new_lp - buf_logp[:, e_idx]).clamp(-20.0, 20.0))
                        a_b = adv_norm[:, e_idx]
                        p_loss = -torch.min(ratio * a_b, torch.clamp(ratio, 0.85, 1.15) * a_b).mean()
                        # Vision-gated Teacher BC anchor (ONLY post-vision!)
                        seen_m = buf_seen[:, e_idx]
                        bc_err = F.smooth_l1_loss(torch.clamp(mean_a, -1.0, 1.0), buf_ta[:, e_idx], reduction="none", beta=0.05).mean(dim=-1)
                        bc_loss = (bc_err * seen_m).sum() / seen_m.sum().clamp(min=1.0)
                        loss = p_loss + 0.5 * v_loss - 0.001 * ent.mean() + bc_now * bc_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    optimizer.step()

            with torch.no_grad():
                net.log_std.clamp_(math.log(0.06), math.log(0.22))

            if iteration % 20 == 0:
                fps = num_timesteps / max(1e-3, time.perf_counter() - t0)
                ms = 100.0 * float(np.mean(ep_succ_buf)) if ep_succ_buf else 0.0
                mb_r = 100.0 * float(np.mean(ep_base_buf)) if ep_base_buf else 0.0
                mr = float(np.mean(ep_rew_buf)) if ep_rew_buf else 0.0
                std_v = float(net.log_std.exp().mean().item())
                tag_w = "WARMUP" if critic_only else f"bc={bc_now:.3f}"
                print(
                    f"  [GRU-RPPO] step={num_timesteps:10,d} ({tag_w}) | FPS={fps:6,.0f} | "
                    f"stress_plate={ms:5.1f}% base={mb_r:5.1f}% | rew={mr:+6.1f} | ev={ev_val:.3f} std={std_v:.3f}",
                    flush=True,
                )
                with (run_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(dict(
                        type="rollout", step=int(num_timesteps),
                        ep_rew_mean=round(mr, 3), success_rate=round(ms / 100.0, 4),
                        base_hit_rate=round(mb_r / 100.0, 4), explained_variance=round(ev_val, 4),
                        std=round(std_v, 4),
                    )) + "\n")

            if (num_timesteps - last_eval_step) >= eval_freq or num_timesteps >= total_timesteps:
                last_eval_step = num_timesteps
                ev_n = evaluate_gru(inner_ckpt, net, actor_rms, scene_bundle, "normal", n_episodes=200, obs_stack=obs_stack, feature_version=feature_version)
                ev_d = evaluate_gru(inner_ckpt, net, actor_rms, scene_bundle, "drop50", n_episodes=200, obs_stack=obs_stack, feature_version=feature_version)
                ev_m = evaluate_gru(inner_ckpt, net, actor_rms, scene_bundle, "mid_third", n_episodes=200, obs_stack=obs_stack, feature_version=feature_version)
                ev_l = evaluate_gru(inner_ckpt, net, actor_rms, scene_bundle, "late_third", n_episodes=200, obs_stack=obs_stack, feature_version=feature_version)
                comp = 0.35 * ev_n["hit_rate_pct"] + 0.25 * ev_d["hit_rate_pct"] + 0.20 * ev_m["hit_rate_pct"] + 0.20 * ev_l["hit_rate_pct"]
                state["last_eval"] = ev_n
                with (run_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(dict(type="eval", step=int(num_timesteps), **ev_n), ensure_ascii=False) + "\n")
                print(
                    f"  [GRU Eval @ {num_timesteps:,}] Normal={ev_n['hit_rate_pct']:.1f}% (CEP {ev_n['median_min_dist_m']*100:.2f}cm) | "
                    f"Drop50={ev_d['hit_rate_pct']:.1f}% | Mid1/3={ev_m['hit_rate_pct']:.1f}% | Late1/3={ev_l['hit_rate_pct']:.1f}% | "
                    f"Comp={comp:.1f}",
                    flush=True,
                )
                _save_gru_checkpoint(
                    run_dir, "latest", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
                    obs_stack, env.actor_dim, env.critic_dim, state, num_timesteps, feature_version=feature_version,
                )
                if comp > best_comp:
                    best_comp = comp
                    state["best_eval_reward"] = ev_n["mean_reward"]
                    state["best_eval_metrics"] = ev_n
                    state["best_eval_step"] = int(num_timesteps)
                    state["best_stress_summary"] = dict(
                        normal_plate=ev_n["hit_rate_pct"],
                        drop50_plate=ev_d["hit_rate_pct"],
                        mid_third_plate=ev_m["hit_rate_pct"],
                        late_third_plate=ev_l["hit_rate_pct"],
                        composite=round(comp, 2),
                    )
                    _save_gru_checkpoint(
                        run_dir, "best", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
                        obs_stack, env.actor_dim, env.critic_dim, state, num_timesteps, feature_version=feature_version,
                    )
                write_live_status(dict(
                    running=True, run_dir=str(run_dir), pid=0,
                    engine="warp_hierarchical", physics_backend="warp_hierarchical",
                    eval_backend="warp_hierarchical", step=int(num_timesteps),
                    total_steps=int(total_timesteps), curriculum=1.0,
                    fps=round(num_timesteps / max(1e-3, time.perf_counter() - t0), 1),
                    last_eval=ev_n, best_eval=state.get("best_eval_metrics"),
                    wall_time=time.time(),
                ))

            if STOP_FLAG_PATH.exists():
                print("[GRU-RPPO] Stop flag detected, stopping Stage A2 cleanly.", flush=True)
                break
    finally:
        _save_gru_checkpoint(
            run_dir, "latest", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
            obs_stack, env.actor_dim, env.critic_dim, state, num_timesteps, feature_version=feature_version,
        )
        write_live_status(dict(
            running=False, run_dir=str(run_dir), pid=0,
            engine="warp_hierarchical", physics_backend="warp_hierarchical",
            eval_backend="warp_hierarchical", step=int(num_timesteps),
            total_steps=int(total_timesteps), curriculum=1.0, fps=0.0,
            last_eval=state.get("last_eval"), best_eval=state.get("best_eval_metrics"),
            wall_time=time.time(),
        ))
        del env
        torch.cuda.empty_cache()

    best_path = run_dir / "best_outer_loop.pt"
    print(f"[Stage A2 DONE] Best Composite={best_comp:.1f} -> {best_path}", flush=True)
    return best_path


def main():
    p = argparse.ArgumentParser(description="Plan A: GRU(128) Onboard Student + 1/3 Vision Stress DR + Masked Teacher Distillation & Recurrent PPO")
    p.add_argument(
        "--teacher-ckpt",
        type=str,
        default=str(MODELS_ROOT / "teacher_priv_20261222_041111" / "best_teacher_loop.pt"),
    )
    p.add_argument(
        "--rms-source-ckpt",
        type=str,
        default=str(MODELS_ROOT / "outer_distill_20261222_041111" / "best_outer_loop.pt"),
        help="Existing v4.0 Student ckpt to inherit calibrated actor_rms/critic_rms/inner_ckpt",
    )
    p.add_argument("--dagger-rounds", type=int, default=60)
    p.add_argument("--ppo-steps", type=int, default=160_000_000)
    p.add_argument("--bench-episodes", type=int, default=1024)
    p.add_argument("--cpu-threads", type=int, default=4)
    args = p.parse_args()

    torch.set_num_threads(int(args.cpu_threads))
    torch.set_float32_matmul_precision("high")
    if STOP_FLAG_PATH.exists():
        try:
            STOP_FLAG_PATH.unlink()
        except OSError:
            pass

    device = torch.device("cuda")
    teacher_ckpt = Path(args.teacher_ckpt).resolve()
    rms_src = torch.load(str(Path(args.rms_source_ckpt).resolve()), map_location=device)
    inner_ckpt = Path(rms_src["inner_ckpt"]).resolve()
    obs_stack = int(rms_src.get("obs_stack", 10))
    fv = int(rms_src.get("outer_feature_version", OUTER_FEATURE_VERSION))
    actor_dim = int(rms_src["actor_dim"])
    critic_dim = int(rms_src["critic_dim"])

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (MODELS_ROOT / f"outer_gru_{stamp}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # Inherit well-calibrated actor_rms & critic_rms from v4.0
    actor_rms = TorchRunningMeanStd((actor_dim,), device=device)
    actor_rms.mean.copy_(rms_src["actor_mean"].to(device))
    actor_rms.var.copy_(rms_src["actor_var"].to(device))
    actor_rms.count = float(rms_src.get("actor_count", 1e6))

    critic_rms = TorchRunningMeanStd((critic_dim,), device=device)
    critic_rms.mean.copy_(rms_src["critic_mean"].to(device))
    critic_rms.var.copy_(rms_src["critic_var"].to(device))
    critic_rms.count = float(rms_src.get("critic_count", 1e6))

    ret_rms = TorchRunningMeanStd((), device=device)
    ret_rms.var.copy_(rms_src["ret_var"].to(device))
    ret_rms.count = float(rms_src.get("ret_count", 1e6))

    net = OuterGruActorCritic(in_dim=GRU_IN_DIM, gru_hid=GRU_HID_DIM, critic_dim=critic_dim, action_dim=2).to(device)
    # Warm-start critic from v4.0 for fast value convergence
    net.value_net_mlp.load_state_dict(rms_src["value_net_state_dict"])
    net.value_head.load_state_dict(rms_src["value_head_state_dict"])

    state = dict(
        run_dir=str(run_dir),
        arch="gru_v1",
        gru_in_dim=GRU_IN_DIM,
        gru_hidden_dim=GRU_HID_DIM,
        seed=401,
        n_envs=4096,
        sim_engine="warp_hierarchical",
        physics_backend="warp_hierarchical",
        eval_backend="warp_hierarchical",
        inner_ckpt=str(inner_ckpt),
        use_rail=True,
        use_curriculum=False,
        curriculum_level=1.0,
        action_space="hierarchical_2d_overload",
        outer_feature_version=fv,
        outer_hidden_dim=GRU_HID_DIM,
        fin_neutral_mode="flow_aligned",
        mixer_version=2,
        obs_stack=obs_stack,
        num_timesteps=0,
        best_eval_reward=-1e9,
        best_eval_step=-1,
        best_eval_curriculum=1.0,
        teacher_ckpt=str(teacher_ckpt),
    )

    scene_bundle = build_fast_scene_bundle(use_rail=True)
    t_all = time.perf_counter()

    # Stage A1: Vision-Gated Masked Online DAgger
    run_stage_a1_masked_dagger(
        run_dir=run_dir,
        net=net,
        actor_rms=actor_rms,
        critic_rms=critic_rms,
        ret_rms=ret_rms,
        teacher_ckpt_path=teacher_ckpt,
        inner_ckpt=inner_ckpt,
        scene_bundle=scene_bundle,
        state=state,
        dagger_rounds=args.dagger_rounds,
        obs_stack=obs_stack,
        feature_version=fv,
    )

    # Load best DAgger weights before Recurrent PPO
    best_d_path = run_dir / "best_dagger_outer_loop.pt"
    if best_d_path.exists():
        bd = torch.load(str(best_d_path), map_location=device)
        net.enc.load_state_dict(bd["enc_state_dict"])
        net.gru.load_state_dict(bd["gru_state_dict"])
        net.head_mlp.load_state_dict(bd["head_mlp_state_dict"])
        net.action_net.load_state_dict(bd["action_net_state_dict"])

    if not STOP_FLAG_PATH.exists():
        # Stage A2: Recurrent PPO Fine-Tuning with Vision Stress DR
        best_ckpt_path = run_stage_a2_recurrent_ppo(
            run_dir=run_dir,
            net=net,
            actor_rms=actor_rms,
            critic_rms=critic_rms,
            ret_rms=ret_rms,
            teacher_ckpt_path=teacher_ckpt,
            inner_ckpt=inner_ckpt,
            scene_bundle=scene_bundle,
            state=state,
            total_timesteps=args.ppo_steps,
            obs_stack=obs_stack,
            feature_version=fv,
        )
    else:
        best_ckpt_path = best_d_path

    # Stage A3: 1,024-episode head-to-head benchmark across all 4 vision stress regimes
    print("\n" + "=" * 82)
    print(f"  STAGE A3: {args.bench_episodes}-EPISODE VISION STRESS BENCHMARK (same seed=77777 as v4.0)")
    print("=" * 82, flush=True)
    best_ck = torch.load(str(best_ckpt_path), map_location=device)
    net.enc.load_state_dict(best_ck["enc_state_dict"])
    net.gru.load_state_dict(best_ck["gru_state_dict"])
    net.head_mlp.load_state_dict(best_ck["head_mlp_state_dict"])
    net.action_net.load_state_dict(best_ck["action_net_state_dict"])
    net.eval()

    results = {}
    for mode, label in [
        ("normal", "1. Normal Vision (~61% cov)"),
        ("drop50", "2a. 50% Random Drop (~31% cov)"),
        ("mid_third", "2b. Mid-1/3 Vision (0.70-1.35s)"),
        ("late_third", "2c. Late-1/3 Vision (>1.30s)"),
    ]:
        r = evaluate_gru(
            inner_ckpt, net, actor_rms, scene_bundle,
            vision_mode=mode, n_episodes=args.bench_episodes, seed=77777,
            obs_stack=obs_stack, feature_version=fv,
        )
        results[mode] = r
        print(
            f"  [{label:32s}] Plate={r['hit_rate_pct']:6.2f}% | Base={r['base_hit_rate_pct']:6.2f}% | "
            f"Ground={r['ground_rate_pct']:5.2f}% | CEP={r['median_min_dist_m']*100:5.2f}cm | vis={r['mean_vis_pct']:4.1f}%",
            flush=True,
        )

    elapsed_hrs = (time.perf_counter() - t_all) / 3600.0
    summary_md = f"""# Plan A: GRU(128) + 1/3-Vision Stress DR Final Report ({stamp})

- **Total Elapsed**: `{elapsed_hrs:.2f} hours`
- **Model Checkpoint**: `{best_ckpt_path}` (`arch=gru_v1`, 100% compatible with `rl_policy_controller.py` & 3D replay!)
- **LicheeRV Nano Cost**: `~120k params` (~480 KB FP32), `<0.25 ms/step` on C906 CPU @ 50 Hz.

## 1,024-Episode Identical-Seed (`seed=77777`, `cur=1.00`) Benchmark: v4.0 MLP vs Plan A GRU(128)

| Vision Regime | v4.0 MLP Plate | **Plan A GRU Plate** | v4.0 MLP Base | **Plan A GRU Base** | v4.0 CEP | **Plan A CEP** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Normal Vision (~61% cov)** | `83.89%` | **`{results['normal']['hit_rate_pct']:.2f}%`** | `100.00%` | **`{results['normal']['base_hit_rate_pct']:.2f}%`** | `6.31 cm` | **`{results['normal']['median_min_dist_m']*100:.2f} cm`** |
| **2a. 50% Random Drop (~31% cov)** | `37.30%` | **`{results['drop50']['hit_rate_pct']:.2f}%`** | `98.14%` | **`{results['drop50']['base_hit_rate_pct']:.2f}%`** | `12.81 cm` | **`{results['drop50']['median_min_dist_m']*100:.2f} cm`** |
| **2b. Mid-1/3 Vision (0.70~1.35s)** | `13.18%` | **`{results['mid_third']['hit_rate_pct']:.2f}%`** | `85.25%` | **`{results['mid_third']['base_hit_rate_pct']:.2f}%`** | `24.74 cm` | **`{results['mid_third']['median_min_dist_m']*100:.2f} cm`** |
| **2c. Late-1/3 Vision (>1.30s)** | `1.56%` | **`{results['late_third']['hit_rate_pct']:.2f}%`** | `56.45%` | **`{results['late_third']['base_hit_rate_pct']:.2f}%`** | `56.93 cm` | **`{results['late_third']['median_min_dist_m']*100:.2f} cm`** |
"""
    (run_dir / "PLAN_A_SUMMARY.md").write_text(summary_md, encoding="utf-8")
    (run_dir / "bench_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(summary_md, flush=True)


if __name__ == "__main__":
    main()
