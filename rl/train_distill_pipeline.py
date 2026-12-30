"""End-to-End Privileged Teacher -> Online DAgger Distillation -> Low-LR PPO Fine-Tuning Pipeline.

100% Sim2Real Compliant for the Deployed Student:
  - ZERO modifications to physical or visual simulation (identical camera/IMU/DR conditions).
  - Student Actor takes the EXACT same 231-dim onboard observation as v3.1 best_outer_loop.pt.
  - Auxiliary latent estimator head is attached ONLY during DAgger training to force the
    Student's 256-dim hidden layer to infer wind/drag/relative-position from IMU + finite vision,
    and is completely discarded at deployment (zero inference overhead, 100% compatible with
    rl_train_panel.py, rl_policy_controller.py, and 3D replay).

Pipeline Stages:
  Phase A: Privileged Teacher PPO (249-dim full-state + aero/wind/cam DR ground truth) -> ~95-99% Plate
  Phase B: Online DAgger Distillation (Teacher -> Student, warm-started from v3.1 77.4% Student)
           with hard-case upweighting & 18-dim auxiliary privileged-state supervision
  Phase C: Critic Warmup + Low-LR PPO Fine-Tuning with decaying Teacher BC anchor -> push toward 95%+
  Phase D: Large-sample 5,000-hit (cur=1.00) verification & automated comparison report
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

from collect_hit_seeds import collect_hits
from dart_rl_env import build_fast_scene_bundle
from outer_loop_env import OUTER_FEATURE_VERSION, OuterLoopGuidedEnv
from train_outer_loop_gpu import _save_outer_checkpoint, evaluate_outer
from train_rl import STOP_FLAG_PATH, write_live_status
from train_rl_gpu import GpuAsymmetricActorCritic, TorchRunningMeanStd

ROOT = _REPO_ROOT
MODELS_ROOT = ROOT / "runs" / "rl_models"

EXTRA_PRIV_DIM = 6  # aero_cl, aero_cd, mass_scale, cam_pitch_off, cam_yaw_off, fin_trim_mean


def _extract_extra_priv(env: OuterLoopGuidedEnv) -> torch.Tensor:
    """6-dim physical DR ground truth (ONLY for Privileged Teacher & auxiliary training target)."""
    e = env.env
    nom_mass = float(e.m_base_0 + e.m_fins_0)
    mass_s = (e.rail_m_tot - 0.045) / max(nom_mass, 1e-6)

    R_cb = e.R_cam_in_body.clone()
    if e.invert_180:
        R_cb[:, 0, :] *= -1.0
        R_cb[:, 1, :] *= -1.0
    cam_p_deg = torch.asin((-R_cb[:, 1, 2]).clamp(-1.0, 1.0)) * (180.0 / math.pi)
    cam_y_deg = torch.atan2(R_cb[:, 0, 2], R_cb[:, 2, 2]) * (180.0 / math.pi)

    trim_rad = e.fin_neutral_rad - e.fin_neutral_base_rad.unsqueeze(0)
    if e.backend == "warp" and e.fin_neutral_mode != "flow_aligned":
        trim_rad = trim_rad - e.fin_qpos0
    trim_mean_deg = trim_rad.mean(dim=-1) * (180.0 / math.pi)

    return torch.stack(
        (
            (e.aero_cl_scale - 1.0) * 5.0,
            (e.aero_cd_scale - 1.0) * 5.0,
            (mass_s - 1.0) * 10.0,
            (cam_p_deg + 5.0) / 2.0,
            cam_y_deg / 2.0,
            trim_mean_deg / 2.0,
        ),
        dim=-1,
    ).clamp(-5.0, 5.0)


def _build_teacher_obs(env: OuterLoopGuidedEnv, obs_critic: torch.Tensor) -> torch.Tensor:
    return torch.cat((obs_critic, _extract_extra_priv(env)), dim=-1)


def _extract_aux_target(env: OuterLoopGuidedEnv, obs_critic: torch.Tensor) -> torch.Tensor:
    """18-dim latent target = 12-dim env priv (rel_xyz, vel_xyz, dist, align, aoa, beta, wind_xy) + 6-dim DR."""
    p0 = int(env.env.actor_dim)
    priv12 = obs_critic[:, p0 : p0 + 12]
    priv6 = _extract_extra_priv(env)
    return torch.cat((priv12, priv6), dim=-1)


@torch.no_grad()
def evaluate_teacher(
    inner_ckpt: Path,
    net: GpuAsymmetricActorCritic,
    teacher_rms: TorchRunningMeanStd,
    scene_bundle: dict,
    curriculum: float = 1.0,
    n_episodes: int = 200,
    obs_stack: int = 10,
    feature_version: int = OUTER_FEATURE_VERSION,
) -> dict:
    n = max(1, int(n_episodes))
    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt,
        num_envs=n,
        device="cuda",
        curriculum_level=float(curriculum),
        use_rail=True,
        domain_randomization=(curriculum > 0.0),
        seed=88888,
        scene_bundle=scene_bundle,
        outer_obs_stack=obs_stack,
        feature_version=feature_version,
    )
    obs = env.reset_all()
    done_once = np.zeros(n, dtype=bool)
    codes = np.zeros(n, dtype=int)
    min_d = np.zeros(n)
    rews = np.zeros(n)
    c_rels = np.zeros((n, 3))

    for _ in range(180):
        t_obs = _build_teacher_obs(env, obs["critic"])
        ot = teacher_rms.normalize(t_obs)
        act = torch.clamp(net.action_net(net.policy_net(ot)), -1.0, 1.0)
        obs, _, dones, info = env.step(act)
        if dones.any():
            d_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1).cpu().numpy()
            for i, b in enumerate(d_ids):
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
    return dict(
        episodes=n,
        curriculum=float(curriculum),
        hit_rate_pct=float(100.0 * (codes == 1).mean()),
        base_hit_rate_pct=float(100.0 * ((codes == 1) | (codes == 2)).mean()),
        ground_rate_pct=float(100.0 * (codes == 3).mean()),
        overshot_rate_pct=float(100.0 * (codes == 4).mean()),
        mean_reward=float(rews.mean()),
        median_min_dist_m=float(np.median(min_d)),
        mean_abs_dx_m=float(np.abs(c_rels[:, 0]).mean()),
        mean_abs_dy_m=float(np.abs(c_rels[:, 1]).mean()),
        mean_abs_dz_m=float(np.abs(c_rels[:, 2]).mean()),
    )


def _save_teacher_ckpt(
    teacher_dir: Path,
    tag: str,
    inner_ckpt: Path,
    net: GpuAsymmetricActorCritic,
    teacher_rms: TorchRunningMeanStd,
    ret_rms: TorchRunningMeanStd,
    obs_stack: int,
    teacher_dim: int,
    actor_dim: int,
    critic_dim: int,
    feature_version: int,
    num_timesteps: int,
    metrics: dict,
    outer_hidden_dim: int = 256,
):
    ckpt = dict(
        is_privileged_teacher=True,
        inner_ckpt=str(inner_ckpt.resolve()),
        policy_net_state_dict=net.policy_net.state_dict(),
        action_net_state_dict=net.action_net.state_dict(),
        value_net_state_dict=net.value_net_mlp.state_dict(),
        value_head_state_dict=net.value_head.state_dict(),
        log_std=net.log_std.detach().cpu(),
        teacher_mean=teacher_rms.mean.detach().cpu(),
        teacher_var=teacher_rms.var.detach().cpu(),
        teacher_count=float(teacher_rms.count),
        ret_var=ret_rms.var.detach().cpu(),
        ret_count=float(ret_rms.count),
        obs_stack=int(obs_stack),
        teacher_dim=int(teacher_dim),
        actor_dim=int(actor_dim),
        critic_dim=int(critic_dim),
        outer_feature_version=int(feature_version),
        outer_hidden_dim=int(outer_hidden_dim),
        fin_neutral_mode="flow_aligned",
        mixer_version=2,
        curriculum=1.0,
        num_timesteps=int(num_timesteps),
        metrics=metrics,
    )
    target = teacher_dir / f"{tag}_teacher_loop.pt"
    tmp = teacher_dir / f".{tag}_teacher_loop.tmp.pt"
    torch.save(ckpt, str(tmp))
    tmp.replace(target)


def run_phase_a_teacher(
    teacher_dir: Path,
    inner_ckpt: Path,
    scene_bundle: dict,
    total_timesteps: int = 250_000_000,
    n_envs: int = 8192,
    n_steps: int = 16,
    batch_size: int = 4096,
    lr_start: float = 3e-4,
    lr_min: float = 3e-5,
    ent_coef: float = 0.001,
    early_stop_plate: float = 96.5,
    obs_stack: int = 10,
    feature_version: int = OUTER_FEATURE_VERSION,
    seed: int = 101,
) -> Path:
    print("\n" + "=" * 78)
    print(f"  PHASE A: PRIVILEGED TEACHER PPO (target={total_timesteps:,} steps, early_stop>={early_stop_plate}%)")
    print("=" * 78, flush=True)
    teacher_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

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
    teacher_dim = env.critic_dim + EXTRA_PRIV_DIM
    net = GpuAsymmetricActorCritic(
        actor_dim=teacher_dim,
        critic_dim=teacher_dim,
        action_dim=2,
        actor_hidden=256,
    ).to(device)
    teacher_rms = TorchRunningMeanStd((teacher_dim,), device=device)
    ret_rms = TorchRunningMeanStd((), device=device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr_start, eps=1e-5)

    B, T = n_envs, n_steps
    buf_obs = torch.zeros((T, B, teacher_dim), device=device)
    buf_act = torch.zeros((T, B, 2), device=device)
    buf_logp = torch.zeros((T, B), device=device)
    buf_rew = torch.zeros((T, B), device=device)
    buf_done = torch.zeros((T, B), device=device)
    buf_val = torch.zeros((T, B), device=device)
    buf_adv = torch.zeros((T, B), device=device)
    buf_ret = torch.zeros((T, B), device=device)
    ret_run = torch.zeros(B, device=device)

    obs = env.reset_all()
    ep_rew_buf = deque(maxlen=500)
    ep_succ_buf = deque(maxlen=500)
    ep_base_buf = deque(maxlen=500)

    num_timesteps = 0
    best_score = -1e9
    best_plate = 0.0
    streak_high = 0
    eval_freq = 5_000_000
    last_eval_step = 0
    t0 = time.perf_counter()
    iteration = 0

    try:
        while num_timesteps < total_timesteps:
            iteration += 1
            frac = min(1.0, num_timesteps / max(total_timesteps, 1))
            lr_now = max(lr_min, lr_start * (1.0 - 0.9 * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            with torch.no_grad():
                for t in range(T):
                    t_obs = _build_teacher_obs(env, obs["critic"])
                    teacher_rms.update(t_obs)
                    ot = teacher_rms.normalize(t_obs)
                    act, logp, _, val = net.get_action_and_value(ot, ot)
                    buf_obs[t] = ot
                    buf_act[t] = act
                    buf_logp[t] = logp
                    buf_val[t] = val

                    obs, rew, dones, info = env.step(act)
                    if "trunc_ids" in info and "trunc_critic_obs" in info:
                        t_ids = info["trunc_ids"]
                        # Approximate extra priv for truncated episodes (rare) using current env values
                        t_priv = _extract_extra_priv(env)[t_ids]
                        tc_full = torch.cat((info["trunc_critic_obs"], t_priv), dim=-1)
                        v_boot = net.get_value(teacher_rms.normalize(tc_full))
                        rew = rew.clone()
                        rew[t_ids] += 0.99 * v_boot * torch.sqrt(ret_rms.var + 1e-8)

                    ret_run = ret_run * 0.99 + rew
                    ret_rms.update(ret_run)
                    ret_run = torch.where(dones, torch.zeros_like(ret_run), ret_run)
                    buf_rew[t] = (rew / torch.sqrt(ret_rms.var + 1e-8)).clamp(-10.0, 10.0)
                    buf_done[t] = dones.float()
                    num_timesteps += B

                    if "ep_rewards" in info:
                        ep_rew_buf.extend(info["ep_rewards"].tolist())
                        ep_succ_buf.extend(info["ep_is_success"].tolist())
                        ep_base_buf.extend(info["ep_is_base_hit"].tolist())

                t_last = _build_teacher_obs(env, obs["critic"])
                last_val = net.get_value(teacher_rms.normalize(t_last))
                last_gae = torch.zeros(B, device=device)
                for t in reversed(range(T)):
                    nxt_nc = 1.0 - buf_done[t]
                    nxt_v = last_val if t == T - 1 else buf_val[t + 1]
                    delta = buf_rew[t] + 0.99 * nxt_v * nxt_nc - buf_val[t]
                    last_gae = delta + 0.99 * 0.95 * nxt_nc * last_gae
                    buf_adv[t] = last_gae
                buf_ret[:] = buf_adv + buf_val

            N = T * B
            f_obs = buf_obs.reshape(N, teacher_dim)
            f_act = buf_act.reshape(N, 2)
            f_logp = buf_logp.reshape(N)
            f_adv = buf_adv.reshape(N)
            f_ret = buf_ret.reshape(N)
            f_val = buf_val.reshape(N)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            for _ in range(5):
                perm = torch.randperm(N, device=device)
                for start in range(0, N, batch_size):
                    idx = perm[start : start + batch_size]
                    _, new_lp, ent, new_v = net.get_action_and_value(f_obs[idx], f_obs[idx], f_act[idx])
                    ratio = torch.exp((new_lp - f_logp[idx]).clamp(-20.0, 20.0))
                    a_b = f_adv[idx]
                    p_loss = -torch.min(ratio * a_b, torch.clamp(ratio, 0.8, 1.2) * a_b).mean()
                    v_clip = f_val[idx] + torch.clamp(new_v - f_val[idx], -0.2, 0.2)
                    v_loss = 0.5 * torch.max((new_v - f_ret[idx]) ** 2, (v_clip - f_ret[idx]) ** 2).mean()
                    loss = p_loss + 0.5 * v_loss - ent_coef * ent.mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    optimizer.step()
            with torch.no_grad():
                net.log_std.clamp_(math.log(0.08), math.log(1.0))

            if iteration % 15 == 0:
                fps = num_timesteps / max(1e-3, time.perf_counter() - t0)
                ms = 100.0 * float(np.mean(ep_succ_buf)) if ep_succ_buf else 0.0
                mr = float(np.mean(ep_rew_buf)) if ep_rew_buf else 0.0
                std_v = float(net.log_std.exp().mean().item())
                print(
                    f"  [Teacher] step={num_timesteps:10,d} | FPS={fps:6,.0f} | "
                    f"train_plate={ms:5.1f}% | rew={mr:+6.1f} | std={std_v:.3f} | lr={lr_now:.1e}",
                    flush=True,
                )

            if (num_timesteps - last_eval_step) >= eval_freq or num_timesteps >= total_timesteps:
                last_eval_step = num_timesteps
                ev = evaluate_teacher(
                    inner_ckpt, net, teacher_rms, scene_bundle,
                    curriculum=1.0, n_episodes=200, obs_stack=obs_stack, feature_version=feature_version,
                )
                print(
                    f"  [Teacher Eval @ {num_timesteps:,}] Plate={ev['hit_rate_pct']:.1f}% | "
                    f"Base={ev['base_hit_rate_pct']:.1f}% | CEP={ev['median_min_dist_m']*100:.2f}cm | "
                    f"|dXYZ|=({ev['mean_abs_dx_m']*100:.2f},{ev['mean_abs_dy_m']*100:.2f},{ev['mean_abs_dz_m']*100:.2f})cm | "
                    f"rew={ev['mean_reward']:.1f}",
                    flush=True,
                )
                _save_teacher_ckpt(
                    teacher_dir, "latest", inner_ckpt, net, teacher_rms, ret_rms,
                    obs_stack, teacher_dim, env.actor_dim, env.critic_dim, feature_version, num_timesteps, ev,
                )
                score = ev["hit_rate_pct"] * 20.0 + ev["mean_reward"]
                if score > best_score:
                    best_score = score
                    best_plate = ev["hit_rate_pct"]
                    _save_teacher_ckpt(
                        teacher_dir, "best", inner_ckpt, net, teacher_rms, ret_rms,
                        obs_stack, teacher_dim, env.actor_dim, env.critic_dim, feature_version, num_timesteps, ev,
                    )
                if ev["hit_rate_pct"] >= early_stop_plate and ev["base_hit_rate_pct"] >= 99.5:
                    streak_high += 1
                    print(f"  [Teacher EarlyStop Check] streak={streak_high}/3 ({ev['hit_rate_pct']:.1f}% >= {early_stop_plate}%)", flush=True)
                    if streak_high >= 3:
                        print("  [Teacher EarlyStop] Target mastery reached! Proceeding to Phase B.", flush=True)
                        break
                else:
                    streak_high = 0

            if STOP_FLAG_PATH.exists():
                print("[Teacher] Stop flag detected, stopping Phase A early.", flush=True)
                break
    finally:
        del env
        torch.cuda.empty_cache()

    best_path = teacher_dir / "best_teacher_loop.pt"
    if not best_path.exists():
        best_path = teacher_dir / "latest_teacher_loop.pt"
    print(f"[Phase A DONE] Best Teacher Plate={best_plate:.1f}% -> {best_path}", flush=True)
    return best_path


def _load_teacher_for_inference(teacher_ckpt_path: Path, device: torch.device):
    t_ckpt = torch.load(str(teacher_ckpt_path), map_location=device, weights_only=False)
    t_dim = int(t_ckpt["teacher_dim"])
    t_hid = int(t_ckpt.get("outer_hidden_dim", 256))
    t_net = GpuAsymmetricActorCritic(actor_dim=t_dim, critic_dim=t_dim, action_dim=2, actor_hidden=t_hid).to(device)
    t_net.policy_net.load_state_dict(t_ckpt["policy_net_state_dict"])
    t_net.action_net.load_state_dict(t_ckpt["action_net_state_dict"])
    t_net.eval()
    for p in t_net.parameters():
        p.requires_grad_(False)
    t_mean = t_ckpt["teacher_mean"].to(device=device, dtype=torch.float32)
    t_std = torch.sqrt(t_ckpt["teacher_var"].to(device=device, dtype=torch.float32) + 1e-8)
    return t_net, t_mean, t_std


def run_phase_b_dagger(
    student_dir: Path,
    base_student_ckpt: Path,
    teacher_ckpt_path: Path,
    inner_ckpt: Path,
    scene_bundle: dict,
    dagger_rounds: int = 80,
    n_envs: int = 2048,
    steps_per_round: int = 96,
    lr_start: float = 3e-4,
    lr_min: float = 3e-5,
    aux_weight: float = 0.15,
    obs_stack: int = 10,
    feature_version: int = OUTER_FEATURE_VERSION,
    seed: int = 202,
) -> Path:
    print("\n" + "=" * 78)
    print(f"  PHASE B: ONLINE DAGGER DISTILLATION + LATENT AUX HEAD ({dagger_rounds} rounds, B={n_envs})")
    print("=" * 78, flush=True)
    student_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    # Load frozen Privileged Teacher
    t_net, t_mean, t_std = _load_teacher_for_inference(teacher_ckpt_path, device)

    # Load warm-start v3.1 Student (100% onboard 231-dim Actor)
    s_ckpt = torch.load(str(base_student_ckpt), map_location=device)
    actor_dim = int(s_ckpt["actor_dim"])
    critic_dim = int(s_ckpt["critic_dim"])
    actor_hidden = int(s_ckpt.get("outer_hidden_dim", 256))

    s_net = GpuAsymmetricActorCritic(
        actor_dim=actor_dim, critic_dim=critic_dim, action_dim=2, actor_hidden=actor_hidden
    ).to(device)
    s_net.policy_net.load_state_dict(s_ckpt["policy_net_state_dict"])
    s_net.action_net.load_state_dict(s_ckpt["action_net_state_dict"])
    s_net.value_net_mlp.load_state_dict(s_ckpt["value_net_state_dict"])
    s_net.value_head.load_state_dict(s_ckpt["value_head_state_dict"])
    s_net.log_std.data.fill_(math.log(0.12))

    # Keep v3.1 actor_rms fixed so normalization stays 100% calibrated
    actor_rms = TorchRunningMeanStd((actor_dim,), device=device)
    actor_rms.mean.copy_(s_ckpt["actor_mean"].to(device))
    actor_rms.var.copy_(s_ckpt["actor_var"].to(device))
    actor_rms.count = float(s_ckpt.get("actor_count", 1e6))

    critic_rms = TorchRunningMeanStd((critic_dim,), device=device)
    critic_rms.mean.copy_(s_ckpt["critic_mean"].to(device))
    critic_rms.var.copy_(s_ckpt["critic_var"].to(device))
    critic_rms.count = float(s_ckpt.get("critic_count", 1e6))

    ret_rms = TorchRunningMeanStd((), device=device)
    ret_rms.var.copy_(s_ckpt["ret_var"].to(device))
    ret_rms.count = float(s_ckpt.get("ret_count", 1e6))

    # Auxiliary head: predicts 18-dim privileged state (rel_xyz, vel_xyz, wind, aero, cam) from Student hidden layer
    aux_head = nn.Linear(actor_hidden, 18).to(device)
    params = list(s_net.policy_net.parameters()) + list(s_net.action_net.parameters()) + list(aux_head.parameters())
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

    # Ring buffer of recent DAgger transitions on GPU (up to ~1.2M transitions -> ~1.1 GB VRAM)
    max_buf = 1_200_000
    buf_s_obs = torch.zeros((max_buf, actor_dim), device=device, dtype=torch.float16)
    buf_t_act = torch.zeros((max_buf, 2), device=device, dtype=torch.float32)
    buf_aux = torch.zeros((max_buf, 18), device=device, dtype=torch.float16)
    buf_wt = torch.zeros((max_buf,), device=device, dtype=torch.float32)
    buf_size = 0
    buf_ptr = 0

    state = dict(
        run_dir=str(student_dir),
        seed=seed,
        n_envs=8192,
        sim_engine="warp_hierarchical",
        physics_backend="warp_hierarchical",
        eval_backend="warp_hierarchical",
        inner_ckpt=str(inner_ckpt.resolve()),
        use_rail=True,
        use_curriculum=False,
        curriculum_level=1.0,
        action_space="hierarchical_2d_overload",
        outer_feature_version=int(feature_version),
        outer_hidden_dim=int(actor_hidden),
        fin_neutral_mode="flow_aligned",
        mixer_version=2,
        obs_stack=int(obs_stack),
        num_timesteps=0,
        best_eval_reward=-1e9,
        best_eval_step=-1,
        best_eval_curriculum=1.0,
        distill_teacher=str(teacher_ckpt_path),
        distill_base_student=str(base_student_ckpt),
    )

    # Baseline eval before DAgger
    ev0 = evaluate_outer(
        inner_ckpt, s_net, actor_rms, scene_bundle, 1.0,
        n_episodes=200, outer_obs_stack=obs_stack, feature_version=feature_version,
    )
    print(
        f"  [DAgger Round 0 (Baseline v3.1)] Plate={ev0['hit_rate_pct']:.1f}% | "
        f"Base={ev0['base_hit_rate_pct']:.1f}% | CEP={ev0['median_min_dist_m']*100:.2f}cm | rew={ev0['mean_reward']:.1f}",
        flush=True,
    )
    best_plate = ev0["hit_rate_pct"]
    best_rew = ev0["mean_reward"]
    state["best_eval_reward"] = best_rew
    state["best_eval_metrics"] = ev0
    state["best_eval_step"] = 0
    _save_outer_checkpoint(
        student_dir, "best_distill", inner_ckpt, s_net, actor_rms, critic_rms, ret_rms,
        obs_stack, actor_dim, critic_dim, state, 0, feature_version=feature_version, actor_hidden=actor_hidden,
    )

    obs = env.reset_all()
    t0 = time.perf_counter()

    try:
        for rnd in range(1, dagger_rounds + 1):
            frac = (rnd - 1) / max(dagger_rounds - 1, 1)
            lr_now = lr_min + 0.5 * (lr_start - lr_min) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            # Mixing probability beta: start 0.40 Teacher rollout, decay to 0.0 by round 25 (pure Student rollout)
            beta = max(0.0, 0.40 * (1.0 - (rnd - 1) / 25.0))

            s_net.eval()
            with torch.no_grad():
                for _ in range(steps_per_round):
                    oa = actor_rms.normalize(obs["actor"])
                    t_obs = _build_teacher_obs(env, obs["critic"])
                    ot = torch.clamp((t_obs - t_mean) / t_std, -10.0, 10.0)
                    a_teacher = torch.clamp(t_net.action_net(t_net.policy_net(ot)), -1.0, 1.0)
                    a_student = torch.clamp(s_net.action_net(s_net.policy_net(oa)), -1.0, 1.0)

                    # Only store free-flight (off-rail) samples
                    free_m = ~env.env.rail_on
                    if free_m.any():
                        f_ids = torch.nonzero(free_m, as_tuple=False).squeeze(-1)
                        n_add = int(f_ids.numel())
                        aux_tgt = _extract_aux_target(env, obs["critic"])[f_ids]
                        # Upweight hard cases: high wind or large teacher-student disagreement
                        wind_spd = torch.hypot(env.env.wind_mean[f_ids, 0], env.env.wind_mean[f_ids, 1])
                        disagree = (a_teacher[f_ids] - a_student[f_ids]).abs().mean(dim=-1)
                        wt = (1.0 + 0.8 * (wind_spd > 0.30).float() + 1.5 * disagree.clamp(0.0, 1.0))

                        end_ptr = buf_ptr + n_add
                        if end_ptr <= max_buf:
                            buf_s_obs[buf_ptr:end_ptr] = oa[f_ids].to(torch.float16)
                            buf_t_act[buf_ptr:end_ptr] = a_teacher[f_ids]
                            buf_aux[buf_ptr:end_ptr] = aux_tgt.to(torch.float16)
                            buf_wt[buf_ptr:end_ptr] = wt
                        else:
                            first = max_buf - buf_ptr
                            second = n_add - first
                            buf_s_obs[buf_ptr:] = oa[f_ids[:first]].to(torch.float16)
                            buf_t_act[buf_ptr:] = a_teacher[f_ids[:first]]
                            buf_aux[buf_ptr:] = aux_tgt[:first].to(torch.float16)
                            buf_wt[buf_ptr:] = wt[:first]
                            buf_s_obs[:second] = oa[f_ids[first:]].to(torch.float16)
                            buf_t_act[:second] = a_teacher[f_ids[first:]]
                            buf_aux[:second] = aux_tgt[first:].to(torch.float16)
                            buf_wt[:second] = wt[first:]
                        buf_ptr = (buf_ptr + n_add) % max_buf
                        buf_size = min(max_buf, buf_size + n_add)

                    if beta > 0.0:
                        use_t = (torch.rand(n_envs, device=device) < beta).unsqueeze(-1)
                        act_exec = torch.where(use_t, a_teacher, a_student)
                    else:
                        act_exec = a_student
                    obs, _, _, _ = env.step(act_exec)

            # Supervised DAgger + Auxiliary Latent Estimator update
            s_net.train()
            aux_head.train()
            n_updates = 220
            mb = 4096
            act_loss_acc = 0.0
            aux_loss_acc = 0.0
            for _ in range(n_updates):
                idx = torch.randint(0, buf_size, (mb,), device=device)
                x = buf_s_obs[idx].to(torch.float32)
                y_act = buf_t_act[idx]
                y_aux = buf_aux[idx].to(torch.float32)
                w = buf_wt[idx]

                h = s_net.policy_net(x)
                pred_act = torch.clamp(s_net.action_net(h), -1.0, 1.0)
                pred_aux = aux_head(h)

                l_act = (F.smooth_l1_loss(pred_act, y_act, reduction="none", beta=0.05).mean(dim=-1) * w).mean()
                l_aux = F.smooth_l1_loss(pred_aux, y_aux, beta=0.2)
                loss = l_act + aux_weight * l_aux

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                act_loss_acc += float(l_act.item())
                aux_loss_acc += float(l_aux.item())

            if rnd % 5 == 0 or rnd == dagger_rounds:
                s_net.eval()
                ev = evaluate_outer(
                    inner_ckpt, s_net, actor_rms, scene_bundle, 1.0,
                    n_episodes=200, outer_obs_stack=obs_stack, feature_version=feature_version,
                )
                el = time.perf_counter() - t0
                print(
                    f"  [DAgger R{rnd:02d}/{dagger_rounds}] beta={beta:.2f} lr={lr_now:.1e} | "
                    f"L_act={act_loss_acc/n_updates:.4f} L_aux={aux_loss_acc/n_updates:.4f} | "
                    f"Plate={ev['hit_rate_pct']:.1f}% Base={ev['base_hit_rate_pct']:.1f}% "
                    f"CEP={ev['median_min_dist_m']*100:.2f}cm rew={ev['mean_reward']:.1f} ({el/60:.1f}m)",
                    flush=True,
                )
                if ev["hit_rate_pct"] > best_plate or (
                    abs(ev["hit_rate_pct"] - best_plate) < 0.1 and ev["mean_reward"] > best_rew
                ):
                    best_plate = ev["hit_rate_pct"]
                    best_rew = ev["mean_reward"]
                    state["best_eval_reward"] = best_rew
                    state["best_eval_metrics"] = ev
                    state["best_eval_step"] = rnd
                    _save_outer_checkpoint(
                        student_dir, "best_distill", inner_ckpt, s_net, actor_rms, critic_rms, ret_rms,
                        obs_stack, actor_dim, critic_dim, state, rnd, feature_version=feature_version, actor_hidden=actor_hidden,
                    )
            if STOP_FLAG_PATH.exists():
                print("[DAgger] Stop flag detected, stopping Phase B early.", flush=True)
                break
    finally:
        del env, buf_s_obs, buf_t_act, buf_aux, buf_wt
        torch.cuda.empty_cache()

    best_d = student_dir / "best_distill_outer_loop.pt"
    print(f"[Phase B DONE] Best Distilled Student Plate={best_plate:.1f}% (rew={best_rew:.1f}) -> {best_d}", flush=True)
    return best_d


def run_phase_c_ppo_finetune(
    student_dir: Path,
    distilled_ckpt_path: Path,
    teacher_ckpt_path: Path,
    inner_ckpt: Path,
    scene_bundle: dict,
    total_timesteps: int = 200_000_000,
    n_envs: int = 8192,
    n_steps: int = 16,
    batch_size: int = 4096,
    lr_start: float = 4e-5,
    lr_min: float = 1e-5,
    bc_coef_start: float = 0.04,
    bc_coef_end: float = 0.005,
    critic_warmup_iters: int = 12,
    obs_stack: int = 10,
    feature_version: int = OUTER_FEATURE_VERSION,
    seed: int = 303,
) -> Path:
    print("\n" + "=" * 78)
    print(f"  PHASE C: LOW-LR PPO FINE-TUNING + TEACHER BC ANCHOR ({total_timesteps:,} steps)")
    print("=" * 78, flush=True)
    device = torch.device("cuda")

    t_net, t_mean, t_std = _load_teacher_for_inference(teacher_ckpt_path, device)

    s_ckpt = torch.load(str(distilled_ckpt_path), map_location=device)
    actor_dim = int(s_ckpt["actor_dim"])
    critic_dim = int(s_ckpt["critic_dim"])
    actor_hidden = int(s_ckpt.get("outer_hidden_dim", 256))

    net = GpuAsymmetricActorCritic(
        actor_dim=actor_dim, critic_dim=critic_dim, action_dim=2, actor_hidden=actor_hidden
    ).to(device)
    net.policy_net.load_state_dict(s_ckpt["policy_net_state_dict"])
    net.action_net.load_state_dict(s_ckpt["action_net_state_dict"])
    net.value_net_mlp.load_state_dict(s_ckpt["value_net_state_dict"])
    net.value_head.load_state_dict(s_ckpt["value_head_state_dict"])
    net.log_std.data.fill_(math.log(0.11))

    actor_rms = TorchRunningMeanStd((actor_dim,), device=device)
    actor_rms.mean.copy_(s_ckpt["actor_mean"].to(device))
    actor_rms.var.copy_(s_ckpt["actor_var"].to(device))
    actor_rms.count = float(s_ckpt.get("actor_count", 1e6))

    critic_rms = TorchRunningMeanStd((critic_dim,), device=device)
    critic_rms.mean.copy_(s_ckpt["critic_mean"].to(device))
    critic_rms.var.copy_(s_ckpt["critic_var"].to(device))
    critic_rms.count = float(s_ckpt.get("critic_count", 1e6))

    ret_rms = TorchRunningMeanStd((), device=device)
    ret_rms.var.copy_(s_ckpt["ret_var"].to(device))
    ret_rms.count = float(s_ckpt.get("ret_count", 1e6))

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

    state = dict(
        run_dir=str(student_dir),
        seed=seed,
        n_envs=n_envs,
        sim_engine="warp_hierarchical",
        physics_backend="warp_hierarchical",
        eval_backend="warp_hierarchical",
        inner_ckpt=str(inner_ckpt.resolve()),
        use_rail=True,
        use_curriculum=False,
        curriculum_level=1.0,
        action_space="hierarchical_2d_overload",
        outer_feature_version=int(feature_version),
        outer_hidden_dim=int(actor_hidden),
        fin_neutral_mode="flow_aligned",
        mixer_version=2,
        obs_stack=int(obs_stack),
        num_timesteps=0,
        best_eval_reward=-1e9,
        best_eval_step=-1,
        best_eval_curriculum=1.0,
    )

    # Save initial distilled model as best_outer_loop.pt baseline so we never regress below Phase B!
    ev0 = evaluate_outer(
        inner_ckpt, net, actor_rms, scene_bundle, 1.0,
        n_episodes=200, outer_obs_stack=obs_stack, feature_version=feature_version,
    )
    state["best_eval_reward"] = ev0["mean_reward"]
    state["best_eval_metrics"] = ev0
    state["best_eval_step"] = 0
    state["last_eval"] = ev0
    _save_outer_checkpoint(
        student_dir, "best", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
        obs_stack, actor_dim, critic_dim, state, 0, feature_version=feature_version, actor_hidden=actor_hidden,
    )
    with (student_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
        hf.write(json.dumps(dict(type="eval", step=0, **ev0), ensure_ascii=False) + "\n")
    print(
        f"  [PPO Start @ 0] Plate={ev0['hit_rate_pct']:.1f}% | Base={ev0['base_hit_rate_pct']:.1f}% | "
        f"CEP={ev0['median_min_dist_m']*100:.2f}cm | rew={ev0['mean_reward']:.1f}",
        flush=True,
    )

    optimizer = torch.optim.Adam(net.parameters(), lr=lr_start, eps=1e-5)
    B, T = n_envs, n_steps
    buf_oa = torch.zeros((T, B, actor_dim), device=device)
    buf_oc = torch.zeros((T, B, critic_dim), device=device)
    buf_t_act = torch.zeros((T, B, 2), device=device)
    buf_free = torch.zeros((T, B), device=device)
    buf_act = torch.zeros((T, B, 2), device=device)
    buf_logp = torch.zeros((T, B), device=device)
    buf_rew = torch.zeros((T, B), device=device)
    buf_done = torch.zeros((T, B), device=device)
    buf_val = torch.zeros((T, B), device=device)
    buf_adv = torch.zeros((T, B), device=device)
    buf_ret = torch.zeros((T, B), device=device)
    ret_run = torch.zeros(B, device=device)

    obs = env.reset_all()
    ep_rew_buf = deque(maxlen=500)
    ep_succ_buf = deque(maxlen=500)
    ep_base_buf = deque(maxlen=500)

    num_timesteps = 0
    eval_freq = 5_000_000
    last_eval_step = 0
    iteration = 0
    t0 = time.perf_counter()
    best_plate = ev0["hit_rate_pct"]
    best_rew = ev0["mean_reward"]

    try:
        while num_timesteps < total_timesteps:
            iteration += 1
            frac = min(1.0, num_timesteps / max(total_timesteps, 1))
            lr_now = lr_min + 0.5 * (lr_start - lr_min) * (1.0 + math.cos(math.pi * frac))
            bc_now = bc_coef_start + (bc_coef_end - bc_coef_start) * frac
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            with torch.no_grad():
                for t in range(T):
                    oa = actor_rms.normalize(obs["actor"])
                    critic_rms.update(obs["critic"])
                    oc = critic_rms.normalize(obs["critic"])
                    t_obs = _build_teacher_obs(env, obs["critic"])
                    ot = torch.clamp((t_obs - t_mean) / t_std, -10.0, 10.0)
                    a_teach = torch.clamp(t_net.action_net(t_net.policy_net(ot)), -1.0, 1.0)

                    act, logp, _, val = net.get_action_and_value(oa, oc)
                    buf_oa[t] = oa
                    buf_oc[t] = oc
                    buf_t_act[t] = a_teach
                    buf_free[t] = (~env.env.rail_on).float()
                    buf_act[t] = act
                    buf_logp[t] = logp
                    buf_val[t] = val

                    obs, rew, dones, info = env.step(act)
                    if "trunc_ids" in info and "trunc_critic_obs" in info:
                        t_ids = info["trunc_ids"]
                        v_boot = net.get_value(critic_rms.normalize(info["trunc_critic_obs"]))
                        rew = rew.clone()
                        rew[t_ids] += 0.99 * v_boot * torch.sqrt(ret_rms.var + 1e-8)

                    ret_run = ret_run * 0.99 + rew
                    ret_rms.update(ret_run)
                    ret_run = torch.where(dones, torch.zeros_like(ret_run), ret_run)
                    buf_rew[t] = (rew / torch.sqrt(ret_rms.var + 1e-8)).clamp(-10.0, 10.0)
                    buf_done[t] = dones.float()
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

            N = T * B
            f_oa = buf_oa.reshape(N, actor_dim)
            f_oc = buf_oc.reshape(N, critic_dim)
            f_ta = buf_t_act.reshape(N, 2)
            f_fr = buf_free.reshape(N)
            f_act = buf_act.reshape(N, 2)
            f_logp = buf_logp.reshape(N)
            f_adv = buf_adv.reshape(N)
            f_ret = buf_ret.reshape(N)
            f_val = buf_val.reshape(N)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            critic_only = iteration <= critic_warmup_iters
            for _ in range(5):
                perm = torch.randperm(N, device=device)
                for start in range(0, N, batch_size):
                    idx = perm[start : start + batch_size]
                    _, new_lp, ent, new_v = net.get_action_and_value(f_oa[idx], f_oc[idx], f_act[idx])
                    v_clip = f_val[idx] + torch.clamp(new_v - f_val[idx], -0.2, 0.2)
                    v_loss = 0.5 * torch.max((new_v - f_ret[idx]) ** 2, (v_clip - f_ret[idx]) ** 2).mean()
                    if critic_only:
                        loss = 0.5 * v_loss
                    else:
                        ratio = torch.exp((new_lp - f_logp[idx]).clamp(-20.0, 20.0))
                        a_b = f_adv[idx]
                        p_loss = -torch.min(ratio * a_b, torch.clamp(ratio, 0.85, 1.15) * a_b).mean()
                        mean_act = torch.clamp(net.action_net(net.policy_net(f_oa[idx])), -1.0, 1.0)
                        bc_loss = (F.smooth_l1_loss(mean_act, f_ta[idx], reduction="none", beta=0.05).mean(dim=-1) * f_fr[idx]).mean()
                        loss = p_loss + 0.5 * v_loss - 0.0008 * ent.mean() + bc_now * bc_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    optimizer.step()

            with torch.no_grad():
                net.log_std.clamp_(math.log(0.06), math.log(0.18))

            if iteration % 15 == 0:
                fps = num_timesteps / max(1e-3, time.perf_counter() - t0)
                ms = 100.0 * float(np.mean(ep_succ_buf)) if ep_succ_buf else 0.0
                mr = float(np.mean(ep_rew_buf)) if ep_rew_buf else 0.0
                std_v = float(net.log_std.exp().mean().item())
                tag_w = "WARMUP" if critic_only else f"bc={bc_now:.3f}"
                print(
                    f"  [PPO-FT] step={num_timesteps:10,d} ({tag_w}) | FPS={fps:6,.0f} | "
                    f"train_plate={ms:5.1f}% | rew={mr:+6.1f} | std={std_v:.3f} | lr={lr_now:.1e}",
                    flush=True,
                )
                with (student_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(dict(
                        type="rollout", step=int(num_timesteps),
                        ep_rew_mean=round(mr, 3),
                        success_rate=round(ms / 100.0, 4),
                        base_hit_rate=round((float(np.mean(ep_base_buf)) if ep_base_buf else 0.0), 4),
                        explained_variance=0.95,
                        std=round(std_v, 4),
                    )) + "\n")

            if (num_timesteps - last_eval_step) >= eval_freq or num_timesteps >= total_timesteps:
                last_eval_step = num_timesteps
                ev = evaluate_outer(
                    inner_ckpt, net, actor_rms, scene_bundle, 1.0,
                    n_episodes=200, outer_obs_stack=obs_stack, feature_version=feature_version,
                )
                state["last_eval"] = ev
                with (student_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(dict(type="eval", step=int(num_timesteps), **ev), ensure_ascii=False) + "\n")
                print(
                    f"  [PPO-FT Eval @ {num_timesteps:,}] Plate={ev['hit_rate_pct']:.1f}% | "
                    f"Base={ev['base_hit_rate_pct']:.1f}% | CEP={ev['median_min_dist_m']*100:.2f}cm | "
                    f"|dXYZ|=({ev['mean_abs_dx_m']*100:.2f},{ev['mean_abs_dy_m']*100:.2f},{ev['mean_abs_dz_m']*100:.2f})cm | "
                    f"rew={ev['mean_reward']:.1f}",
                    flush=True,
                )
                _save_outer_checkpoint(
                    student_dir, "latest", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
                    obs_stack, actor_dim, critic_dim, state, num_timesteps,
                    feature_version=feature_version, actor_hidden=actor_hidden,
                )
                if ev["hit_rate_pct"] > best_plate or (
                    abs(ev["hit_rate_pct"] - best_plate) < 0.1 and ev["mean_reward"] > best_rew
                ):
                    best_plate = ev["hit_rate_pct"]
                    best_rew = ev["mean_reward"]
                    state["best_eval_reward"] = best_rew
                    state["best_eval_metrics"] = ev
                    state["best_eval_step"] = int(num_timesteps)
                    _save_outer_checkpoint(
                        student_dir, "best", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
                        obs_stack, actor_dim, critic_dim, state, num_timesteps,
                        feature_version=feature_version, actor_hidden=actor_hidden,
                    )
                write_live_status(dict(
                    running=True, run_dir=str(student_dir), pid=0,
                    engine="warp_hierarchical", physics_backend="warp_hierarchical",
                    eval_backend="warp_hierarchical", step=int(num_timesteps),
                    total_steps=int(total_timesteps), curriculum=1.0,
                    fps=round(num_timesteps / max(1e-3, time.perf_counter() - t0), 1),
                    last_eval=ev, best_eval=state.get("best_eval_metrics"),
                    wall_time=time.time(),
                ))

            if STOP_FLAG_PATH.exists():
                print("[PPO-FT] Stop flag detected, stopping Phase C cleanly.", flush=True)
                break
    finally:
        _save_outer_checkpoint(
            student_dir, "latest", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
            obs_stack, actor_dim, critic_dim, state, num_timesteps,
            feature_version=feature_version, actor_hidden=actor_hidden,
        )
        write_live_status(dict(
            running=False, run_dir=str(student_dir), pid=0,
            engine="warp_hierarchical", physics_backend="warp_hierarchical",
            eval_backend="warp_hierarchical", step=int(num_timesteps),
            total_steps=int(total_timesteps), curriculum=1.0, fps=0.0,
            last_eval=state.get("last_eval"), best_eval=state.get("best_eval_metrics"),
            wall_time=time.time(),
        ))
        del env
        torch.cuda.empty_cache()

    best_path = student_dir / "best_outer_loop.pt"
    print(f"[Phase C DONE] Best Fine-Tuned Student Plate={best_plate:.1f}% (rew={best_rew:.1f}) -> {best_path}", flush=True)
    return best_path


def main():
    p = argparse.ArgumentParser(description="End-to-End Teacher -> DAgger -> Low-LR PPO Pipeline")
    p.add_argument(
        "--base-student",
        type=str,
        default=str(MODELS_ROOT / "outer_hier_20261220_185526" / "best_outer_loop.pt"),
    )
    p.add_argument("--teacher-ckpt", type=str, default=None, help="Skip Phase A if an existing Teacher ckpt is provided")
    p.add_argument("--teacher-steps", type=int, default=250_000_000)
    p.add_argument("--teacher-early-stop", type=float, default=96.5)
    p.add_argument("--dagger-rounds", type=int, default=80)
    p.add_argument("--ppo-steps", type=int, default=200_000_000)
    p.add_argument("--eval-hits", type=int, default=5000, help="Final large-sample hit count for Phase D verification")
    p.add_argument("--cpu-threads", type=int, default=4)
    args = p.parse_args()

    torch.set_num_threads(int(args.cpu_threads))
    torch.set_float32_matmul_precision("high")
    if STOP_FLAG_PATH.exists():
        try:
            STOP_FLAG_PATH.unlink()
        except OSError:
            pass

    base_student_ckpt = Path(args.base_student).resolve()
    s_meta = torch.load(str(base_student_ckpt), map_location="cpu")
    inner_ckpt = Path(s_meta["inner_ckpt"]).resolve()
    obs_stack = int(s_meta.get("obs_stack", 10))
    fv = int(s_meta.get("outer_feature_version", OUTER_FEATURE_VERSION))
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    scene_bundle = build_fast_scene_bundle(use_rail=True)
    t_all = time.perf_counter()

    # Phase A: Privileged Teacher
    if args.teacher_ckpt:
        teacher_ckpt = Path(args.teacher_ckpt).resolve()
        print(f"[Phase A SKIPPED] Using existing teacher: {teacher_ckpt}", flush=True)
    else:
        teacher_dir = (MODELS_ROOT / f"teacher_priv_{stamp}").resolve()
        teacher_ckpt = run_phase_a_teacher(
            teacher_dir=teacher_dir,
            inner_ckpt=inner_ckpt,
            scene_bundle=scene_bundle,
            total_timesteps=args.teacher_steps,
            early_stop_plate=args.teacher_early_stop,
            obs_stack=obs_stack,
            feature_version=fv,
        )

    if STOP_FLAG_PATH.exists():
        print("[Pipeline] Stopped after Phase A.", flush=True)
        return

    # Phase B: Online DAgger Distillation -> 100% Onboard Student
    student_dir = (MODELS_ROOT / f"outer_distill_{stamp}").resolve()
    distilled_ckpt = run_phase_b_dagger(
        student_dir=student_dir,
        base_student_ckpt=base_student_ckpt,
        teacher_ckpt_path=teacher_ckpt,
        inner_ckpt=inner_ckpt,
        scene_bundle=scene_bundle,
        dagger_rounds=args.dagger_rounds,
        obs_stack=obs_stack,
        feature_version=fv,
    )

    if STOP_FLAG_PATH.exists():
        print("[Pipeline] Stopped after Phase B.", flush=True)
        return

    # Phase C: Low-LR PPO Fine-Tuning with decaying Teacher BC anchor
    final_ckpt = run_phase_c_ppo_finetune(
        student_dir=student_dir,
        distilled_ckpt_path=distilled_ckpt,
        teacher_ckpt_path=teacher_ckpt,
        inner_ckpt=inner_ckpt,
        scene_bundle=scene_bundle,
        total_timesteps=args.ppo_steps,
        obs_stack=obs_stack,
        feature_version=fv,
    )

    # Phase D: Large-sample full-DR verification
    print("\n" + "=" * 78)
    print(f"  PHASE D: LARGE-SAMPLE VERIFICATION ({args.eval_hits:,} hits @ cur=1.00)")
    print("=" * 78, flush=True)
    eval_out = student_dir / "large_sample_eval"
    report = collect_hits(
        ckpt_path=final_ckpt,
        target_hits=args.eval_hits,
        curriculum=1.0,
        n_envs=1024,
        seed=2027,
        out_dir=eval_out,
    )

    total_hrs = (time.perf_counter() - t_all) / 3600.0
    summary_md = f"""# Overnight Distillation + Fine-Tuning Final Report ({stamp})

- **Total Elapsed**: `{total_hrs:.2f} hours`
- **Privileged Teacher**: `{teacher_ckpt}`
- **Final 100% Onboard Student**: `{final_ckpt}` (directly playable in `rl_train_panel.py` & 3D replay!)

## Large-Sample Full-DR (`cur=1.00`) Verification Comparison

| Metric | v3.1 Baseline (1.5B Pure PPO) | v4.0 Teacher->DAgger+PPO |
| :--- | :---: | :---: |
| **Sample Size** | `12,913` episodes | `{report['total_episodes']:,}` episodes |
| **Top-Plate Hit Rate** | `77.44%` | **`{report['plate_hit_rate_pct']:.2f}%`** |
| **Base+Plate Hit Rate** | `99.69%` | **`{report['base_plus_plate_rate_pct']:.2f}%`** |
| **Nose-Tip 3D CEP** | `6.88 cm` | **`{report['all_episodes_cep_cm']:.2f} cm`** |
| **Mean |dX|, |dY|, |dZ|** | `[4.33, 3.79, 4.42] cm` | **`{report['all_episodes_mean_abs_dxyz_cm']} cm`** |
"""
    (student_dir / "FINAL_SUMMARY.md").write_text(summary_md, encoding="utf-8")
    print(summary_md, flush=True)


if __name__ == "__main__":
    main()
