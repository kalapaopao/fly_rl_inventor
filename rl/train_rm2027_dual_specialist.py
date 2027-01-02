"""RM2027 Dual-Specialist 90%+ Training Pipeline (Base 24.44m + Outpost 15.20m).

Architecture:
  - Trains TWO independent 100% onboard 231-dim dual-MLP models (100% RLP1 & 3D replay compatible):
      1) rm2027_base    : 24.44m, 15.85 deg oblique, v_ref = 18.3 m/s
      2) rm2027_outpost : 15.20m, 10.51 deg oblique, v_ref = 14.1 m/s
  - At deployment on LicheeRV Nano (Plan B): rail-exit IMU acceleration integral (threshold ~16.2 m/s)
    automatically selects rm2027_outpost.rlp vs rm2027_base.rlp with 100% accuracy, zero UART changes.
  - Per-target 4-phase pipeline:
      Phase A: Privileged Teacher PPO (160M steps, early-stop >= 97.0%)
      Phase B: Vision-Gated Masked Online DAgger (40 rounds; Teacher imitation ONLY after green LED seen!)
      Phase C: Low-LR PPO + Decaying Vision-Gated Teacher BC Anchor (240M steps)
      Phase D: 1,000-episode full-DR (cur=1.00) verification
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
import gc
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
    EXTRA_PRIV_DIM,
    _build_teacher_obs,
    _extract_aux_target,
    _extract_extra_priv,
    _load_teacher_for_inference,
    _save_teacher_ckpt,
)
from train_outer_loop_gpu import _save_outer_checkpoint, evaluate_outer
from train_rl import STOP_FLAG_PATH, write_live_status
from train_rl_gpu import GpuAsymmetricActorCritic, TorchRunningMeanStd

ROOT = _REPO_ROOT
MODELS_ROOT = ROOT / "runs" / "rl_models"


def _configure_target_speed(env: OuterLoopGuidedEnv, target_mode: str):
    if target_mode == "outpost":
        ls = env.env.rand_cfg["launch_speed"]
        ls["ref_speed_m_s"] = 14.35
        ls["value_m_s"] = 14.35
        sc = float(ls.get("scatter_m_s", 0.22)) * 0.85
        ls["scatter_m_s"] = round(sc, 3)
        ls["range_m_s"] = [round(14.35 - 2.8 * sc, 2), round(14.35 + 2.8 * sc, 2)]


@torch.no_grad()
def _eval_teacher_mode(
    inner_ckpt: Path, net, teacher_rms, scene_bundle: dict, target_mode: str,
    n_episodes: int = 1000, obs_stack: int = 10,
) -> dict:
    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt, num_envs=n_episodes, device="cuda",
        curriculum_level=1.0, use_rail=True, domain_randomization=True,
        seed=88888, scene_bundle=scene_bundle, outer_obs_stack=obs_stack,
        feature_version=OUTER_FEATURE_VERSION, target_mode=target_mode,
    )
    _configure_target_speed(env, target_mode)
    obs = env.reset_all()
    done_once = np.zeros(n_episodes, dtype=bool)
    codes = np.zeros(n_episodes, dtype=int)
    min_d = np.zeros(n_episodes)
    rews = np.zeros(n_episodes)
    for _ in range(180):
        ot = teacher_rms.normalize(_build_teacher_obs(env, obs["critic"]))
        act = torch.clamp(net.action_net(net.policy_net(ot)), -1.0, 1.0)
        # Prevent blind-phase lateral cheating for BOTH Base & Outpost so Teachers match pure-vision Student observability
        seen_f = (env.vis_seen_ever > 0.5).unsqueeze(-1)
        act = torch.where(seen_f, act, torch.stack((torch.zeros_like(act[:, 0]), act[:, 1]), dim=-1))
        obs, _, dones, info = env.step(act)
        if dones.any():
            d_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1).cpu().numpy()
            for i, b in enumerate(d_ids):
                if not done_once[b]:
                    done_once[b] = True
                    codes[b] = int(info["ep_term_codes"][i])
                    min_d[b] = float(info["ep_min_dists"][i])
                    rews[b] = float(info["ep_rewards"][i])
        if done_once.all():
            break
    if hasattr(env, "env"):
        env.env._warp_substep_kernels = None
        env.env._compute_aero_wrench = None
        env.env._warp_step_graph = None
    del env
    gc.collect()
    torch.cuda.empty_cache()
    return dict(
        episodes=n_episodes,
        hit_rate_pct=float(100.0 * (codes == 1).mean()),
        base_hit_rate_pct=float(100.0 * ((codes == 1) | (codes == 2)).mean()),
        mean_reward=float(rews.mean()),
        median_min_dist_m=float(np.median(min_d)),
    )


def _train_teacher_for_target(
    teacher_dir: Path, inner_ckpt: Path, scene_bundle: dict, target_mode: str,
    total_steps: int = 180_000_000, init_teacher_ckpt: Path | None = None,
    n_envs: int = 8192, obs_stack: int = 10, teacher_hidden: int = 256,
    teacher_target_plate: float = 99.5, max_teacher_steps_cap: int = 800_000_000,
    n_steps: int = 16, kl_target: float = 0.012,
) -> Path:
    print(f"\n{'='*84}\n  [{target_mode.upper()}] PHASE A: PRIVILEGED TEACHER ({total_steps:,}..{max_teacher_steps_cap:,} steps, target>={teacher_target_plate:.1f}%, n_envs={n_envs}, n_steps={n_steps}, kl={kl_target}, stack={obs_stack}, hid={teacher_hidden})\n{'='*84}", flush=True)
    teacher_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    n_steps = max(4, int(n_steps))
    batch_size = min(4096, max(2048, (n_envs * n_steps) // 16))
    ppo_epochs = 5
    eval_interval = 15_000_000 if n_envs >= 16384 else 10_000_000

    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt, num_envs=n_envs, device="cuda",
        curriculum_level=1.0, use_rail=True, domain_randomization=True,
        seed=101 if target_mode == "base" else 201,
        scene_bundle=scene_bundle, outer_obs_stack=obs_stack,
        feature_version=OUTER_FEATURE_VERSION, target_mode=target_mode,
    )
    env.env.fast_training_info = True
    _configure_target_speed(env, target_mode)
    t_dim = env.critic_dim + EXTRA_PRIV_DIM
    net = GpuAsymmetricActorCritic(actor_dim=t_dim, critic_dim=t_dim, action_dim=2, actor_hidden=teacher_hidden).to(device)
    t_rms = TorchRunningMeanStd((t_dim,), device=device)
    ret_rms = TorchRunningMeanStd((), device=device)
    if init_teacher_ckpt is not None and init_teacher_ckpt.exists():
        tck = torch.load(str(init_teacher_ckpt), map_location=device, weights_only=False)
        net.policy_net.load_state_dict(tck["policy_net_state_dict"])
        net.action_net.load_state_dict(tck["action_net_state_dict"])
        if "value_net_state_dict" in tck and hasattr(net, "value_net_mlp"):
            net.value_net_mlp.load_state_dict(tck["value_net_state_dict"])
        elif "value_net_state_dict" in tck and hasattr(net, "critic_net"):
            net.critic_net.load_state_dict(tck["value_net_state_dict"])
        elif "value_net_state_dict" in tck and hasattr(net, "value_net"):
            net.value_net.load_state_dict(tck["value_net_state_dict"])
        if "value_head_state_dict" in tck and hasattr(net, "value_head"):
            net.value_head.load_state_dict(tck["value_head_state_dict"])
        t_rms.mean.copy_(tck["teacher_mean"].to(device))
        t_rms.var.copy_(tck["teacher_var"].to(device))
        t_rms.count = float(tck.get("teacher_count", 1e6))
        if "ret_var" in tck:
            ret_rms.var.copy_(tck["ret_var"].to(device))
            ret_rms.count = float(tck.get("ret_count", 1e4))
        if "log_std" in tck:
            net.log_std.data.copy_(tck["log_std"].to(device).clamp(math.log(0.08), math.log(0.16)))
        else:
            net.log_std.data.fill_(math.log(0.12))
        print(f"  [WARM-START TEACHER] Loaded weights+critic+rms from {init_teacher_ckpt}", flush=True)
    base_lr = (2.2e-4 if n_envs >= 32768 else 1.6e-4) if init_teacher_ckpt else (4.5e-4 if n_envs >= 32768 else (4e-4 if n_envs >= 16384 else 3e-4))
    opt = torch.optim.Adam(net.parameters(), lr=base_lr, eps=1e-5)

    B, T = n_envs, n_steps
    buf_obs = torch.zeros((T, B, t_dim), device=device)
    buf_act = torch.zeros((T, B, 2), device=device)
    buf_logp = torch.zeros((T, B), device=device)
    buf_rew = torch.zeros((T, B), device=device)
    buf_done = torch.zeros((T, B), device=device)
    buf_val = torch.zeros((T, B), device=device)
    buf_adv = torch.zeros((T, B), device=device)
    buf_ret = torch.zeros((T, B), device=device)
    ret_run = torch.zeros(B, device=device)

    obs = env.reset_all()
    ep_rew = deque(maxlen=max(2048, B))
    ep_succ = deque(maxlen=max(2048, B))
    ep_base = deque(maxlen=max(2048, B))
    num_steps = 0
    best_score = -1e9
    best_plate = 0.0
    streak = 0
    no_improve_evals = 0
    max_teacher_steps = max(total_steps * 3, int(max_teacher_steps_cap))
    last_eval = 0
    last_eval_ev = None
    best_eval_ev = None
    t0 = time.perf_counter()
    last_status_t = 0.0
    last_rollout_t = 0.0
    it = 0

    def _push_teacher_status(running: bool = True):
        fps_now = num_steps / max(1e-3, time.perf_counter() - t0) if num_steps > 0 else 0.0
        write_live_status(dict(
            running=bool(running),
            run_dir=str(teacher_dir),
            phase=f"Teacher-{target_mode}",
            step=int(num_steps),
            total_steps=int(total_steps),
            curriculum=1.0,
            fps=round(fps_now, 1) if running else 0.0,
            last_eval=last_eval_ev,
            best_eval=best_eval_ev,
            wall_time=time.time(),
        ))

    _push_teacher_status(running=True)
    cur_lr = float(base_lr)
    lr_min_t = 3.0e-5
    lr_max_t = max(float(base_lr) * 2.0, 6.0e-4)

    try:
        while num_steps < total_steps:
            it += 1
            if kl_target <= 0.0:
                frac = min(1.0, num_steps / max(total_steps, 1))
                cur_lr = max(5e-5, base_lr * (1.0 - 0.85 * frac))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            with torch.no_grad():
                for t in range(T):
                    t_obs = _build_teacher_obs(env, obs["critic"])
                    t_rms.update(t_obs)
                    ot = t_rms.normalize(t_obs)
                    act, logp, _, val = net.get_action_and_value(ot, ot)
                    buf_obs[t] = ot; buf_act[t] = act; buf_logp[t] = logp; buf_val[t] = val
                    # Zero lateral command before green LED is seen so BOTH Base & Outpost Teachers cannot cheat with privileged
                    # blind-phase yaw/wind knowledge, making their trajectories 100% imitable by the pure-vision Student!
                    seen_f = (env.vis_seen_ever > 0.5).unsqueeze(-1)
                    act_exec = torch.where(seen_f, act, torch.stack((torch.zeros_like(act[:, 0]), act[:, 1]), dim=-1))
                    obs, rew, dones, info = env.step(act_exec)
                    if "trunc_ids" in info and "trunc_critic_obs" in info:
                        t_ids = info["trunc_ids"]
                        tc_full = torch.cat((info["trunc_critic_obs"], _extract_extra_priv(env)[t_ids]), dim=-1)
                        rew = rew.clone()
                        rew[t_ids] += 0.99 * net.get_value(t_rms.normalize(tc_full)) * torch.sqrt(ret_rms.var + 1e-8)
                    ret_run = ret_run * 0.99 + rew
                    ret_rms.update(ret_run)
                    ret_run = torch.where(dones, torch.zeros_like(ret_run), ret_run)
                    buf_rew[t] = (rew / torch.sqrt(ret_rms.var + 1e-8)).clamp(-10.0, 10.0)
                    buf_done[t] = dones.float()
                    num_steps += B
                    if info.get("finished_count", 0) > 0:
                        if "ep_rewards" in info:
                            ep_rew.extend(info["ep_rewards"].tolist())
                        if "ep_is_success" in info:
                            ep_succ.extend(info["ep_is_success"].astype(float).tolist())
                        if "ep_is_base_hit" in info:
                            ep_base.extend(info["ep_is_base_hit"].astype(float).tolist())

                last_val = net.get_value(t_rms.normalize(_build_teacher_obs(env, obs["critic"])))
                last_gae = torch.zeros(B, device=device)
                for t in reversed(range(T)):
                    nc = 1.0 - buf_done[t]
                    nv = last_val if t == T - 1 else buf_val[t + 1]
                    delta = buf_rew[t] + 0.99 * nv * nc - buf_val[t]
                    last_gae = delta + 0.99 * 0.95 * nc * last_gae
                    buf_adv[t] = last_gae
                buf_ret[:] = buf_adv + buf_val

            N = T * B
            f_obs = buf_obs.reshape(N, t_dim); f_act = buf_act.reshape(N, 2)
            f_lp = buf_logp.reshape(N); f_val = buf_val.reshape(N); f_ret = buf_ret.reshape(N)
            f_adv = buf_adv.reshape(N)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            iter_kls = []
            for _ in range(ppo_epochs):
                perm = torch.randperm(N, device=device)
                for s in range(0, N, batch_size):
                    idx = perm[s : s + batch_size]
                    _, nlp, ent, nv = net.get_action_and_value(f_obs[idx], f_obs[idx], f_act[idx])
                    log_r = (nlp - f_lp[idx]).clamp(-20.0, 20.0)
                    ratio = torch.exp(log_r)
                    with torch.no_grad():
                        iter_kls.append(float(((ratio - 1.0) - log_r).mean().item()))
                    pl = -torch.min(ratio * f_adv[idx], torch.clamp(ratio, 0.8, 1.2) * f_adv[idx]).mean()
                    vc = f_val[idx] + torch.clamp(nv - f_val[idx], -0.2, 0.2)
                    vl = 0.5 * torch.max((nv - f_ret[idx]) ** 2, (vc - f_ret[idx]) ** 2).mean()
                    loss = pl + 0.5 * vl - 0.001 * ent.mean()
                    opt.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
            if kl_target > 0.0 and iter_kls:
                mean_kl = float(np.mean(iter_kls))
                if mean_kl > kl_target * 2.0:
                    cur_lr = max(lr_min_t, cur_lr / 1.5)
                elif mean_kl < kl_target * 0.5:
                    cur_lr = min(lr_max_t, cur_lr * 1.5)
            with torch.no_grad():
                net.log_std.clamp_(math.log(0.05), math.log(1.0))

            now_t = time.perf_counter()
            if ep_rew and (now_t - last_rollout_t >= 2.0):
                last_rollout_t = now_t
                var_y = torch.var(f_ret)
                ev_v = float((1.0 - torch.var(f_ret - f_val) / var_y).item()) if float(var_y.item()) > 1e-8 else 0.0
                roll_rec = dict(
                    type="rollout",
                    step=int(num_steps),
                    ep_rew_mean=round(float(np.mean(ep_rew)), 3),
                    success_rate=round(float(np.mean(ep_succ)), 4) if ep_succ else 0.0,
                    base_hit_rate=round(float(np.mean(ep_base)), 4) if ep_base else None,
                    explained_variance=round(ev_v, 4),
                    std=round(float(net.log_std.exp().mean().item()), 4),
                )
                with (teacher_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(roll_rec, ensure_ascii=False) + "\n")
            if now_t - last_status_t >= 1.5:
                last_status_t = now_t
                _push_teacher_status(running=True)

            if (num_steps - last_eval) >= eval_interval or num_steps >= total_steps:
                last_eval = num_steps
                ev = _eval_teacher_mode(inner_ckpt, net, t_rms, scene_bundle, target_mode, n_episodes=1000, obs_stack=obs_stack)
                last_eval_ev = ev
                fps = num_steps / max(1e-3, time.perf_counter() - t0)
                print(
                    f"  [Teacher-{target_mode} @ {num_steps:10,d} | {fps:6,.0f} FPS] "
                    f"Plate={ev['hit_rate_pct']:5.1f}% | Bldg={ev['base_hit_rate_pct']:5.1f}% | CEP={ev['median_min_dist_m']*100:4.2f}cm",
                    flush=True,
                )
                with (teacher_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(dict(type="eval", step=int(num_steps), **ev), ensure_ascii=False) + "\n")
                sc = ev["hit_rate_pct"] * 20.0 + ev["mean_reward"]
                min_gain = 0.2 if best_plate >= 92.0 else 0.5
                improved_plate = (ev["hit_rate_pct"] >= best_plate + min_gain)
                if sc > best_score:
                    best_score = sc; best_plate = max(best_plate, ev["hit_rate_pct"]); best_eval_ev = ev
                    _save_teacher_ckpt(
                        teacher_dir, "best", inner_ckpt, net, t_rms, ret_rms,
                        obs_stack, t_dim, env.actor_dim, env.critic_dim, OUTER_FEATURE_VERSION, num_steps, ev,
                        outer_hidden_dim=teacher_hidden,
                    )
                _push_teacher_status(running=True)
                if improved_plate:
                    no_improve_evals = 0
                else:
                    no_improve_evals += 1
                if ev["hit_rate_pct"] >= teacher_target_plate:
                    streak += 1
                    if streak >= 2:
                        print(f"  [Teacher-{target_mode}] Early-stop mastered ({ev['hit_rate_pct']:.1f}% >= {teacher_target_plate:.1f}%)!", flush=True)
                        break
                else:
                    streak = 0
                if num_steps >= total_steps and best_plate < teacher_target_plate and no_improve_evals < 6 and total_steps < max_teacher_steps:
                    total_steps = min(max_teacher_steps, total_steps + 80_000_000)
                    print(
                        f"  [Teacher-{target_mode}] Still climbing (Best={best_plate:.1f}% < {teacher_target_plate:.1f}%, no_improve={no_improve_evals}/6) -> auto-extending to {total_steps:,} steps!",
                        flush=True,
                    )
            if STOP_FLAG_PATH.exists():
                break
    finally:
        _push_teacher_status(running=False)
        del env
        torch.cuda.empty_cache()
    print(f"  [Phase A DONE | {target_mode}] Best Teacher Plate={best_plate:.1f}%", flush=True)
    return teacher_dir / "best_teacher_loop.pt"


def _train_student_for_target(
    run_dir: Path,
    base_student_ckpt: Path | None,
    teacher_ckpt_path: Path,
    inner_ckpt: Path,
    scene_bundle: dict,
    target_mode: str,
    dagger_rounds: int = 40,
    ppo_steps: int = 240_000_000,
    n_envs: int = 8192,
    resume_student_ckpt: Path | None = None,
    patience_evals: int = 0,
    bc_anneal_frac: float = 0.30,
    obs_stack: int = 10,
    outer_hidden: int = 256,
    max_ppo_steps_cap: int = 800_000_000,
    n_steps: int = 16,
    kl_target: float = 0.010,
    student_target_plate: float = 95.0,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t_net, t_mean, t_std = _load_teacher_for_inference(teacher_ckpt_path, device)

    extra_dim = 11 if OUTER_FEATURE_VERSION >= 3 else 8
    actor_dim = int(obs_stack) * 22 + extra_dim
    critic_dim = actor_dim + 12
    actor_hid = int(outer_hidden)
    if resume_student_ckpt is not None and resume_student_ckpt.exists():
        r_meta = torch.load(str(resume_student_ckpt), map_location="cpu", weights_only=False)
        obs_stack = int(r_meta.get("obs_stack", obs_stack))
        actor_dim = int(r_meta["actor_dim"])
        critic_dim = int(r_meta["critic_dim"])
        actor_hid = int(r_meta.get("outer_hidden_dim", actor_hid))

    # Train BOTH Base and Outpost 100% from scratch (zero legacy 25.5m/0-deg bias!)
    net = GpuAsymmetricActorCritic(actor_dim=actor_dim, critic_dim=critic_dim, action_dim=2, actor_hidden=actor_hid).to(device)

    actor_rms = TorchRunningMeanStd((actor_dim,), device=device)
    critic_rms = TorchRunningMeanStd((critic_dim,), device=device)
    ret_rms = TorchRunningMeanStd((), device=device)
    # Keep actor_rms/critic_rms/ret_rms fresh for BOTH Base and Outpost so new weather/wind/delay DR stats fit cleanly!

    state = dict(
        run_dir=str(run_dir), seed=42, n_envs=n_envs, sim_engine="warp_hierarchical",
        physics_backend="warp_hierarchical", eval_backend="warp_hierarchical",
        inner_ckpt=str(inner_ckpt), use_rail=True, use_curriculum=False, curriculum_level=1.0,
        action_space="hierarchical_2d_overload", outer_feature_version=OUTER_FEATURE_VERSION,
        outer_hidden_dim=actor_hid, fin_neutral_mode="flow_aligned", mixer_version=2,
        target_mode=target_mode, obs_stack=int(obs_stack), num_timesteps=0,
        best_eval_reward=-1e9, best_eval_step=-1, best_eval_curriculum=1.0,
    )

    rck_steps = 0
    if resume_student_ckpt is not None and resume_student_ckpt.exists():
        print(f"\n{'='*84}\n  [{target_mode.upper()}] RESUMING STUDENT DIRECTLY INTO PHASE C PPO: {resume_student_ckpt}\n{'='*84}", flush=True)
        rck = torch.load(str(resume_student_ckpt), map_location=device, weights_only=False)
        rck_steps = int(rck.get("num_timesteps", 0))
        net.policy_net.load_state_dict(rck["policy_net_state_dict"])
        net.action_net.load_state_dict(rck["action_net_state_dict"])
        if "value_net_state_dict" in rck and hasattr(net, "value_net_mlp"):
            net.value_net_mlp.load_state_dict(rck["value_net_state_dict"])
        if "value_head_state_dict" in rck and hasattr(net, "value_head"):
            net.value_head.load_state_dict(rck["value_head_state_dict"])
        actor_rms.mean.copy_(rck["actor_mean"].to(device)); actor_rms.var.copy_(rck["actor_var"].to(device)); actor_rms.count = float(rck.get("actor_count", 1e6))
        critic_rms.mean.copy_(rck["critic_mean"].to(device)); critic_rms.var.copy_(rck["critic_var"].to(device)); critic_rms.count = float(rck.get("critic_count", 1e6))
        if "ret_var" in rck:
            ret_rms.var.copy_(rck["ret_var"].to(device)); ret_rms.count = float(rck.get("ret_count", 1e4))
        ev0 = evaluate_outer(inner_ckpt, net, actor_rms, scene_bundle, 1.0, n_episodes=1000, outer_obs_stack=obs_stack, feature_version=OUTER_FEATURE_VERSION, target_mode=target_mode)
        best_d_plate = float(ev0["hit_rate_pct"])
        state["last_eval"] = ev0
        state["best_eval_metrics"] = ev0
        state["best_eval_reward"] = float(ev0["mean_reward"])
        state["best_eval_step"] = 0
        print(f"  [RESUME-{target_mode} BASELINE] Plate={ev0['hit_rate_pct']:5.1f}% | Bldg={ev0['base_hit_rate_pct']:5.1f}% | CEP={ev0['median_min_dist_m']*100:4.2f}cm", flush=True)
        _save_outer_checkpoint(run_dir, "best", inner_ckpt, net, actor_rms, critic_rms, ret_rms, obs_stack, actor_dim, critic_dim, state, 0, OUTER_FEATURE_VERSION, actor_hid)
    else:
        # --- Phase B: Vision-Gated Masked DAgger (ONLY supervise post-vision!) ---
        print(f"\n{'='*84}\n  [{target_mode.upper()}] PHASE B: VISION-GATED MASKED DAGGER ({dagger_rounds} rounds, stack={obs_stack}, hid={actor_hid})\n{'='*84}", flush=True)
        aux_head = nn.Linear(actor_hid, 18).to(device)
        d_params = list(net.policy_net.parameters()) + list(net.action_net.parameters()) + list(aux_head.parameters())
        d_opt = torch.optim.AdamW(d_params, lr=3e-4, weight_decay=1e-5)

        dagger_envs = min(4096, n_envs)
        dagger_steps_per_round = 128 if target_mode == "base" else 96
        dagger_warmup_steps = 160
        env_d = OuterLoopGuidedEnv(
            inner_ckpt_path=inner_ckpt, num_envs=dagger_envs, device="cuda",
            curriculum_level=1.0, use_rail=True, domain_randomization=True,
            seed=301 if target_mode == "base" else 401,
            scene_bundle=scene_bundle, outer_obs_stack=obs_stack,
            feature_version=OUTER_FEATURE_VERSION, target_mode=target_mode,
        )
        _configure_target_speed(env_d, target_mode)
        max_buf = 1_200_000
        dagger_mb = 4096
        b_obs = torch.zeros((max_buf, actor_dim), device=device, dtype=torch.float16)
        b_ta = torch.zeros((max_buf, 2), device=device, dtype=torch.float32)
        b_aux = torch.zeros((max_buf, 18), device=device, dtype=torch.float16)
        b_ptr = 0; b_sz = 0
        obs = env_d.reset_all()
        best_d_plate = -1.0

        try:
            # Warm up actor_rms & critic_rms over FULL Teacher-guided flights (160 steps = 3.2s)
            # so normalization covers launch -> climb -> vision lock -> terminal dive, then keep actor_rms frozen in DAgger!
            with torch.no_grad():
                for _ in range(dagger_warmup_steps):
                    actor_rms.update(obs["actor"])
                    critic_rms.update(obs["critic"])
                    ot = torch.clamp((_build_teacher_obs(env_d, obs["critic"]) - t_mean) / t_std, -10.0, 10.0)
                    a_t = torch.clamp(t_net.action_net(t_net.policy_net(ot)), -1.0, 1.0)
                    seen_f = (env_d.vis_seen_ever > 0.5).unsqueeze(-1)
                    pre_vis_t = torch.stack((torch.zeros_like(a_t[:, 0]), a_t[:, 1]), dim=-1)
                    obs, _, _, _ = env_d.step(torch.where(seen_f, a_t, pre_vis_t))
            obs = env_d.reset_all()

            for rnd in range(1, dagger_rounds + 1):
                # Keep a 0.15 Teacher-guidance floor + gentle cosine LR decay so long-range Base DAgger never drifts/collapses
                beta = max(0.15, 0.92 * (1.0 - (rnd - 1) / max(35.0, dagger_rounds * 0.85)))
                d_lr = 1.0e-4 + 0.5 * (3.0e-4 - 1.0e-4) * (1.0 + math.cos(math.pi * (rnd - 1) / max(1, dagger_rounds - 1)))
                for pg in d_opt.param_groups:
                    pg["lr"] = d_lr
                net.eval()
                with torch.no_grad():
                    for _ in range(dagger_steps_per_round):
                        oa = actor_rms.normalize(obs["actor"])
                        ot = torch.clamp((_build_teacher_obs(env_d, obs["critic"]) - t_mean) / t_std, -10.0, 10.0)
                        a_t = torch.clamp(t_net.action_net(t_net.policy_net(ot)), -1.0, 1.0)
                        a_s = torch.clamp(net.action_net(net.policy_net(oa)), -1.0, 1.0)
                        # Collect ALL free-flight frames: pre-vision -> [0, Teacher_ay] (keep vertical loft!), post-vision -> Teacher!
                        free_m = ~env_d.env.rail_on
                        seen_f = (env_d.vis_seen_ever > 0.5).unsqueeze(-1)
                        pre_vis_t = torch.stack((torch.zeros_like(a_t[:, 0]), a_t[:, 1]), dim=-1)
                        a_target = torch.where(seen_f, a_t, pre_vis_t)
                        if free_m.any():
                            f_ids = torch.nonzero(free_m, as_tuple=False).squeeze(-1)
                            n_add = int(f_ids.numel())
                            aux_t = _extract_aux_target(env_d, obs["critic"])[f_ids]
                            ep = b_ptr + n_add
                            if ep <= max_buf:
                                b_obs[b_ptr:ep] = oa[f_ids].to(torch.float16)
                                b_ta[b_ptr:ep] = a_target[f_ids]
                                b_aux[b_ptr:ep] = aux_t.to(torch.float16)
                            else:
                                f1 = max_buf - b_ptr; f2 = n_add - f1
                                b_obs[b_ptr:] = oa[f_ids[:f1]].to(torch.float16); b_ta[b_ptr:] = a_target[f_ids[:f1]]; b_aux[b_ptr:] = aux_t[:f1].to(torch.float16)
                                b_obs[:f2] = oa[f_ids[f1:]].to(torch.float16); b_ta[:f2] = a_target[f_ids[f1:]]; b_aux[:f2] = aux_t[f1:].to(torch.float16)
                            b_ptr = (b_ptr + n_add) % max_buf; b_sz = min(max_buf, b_sz + n_add)
                        use_t = (free_m & (torch.rand(dagger_envs, device=device) < beta)).unsqueeze(-1)
                        obs, _, _, _ = env_d.step(torch.where(use_t, a_target, a_s))

                if b_sz > 8192:
                    net.train(); aux_head.train()
                    for _ in range(180):
                        idx = torch.randint(0, b_sz, (dagger_mb,), device=device)
                        h = net.policy_net(b_obs[idx].to(torch.float32))
                        raw_pa = net.action_net(h)
                        pa = torch.clamp(raw_pa, -1.0, 1.0)
                        sat_guard = 0.02 * ((raw_pa.abs() - 0.92).clamp(min=0.0) ** 2).mean()
                        loss = F.smooth_l1_loss(pa, b_ta[idx], beta=0.05) + 0.15 * F.smooth_l1_loss(aux_head(h), b_aux[idx].to(torch.float32), beta=0.2) + sat_guard
                        d_opt.zero_grad(set_to_none=True); loss.backward()
                        nn.utils.clip_grad_norm_(d_params, 1.0); d_opt.step()

                if rnd % 10 == 0 or rnd == dagger_rounds:
                    net.eval()
                    ev = evaluate_outer(inner_ckpt, net, actor_rms, scene_bundle, 1.0, n_episodes=500, outer_obs_stack=obs_stack, feature_version=OUTER_FEATURE_VERSION, target_mode=target_mode)
                    print(f"  [DAgger-{target_mode} R{rnd:02d}/{dagger_rounds}] Plate={ev['hit_rate_pct']:5.1f}% | Bldg={ev['base_hit_rate_pct']:5.1f}% | CEP={ev['median_min_dist_m']*100:4.2f}cm", flush=True)
                    if ev["hit_rate_pct"] > best_d_plate:
                        best_d_plate = ev["hit_rate_pct"]
                        _save_outer_checkpoint(run_dir, "best", inner_ckpt, net, actor_rms, critic_rms, ret_rms, obs_stack, actor_dim, critic_dim, state, rnd, OUTER_FEATURE_VERSION, actor_hid)
                if STOP_FLAG_PATH.exists():
                    break
        finally:
            del env_d, b_obs, b_ta, b_aux
            torch.cuda.empty_cache()

        # Reload best DAgger weights before Phase C PPO
        best_p = run_dir / "best_outer_loop.pt"
        if best_p.exists():
            bd = torch.load(str(best_p), map_location=device, weights_only=False)
            net.policy_net.load_state_dict(bd["policy_net_state_dict"])
            net.action_net.load_state_dict(bd["action_net_state_dict"])

    # --- Phase C: Low-LR PPO + Decaying Vision-Gated Teacher BC Anchor ---
    is_resume = (resume_student_ckpt is not None and resume_student_ckpt.exists())
    is_ppo_polish = bool(is_resume and best_d_plate >= 70.0 and rck_steps >= 1_000_000)
    is_high_polish = bool(is_ppo_polish and best_d_plate >= 84.0)
    print(f"\n{'='*84}\n  [{target_mode.upper()}] PHASE C: {'SURGICAL POLISH PPO' if is_high_polish else ('PRECISION POLISH PPO' if is_resume else 'LOW-LR PPO + VISION-GATED BC')} ({ppo_steps:,}..{max_ppo_steps_cap:,} steps, target>={student_target_plate:.1f}%, n_envs={n_envs})\n{'='*84}", flush=True)
    net.log_std.data.fill_(math.log(0.065 if is_high_polish else (0.085 if is_ppo_polish else 0.14)))
    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt, num_envs=n_envs, device="cuda",
        curriculum_level=1.0, use_rail=True, domain_randomization=True,
        seed=501 if target_mode == "base" else 601,
        scene_bundle=scene_bundle, outer_obs_stack=obs_stack,
        feature_version=OUTER_FEATURE_VERSION, target_mode=target_mode,
    )
    env.env.fast_training_info = True
    _configure_target_speed(env, target_mode)
    ppo_lr_init = (4.5e-5 if is_high_polish else (6.0e-5 if is_ppo_polish else (8.0e-5 if is_resume else 1.0e-4)))
    ent_coef_c = 0.00015 if is_high_polish else (0.0002 if is_ppo_polish else (0.0004 if is_resume else 0.0006))
    std_min_c = math.log(0.035 if is_high_polish else (0.04 if is_ppo_polish else 0.05))
    std_max_c = math.log(0.11 if is_high_polish else (0.14 if is_ppo_polish else 0.25))
    opt = torch.optim.Adam(net.parameters(), lr=ppo_lr_init, eps=1e-5)
    B, T = n_envs, max(4, int(n_steps))
    ppo_mb = min(4096, max(2048, (B * T) // 16))
    ppo_c_epochs = 5
    ppo_eval_interval = 15_000_000 if n_envs >= 16384 else 10_000_000
    buf_oa = torch.zeros((T, B, actor_dim), device=device)
    buf_oc = torch.zeros((T, B, critic_dim), device=device)
    buf_ta = torch.zeros((T, B, 2), device=device)
    buf_seen = torch.zeros((T, B), device=device)
    buf_act = torch.zeros((T, B, 2), device=device)
    buf_lp = torch.zeros((T, B), device=device)
    buf_rew = torch.zeros((T, B), device=device)
    buf_done = torch.zeros((T, B), device=device)
    buf_val = torch.zeros((T, B), device=device)
    buf_adv = torch.zeros((T, B), device=device)
    buf_ret = torch.zeros((T, B), device=device)
    ret_run = torch.zeros(B, device=device)

    obs = env.reset_all()
    ep_rew_c = deque(maxlen=max(2048, B))
    ep_succ_c = deque(maxlen=max(2048, B))
    ep_base_c = deque(maxlen=max(2048, B))
    num_steps = 0; last_eval = 0; best_plate = best_d_plate; best_rew = -1e9; it = 0
    no_improve_evals = 0
    target_streak = 0
    lr_leg_start = 0
    lr_leg_peak = ppo_lr_init
    lr_floor = 1.5e-5
    lr_ceil = 2.0e-4 if is_resume else 2.5e-4
    cur_lr_c = float(ppo_lr_init)
    t0 = time.perf_counter()
    last_status_t = 0.0
    last_rollout_t = 0.0

    def _push_student_status(running: bool = True):
        fps_now = num_steps / max(1e-3, time.perf_counter() - t0) if num_steps > 0 else 0.0
        write_live_status(dict(
            running=bool(running),
            run_dir=str(run_dir),
            phase=f"PPO-{target_mode}",
            step=int(num_steps),
            total_steps=int(ppo_steps),
            curriculum=1.0,
            fps=round(fps_now, 1) if running else 0.0,
            last_eval=state.get("last_eval"),
            best_eval=state.get("best_eval_metrics"),
            wall_time=time.time(),
        ))

    _push_student_status(running=True)

    try:
        while num_steps < ppo_steps:
            it += 1
            frac = min(1.0, num_steps / max(ppo_steps, 1))
            if kl_target <= 0.0:
                leg_span = max(ppo_steps - lr_leg_start, 1)
                leg_frac = min(1.0, max(0.0, (num_steps - lr_leg_start) / leg_span))
                cur_lr_c = lr_floor + 0.5 * (lr_leg_peak - lr_floor) * (1.0 + math.cos(math.pi * leg_frac))
            lr_now = cur_lr_c
            # Anneal Teacher BC anchor cleanly to 0.0 over first bc_anneal_frac of Phase C
            # so pure-vision Student Actor breaks free from privileged-Teacher averaging bias!
            if bc_anneal_frac <= 0.0 or frac >= bc_anneal_frac:
                bc_now = 0.0
            else:
                bc_now = 0.04 * (1.0 - frac / bc_anneal_frac)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            with torch.no_grad():
                for t in range(T):
                    oa = actor_rms.normalize(obs["actor"])
                    critic_rms.update(obs["critic"])
                    oc = critic_rms.normalize(obs["critic"])
                    ot = torch.clamp((_build_teacher_obs(env, obs["critic"]) - t_mean) / t_std, -10.0, 10.0)
                    a_t = torch.clamp(t_net.action_net(t_net.policy_net(ot)), -1.0, 1.0)
                    act, lp, _, val = net.get_action_and_value(oa, oc)
                    buf_oa[t] = oa; buf_oc[t] = oc; buf_ta[t] = a_t
                    buf_seen[t] = ((~env.env.rail_on) & (env.vis_seen_ever > 0.5)).float()
                    buf_act[t] = act; buf_lp[t] = lp; buf_val[t] = val
                    obs, rew, dones, info = env.step(act)
                    if "trunc_ids" in info and "trunc_critic_obs" in info:
                        t_ids = info["trunc_ids"]
                        rew = rew.clone()
                        rew[t_ids] += 0.99 * net.get_value(critic_rms.normalize(info["trunc_critic_obs"])) * torch.sqrt(ret_rms.var + 1e-8)
                    ret_run = ret_run * 0.99 + rew
                    ret_rms.update(ret_run)
                    ret_run = torch.where(dones, torch.zeros_like(ret_run), ret_run)
                    buf_rew[t] = (rew / torch.sqrt(ret_rms.var + 1e-8)).clamp(-10.0, 10.0)
                    buf_done[t] = dones.float()
                    num_steps += B
                    if info.get("finished_count", 0) > 0:
                        if "ep_rewards" in info:
                            ep_rew_c.extend(info["ep_rewards"].tolist())
                        if "ep_is_success" in info:
                            ep_succ_c.extend(info["ep_is_success"].astype(float).tolist())
                        if "ep_is_base_hit" in info:
                            ep_base_c.extend(info["ep_is_base_hit"].astype(float).tolist())

                last_val = net.get_value(critic_rms.normalize(obs["critic"]))
                last_gae = torch.zeros(B, device=device)
                for t in reversed(range(T)):
                    nc = 1.0 - buf_done[t]
                    nv = last_val if t == T - 1 else buf_val[t + 1]
                    delta = buf_rew[t] + 0.99 * nv * nc - buf_val[t]
                    last_gae = delta + 0.99 * 0.95 * nc * last_gae
                    buf_adv[t] = last_gae
                buf_ret[:] = buf_adv + buf_val

            N = T * B
            f_oa = buf_oa.reshape(N, actor_dim); f_oc = buf_oc.reshape(N, critic_dim)
            f_ta = buf_ta.reshape(N, 2); f_sn = buf_seen.reshape(N)
            f_act = buf_act.reshape(N, 2); f_lp = buf_lp.reshape(N)
            f_val = buf_val.reshape(N); f_ret = buf_ret.reshape(N)
            f_adv = buf_adv.reshape(N); f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            critic_warmup_iters = 10 if is_ppo_polish else (30 if is_resume else 60)
            critic_only = it <= critic_warmup_iters
            if critic_only:
                # Train the fresh DAgger Critic briskly at 3e-4 before unfreezing Actor so advantage estimates are clean!
                for pg in opt.param_groups:
                    pg["lr"] = 3.0e-4
            elif it <= critic_warmup_iters + 25:
                # Linear actor LR warmup over first 25 actor-update iterations so fresh Adam never shocks a 65%+ DAgger policy!
                warm_scale = 0.05 + 0.95 * ((it - critic_warmup_iters) / 25.0)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now * warm_scale
            kl_stop = False
            iter_kls_c = []
            for _ in range(ppo_c_epochs):
                if kl_stop:
                    break
                perm = torch.randperm(N, device=device)
                for s in range(0, N, ppo_mb):
                    idx = perm[s : s + ppo_mb]
                    _, nlp, ent, nv = net.get_action_and_value(f_oa[idx], f_oc[idx], f_act[idx])
                    vc = f_val[idx] + torch.clamp(nv - f_val[idx], -0.2, 0.2)
                    vl = 0.5 * torch.max((nv - f_ret[idx]) ** 2, (vc - f_ret[idx]) ** 2).mean()
                    if critic_only:
                        loss = 0.5 * vl
                    else:
                        log_r = (nlp - f_lp[idx]).clamp(-20.0, 20.0)
                        ratio = torch.exp(log_r)
                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_r).mean().item()
                            iter_kls_c.append(approx_kl)
                        if approx_kl > 0.020:
                            kl_stop = True
                            break
                        pl = -torch.min(ratio * f_adv[idx], torch.clamp(ratio, 0.85, 1.15) * f_adv[idx]).mean()
                        raw_mu = net.action_net(net.policy_net(f_oa[idx]))
                        # Soft pre-activation saturation guard prevents |mu|>1.0 zero-gradient death spiral!
                        sat_guard = 0.03 * ((raw_mu.abs() - 0.92).clamp(min=0.0) ** 2).mean()
                        if bc_now > 0.0:
                            ma = torch.clamp(raw_mu, -1.0, 1.0)
                            bcl = (F.smooth_l1_loss(ma, f_ta[idx], reduction="none", beta=0.05).mean(dim=-1) * f_sn[idx]).sum() / f_sn[idx].sum().clamp(min=1.0)
                            loss = pl + 0.5 * vl - ent_coef_c * ent.mean() + bc_now * bcl + sat_guard
                        else:
                            loss = pl + 0.5 * vl - ent_coef_c * ent.mean() + sat_guard
                    opt.zero_grad(set_to_none=True); loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5); opt.step()
            if (not critic_only) and it > critic_warmup_iters + 25 and kl_target > 0.0 and iter_kls_c:
                mean_kl_c = float(np.mean(iter_kls_c))
                if mean_kl_c > kl_target * 2.0 or kl_stop:
                    cur_lr_c = max(lr_floor, cur_lr_c / 1.5)
                elif mean_kl_c < kl_target * 0.5:
                    cur_lr_c = min(lr_ceil, cur_lr_c * 1.5)
            with torch.no_grad():
                net.log_std.clamp_(std_min_c, std_max_c)

            now_t = time.perf_counter()
            if ep_rew_c and (now_t - last_rollout_t >= 2.0):
                last_rollout_t = now_t
                var_y = torch.var(f_ret)
                ev_v = float((1.0 - torch.var(f_ret - f_val) / var_y).item()) if float(var_y.item()) > 1e-8 else 0.0
                roll_rec = dict(
                    type="rollout",
                    step=int(num_steps),
                    ep_rew_mean=round(float(np.mean(ep_rew_c)), 3),
                    success_rate=round(float(np.mean(ep_succ_c)), 4) if ep_succ_c else 0.0,
                    base_hit_rate=round(float(np.mean(ep_base_c)), 4) if ep_base_c else None,
                    explained_variance=round(ev_v, 4),
                    std=round(float(net.log_std.exp().mean().item()), 4),
                )
                with (run_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(roll_rec, ensure_ascii=False) + "\n")
            if now_t - last_status_t >= 1.5:
                last_status_t = now_t
                _push_student_status(running=True)

            if (num_steps - last_eval) >= ppo_eval_interval or num_steps >= ppo_steps:
                last_eval = num_steps
                ev = evaluate_outer(inner_ckpt, net, actor_rms, scene_bundle, 1.0, n_episodes=1000, outer_obs_stack=obs_stack, feature_version=OUTER_FEATURE_VERSION, target_mode=target_mode)
                fps = num_steps / max(1e-3, time.perf_counter() - t0)
                print(
                    f"  [PPO-{target_mode} @ {num_steps:10,d} | {fps:6,.0f} FPS] "
                    f"Plate={ev['hit_rate_pct']:5.1f}% | Bldg={ev['base_hit_rate_pct']:5.1f}% | CEP={ev['median_min_dist_m']*100:4.2f}cm | rew={ev['mean_reward']:.1f}",
                    flush=True,
                )
                state["last_eval"] = ev
                with (run_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(dict(type="eval", step=int(num_steps), **ev), ensure_ascii=False) + "\n")
                _save_outer_checkpoint(run_dir, "latest", inner_ckpt, net, actor_rms, critic_rms, ret_rms, obs_stack, actor_dim, critic_dim, state, num_steps, OUTER_FEATURE_VERSION, actor_hid)
                if ev["hit_rate_pct"] > best_plate or (abs(ev["hit_rate_pct"] - best_plate) < 0.1 and ev["mean_reward"] > best_rew):
                    min_gain = 0.2 if best_plate >= 80.0 else 0.5
                    improved_plate = (ev["hit_rate_pct"] >= best_plate + min_gain)
                    best_plate = ev["hit_rate_pct"]; best_rew = ev["mean_reward"]
                    state["best_eval_reward"] = best_rew; state["best_eval_metrics"] = ev; state["best_eval_step"] = num_steps
                    _save_outer_checkpoint(run_dir, "best", inner_ckpt, net, actor_rms, critic_rms, ret_rms, obs_stack, actor_dim, critic_dim, state, num_steps, OUTER_FEATURE_VERSION, actor_hid)
                    if improved_plate:
                        no_improve_evals = 0
                    else:
                        no_improve_evals += 1
                else:
                    no_improve_evals += 1
                if ev["hit_rate_pct"] >= student_target_plate:
                    target_streak += 1
                    if target_streak >= 2:
                        print(f"  [PPO-{target_mode}] TARGET ACHIEVED ({ev['hit_rate_pct']:.1f}% >= {student_target_plate:.1f}% x2)! Early-stopping cleanly.", flush=True)
                        break
                else:
                    target_streak = 0
                if patience_evals > 0 and num_steps >= 100_000_000 and no_improve_evals >= patience_evals:
                    print(f"  [PPO-{target_mode}] Plateau early-stop after {no_improve_evals} evals without Plate gain (Best={best_plate:.1f}%).", flush=True)
                    break
                max_ppo_steps = max(ppo_steps * 2, int(max_ppo_steps_cap))
                if num_steps >= ppo_steps and best_plate < student_target_plate and no_improve_evals < max(8, patience_evals // 2) and ppo_steps < max_ppo_steps:
                    ppo_steps = min(max_ppo_steps, ppo_steps + 100_000_000)
                    print(
                        f"  [PPO-{target_mode}] Still climbing (Best={best_plate:.1f}% < {student_target_plate:.1f}%, no_improve={no_improve_evals}) -> auto-extending to {ppo_steps:,} steps (smooth lr={cur_lr_c:.1e})!",
                        flush=True,
                    )
                _push_student_status(running=True)
            if STOP_FLAG_PATH.exists():
                break
    finally:
        _push_student_status(running=False)
        del env
        torch.cuda.empty_cache()

    # --- Phase D: 1,000-Episode Full-DR Final Verification ---
    best_ck = torch.load(str(run_dir / "best_outer_loop.pt"), map_location=device, weights_only=False)
    net.policy_net.load_state_dict(best_ck["policy_net_state_dict"])
    net.action_net.load_state_dict(best_ck["action_net_state_dict"])
    net.eval()
    final_ev = evaluate_outer(inner_ckpt, net, actor_rms, scene_bundle, 1.0, n_episodes=1000, outer_obs_stack=obs_stack, feature_version=OUTER_FEATURE_VERSION, target_mode=target_mode)
    print(
        f"\n  [FINAL 1,000-EP VERIFICATION | {target_mode.upper()}] "
        f"Plate={final_ev['hit_rate_pct']:.2f}% | Bldg+Plate={final_ev['base_hit_rate_pct']:.2f}% | "
        f"Ground={final_ev['ground_rate_pct']:.2f}% | CEP={final_ev['median_min_dist_m']*100:.2f}cm\n",
        flush=True,
    )
    return final_ev


def main():
    p = argparse.ArgumentParser(description="RM2027 Dual-Specialist 90%+ Pipeline (Base + Outpost)")
    p.add_argument("--base-student", type=str, default=str(MODELS_ROOT / "outer_distill_20261222_041111" / "best_outer_loop.pt"))
    p.add_argument("--base-teacher-ckpt", type=str, default=None, help="Reuse an already-trained 97% Base Teacher checkpoint")
    p.add_argument("--outpost-teacher-ckpt", type=str, default=None, help="Reuse an already-trained 96.5% Outpost Teacher checkpoint")
    p.add_argument("--init-base-teacher", type=str, default=None, help="Warm-start Base Teacher from existing Teacher checkpoint")
    p.add_argument("--init-outpost-teacher", type=str, default=None, help="Warm-start Outpost Teacher from existing Teacher checkpoint")
    p.add_argument("--targets", type=str, default="base,outpost", help="Comma-separated targets to run: base,outpost or outpost")
    p.add_argument("--teacher-steps", type=int, default=180_000_000)
    p.add_argument("--max-teacher-steps", type=int, default=800_000_000)
    p.add_argument("--teacher-target-plate", type=float, default=99.5, help="Teacher early-stop plate hit rate %% (2-eval streak)")
    p.add_argument("--dagger-rounds", type=int, default=40)
    p.add_argument("--ppo-steps", type=int, default=240_000_000)
    p.add_argument("--max-ppo-steps", type=int, default=800_000_000)
    p.add_argument("--student-target-plate", type=float, default=95.0, help="Student early-stop plate hit rate %% (2-eval streak)")
    p.add_argument("--n-envs", type=int, default=8192, help="Parallel GPU envs (8192x8 on RTX 5060, 16384x8 on L40)")
    p.add_argument("--n-steps", type=int, default=8, help="Rollout horizon per PPO update (8 pairs cleanly with n_envs=8192/16384)")
    p.add_argument("--kl-target", type=float, default=0.012, help="Isaac Lab Adaptive KL target (<=0 disables adaptive LR)")
    p.add_argument("--teacher-only", action="store_true", help="Stop after Phase A Teacher training")
    p.add_argument("--obs-stack", type=int, default=10, help="Outer-loop history frames (10=0.20s proven default)")
    p.add_argument("--outer-hidden-dim", type=int, default=256, help="Student outer MLP hidden width (256 or 384; RLP1 auto-adapts)")
    p.add_argument("--teacher-hidden-dim", type=int, default=256, help="Teacher MLP hidden width (256 or 384)")
    p.add_argument("--resume-student", type=str, default=None, help="Resume Student directly into Phase C PPO from saved best_outer_loop.pt")
    p.add_argument("--patience-evals", type=int, default=0, help="Plateau early-stop patience in evals (0=disabled)")
    p.add_argument("--bc-anneal-frac", type=float, default=0.30, help="Fraction of Phase C over which Teacher BC anneals to 0.0 (0.0=pure Asymmetric PPO)")
    p.add_argument("--inner-ckpt", type=str, default=None, help="Override inner-loop (cerebellum) checkpoint path")
    args = p.parse_args()

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    if STOP_FLAG_PATH.exists():
        try: STOP_FLAG_PATH.unlink()
        except OSError: pass

    base_s = Path(args.base_student).resolve() if args.base_student and Path(args.base_student).exists() else None
    if args.inner_ckpt:
        inner_ckpt = Path(args.inner_ckpt).resolve()
    elif base_s is not None:
        inner_ckpt = Path(torch.load(str(base_s), map_location="cpu", weights_only=False)["inner_ckpt"]).resolve()
    else:
        raise FileNotFoundError("Please specify --inner-ckpt or a valid --base-student checkpoint")
    print(f"[INNER-LOOP CEREBELLUM] Using: {inner_ckpt}", flush=True)
    scene_bundle = build_fast_scene_bundle(use_rail=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    t_all = time.perf_counter()

    results = {}
    dirs = {}
    target_list = [t.strip().lower() for t in args.targets.split(",") if t.strip()]
    for mode in target_list:
        t_dir = (MODELS_ROOT / f"rm2027_teacher_{mode}_{stamp}").resolve()
        s_dir = (MODELS_ROOT / f"rm2027_specialist_{mode}_{stamp}").resolve()
        dirs[mode] = s_dir
        if mode == "base" and args.base_teacher_ckpt:
            t_ckpt = Path(args.base_teacher_ckpt).resolve()
            print(f"[BASE Phase A SKIPPED] Reusing Teacher: {t_ckpt}", flush=True)
        elif mode == "outpost" and args.outpost_teacher_ckpt:
            t_ckpt = Path(args.outpost_teacher_ckpt).resolve()
            print(f"[OUTPOST Phase A SKIPPED] Reusing Teacher: {t_ckpt}", flush=True)
        else:
            init_t = None
            if mode == "base" and args.init_base_teacher:
                init_t = Path(args.init_base_teacher).resolve()
            elif mode == "outpost" and args.init_outpost_teacher:
                init_t = Path(args.init_outpost_teacher).resolve()
            t_ckpt = _train_teacher_for_target(
                t_dir, inner_ckpt, scene_bundle, mode,
                total_steps=args.teacher_steps, init_teacher_ckpt=init_t, n_envs=args.n_envs,
                obs_stack=args.obs_stack, teacher_hidden=args.teacher_hidden_dim,
                teacher_target_plate=args.teacher_target_plate,
                max_teacher_steps_cap=args.max_teacher_steps,
                n_steps=args.n_steps, kl_target=args.kl_target,
            )
        if STOP_FLAG_PATH.exists() or args.teacher_only:
            continue
        resume_s = Path(args.resume_student).resolve() if args.resume_student else None
        results[mode] = _train_student_for_target(
            s_dir, base_s, t_ckpt, inner_ckpt, scene_bundle, mode,
            dagger_rounds=args.dagger_rounds, ppo_steps=args.ppo_steps, n_envs=args.n_envs,
            resume_student_ckpt=resume_s, patience_evals=args.patience_evals,
            bc_anneal_frac=args.bc_anneal_frac,
            obs_stack=args.obs_stack, outer_hidden=args.outer_hidden_dim,
            max_ppo_steps_cap=args.max_ppo_steps,
            n_steps=args.n_steps, kl_target=min(args.kl_target, 0.010) if args.kl_target > 0 else 0.0,
            student_target_plate=args.student_target_plate,
        )
        if STOP_FLAG_PATH.exists():
            break

    hrs = (time.perf_counter() - t_all) / 3600.0
    md = f"# RM2027 Dual-Specialist Final Report ({stamp})\n\n- **Total Elapsed**: `{hrs:.2f} hours`\n\n"
    md += "| Target | 1,000-Ep Plate Hit | Bldg+Plate | Ground | 3D CEP | Checkpoint |\n| :---: | :---: | :---: | :---: | :---: | :--- |\n"
    for mode, r in results.items():
        md += f"| **{mode.upper()}** | **`{r['hit_rate_pct']:.2f}%`** | `{r['base_hit_rate_pct']:.2f}%` | `{r['ground_rate_pct']:.2f}%` | `{r['median_min_dist_m']*100:.2f} cm` | `{dirs[mode] / 'best_outer_loop.pt'}` |\n"
    tag = "_".join(target_list)
    out_md = MODELS_ROOT / f"RM2027_DUAL_SUMMARY_{tag}_{stamp}.md"
    out_md.write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
