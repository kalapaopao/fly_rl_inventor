"""Stage 2 Hierarchical Outer-Loop Visual Guidance GPU Trainer (MuJoCo Warp).

Trains a 2D-action outer-loop visual guidance policy on top of a frozen
Stage 1 Inner-Loop Overload Controller (best_inner_loop.pt).
Fully integrated with rl_train_panel.py (supports --resume, safe-stop flag,
live metrics_history.jsonl, train_state.json, training_curves.png, and 3D replay).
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
import os
from pathlib import Path
import time

import numpy as np
import torch

from dart_rl_env import build_fast_scene_bundle
from outer_loop_env import OUTER_FEATURE_VERSION, OuterLoopGuidedEnv
from train_rl import STOP_FLAG_PATH, save_training_curves, write_live_status
from train_rl_gpu import GpuAsymmetricActorCritic, TorchRunningMeanStd

ROOT = _REPO_ROOT
MODELS_ROOT = ROOT / "runs" / "rl_models"
CURRICULUM_STAGES = [0.0, 0.15, 0.30, 0.50, 0.75, 1.0]


def _find_latest_inner_ckpt() -> Path:
    cands = sorted(
        MODELS_ROOT.glob("inner_overload_*/best_inner_loop.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not cands:
        cands = sorted(
            MODELS_ROOT.glob("inner_loop_*/best_inner_loop.pt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    if not cands:
        raise FileNotFoundError(
            "No Stage 1 inner-loop checkpoint found under runs/rl_models/inner_overload_*/best_inner_loop.pt"
        )
    return cands[0].resolve()


@torch.no_grad()
def evaluate_outer(
    inner_ckpt: str | Path,
    net: GpuAsymmetricActorCritic,
    actor_rms: TorchRunningMeanStd,
    scene_bundle: dict,
    curriculum: float,
    n_episodes: int = 50,
    outer_obs_stack: int = 10,
    feature_version: int = OUTER_FEATURE_VERSION,
    target_mode: str = "base",
) -> dict:
    n = max(1, int(n_episodes))
    eval_cur = 1.0 if curriculum > 1.05 else float(curriculum)
    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt,
        num_envs=n,
        device="cuda",
        curriculum_level=eval_cur,
        use_rail=True,
        domain_randomization=(eval_cur > 0.0),
        seed=99999,
        scene_bundle=scene_bundle,
        outer_obs_stack=outer_obs_stack,
        feature_version=feature_version,
        target_mode=target_mode,
    )
    if target_mode == "outpost":
        ls = env.env.rand_cfg["launch_speed"]
        ls["ref_speed_m_s"] = 14.35
        ls["value_m_s"] = 14.35
        sc = float(ls.get("scatter_m_s", 0.22)) * 0.85
        ls["scatter_m_s"] = round(sc, 3)
        ls["range_m_s"] = [round(14.35 - 2.8 * sc, 2), round(14.35 + 2.8 * sc, 2)]
    obs = env.reset_all()
    done_once = np.zeros(n, dtype=bool)
    codes = np.zeros(n, dtype=int)
    min_d = np.zeros(n)
    rews = np.zeros(n)
    c_rels = np.zeros((n, 3))
    act_sq = np.zeros(n)
    act_cnt = np.zeros(n)
    vis_steps = np.zeros(n)
    free_steps = np.zeros(n)
    max_roll = np.zeros(n)

    for _ in range(180):
        oa = actor_rms.normalize(obs["actor"])
        act = torch.clamp(net.action_net(net.policy_net(oa)), -1.0, 1.0)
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

    if hasattr(env, "env"):
        env.env._warp_substep_kernels = None
        env.env._compute_aero_wrench = None
        env.env._warp_step_graph = None
    del env
    gc.collect()
    torch.cuda.empty_cache()
    plate_pct = float(100.0 * (codes == 1).mean())
    base_pct = float(100.0 * ((codes == 1) | (codes == 2)).mean())
    base_only_pct = float(100.0 * (codes == 2).mean())
    ground_pct = float(100.0 * (codes == 3).mean())
    overshot_pct = float(100.0 * (codes == 4).mean())
    return dict(
        episodes=n,
        eval_backend="warp_hierarchical",
        curriculum=float(eval_cur),
        hit_rate_pct=plate_pct,
        base_hit_rate_pct=base_pct,
        base_only_rate_pct=base_only_pct,
        ground_rate_pct=ground_pct,
        overshot_rate_pct=overshot_pct,
        mean_reward=float(rews.mean()),
        mean_min_dist_m=float(min_d.mean()),
        median_min_dist_m=float(np.median(min_d)),
        mean_abs_dx_m=float(np.abs(c_rels[:, 0]).mean()),
        mean_abs_dy_m=float(np.abs(c_rels[:, 1]).mean()),
        mean_abs_dz_m=float(np.abs(c_rels[:, 2]).mean()),
        mean_act_rms=float(np.sqrt(act_sq / np.maximum(1.0, act_cnt)).mean()),
        mean_max_roll_deg_s=float(max_roll.mean()),
        mean_vis_pct=float((100.0 * vis_steps / np.maximum(1.0, free_steps)).mean()),
    )


def _save_outer_checkpoint(
    run_dir: Path,
    tag: str,
    inner_ckpt: str | Path,
    net: GpuAsymmetricActorCritic,
    actor_rms: TorchRunningMeanStd,
    critic_rms: TorchRunningMeanStd,
    ret_rms: TorchRunningMeanStd,
    obs_stack: int,
    actor_dim: int,
    critic_dim: int,
    state: dict,
    num_timesteps: int,
    feature_version: int = OUTER_FEATURE_VERSION,
    actor_hidden: int = 256,
):
    ckpt = dict(
        inner_ckpt=str(Path(inner_ckpt).resolve()),
        policy_net_state_dict=net.policy_net.state_dict(),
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
        outer_hidden_dim=int(actor_hidden),
        fin_neutral_mode=str(state.get("fin_neutral_mode", "flow_aligned")),
        mixer_version=int(state.get("mixer_version", 2)),
        curriculum=float(state.get("curriculum_level", 0.0)),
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


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Hierarchical Outer-Loop Visual Guidance Trainer")
    parser.add_argument("--inner-ckpt", type=str, default=None, help="Path to Stage 1 best_inner_loop.pt (auto-latest if omitted)")
    parser.add_argument("--resume", type=str, default=None, help="Existing outer_hier_* run directory to resume")
    parser.add_argument("--total-timesteps", type=int, default=80_000_000)
    parser.add_argument("--n-envs", type=int, default=8192)
    parser.add_argument("--n-steps", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--n-epochs", type=int, default=6)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--nice", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--obs-stack", type=int, default=10)
    parser.add_argument("--outer-hidden-dim", type=int, default=256)
    parser.add_argument("--init-curriculum", type=float, default=-1.0)
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--save-freq", type=int, default=2_000_000)
    parser.add_argument("--eval-freq", type=int, default=2_000_000)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-min", type=float, default=5e-5)
    parser.add_argument("--kl-target", type=float, default=0.0, help="Isaac Lab Adaptive KL target (e.g. 0.012; 0=cosine LR)")
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--min-std", type=float, default=0.10)
    parser.add_argument("--reset-std", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--target-mode", type=str, default="base", choices=["base", "outpost"])
    args = parser.parse_args()

    if args.cpu_threads > 0:
        torch.set_num_threads(int(args.cpu_threads))
    if args.nice > 0 and hasattr(os, "nice"):
        try:
            os.nice(int(args.nice))
        except OSError:
            pass
    if STOP_FLAG_PATH.exists():
        try:
            STOP_FLAG_PATH.unlink()
        except OSError:
            pass

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    use_curriculum = not args.no_curriculum
    resume_ckpt = None
    if args.resume:
        run_dir = Path(args.resume).resolve()
        ckpt_file = run_dir / "latest_outer_loop.pt"
        if not ckpt_file.exists():
            ckpt_file = run_dir / "best_outer_loop.pt"
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Missing latest_outer_loop.pt in {run_dir}")
        resume_ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
        st_path = run_dir / "train_state.json"
        state = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else {}
        inner_ckpt = Path(args.inner_ckpt) if args.inner_ckpt else Path(resume_ckpt["inner_ckpt"])
        if not inner_ckpt.exists():
            inner_ckpt = _find_latest_inner_ckpt()
        obs_stack = int(resume_ckpt.get("obs_stack", args.obs_stack))
        feature_version = int(resume_ckpt.get("outer_feature_version", 1))
        actor_hidden = int(resume_ckpt.get("outer_hidden_dim", 128))
        cur = float(state.get("curriculum_level", resume_ckpt.get("curriculum", 0.0)))
        if args.init_curriculum >= 0.0:
            cur = float(np.clip(args.init_curriculum, 0.0, 1.25))
        num_timesteps = int(state.get("num_timesteps", resume_ckpt.get("num_timesteps", 0)))
        state["curriculum_level"] = round(cur, 3)
        state["use_curriculum"] = use_curriculum
        state["physics_backend"] = "warp_hierarchical"
        state["eval_backend"] = "warp_hierarchical"
        print(f"[Stage 2 Resume] {run_dir} (steps={num_timesteps:,}, cur={cur:.2f}, v={feature_version}, hid={actor_hidden}, inner={inner_ckpt.name})", flush=True)
    else:
        inner_ckpt = Path(args.inner_ckpt).resolve() if args.inner_ckpt else _find_latest_inner_ckpt()
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = (MODELS_ROOT / (args.run_name or f"outer_hier_{stamp}")).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        obs_stack = max(1, int(args.obs_stack))
        feature_version = OUTER_FEATURE_VERSION
        actor_hidden = int(args.outer_hidden_dim)
        cur = (0.0 if use_curriculum else 1.25) if args.init_curriculum < 0.0 else float(np.clip(args.init_curriculum, 0.0, 1.25))
        num_timesteps = 0
        state = dict(
            run_dir=str(run_dir),
            seed=int(args.seed),
            n_envs=int(args.n_envs),
            sim_engine="warp_hierarchical",
            physics_backend="warp_hierarchical",
            eval_backend="warp_hierarchical",
            inner_ckpt=str(inner_ckpt),
            use_rail=True,
            use_curriculum=use_curriculum,
            curriculum_level=round(cur, 3),
            action_space="hierarchical_2d_overload",
            outer_feature_version=int(feature_version),
            outer_hidden_dim=int(actor_hidden),
            fin_neutral_mode="flow_aligned",
            mixer_version=2,
            target_mode=str(args.target_mode),
            obs_stack=int(obs_stack),
            num_timesteps=0,
            best_eval_reward=-1e9,
            best_eval_step=-1,
            best_eval_curriculum=-1.0,
        )
        print(f"[Stage 2 New] {run_dir} (B={args.n_envs}, cur={cur:.2f}, v={feature_version}, hid={actor_hidden}, inner={inner_ckpt})", flush=True)

    scene_bundle = build_fast_scene_bundle(use_rail=True)
    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt,
        num_envs=args.n_envs,
        device=str(device),
        curriculum_level=cur,
        use_rail=True,
        domain_randomization=True,
        seed=args.seed,
        scene_bundle=scene_bundle,
        outer_obs_stack=obs_stack,
        feature_version=feature_version,
        target_mode=str(args.target_mode),
    )
    env.env.fast_training_info = True
    if args.target_mode == "outpost":
        ls = env.env.rand_cfg["launch_speed"]
        ls["ref_speed_m_s"] = 14.35
        ls["value_m_s"] = 14.35
        sc = float(ls.get("scatter_m_s", 0.22)) * 0.85
        ls["scatter_m_s"] = round(sc, 3)
        ls["range_m_s"] = [round(14.35 - 2.8 * sc, 2), round(14.35 + 2.8 * sc, 2)]

    net = GpuAsymmetricActorCritic(env.actor_dim, env.critic_dim, 2, actor_hidden=actor_hidden).to(device)
    actor_rms = TorchRunningMeanStd((env.actor_dim,), device=device)
    critic_rms = TorchRunningMeanStd((env.critic_dim,), device=device)
    ret_rms = TorchRunningMeanStd((), device=device)

    if resume_ckpt is not None:
        net.policy_net.load_state_dict(resume_ckpt["policy_net_state_dict"])
        net.action_net.load_state_dict(resume_ckpt["action_net_state_dict"])
        if "value_net_state_dict" in resume_ckpt:
            net.value_net_mlp.load_state_dict(resume_ckpt["value_net_state_dict"])
            net.value_head.load_state_dict(resume_ckpt["value_head_state_dict"])
        if "log_std" in resume_ckpt:
            with torch.no_grad():
                net.log_std.copy_(resume_ckpt["log_std"].to(device))
        actor_rms.mean.copy_(resume_ckpt["actor_mean"].to(device=device, dtype=torch.float64))
        actor_rms.var.copy_(resume_ckpt["actor_var"].to(device=device, dtype=torch.float64))
        actor_rms.count = float(resume_ckpt.get("actor_count", 1e5))
        if "critic_mean" in resume_ckpt:
            critic_rms.mean.copy_(resume_ckpt["critic_mean"].to(device=device, dtype=torch.float64))
            critic_rms.var.copy_(resume_ckpt["critic_var"].to(device=device, dtype=torch.float64))
            critic_rms.count = float(resume_ckpt.get("critic_count", 1e5))
        if "ret_var" in resume_ckpt:
            ret_rms.var.copy_(resume_ckpt["ret_var"].to(device=device, dtype=torch.float64))
            ret_rms.count = float(resume_ckpt.get("ret_count", 1e5))

    if args.reset_std > 0.0:
        with torch.no_grad():
            net.log_std.fill_(math.log(float(args.reset_std)))
        print(f"[Override] Force-reset Action Std -> {args.reset_std:.3f}", flush=True)

    if num_timesteps >= int(args.total_timesteps):
        print(f"Already at {num_timesteps:,} >= {args.total_timesteps:,} steps.", flush=True)
        return

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    B = env.num_envs
    T = int(args.n_steps)
    gamma, gae_lambda, clip_range, vf_coef, max_grad_norm = 0.99, 0.95, 0.2, 0.5, 0.5
    min_log_std = math.log(max(0.02, float(args.min_std)))

    buf_actor = torch.zeros((T, B, env.actor_dim), device=device)
    buf_critic = torch.zeros((T, B, env.critic_dim), device=device)
    buf_actions = torch.zeros((T, B, 2), device=device)
    buf_logprobs = torch.zeros((T, B), device=device)
    buf_rewards = torch.zeros((T, B), device=device)
    buf_dones = torch.zeros((T, B), device=device)
    buf_values = torch.zeros((T, B), device=device)
    running_ret = torch.zeros(B, device=device)

    env.reset_all()
    zero_act = torch.zeros((B, 2), device=device)
    for bk in range(80):
        env.step(zero_act)
        s0, s1 = (bk * B) // 80, ((bk + 1) * B) // 80
        if s1 > s0:
            env.reset_idx(torch.arange(s0, s1, device=device, dtype=torch.long))
    obs_raw = env.build_obs()
    actor_rms.update(obs_raw["actor"])
    critic_rms.update(obs_raw["critic"])
    obs_actor = actor_rms.normalize(obs_raw["actor"])
    obs_critic = critic_rms.normalize(obs_raw["critic"])

    ep_rew_buf: deque[float] = deque(maxlen=max(2048, B))
    ep_succ_buf: deque[float] = deque(maxlen=max(2048, B))
    ep_base_buf: deque[float] = deque(maxlen=max(2048, B))

    last_save_step = num_timesteps
    last_eval_step = num_timesteps
    t0 = time.perf_counter()
    last_status_t = 0.0
    last_rollout_t = 0.0
    step0 = num_timesteps
    iteration = 0

    def _push_live_status(running: bool = True):
        elapsed_s = max(1e-3, time.perf_counter() - t0)
        fps_now = (num_timesteps - step0) / elapsed_s if num_timesteps > step0 else 0.0
        write_live_status(dict(
            running=bool(running),
            run_dir=str(run_dir),
            step=int(num_timesteps),
            total_steps=int(args.total_timesteps),
            curriculum=round(cur, 3),
            fps=round(fps_now, 1) if running else 0.0,
            last_eval=state.get("last_eval"),
            best_eval=state.get("best_eval_metrics"),
            wall_time=time.time(),
        ))

    _push_live_status(running=True)
    adaptive_lr = float(args.lr)
    lr_max_a = max(float(args.lr) * 2.0, 6.0e-4)

    try:
        while num_timesteps < int(args.total_timesteps):
            iteration += 1
            with torch.no_grad():
                net.log_std.clamp_(min=min_log_std)

            for step_t in range(T):
                buf_actor[step_t] = obs_actor
                buf_critic[step_t] = obs_critic
                with torch.no_grad():
                    action, logprob, _, value = net.get_action_and_value(obs_actor, obs_critic)
                buf_actions[step_t] = action
                buf_logprobs[step_t] = logprob
                buf_values[step_t] = value

                obs_raw, rew_raw, dones, info = env.step(action)
                num_timesteps += B

                running_ret = running_ret * gamma + rew_raw
                ret_rms.update(running_ret)
                rew_norm = (rew_raw / torch.sqrt(ret_rms.var + 1e-8)).clamp(-10.0, 10.0)
                if "trunc_ids" in info:
                    with torch.no_grad():
                        tc = critic_rms.normalize(info["trunc_critic_obs"])
                        rew_norm[info["trunc_ids"]] += gamma * net.get_value(tc)

                buf_rewards[step_t] = rew_norm
                buf_dones[step_t] = dones.float()
                running_ret = torch.where(dones, torch.zeros_like(running_ret), running_ret)

                if info.get("finished_count", 0) > 0:
                    ep_rew_buf.extend(info["ep_rewards"].tolist())
                    ep_succ_buf.extend(info["ep_is_success"].astype(float).tolist())
                    ep_base_buf.extend(info["ep_is_base_hit"].astype(float).tolist())

                actor_rms.update(obs_raw["actor"])
                critic_rms.update(obs_raw["critic"])
                obs_actor = actor_rms.normalize(obs_raw["actor"])
                obs_critic = critic_rms.normalize(obs_raw["critic"])

            with torch.no_grad():
                next_value = net.get_value(obs_critic)
                advantages = torch.zeros_like(buf_rewards)
                last_gae = torch.zeros(B, device=device)
                for step_t in reversed(range(T)):
                    next_non_term = 1.0 - buf_dones[step_t]
                    next_val = next_value if step_t == T - 1 else buf_values[step_t + 1]
                    delta = buf_rewards[step_t] + gamma * next_val * next_non_term - buf_values[step_t]
                    last_gae = delta + gamma * gae_lambda * next_non_term * last_gae
                    advantages[step_t] = last_gae
                returns = advantages + buf_values

            y_true = returns.reshape(-1)
            y_pred = buf_values.reshape(-1)
            var_y = torch.var(y_true)
            ev_val = float((1.0 - torch.var(y_true - y_pred) / var_y).item()) if float(var_y.item()) > 1e-8 else 0.0

            flat_actor = buf_actor.reshape(-1, env.actor_dim)
            flat_critic = buf_critic.reshape(-1, env.critic_dim)
            flat_actions = buf_actions.reshape(-1, 2)
            flat_logprobs = buf_logprobs.reshape(-1)
            flat_adv = advantages.reshape(-1)
            flat_returns = returns.reshape(-1)

            N_total = T * B
            mb_size = min(int(args.batch_size), N_total)
            if float(args.kl_target) > 0.0:
                cur_lr = adaptive_lr
            else:
                prog = min(1.0, max(0.0, float(num_timesteps - step0) / max(1.0, float(int(args.total_timesteps) - step0))))
                cur_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            all_kls = []
            for _ in range(args.n_epochs):
                perm = torch.randperm(N_total, device=device)
                epoch_kls = []
                for start in range(0, N_total, mb_size):
                    idx = perm[start : start + mb_size]
                    _, new_lp, entropy, new_val = net.get_action_and_value(flat_actor[idx], flat_critic[idx], flat_actions[idx])
                    log_ratio = new_lp - flat_logprobs[idx]
                    ratio = torch.exp(log_ratio)
                    mb_adv = flat_adv[idx]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)).mean()
                    vf_loss = 0.5 * ((new_val - flat_returns[idx]) ** 2).mean()
                    ent_loss = -entropy.mean()
                    loss = pg_loss + vf_coef * vf_loss + args.ent_coef * ent_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
                    optimizer.step()
                    with torch.no_grad():
                        kl_v = float(((ratio - 1.0) - log_ratio).mean().item())
                        epoch_kls.append(kl_v)
                        all_kls.append(kl_v)
                if np.mean(epoch_kls) > 0.02:
                    break
            if float(args.kl_target) > 0.0 and all_kls:
                mean_kl = float(np.mean(all_kls))
                if mean_kl > float(args.kl_target) * 2.0:
                    adaptive_lr = max(float(args.lr_min), adaptive_lr / 1.5)
                elif mean_kl < float(args.kl_target) * 0.5:
                    adaptive_lr = min(lr_max_a, adaptive_lr * 1.5)

            with torch.no_grad():
                net.log_std.clamp_(min=min_log_std)

            now = time.perf_counter()
            if ep_rew_buf and (now - last_rollout_t >= 1.5 or iteration <= 2):
                last_rollout_t = now
                roll_rec = dict(
                    type="rollout",
                    step=int(num_timesteps),
                    ep_rew_mean=round(float(np.mean(ep_rew_buf)), 3),
                    success_rate=round(float(np.mean(ep_succ_buf)), 4),
                    base_hit_rate=round(float(np.mean(ep_base_buf)), 4),
                    explained_variance=round(ev_val, 4),
                    std=round(float(net.log_std.exp().mean().item()), 4),
                )
                with (run_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(roll_rec, ensure_ascii=False) + "\n")

            if iteration % 10 == 0:
                elapsed = max(1e-3, time.perf_counter() - t0)
                fps = (num_timesteps - step0) / elapsed
                mr = float(np.mean(ep_rew_buf)) if ep_rew_buf else 0.0
                ms = 100.0 * float(np.mean(ep_succ_buf)) if ep_succ_buf else 0.0
                mb = 100.0 * float(np.mean(ep_base_buf)) if ep_base_buf else 0.0
                std_v = float(net.log_std.exp().mean().item())
                print(
                    f"  step={num_timesteps:10,d} cur={cur:.2f} | FPS={fps:6,.0f} | rew={mr:+6.1f} | "
                    f"plate={ms:5.1f}% base={mb:5.1f}% | ev={ev_val:.3f} std={std_v:.3f}",
                    flush=True,
                )

            if now - last_status_t >= 1.0:
                last_status_t = now
                _push_live_status(running=True)

            if (num_timesteps - last_save_step) >= int(args.save_freq):
                last_save_step = num_timesteps
                _save_outer_checkpoint(
                    run_dir, "latest", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
                    obs_stack, env.actor_dim, env.critic_dim, state, num_timesteps,
                    feature_version=feature_version, actor_hidden=actor_hidden,
                )

            if (num_timesteps - last_eval_step) >= int(args.eval_freq) or num_timesteps >= int(args.total_timesteps):
                last_eval_step = num_timesteps
                ev = evaluate_outer(
                    inner_ckpt, net, actor_rms, scene_bundle, cur,
                    n_episodes=int(args.eval_episodes), outer_obs_stack=obs_stack,
                    feature_version=feature_version, target_mode=str(args.target_mode),
                )
                state["last_eval"] = ev
                hist_rec = dict(type="eval", step=int(num_timesteps), **ev)
                with (run_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(hist_rec, ensure_ascii=False) + "\n")
                eval_tag = f"cur=1.00(mix1.25)" if cur > 1.05 else f"cur={cur:.2f}"
                print(
                    f"  [Eval @ {num_timesteps:,} | {eval_tag} | Hierarchical-v{feature_version}] hit_rate={ev['hit_rate_pct']:.1f}% "
                    f"(base+plate={ev['base_hit_rate_pct']:.1f}%) | "
                    f"dXYZ=({ev['mean_abs_dx_m']:.3f},{ev['mean_abs_dy_m']:.3f},{ev['mean_abs_dz_m']:.3f})m "
                    f"med3D={ev['median_min_dist_m']:.3f}m | vis={ev['mean_vis_pct']:.0f}% | mean_rew={ev['mean_reward']:.1f}",
                    flush=True,
                )
                _save_outer_checkpoint(
                    run_dir, "latest", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
                    obs_stack, env.actor_dim, env.critic_dim, state, num_timesteps,
                    feature_version=feature_version, actor_hidden=actor_hidden,
                )
                eval_cur_val = float(ev["curriculum"])
                if eval_cur_val > state.get("best_eval_curriculum", -1.0) + 1e-6 or (
                    abs(eval_cur_val - state.get("best_eval_curriculum", -1.0)) <= 1e-6
                    and ev["mean_reward"] > state.get("best_eval_reward", -1e9)
                ):
                    state["best_eval_reward"] = ev["mean_reward"]
                    state["best_eval_metrics"] = ev
                    state["best_eval_step"] = int(num_timesteps)
                    state["best_eval_curriculum"] = round(eval_cur_val, 3)
                    _save_outer_checkpoint(
                        run_dir, "best", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
                        obs_stack, env.actor_dim, env.critic_dim, state, num_timesteps,
                        feature_version=feature_version, actor_hidden=actor_hidden,
                    )

                if use_curriculum and cur < 1.0:
                    if cur < 0.05:
                        gate = 98.0
                    elif cur <= 0.20:
                        gate = 85.0
                    elif cur <= 0.35:
                        gate = 75.0
                    elif cur <= 0.55:
                        gate = 65.0
                    else:
                        gate = 55.0
                    if ev["hit_rate_pct"] >= gate and ev["base_hit_rate_pct"] >= 95.0:
                        next_c = next((s for s in CURRICULUM_STAGES if s > cur + 1e-6), 1.0)
                        print(f"  [CURRICULUM UP] {cur:.2f} -> {next_c:.2f} (plate={ev['hit_rate_pct']:.1f}% >= {gate:.0f}%)", flush=True)
                        cur = next_c
                        state["curriculum_level"] = round(cur, 3)
                        env.set_curriculum(cur)
                        with torch.no_grad():
                            net.log_std.fill_(math.log(0.25))
                _push_live_status(running=True)

            if STOP_FLAG_PATH.exists():
                print("[Safe Pause] Stop flag detected — saving latest checkpoint and exiting cleanly.", flush=True)
                try:
                    STOP_FLAG_PATH.unlink()
                except OSError:
                    pass
                break
    finally:
        _save_outer_checkpoint(
            run_dir, "latest", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
            obs_stack, env.actor_dim, env.critic_dim, state, num_timesteps,
            feature_version=feature_version, actor_hidden=actor_hidden,
        )
        _push_live_status(running=False)
        print(f"[Stage 2 Saved] {run_dir / 'latest_outer_loop.pt'} (steps={num_timesteps:,})", flush=True)


if __name__ == "__main__":
    main()
