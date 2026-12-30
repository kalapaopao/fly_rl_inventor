"""Stage 1 Inner-Loop Aerodynamic Overload (Specific Force) GPU Trainer (MuJoCo Warp).

Trains a 100% Sim2Real onboard IMU-only inner-loop flight controller:
  [6-frame IMU + prev_action + commanded (a_x_cmd, a_y_cmd) in +-3.5 m/s^2] -> 4 tail fins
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

from dart_rl_env import build_fast_scene_bundle
from inner_loop_env import InnerLoopOverloadEnv
from train_rl_gpu import GpuAsymmetricActorCritic, TorchRunningMeanStd

ROOT = _REPO_ROOT
INNER_MODELS_ROOT = ROOT / "runs" / "rl_models"


@torch.no_grad()
def evaluate_step_responses(net: GpuAsymmetricActorCritic, actor_rms: TorchRunningMeanStd, scene_bundle: dict, obs_stack: int = 6):
    """Run deterministic step-response tests across 5 canonical overload maneuvers (B=64 full DR)."""
    B = 64
    env = InnerLoopOverloadEnv(
        num_envs=B,
        device="cuda",
        curriculum_level=1.0,
        domain_randomization=True,
        seed=9999,
        scene_bundle=scene_bundle,
        obs_stack=obs_stack,
        max_flight_s=1.5,
    )
    cases = [
        ("Hold Ballistic (0, 0)", 0.0, 0.0),
        ("Pull Lift  (0, +4.0)", 0.0, +4.0),
        ("Push Down  (0, -4.0)", 0.0, -4.0),
        ("Turn +X   (+4.0, 0)", +4.0, 0.0),
        ("Turn -X   (-4.0, 0)", -4.0, 0.0),
    ]
    print("\n=== Stage 1 Overload Inner-Loop Step-Response Acceptance (B=64, Full DR=1.0, 1.0s) ===", flush=True)
    summary = {}
    for label, ax_cmd, ay_cmd in cases:
        torch.manual_seed(2026)
        env.gen.manual_seed(2026)
        env.reset_all()
        env.cmd_accel_xy[:, 0] = ax_cmd
        env.cmd_accel_xy[:, 1] = ay_cmd
        env.cmd_timer_steps[:] = 999
        f0 = env._build_actor_frame_subset(env.b_idx)
        env.obs_history[:] = f0.unsqueeze(1).expand(B, env.obs_stack, env.obs_frame_dim)
        obs = env._build_obs()

        ax_vals, ay_vals, ax_errs, ay_errs, r_errs = [], [], [], [], []
        for s in range(50):
            oa = actor_rms.normalize(obs["actor"])
            act = torch.clamp(net.action_net(net.policy_net(oa)), -1.0, 1.0)
            obs, _, _, _ = env.step(act)
            if s >= 8:  # steady-state after 0.16s transient
                a = env.last_true_accel_b
                om = env.omega_b * (180.0 / math.pi)
                ax_vals.append(float(a[:, 0].mean().item()))
                ay_vals.append(float(a[:, 1].mean().item()))
                ax_errs.append(float((a[:, 0] - ax_cmd).abs().mean().item()))
                ay_errs.append(float((a[:, 1] - ay_cmd).abs().mean().item()))
                r_errs.append(float(om[:, 2].abs().mean().item()))
        axm, aym = float(np.mean(ax_vals)), float(np.mean(ay_vals))
        axe, aye, re = float(np.mean(ax_errs)), float(np.mean(ay_errs)), float(np.mean(r_errs))
        print(
            f"  [{label:22s}] actual=({axm:+5.2f}, {aym:+5.2f}) m/s^2 | "
            f"MAE ax={axe:4.2f} ay={aye:4.2f} m/s^2 | roll={re:4.1f} deg/s",
            flush=True,
        )
        summary[label] = dict(ax_mean=axm, ay_mean=aym, ax_mae=axe, ay_mae=aye, roll_mae_dps=re)
    del env
    torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description="Stage 1 Inner-Loop Overload Tracking GPU PPO Trainer")
    parser.add_argument("--total-timesteps", type=int, default=12_000_000)
    parser.add_argument("--n-envs", type=int, default=4096)
    parser.add_argument("--n-steps", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--n-epochs", type=int, default=6)
    parser.add_argument("--obs-stack", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-min", type=float, default=5e-5)
    parser.add_argument("--ent-coef", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (INNER_MODELS_ROOT / (args.run_name or f"inner_overload_{stamp}")).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Stage 1 Overload Inner-Loop] Saving to {run_dir} (B={args.n_envs}, total={args.total_timesteps:,})", flush=True)

    scene_bundle = build_fast_scene_bundle(use_rail=False)
    env = InnerLoopOverloadEnv(
        num_envs=args.n_envs,
        device="cuda",
        curriculum_level=1.0,
        domain_randomization=True,
        seed=args.seed,
        scene_bundle=scene_bundle,
        obs_stack=args.obs_stack,
        max_flight_s=2.0,
    )

    net = GpuAsymmetricActorCritic(env.actor_dim, env.critic_dim, 4).to(device)
    actor_rms = TorchRunningMeanStd((env.actor_dim,), device=device)
    critic_rms = TorchRunningMeanStd((env.critic_dim,), device=device)
    ret_rms = TorchRunningMeanStd((), device=device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)

    B = env.num_envs
    T = int(args.n_steps)
    gamma, gae_lambda, clip_range, vf_coef, max_grad_norm = 0.98, 0.95, 0.2, 0.5, 0.5
    min_log_std = math.log(0.06)

    buf_actor = torch.zeros((T, B, env.actor_dim), device=device)
    buf_critic = torch.zeros((T, B, env.critic_dim), device=device)
    buf_actions = torch.zeros((T, B, 4), device=device)
    buf_logprobs = torch.zeros((T, B), device=device)
    buf_rewards = torch.zeros((T, B), device=device)
    buf_dones = torch.zeros((T, B), device=device)
    buf_values = torch.zeros((T, B), device=device)
    running_ret = torch.zeros(B, device=device)

    obs_raw = env.reset_all()
    actor_rms.update(obs_raw["actor"])
    critic_rms.update(obs_raw["critic"])
    obs_actor = actor_rms.normalize(obs_raw["actor"])
    obs_critic = critic_rms.normalize(obs_raw["critic"])

    ep_rew_buf: deque[float] = deque(maxlen=2048)
    ep_ax_buf: deque[float] = deque(maxlen=2048)
    ep_ay_buf: deque[float] = deque(maxlen=2048)
    ep_r_buf: deque[float] = deque(maxlen=2048)

    num_timesteps = 0
    best_rew = -1e9
    t0 = time.perf_counter()
    iteration = 0

    while num_timesteps < args.total_timesteps:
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
                    t_val = net.get_value(tc)
                    rew_norm[info["trunc_ids"]] += gamma * t_val

            buf_rewards[step_t] = rew_norm
            buf_dones[step_t] = dones.float()
            running_ret = torch.where(dones, torch.zeros_like(running_ret), running_ret)

            if info.get("finished_count", 0) > 0:
                ep_rew_buf.extend(info["ep_rewards"].tolist())
                ep_ax_buf.extend(info["ep_ax_err_ms2"].tolist())
                ep_ay_buf.extend(info["ep_ay_err_ms2"].tolist())
                ep_r_buf.extend(info["ep_roll_dps"].tolist())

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

        flat_actor = buf_actor.reshape(-1, env.actor_dim)
        flat_critic = buf_critic.reshape(-1, env.critic_dim)
        flat_actions = buf_actions.reshape(-1, 4)
        flat_logprobs = buf_logprobs.reshape(-1)
        flat_adv = advantages.reshape(-1)
        flat_returns = returns.reshape(-1)

        N_total = T * B
        mb_size = min(int(args.batch_size), N_total)
        prog = min(1.0, float(num_timesteps) / max(1.0, float(args.total_timesteps)))
        cur_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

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
                    epoch_kls.append(float(((ratio - 1.0) - log_ratio).mean().item()))
            if np.mean(epoch_kls) > 0.02:
                break

        with torch.no_grad():
            net.log_std.clamp_(min=min_log_std)

        if iteration % 15 == 0 or num_timesteps >= args.total_timesteps:
            elapsed = max(1e-3, time.perf_counter() - t0)
            fps = num_timesteps / elapsed
            mr = float(np.mean(ep_rew_buf)) if ep_rew_buf else 0.0
            maxe = float(np.mean(ep_ax_buf)) if ep_ax_buf else 0.0
            maye = float(np.mean(ep_ay_buf)) if ep_ay_buf else 0.0
            mroll = float(np.mean(ep_r_buf)) if ep_r_buf else 0.0
            std_v = float(net.log_std.exp().mean().item())
            print(
                f"  step={num_timesteps:10,d} | FPS={fps:6,.0f} | rew={mr:+6.1f} | "
                f"ax_err={maxe:4.2f} ay_err={maye:4.2f} m/s^2 | roll={mroll:4.1f} deg/s | std={std_v:.3f}",
                flush=True,
            )
            if mr > best_rew and ep_rew_buf:
                best_rew = mr
                ckpt = dict(
                    mode="overload_xy",
                    policy_net_state_dict=net.policy_net.state_dict(),
                    action_net_state_dict=net.action_net.state_dict(),
                    value_net_state_dict=net.value_net_mlp.state_dict(),
                    value_head_state_dict=net.value_head.state_dict(),
                    log_std=net.log_std.detach().cpu(),
                    actor_mean=actor_rms.mean.detach().cpu(),
                    actor_var=actor_rms.var.detach().cpu(),
                    obs_stack=env.obs_stack,
                    obs_frame_dim=env.obs_frame_dim,
                    actor_dim=env.actor_dim,
                    critic_dim=env.critic_dim,
                    cmd_accel_max=env.cmd_accel_max,
                    fin_neutral_mode=env.fin_neutral_mode,
                    mixer_version=2,
                    num_timesteps=num_timesteps,
                    mean_reward=mr,
                    ax_err_ms2=maxe,
                    ay_err_ms2=maye,
                    roll_dps=mroll,
                )
                torch.save(ckpt, str(run_dir / "best_inner_loop.pt"))

    best_ckpt = torch.load(str(run_dir / "best_inner_loop.pt"), map_location=device)
    net.policy_net.load_state_dict(best_ckpt["policy_net_state_dict"])
    net.action_net.load_state_dict(best_ckpt["action_net_state_dict"])
    actor_rms.mean.copy_(best_ckpt["actor_mean"].to(device))
    actor_rms.var.copy_(best_ckpt["actor_var"].to(device))
    del env
    torch.cuda.empty_cache()

    summary = evaluate_step_responses(net, actor_rms, scene_bundle, obs_stack=args.obs_stack)
    (run_dir / "inner_loop_report.json").write_text(
        json.dumps(dict(best_reward=best_rew, step_responses=summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[Stage 1 DONE] Saved best overload inner-loop controller to: {run_dir / 'best_inner_loop.pt'}", flush=True)


if __name__ == "__main__":
    main()
