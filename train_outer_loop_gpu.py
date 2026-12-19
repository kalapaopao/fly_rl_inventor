"""Stage 2 Hierarchical Outer-Loop Visual Guidance GPU Trainer (MuJoCo Warp).

Trains a lightweight 2D-action outer-loop visual guidance policy on top of a frozen
Stage 1 Inner-Loop Overload Controller (best_inner_loop.pt).
Supports automatic curriculum progression (cur = 0.0 -> 0.25 -> 0.50 -> 0.75 -> 1.0)
so we first verify >80% top-plate hit rate at cur=0.0, then smoothly scale to full DR!
"""
from __future__ import annotations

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
from outer_loop_env import OuterLoopGuidedEnv
from train_rl_gpu import GpuAsymmetricActorCritic, TorchRunningMeanStd

ROOT = Path(__file__).resolve().parent
MODELS_ROOT = ROOT / "runs" / "rl_models"
CURRICULUM_STAGES = [0.0, 0.25, 0.50, 0.75, 1.0]


@torch.no_grad()
def evaluate_outer(
    inner_ckpt: str | Path,
    net: GpuAsymmetricActorCritic,
    actor_rms: TorchRunningMeanStd,
    scene_bundle: dict,
    curriculum: float,
    n_episodes: int = 64,
    outer_obs_stack: int = 10,
) -> dict:
    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt,
        num_envs=n_episodes,
        device="cuda",
        curriculum_level=curriculum,
        use_rail=True,
        domain_randomization=(curriculum > 0.0),
        seed=99999,
        scene_bundle=scene_bundle,
        outer_obs_stack=outer_obs_stack,
    )
    obs = env.reset_all()
    done_once = np.zeros(n_episodes, dtype=bool)
    codes = np.zeros(n_episodes, dtype=int)
    min_d = np.zeros(n_episodes)
    rews = np.zeros(n_episodes)
    c_rels = np.zeros((n_episodes, 3))

    for _ in range(180):
        oa = actor_rms.normalize(obs["actor"])
        act = torch.clamp(net.action_net(net.policy_net(oa)), -1.0, 1.0)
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
        curriculum=float(curriculum),
        plate_pct=float(100.0 * (codes == 1).mean()),
        base_pct=float(100.0 * ((codes == 1) | (codes == 2)).mean()),
        ground_pct=float(100.0 * (codes == 3).mean()),
        mean_rew=float(rews.mean()),
        med3d_m=float(np.median(min_d)),
        mean_abs_dx=float(np.abs(c_rels[:, 0]).mean()),
        mean_abs_dy=float(np.abs(c_rels[:, 1]).mean()),
        mean_abs_dz=float(np.abs(c_rels[:, 2]).mean()),
    )


def main():
    parser = argparse.ArgumentParser(description="Stage 2 Hierarchical Outer-Loop Visual Guidance Trainer")
    parser.add_argument("--inner-ckpt", type=str, required=True, help="Path to Stage 1 best_inner_loop.pt")
    parser.add_argument("--total-timesteps", type=int, default=30_000_000)
    parser.add_argument("--n-envs", type=int, default=4096)
    parser.add_argument("--n-steps", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--n-epochs", type=int, default=6)
    parser.add_argument("--obs-stack", type=int, default=10)
    parser.add_argument("--init-curriculum", type=float, default=0.0)
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--eval-freq", type=int, default=2_000_000)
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
    run_dir = (MODELS_ROOT / (args.run_name or f"outer_hier_{stamp}")).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    cur = 1.0 if args.no_curriculum else float(np.clip(args.init_curriculum, 0.0, 1.0))
    print(f"[Stage 2 Outer-Loop] Saving to {run_dir} (inner={args.inner_ckpt}, B={args.n_envs}, init_cur={cur:.2f})", flush=True)

    scene_bundle = build_fast_scene_bundle(use_rail=True)
    env = OuterLoopGuidedEnv(
        inner_ckpt_path=args.inner_ckpt,
        num_envs=args.n_envs,
        device="cuda",
        curriculum_level=cur,
        use_rail=True,
        domain_randomization=True,
        seed=args.seed,
        scene_bundle=scene_bundle,
        outer_obs_stack=args.obs_stack,
    )

    net = GpuAsymmetricActorCritic(env.actor_dim, env.critic_dim, 2).to(device)
    actor_rms = TorchRunningMeanStd((env.actor_dim,), device=device)
    critic_rms = TorchRunningMeanStd((env.critic_dim,), device=device)
    ret_rms = TorchRunningMeanStd((), device=device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)

    B = env.num_envs
    T = int(args.n_steps)
    gamma, gae_lambda, clip_range, vf_coef, max_grad_norm = 0.99, 0.95, 0.2, 0.5, 0.5
    min_log_std = math.log(0.08)

    buf_actor = torch.zeros((T, B, env.actor_dim), device=device)
    buf_critic = torch.zeros((T, B, env.critic_dim), device=device)
    buf_actions = torch.zeros((T, B, 2), device=device)
    buf_logprobs = torch.zeros((T, B), device=device)
    buf_rewards = torch.zeros((T, B), device=device)
    buf_dones = torch.zeros((T, B), device=device)
    buf_values = torch.zeros((T, B), device=device)
    running_ret = torch.zeros(B, device=device)

    # Stagger initial flight phases across parallel envs
    env.reset_all()
    zero_act = torch.zeros((B, 2), device=device)
    for bk in range(80):
        env.step(zero_act)
        s0, s1 = (bk * B) // 80, ((bk + 1) * B) // 80
        if s1 > s0:
            env.reset_idx(torch.arange(s0, s1, device=device, dtype=torch.long))
    obs_raw = env.env._build_obs()
    actor_rms.update(obs_raw["actor"])
    critic_rms.update(obs_raw["critic"])
    obs_actor = actor_rms.normalize(obs_raw["actor"])
    obs_critic = critic_rms.normalize(obs_raw["critic"])

    ep_rew_buf: deque[float] = deque(maxlen=2048)
    ep_succ_buf: deque[float] = deque(maxlen=2048)
    ep_base_buf: deque[float] = deque(maxlen=2048)

    num_timesteps = 0
    last_eval_step = 0
    best_plate = -1.0
    t0 = time.perf_counter()
    iteration = 0
    eval_history = []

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

        flat_actor = buf_actor.reshape(-1, env.actor_dim)
        flat_critic = buf_critic.reshape(-1, env.critic_dim)
        flat_actions = buf_actions.reshape(-1, 2)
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

        if iteration % 15 == 0:
            elapsed = max(1e-3, time.perf_counter() - t0)
            fps = num_timesteps / elapsed
            mr = float(np.mean(ep_rew_buf)) if ep_rew_buf else 0.0
            ms = 100.0 * float(np.mean(ep_succ_buf)) if ep_succ_buf else 0.0
            mb = 100.0 * float(np.mean(ep_base_buf)) if ep_base_buf else 0.0
            std_v = float(net.log_std.exp().mean().item())
            print(
                f"  step={num_timesteps:10,d} cur={cur:.2f} | FPS={fps:6,.0f} | rew={mr:+6.1f} | "
                f"plate={ms:5.1f}% base={mb:5.1f}% | std={std_v:.3f}",
                flush=True,
            )

        if (num_timesteps - last_eval_step) >= args.eval_freq or num_timesteps >= args.total_timesteps:
            last_eval_step = num_timesteps
            ev = evaluate_outer(args.inner_ckpt, net, actor_rms, scene_bundle, cur, n_episodes=64, outer_obs_stack=args.obs_stack)
            ev["step"] = num_timesteps
            eval_history.append(ev)
            print(
                f"  [EVAL @ {num_timesteps:,} cur={cur:.2f}] plate={ev['plate_pct']:5.1f}% base={ev['base_pct']:5.1f}% "
                f"gnd={ev['ground_pct']:4.1f}% | dXYZ=({ev['mean_abs_dx']:.3f},{ev['mean_abs_dy']:.3f},{ev['mean_abs_dz']:.3f}) "
                f"med3D={ev['med3d_m']:.3f}m rew={ev['mean_rew']:.1f}",
                flush=True,
            )
            ckpt = dict(
                inner_ckpt=str(Path(args.inner_ckpt).resolve()),
                policy_net_state_dict=net.policy_net.state_dict(),
                action_net_state_dict=net.action_net.state_dict(),
                actor_mean=actor_rms.mean.detach().cpu(),
                actor_var=actor_rms.var.detach().cpu(),
                obs_stack=args.obs_stack,
                actor_dim=env.actor_dim,
                curriculum=cur,
                num_timesteps=num_timesteps,
                eval_metrics=ev,
            )
            torch.save(ckpt, str(run_dir / "latest_outer_loop.pt"))
            if ev["plate_pct"] >= best_plate:
                best_plate = ev["plate_pct"]
                torch.save(ckpt, str(run_dir / "best_outer_loop.pt"))

            # Automatic curriculum promotion once plate hit rate is solid at current stage
            if (not args.no_curriculum) and cur < 1.0:
                gate = 70.0 if cur < 0.05 else 35.0
                if ev["plate_pct"] >= gate and ev["base_pct"] >= 90.0:
                    next_c = next((s for s in CURRICULUM_STAGES if s > cur + 1e-6), 1.0)
                    print(f"  [CURRICULUM UP] {cur:.2f} -> {next_c:.2f} (plate={ev['plate_pct']:.1f}%)", flush=True)
                    cur = next_c
                    env.set_curriculum(cur)
                    with torch.no_grad():
                        net.log_std.fill_(math.log(0.25))

    (run_dir / "eval_history.json").write_text(json.dumps(eval_history, indent=2), encoding="utf-8")
    print(f"\n[Stage 2 DONE] Best outer-loop saved to: {run_dir / 'best_outer_loop.pt'}", flush=True)


if __name__ == "__main__":
    main()
