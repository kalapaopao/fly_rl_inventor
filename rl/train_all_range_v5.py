"""v5.0 All-Range (16m ~ 28m) Anti-Cheating Visual Guidance Trainer (100% Onboard MLP, RLP1-compatible).

Eliminates distance/time-table overfitting discovered in the 18m OOD test:
  1) Masks out `t_air` (actor_obs[:, 220] = 0.0) so the policy CANNOT memorize a fixed 2.0s schedule
     and MUST rely purely on closed-loop visual (dx, dy, r, lam_dot) + onboard IMU.
  2) Trains uniformly across 16.0m ~ 28.0m with calibrated distance-matched launch speed
     (ref_radius=22.0m, ref_speed=17.36 m/s, slope=0.54 m/s/m, scatter=0.25 m/s).
  3) Evaluates simultaneously at 18m, 22m, and 25.5m (cur=1.00) every 10M steps and saves
     `best_outer_loop.pt` (with `mask_t_air=True`, 100% compatible with rl_policy_controller.py & RLP1).
  4) Finishes with a 5-distance (16m / 18m / 22m / 25.5m / 28m) x 512-episode benchmark report.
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
import copy
import datetime
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn

from dart_rl_env import build_fast_scene_bundle
from outer_loop_env import OUTER_FEATURE_VERSION, OuterLoopGuidedEnv
from train_outer_loop_gpu import _save_outer_checkpoint
from train_rl import STOP_FLAG_PATH, write_live_status
from train_rl_gpu import GpuAsymmetricActorCritic, TorchRunningMeanStd

ROOT = _REPO_ROOT
MODELS_ROOT = ROOT / "runs" / "rl_models"

REF_RADIUS_M = 22.0
REF_SPEED_M_S = 17.12
SPEED_SLOPE = 0.485
SPEED_SCATTER = 0.18


def patch_env_range(env: OuterLoopGuidedEnv, r_min: float, r_max: float, scatter: float = SPEED_SCATTER):
    rc = copy.deepcopy(env.env.rand_cfg)
    r_mid = 0.5 * (r_min + r_max)
    v_mid = REF_SPEED_M_S + SPEED_SLOPE * (r_mid - REF_RADIUS_M)
    v_lo = max(12.0, REF_SPEED_M_S + SPEED_SLOPE * (r_min - REF_RADIUS_M) - 1.0)
    v_hi = min(23.5, REF_SPEED_M_S + SPEED_SLOPE * (r_max - REF_RADIUS_M) + 1.0)
    rc["position"]["inner_radius_m"] = float(r_min)
    rc["position"]["outer_radius_m"] = float(r_max)
    rc["position"]["reference_radius_m"] = float(r_mid)
    ls = rc["launch_speed"]
    ls["distance_matched"] = True
    ls["ref_radius_m"] = float(REF_RADIUS_M)
    ls["ref_speed_m_s"] = float(REF_SPEED_M_S)
    ls["slope_m_s_per_m"] = float(SPEED_SLOPE)
    ls["scatter_m_s"] = float(scatter)
    ls["value_m_s"] = float(v_mid)
    ls["range_m_s"] = [round(v_lo, 3), round(v_hi, 3)]
    env.env.rand_cfg = rc


def _mask_actor_t_air(actor_obs: torch.Tensor) -> torch.Tensor:
    out = actor_obs.clone()
    if out.shape[-1] >= 221:
        out[:, 220] = 0.0
    return out


def _save_v5_checkpoint(
    run_dir: Path,
    tag: str,
    inner_ckpt: Path,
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
    _save_outer_checkpoint(
        run_dir, tag, inner_ckpt, net, actor_rms, critic_rms, ret_rms,
        obs_stack, actor_dim, critic_dim, state, num_timesteps,
        feature_version=feature_version, actor_hidden=actor_hidden,
    )
    # Stamp mask_t_air=True into the saved checkpoint for rl_policy_controller.py
    target = run_dir / f"{tag}_outer_loop.pt"
    ck = torch.load(str(target), map_location="cpu")
    ck["mask_t_air"] = True
    ck["train_range_m"] = [16.0, 28.0]
    tmp = run_dir / f".{tag}_outer_loop.v5.tmp.pt"
    torch.save(ck, str(tmp))
    tmp.replace(target)


@torch.no_grad()
def evaluate_at_distance(
    inner_ckpt: Path,
    net: GpuAsymmetricActorCritic,
    actor_rms: TorchRunningMeanStd,
    scene_bundle: dict,
    dist_m: float,
    n_episodes: int = 100,
    seed: int = 55555,
    obs_stack: int = 10,
    feature_version: int = OUTER_FEATURE_VERSION,
) -> dict:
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
    patch_env_range(env, dist_m - 0.5, dist_m + 0.5, scatter=0.20)
    obs = env.reset_all()
    done_once = np.zeros(n, dtype=bool)
    codes = np.zeros(n, dtype=int)
    min_d = np.zeros(n)
    rews = np.zeros(n)
    c_rels = np.zeros((n, 3))
    ft = np.zeros(n)

    for _ in range(180):
        oa = actor_rms.normalize(_mask_actor_t_air(obs["actor"]))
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
                    ft[b] = float(info["ep_term_time"][i])
        if done_once.all():
            break

    del env
    torch.cuda.empty_cache()
    return dict(
        episodes=n,
        eval_backend="warp_hierarchical",
        curriculum=1.0,
        dist_m=float(dist_m),
        hit_rate_pct=float(100.0 * (codes == 1).mean()),
        base_hit_rate_pct=float(100.0 * ((codes == 1) | (codes == 2)).mean()),
        base_only_rate_pct=float(100.0 * (codes == 2).mean()),
        ground_rate_pct=float(100.0 * (codes == 3).mean()),
        overshot_rate_pct=float(100.0 * (codes == 4).mean()),
        mean_reward=float(rews.mean()),
        mean_min_dist_m=float(min_d.mean()),
        median_min_dist_m=float(np.median(min_d)),
        mean_abs_dx_m=float(np.abs(c_rels[:, 0]).mean()),
        mean_abs_dy_m=float(np.abs(c_rels[:, 1]).mean()),
        mean_abs_dz_m=float(np.abs(c_rels[:, 2]).mean()),
        mean_flight_s=float(np.median(ft)),
    )


def main():
    p = argparse.ArgumentParser(description="v5.0 All-Range (16m~28m) Anti-Cheating Visual Guidance Trainer")
    p.add_argument(
        "--base-ckpt",
        type=str,
        default=str(MODELS_ROOT / "outer_distill_20261222_041111" / "best_outer_loop.pt"),
    )
    p.add_argument("--total-timesteps", type=int, default=300_000_000)
    p.add_argument("--n-envs", type=int, default=8192)
    p.add_argument("--n-steps", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr-start", type=float, default=1.5e-4)
    p.add_argument("--lr-min", type=float, default=2.0e-5)
    p.add_argument("--eval-freq", type=int, default=10_000_000)
    p.add_argument("--bench-episodes", type=int, default=512)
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
    base_ckpt = torch.load(str(Path(args.base_ckpt).resolve()), map_location=device)
    inner_ckpt = Path(base_ckpt["inner_ckpt"]).resolve()
    obs_stack = int(base_ckpt.get("obs_stack", 10))
    fv = int(base_ckpt.get("outer_feature_version", OUTER_FEATURE_VERSION))
    actor_dim = int(base_ckpt["actor_dim"])
    critic_dim = int(base_ckpt["critic_dim"])
    actor_hidden = int(base_ckpt.get("outer_hidden_dim", 256))

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (MODELS_ROOT / f"outer_allrange_v5_{stamp}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    net = GpuAsymmetricActorCritic(
        actor_dim=actor_dim, critic_dim=critic_dim, action_dim=2, actor_hidden=actor_hidden
    ).to(device)
    net.policy_net.load_state_dict(base_ckpt["policy_net_state_dict"])
    net.action_net.load_state_dict(base_ckpt["action_net_state_dict"])
    net.value_net_mlp.load_state_dict(base_ckpt["value_net_state_dict"])
    net.value_head.load_state_dict(base_ckpt["value_head_state_dict"])
    net.log_std.data.fill_(math.log(0.18))

    actor_rms = TorchRunningMeanStd((actor_dim,), device=device)
    actor_rms.mean.copy_(base_ckpt["actor_mean"].to(device))
    actor_rms.var.copy_(base_ckpt["actor_var"].to(device))
    actor_rms.count = float(base_ckpt.get("actor_count", 1e6))

    critic_rms = TorchRunningMeanStd((critic_dim,), device=device)
    critic_rms.mean.copy_(base_ckpt["critic_mean"].to(device))
    critic_rms.var.copy_(base_ckpt["critic_var"].to(device))
    critic_rms.count = float(base_ckpt.get("critic_count", 1e6))

    ret_rms = TorchRunningMeanStd((), device=device)
    ret_rms.var.copy_(base_ckpt["ret_var"].to(device))
    ret_rms.count = float(base_ckpt.get("ret_count", 1e6))

    scene_bundle = build_fast_scene_bundle(use_rail=True)
    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt,
        num_envs=args.n_envs,
        device="cuda",
        curriculum_level=1.0,
        use_rail=True,
        domain_randomization=True,
        seed=501,
        scene_bundle=scene_bundle,
        outer_obs_stack=obs_stack,
        feature_version=fv,
    )
    patch_env_range(env, 16.0, 28.0, scatter=SPEED_SCATTER)

    state = dict(
        run_dir=str(run_dir),
        seed=501,
        n_envs=args.n_envs,
        sim_engine="warp_hierarchical",
        physics_backend="warp_hierarchical",
        eval_backend="warp_hierarchical",
        inner_ckpt=str(inner_ckpt),
        use_rail=True,
        use_curriculum=False,
        curriculum_level=1.0,
        action_space="hierarchical_2d_overload",
        outer_feature_version=fv,
        outer_hidden_dim=actor_hidden,
        fin_neutral_mode="flow_aligned",
        mixer_version=2,
        obs_stack=obs_stack,
        mask_t_air=True,
        train_range_m=[16.0, 28.0],
        num_timesteps=0,
        best_eval_reward=-1e9,
        best_eval_step=-1,
        best_eval_curriculum=1.0,
    )

    print("=" * 88)
    print(f"  v5.0 ALL-RANGE (16m ~ 28m, t_air=MASKED) TRAINER | target={args.total_timesteps:,} steps")
    print("=" * 88, flush=True)

    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr_start, eps=1e-5)
    B, T = args.n_envs, args.n_steps
    buf_oa = torch.zeros((T, B, actor_dim), device=device)
    buf_oc = torch.zeros((T, B, critic_dim), device=device)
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
    last_eval_step = 0
    best_avg_plate = -1.0
    iteration = 0
    t0 = time.perf_counter()

    try:
        while num_timesteps < args.total_timesteps:
            iteration += 1
            frac = min(1.0, num_timesteps / max(args.total_timesteps, 1))
            lr_now = args.lr_min + 0.5 * (args.lr_start - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            with torch.no_grad():
                for t in range(T):
                    oa_raw = _mask_actor_t_air(obs["actor"])
                    actor_rms.update(oa_raw)
                    critic_rms.update(obs["critic"])
                    oa = actor_rms.normalize(oa_raw)
                    oc = critic_rms.normalize(obs["critic"])
                    act, logp, _, val = net.get_action_and_value(oa, oc)
                    buf_oa[t] = oa
                    buf_oc[t] = oc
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
            f_act = buf_act.reshape(N, 2)
            f_logp = buf_logp.reshape(N)
            f_adv = buf_adv.reshape(N)
            f_ret = buf_ret.reshape(N)
            f_val = buf_val.reshape(N)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            y_true = f_ret
            y_pred = f_val
            var_y = torch.var(y_true)
            ev_val = float((1.0 - torch.var(y_true - y_pred) / var_y).item()) if float(var_y.item()) > 1e-8 else 0.0

            critic_only = iteration <= 8
            for _ in range(5):
                perm = torch.randperm(N, device=device)
                for start in range(0, N, args.batch_size):
                    idx = perm[start : start + args.batch_size]
                    _, new_lp, ent, new_v = net.get_action_and_value(f_oa[idx], f_oc[idx], f_act[idx])
                    v_clip = f_val[idx] + torch.clamp(new_v - f_val[idx], -0.2, 0.2)
                    v_loss = 0.5 * torch.max((new_v - f_ret[idx]) ** 2, (v_clip - f_ret[idx]) ** 2).mean()
                    if critic_only:
                        loss = 0.5 * v_loss
                    else:
                        ratio = torch.exp((new_lp - f_logp[idx]).clamp(-20.0, 20.0))
                        a_b = f_adv[idx]
                        p_loss = -torch.min(ratio * a_b, torch.clamp(ratio, 0.85, 1.15) * a_b).mean()
                        loss = p_loss + 0.5 * v_loss - 0.0012 * ent.mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    optimizer.step()

            with torch.no_grad():
                net.log_std.clamp_(math.log(0.08), math.log(0.25))

            if iteration % 15 == 0:
                fps = num_timesteps / max(1e-3, time.perf_counter() - t0)
                ms = 100.0 * float(np.mean(ep_succ_buf)) if ep_succ_buf else 0.0
                mb = 100.0 * float(np.mean(ep_base_buf)) if ep_base_buf else 0.0
                mr = float(np.mean(ep_rew_buf)) if ep_rew_buf else 0.0
                std_v = float(net.log_std.exp().mean().item())
                print(
                    f"  [AllRange-v5] step={num_timesteps:10,d} | FPS={fps:6,.0f} | "
                    f"train_plate={ms:5.1f}% base={mb:5.1f}% | rew={mr:+6.1f} | ev={ev_val:.3f} std={std_v:.3f}",
                    flush=True,
                )
                with (run_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(dict(
                        type="rollout", step=int(num_timesteps),
                        ep_rew_mean=round(mr, 3), success_rate=round(ms / 100.0, 4),
                        base_hit_rate=round(mb / 100.0, 4), explained_variance=round(ev_val, 4),
                        std=round(std_v, 4),
                    )) + "\n")

            if (num_timesteps - last_eval_step) >= args.eval_freq or num_timesteps >= args.total_timesteps:
                last_eval_step = num_timesteps
                ev18 = evaluate_at_distance(inner_ckpt, net, actor_rms, scene_bundle, 18.0, n_episodes=100, obs_stack=obs_stack, feature_version=fv)
                ev22 = evaluate_at_distance(inner_ckpt, net, actor_rms, scene_bundle, 22.0, n_episodes=100, obs_stack=obs_stack, feature_version=fv)
                ev25 = evaluate_at_distance(inner_ckpt, net, actor_rms, scene_bundle, 25.5, n_episodes=100, obs_stack=obs_stack, feature_version=fv)
                avg_plate = (ev18["hit_rate_pct"] + ev22["hit_rate_pct"] + ev25["hit_rate_pct"]) / 3.0
                avg_rew = (ev18["mean_reward"] + ev22["mean_reward"] + ev25["mean_reward"]) / 3.0
                state["last_eval"] = ev25
                with (run_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(dict(type="eval", step=int(num_timesteps), **ev25), ensure_ascii=False) + "\n")
                print(
                    f"  [Eval @ {num_timesteps:,}] 18m={ev18['hit_rate_pct']:5.1f}% (CEP {ev18['median_min_dist_m']*100:4.1f}cm) | "
                    f"22m={ev22['hit_rate_pct']:5.1f}% (CEP {ev22['median_min_dist_m']*100:4.1f}cm) | "
                    f"25.5m={ev25['hit_rate_pct']:5.1f}% (CEP {ev25['median_min_dist_m']*100:4.1f}cm) | "
                    f"AvgPlate={avg_plate:5.1f}%",
                    flush=True,
                )
                _save_v5_checkpoint(
                    run_dir, "latest", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
                    obs_stack, actor_dim, critic_dim, state, num_timesteps, feature_version=fv, actor_hidden=actor_hidden,
                )
                if avg_plate > best_avg_plate:
                    best_avg_plate = avg_plate
                    state["best_eval_reward"] = avg_rew
                    state["best_eval_metrics"] = ev25
                    state["best_eval_step"] = int(num_timesteps)
                    state["best_all_range"] = dict(
                        plate_18m=ev18["hit_rate_pct"],
                        plate_22m=ev22["hit_rate_pct"],
                        plate_25_5m=ev25["hit_rate_pct"],
                        avg_plate=round(avg_plate, 2),
                    )
                    _save_v5_checkpoint(
                        run_dir, "best", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
                        obs_stack, actor_dim, critic_dim, state, num_timesteps, feature_version=fv, actor_hidden=actor_hidden,
                    )
                write_live_status(dict(
                    running=True, run_dir=str(run_dir), pid=0,
                    engine="warp_hierarchical", physics_backend="warp_hierarchical",
                    eval_backend="warp_hierarchical", step=int(num_timesteps),
                    total_steps=int(args.total_timesteps), curriculum=1.0,
                    fps=round(num_timesteps / max(1e-3, time.perf_counter() - t0), 1),
                    last_eval=ev25, best_eval=state.get("best_eval_metrics"),
                    wall_time=time.time(),
                ))

            if STOP_FLAG_PATH.exists():
                print("[AllRange-v5] Stop flag detected, exiting cleanly.", flush=True)
                break
    finally:
        _save_v5_checkpoint(
            run_dir, "latest", inner_ckpt, net, actor_rms, critic_rms, ret_rms,
            obs_stack, actor_dim, critic_dim, state, num_timesteps, feature_version=fv, actor_hidden=actor_hidden,
        )
        write_live_status(dict(
            running=False, run_dir=str(run_dir), pid=0,
            engine="warp_hierarchical", physics_backend="warp_hierarchical",
            eval_backend="warp_hierarchical", step=int(num_timesteps),
            total_steps=int(args.total_timesteps), curriculum=1.0, fps=0.0,
            last_eval=state.get("last_eval"), best_eval=state.get("best_eval_metrics"),
            wall_time=time.time(),
        ))
        del env
        torch.cuda.empty_cache()

    # Final 5-distance x 512-episode benchmark
    print("\n" + "=" * 88)
    print(f"  FINAL 5-DISTANCE BENCHMARK ({args.bench_episodes} eps each @ cur=1.00)")
    print("=" * 88, flush=True)
    best_ck = torch.load(str(run_dir / "best_outer_loop.pt"), map_location=device)
    net.policy_net.load_state_dict(best_ck["policy_net_state_dict"])
    net.action_net.load_state_dict(best_ck["action_net_state_dict"])
    net.eval()
    actor_rms.mean.copy_(best_ck["actor_mean"].to(device))
    actor_rms.var.copy_(best_ck["actor_var"].to(device))

    rows = []
    for d_m in [16.0, 18.0, 22.0, 25.5, 28.0]:
        r = evaluate_at_distance(
            inner_ckpt, net, actor_rms, scene_bundle, d_m,
            n_episodes=args.bench_episodes, seed=18888, obs_stack=obs_stack, feature_version=fv,
        )
        rows.append(r)
        print(
            f"  [{d_m:4.1f}m] Plate={r['hit_rate_pct']:6.2f}% | Base={r['base_hit_rate_pct']:6.2f}% | "
            f"Ground={r['ground_rate_pct']:5.2f}% | CEP={r['median_min_dist_m']*100:5.2f}cm | "
            f"|dXYZ|=({r['mean_abs_dx_m']*100:4.2f},{r['mean_abs_dy_m']*100:4.2f},{r['mean_abs_dz_m']*100:4.2f})cm | t={r['mean_flight_s']:.2f}s",
            flush=True,
        )

    el_hrs = (time.perf_counter() - t0) / 3600.0
    md = f"""# v5.0 All-Range (16m ~ 28m, Zero-Clock) Final Report ({stamp})

- **Total Elapsed**: `{el_hrs:.2f} hours`
- **Best Checkpoint**: `{run_dir / 'best_outer_loop.pt'}` (`mask_t_air=True`, 100% RLP1 & 3D replay compatible)

## 5-Distance x {args.bench_episodes}-Episode Full-DR (`cur=1.00`) Benchmark

| Distance | Plate Hit | Base+Plate | Ground | 3D CEP | Mean |dX|, |dY|, |dZ| | Flight Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for r in rows:
        md += (
            f"| **{r['dist_m']:.1f} m** | **`{r['hit_rate_pct']:.2f}%`** | `{r['base_hit_rate_pct']:.2f}%` | "
            f"`{r['ground_rate_pct']:.2f}%` | `{r['median_min_dist_m']*100:.2f} cm` | "
            f"`({r['mean_abs_dx_m']*100:.2f}, {r['mean_abs_dy_m']*100:.2f}, {r['mean_abs_dz_m']*100:.2f}) cm` | `{r['mean_flight_s']:.2f} s` |\n"
        )
    (run_dir / "ALL_RANGE_SUMMARY.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
