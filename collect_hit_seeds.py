"""Fast MuJoCo Warp GPU collector for 1,000+ top-plate hit episodes & distillation trajectories.

Supports both onboard Stage 2 Student checkpoints (best_outer_loop.pt) and Privileged Teacher
checkpoints (best_teacher_loop.pt). Saves:
  - seed/hit_target_seeds.csv   : human-readable summary of every collected top-plate hit
  - seed/hit_target_seeds.json  : structured metadata + aggregate statistics
  - seed/hit_trajectories.pt    : compact (actor_obs, action) expert dataset for distillation
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from dart_rl_env import build_fast_scene_bundle
from gpu_dart_env import _quat_to_mat_t
from outer_loop_env import OUTER_FEATURE_VERSION, OuterLoopGuidedEnv
from train_rl_gpu import GpuAsymmetricActorCritic

ROOT = Path(__file__).resolve().parent
SEED_DIR = ROOT / "seed"


def _load_policy(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(str(ckpt_path), map_location=device)
    is_teacher = bool(ckpt.get("is_privileged_teacher", False))
    obs_key = "critic" if is_teacher else "actor"
    in_dim = int(ckpt["critic_dim"] if is_teacher else ckpt["actor_dim"])
    hid = int(ckpt.get("outer_hidden_dim", 256))
    net = GpuAsymmetricActorCritic(
        actor_dim=in_dim,
        critic_dim=int(ckpt["critic_dim"]),
        action_dim=2,
        actor_hidden=hid,
    ).to(device)
    net.policy_net.load_state_dict(ckpt["policy_net_state_dict"])
    net.action_net.load_state_dict(ckpt["action_net_state_dict"])
    net.eval()
    mean_k = "critic_mean" if is_teacher else "actor_mean"
    var_k = "critic_var" if is_teacher else "actor_var"
    mean = ckpt[mean_k].to(device=device, dtype=torch.float32)
    std = torch.sqrt(ckpt[var_k].to(device=device, dtype=torch.float32) + 1e-8)
    return ckpt, net, mean, std, obs_key


@torch.no_grad()
def collect_hits(
    ckpt_path: str | Path,
    target_hits: int = 1000,
    curriculum: float = 1.0,
    n_envs: int = 512,
    seed: int = 2026,
    out_dir: str | Path = SEED_DIR,
    device_str: str = "cuda",
) -> dict:
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(ckpt_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt, net, mean, std, obs_key = _load_policy(ckpt_path, device)
    fv = int(ckpt.get("outer_feature_version", OUTER_FEATURE_VERSION))
    obs_stack = int(ckpt.get("obs_stack", 10))
    inner_ckpt = Path(ckpt["inner_ckpt"])

    scene_bundle = build_fast_scene_bundle(use_rail=True)
    env = OuterLoopGuidedEnv(
        inner_ckpt_path=inner_ckpt,
        num_envs=int(n_envs),
        device=str(device),
        curriculum_level=float(curriculum),
        use_rail=True,
        domain_randomization=True,
        seed=int(seed),
        scene_bundle=scene_bundle,
        outer_obs_stack=obs_stack,
        feature_version=fv,
    )

    B = env.num_envs
    max_ep_steps = 180
    # Per-env trajectory ring buffers on CPU/GPU (store onboard actor_obs + expert action)
    ep_obs_buf = torch.zeros((B, max_ep_steps, env.actor_dim), device=device, dtype=torch.float32)
    ep_act_buf = torch.zeros((B, max_ep_steps, 2), device=device, dtype=torch.float32)
    ep_step_ptr = torch.zeros(B, device=device, dtype=torch.long)

    # Per-env initial launch condition snapshot
    def _snap_init(ids: torch.Tensor):
        e = env.env
        R0 = _quat_to_mat_t(e.q_bw[ids])
        nose0 = -R0[:, :, 2]
        muzzle0 = e.rail_start_pos[ids] + e.rail_L[ids, None] * e.rail_dir[ids]
        rel_g = e.green_world.unsqueeze(0) - muzzle0
        dist0 = torch.hypot(rel_g[:, 0], rel_g[:, 1])
        ang_n = torch.atan2(-nose0[:, 0], nose0[:, 1])
        ang_g = torch.atan2(-rel_g[:, 0], rel_g[:, 1])
        yaw_e = ((ang_n - ang_g + math.pi) % (2.0 * math.pi) - math.pi) * (180.0 / math.pi)
        pitch_d = torch.asin(nose0[:, 2].clamp(-1.0, 1.0)) * (180.0 / math.pi)
        work0 = 0.5 * e.rail_f_peak[ids] * e.rail_L[ids]
        v0 = torch.sqrt(((work0 - e.rail_f_resist[ids] * e.rail_L[ids]) / (0.5 * e.rail_m_tot[ids] * 1.012)).clamp(min=1.0))
        return torch.stack((dist0, pitch_d, yaw_e, v0, e.wind_mean[ids, 0], e.wind_mean[ids, 1]), dim=-1)

    obs = env.reset_all()
    init_meta = _snap_init(env.env.b_idx)

    collected_obs: list[torch.Tensor] = []
    collected_act: list[torch.Tensor] = []
    hit_rows: list[dict] = []
    total_episodes = 0
    t0 = time.perf_counter()

    print(
        f"[CollectHits] Source={ckpt_path.name} ({'Teacher' if obs_key=='critic' else 'Student'} v{fv}) | "
        f"target={target_hits} hits @ cur={curriculum:.2f}, B={B}",
        flush=True,
    )

    while len(hit_rows) < target_hits:
        pol_in = torch.clamp((obs[obs_key] - mean) / std, -10.0, 10.0)
        act = torch.clamp(net.action_net(net.policy_net(pol_in)), -1.0, 1.0)

        # Record onboard actor_obs & expert action for non-rail steps
        on_r = env.env.rail_on
        rec_m = (~on_r) & (ep_step_ptr < max_ep_steps)
        if rec_m.any():
            r_ids = torch.nonzero(rec_m, as_tuple=False).squeeze(-1)
            p_idx = ep_step_ptr[r_ids]
            ep_obs_buf[r_ids, p_idx] = obs["actor"][r_ids]
            ep_act_buf[r_ids, p_idx] = act[r_ids]
            ep_step_ptr[r_ids] = p_idx + 1

        obs, _, dones, info = env.step(act)

        if dones.any() and "ep_term_codes" in info:
            d_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            codes = info["ep_term_codes"]
            min_ds = info["ep_min_dists"]
            c_xyzs = info["ep_closest_rel_xyz_m"]
            t_times = info["ep_term_time"]
            total_episodes += int(d_ids.numel())

            for k in range(int(d_ids.numel())):
                if len(hit_rows) >= target_hits:
                    break
                eid = int(d_ids[k].item())
                if int(codes[k]) == 1:  # Top landing plate hit!
                    L = int(ep_step_ptr[eid].item())
                    if L > 5:
                        collected_obs.append(ep_obs_buf[eid, :L].cpu().clone())
                        collected_act.append(ep_act_buf[eid, :L].cpu().clone())
                        im = init_meta[eid].cpu().numpy()
                        cxyz = c_xyzs[k] * 100.0
                        hit_rows.append(dict(
                            hit_id=len(hit_rows) + 1,
                            curriculum=round(float(curriculum), 2),
                            dist_m=round(float(im[0]), 3),
                            pitch_deg=round(float(im[1]), 2),
                            yaw_err_deg=round(float(im[2]), 3),
                            launch_speed_m_s=round(float(im[3]), 3),
                            wind_x_m_s=round(float(im[4]), 3),
                            wind_y_m_s=round(float(im[5]), 3),
                            flight_time_s=round(float(t_times[k]), 3),
                            min_dist_cm=round(float(min_ds[k]) * 100.0, 2),
                            closest_dx_cm=round(float(cxyz[0]), 2),
                            closest_dy_cm=round(float(cxyz[1]), 2),
                            closest_dz_cm=round(float(cxyz[2]), 2),
                            steps=L,
                        ))
            ep_step_ptr[d_ids] = 0
            init_meta[d_ids] = _snap_init(d_ids)

            if total_episodes % (B * 2) < B:
                el = time.perf_counter() - t0
                rate = 100.0 * len(hit_rows) / max(total_episodes, 1)
                print(
                    f"  [CollectHits] {len(hit_rows):4d}/{target_hits} hits "
                    f"(episodes={total_episodes:,}, plate_rate={rate:.1f}%, {el:.1f}s)",
                    flush=True,
                )

    all_obs = torch.cat(collected_obs, dim=0)
    all_act = torch.cat(collected_act, dim=0)
    elapsed = time.perf_counter() - t0

    # Save CSV, JSON, and distillation .pt dataset into seed/
    csv_path = out_dir / "hit_target_seeds.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hit_rows[0].keys()))
        w.writeheader()
        w.writerows(hit_rows)

    summary = dict(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_ckpt=str(ckpt_path),
        source_type="privileged_teacher" if obs_key == "critic" else "onboard_student",
        outer_feature_version=fv,
        curriculum=float(curriculum),
        hits_collected=len(hit_rows),
        total_episodes=total_episodes,
        plate_hit_rate_pct=round(100.0 * len(hit_rows) / max(total_episodes, 1), 2),
        total_transitions=int(all_obs.shape[0]),
        actor_dim=int(env.actor_dim),
        elapsed_s=round(elapsed, 2),
        hits=hit_rows,
    )
    (out_dir / "hit_target_seeds.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    pt_path = out_dir / "hit_trajectories.pt"
    torch.save(
        dict(
            actor_obs=all_obs.to(torch.float16),
            actions=all_act.to(torch.float32),
            actor_dim=int(env.actor_dim),
            outer_feature_version=fv,
            inner_ckpt=str(inner_ckpt),
            hits_collected=len(hit_rows),
            curriculum=float(curriculum),
            source_ckpt=str(ckpt_path),
        ),
        str(pt_path),
    )

    print(
        f"[CollectHits DONE] {len(hit_rows)} hits ({all_obs.shape[0]:,} transitions) in {elapsed:.1f}s "
        f"(plate_rate={summary['plate_hit_rate_pct']:.1f}%) -> {out_dir}",
        flush=True,
    )
    del env
    torch.cuda.empty_cache()
    return summary


def main():
    p = argparse.ArgumentParser(description="Collect 1,000+ top-plate hit episodes & distillation trajectories on Warp GPU")
    p.add_argument("--ckpt", type=str, required=True, help="Path to best_outer_loop.pt or best_teacher_loop.pt")
    p.add_argument("--target-hits", type=int, default=1000)
    p.add_argument("--curriculum", type=float, default=1.0)
    p.add_argument("--n-envs", type=int, default=512)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out-dir", type=str, default=str(SEED_DIR))
    args = p.parse_args()
    collect_hits(
        ckpt_path=args.ckpt,
        target_hits=args.target_hits,
        curriculum=args.curriculum,
        n_envs=args.n_envs,
        seed=args.seed,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
