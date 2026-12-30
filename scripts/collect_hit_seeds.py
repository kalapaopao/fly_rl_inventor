"""Fast MuJoCo Warp GPU collector & failure analyzer for top-plate hits and misses.

Supports both onboard Stage 2 Student checkpoints (best_outer_loop.pt) and Privileged Teacher
checkpoints (best_teacher_loop.pt). Saves into seed/:
  - hit_target_seeds.csv        : summary & DR parameters of every collected top-plate hit
  - hit_target_seeds.json       : structured metadata + hit records
  - hit_trajectories.pt         : compact (actor_obs, action) expert dataset for distillation
  - miss_target_seeds.csv       : summary & DR parameters of every missed episode
  - miss_target_seeds.json      : structured metadata + miss records
  - failure_analysis_report.json: automated root-cause attribution (hit vs miss)
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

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

ROOT = _REPO_ROOT
SEED_DIR = ROOT / "seed"

OUTCOME_MAP = {
    1: "hit_target",
    2: "hit_base",
    3: "ground",
    4: "overshot",
    5: "timeout",
}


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


def _analyze_failures(hit_rows: list[dict], miss_rows: list[dict], total_episodes: int) -> dict:
    """Compute hit vs miss attribution, geometric error breakdown, and quantile hit-rate buckets."""
    all_rows = hit_rows + miss_rows
    n_hit = len(hit_rows)
    n_miss = len(miss_rows)
    hit_rate = 100.0 * n_hit / max(total_episodes, 1)

    # 1. Outcome breakdown
    outcomes: dict[str, int] = {}
    for r in all_rows:
        oc = r["outcome"]
        outcomes[oc] = outcomes.get(oc, 0) + 1
    outcome_pct = {k: round(100.0 * v / max(total_episodes, 1), 2) for k, v in outcomes.items()}

    # 2. Geometric failure breakdown on misses (plate is ~13.6cm wide x 12.4cm deep -> half ~6.8cm x 6.2cm)
    miss_geo = {}
    if n_miss > 0:
        dx = np.array([r["closest_dx_cm"] for r in miss_rows], dtype=np.float64)
        dy = np.array([r["closest_dy_cm"] for r in miss_rows], dtype=np.float64)
        dz = np.array([r["closest_dz_cm"] for r in miss_rows], dtype=np.float64)
        md = np.array([r["min_dist_cm"] for r in miss_rows], dtype=np.float64)
        sat_y = np.array([r["act_y_sat_pct"] for r in miss_rows], dtype=np.float64)
        sat_x = np.array([r["act_x_sat_pct"] for r in miss_rows], dtype=np.float64)
        miss_geo = dict(
            count=n_miss,
            mean_min_dist_cm=round(float(md.mean()), 2),
            median_min_dist_cm=round(float(np.median(md)), 2),
            p90_min_dist_cm=round(float(np.percentile(md, 90)), 2),
            mean_dx_cm=round(float(dx.mean()), 2),
            mean_abs_dx_cm=round(float(np.abs(dx).mean()), 2),
            mean_dy_cm=round(float(dy.mean()), 2),
            mean_abs_dy_cm=round(float(np.abs(dy).mean()), 2),
            mean_dz_cm=round(float(dz.mean()), 2),
            mean_abs_dz_cm=round(float(np.abs(dz).mean()), 2),
            too_low_pct=round(float(100.0 * np.mean(dz < -3.0)), 1),
            too_high_pct=round(float(100.0 * np.mean(dz > 3.0)), 1),
            left_miss_pct=round(float(100.0 * np.mean(dx < -5.5)), 1),
            right_miss_pct=round(float(100.0 * np.mean(dx > 5.5)), 1),
            near_miss_under_12cm_pct=round(float(100.0 * np.mean(md < 12.0)), 1),
            near_miss_under_18cm_pct=round(float(100.0 * np.mean(md < 18.0)), 1),
            miss_act_y_sat_mean_pct=round(float(sat_y.mean()), 1),
            miss_act_x_sat_mean_pct=round(float(sat_x.mean()), 1),
        )

    # 3. Feature-by-feature effect size (Cohen's d: miss_mean - hit_mean) + 4-bin hit-rate buckets
    features = [
        "dist_m",
        "pitch_deg",
        "yaw_err_deg",
        "launch_speed_m_s",
        "wind_along_m_s",
        "wind_cross_m_s",
        "wind_speed_m_s",
        "aero_cl_scale",
        "aero_cd_scale",
        "mass_scale",
        "cam_pitch_off_deg",
        "cam_yaw_off_deg",
        "fin_trim_max_deg",
        "vis_lock_pct",
        "blind_time_s",
        "act_x_sat_pct",
        "act_y_sat_pct",
    ]
    feature_stats = []
    buckets_out: dict[str, list[dict]] = {}
    y_hit = np.array([1.0 if r["outcome"] == "hit_target" else 0.0 for r in all_rows], dtype=np.float64)

    for feat in features:
        h_v = np.array([r[feat] for r in hit_rows], dtype=np.float64)
        m_v = np.array([r[feat] for r in miss_rows], dtype=np.float64) if n_miss > 0 else np.zeros(1)
        a_v = np.array([r[feat] for r in all_rows], dtype=np.float64)
        pooled_std = math.sqrt(0.5 * (float(h_v.var()) + float(m_v.var())) + 1e-12)
        cohen_d = (float(m_v.mean()) - float(h_v.mean())) / pooled_std if n_miss > 0 else 0.0
        # Also check variance/tail effect via |z-score| (extreme values on both sides hurting hit rate)
        z_abs_h = float(np.abs((h_v - a_v.mean()) / (a_v.std() + 1e-12)).mean())
        z_abs_m = float(np.abs((m_v - a_v.mean()) / (a_v.std() + 1e-12)).mean()) if n_miss > 0 else 0.0
        tail_diff = z_abs_m - z_abs_h

        feature_stats.append(dict(
            feature=feat,
            hit_mean=round(float(h_v.mean()), 4),
            miss_mean=round(float(m_v.mean()), 4),
            cohen_d=round(cohen_d, 3),
            abs_cohen_d=round(abs(cohen_d), 3),
            tail_extreme_diff=round(tail_diff, 3),
        ))

        # 4 quantile bins
        qs = np.quantile(a_v, [0.0, 0.25, 0.50, 0.75, 1.0])
        b_list = []
        for bi in range(4):
            lo, hi = float(qs[bi]), float(qs[bi + 1])
            mask = (a_v >= lo) & (a_v <= hi if bi == 3 else a_v < hi)
            cnt = int(mask.sum())
            hr = round(100.0 * float(y_hit[mask].mean()), 1) if cnt > 0 else 0.0
            b_list.append(dict(range=[round(lo, 3), round(hi, 3)], n=cnt, plate_hit_pct=hr))
        buckets_out[feat] = b_list

    feature_stats.sort(key=lambda x: max(x["abs_cohen_d"], abs(x["tail_extreme_diff"])), reverse=True)

    # Global CEP across ALL episodes
    all_md = np.array([r["min_dist_cm"] for r in all_rows], dtype=np.float64)
    all_dx = np.abs(np.array([r["closest_dx_cm"] for r in all_rows], dtype=np.float64))
    all_dy = np.abs(np.array([r["closest_dy_cm"] for r in all_rows], dtype=np.float64))
    all_dz = np.abs(np.array([r["closest_dz_cm"] for r in all_rows], dtype=np.float64))

    return dict(
        total_episodes=total_episodes,
        hits=n_hit,
        misses=n_miss,
        plate_hit_rate_pct=round(hit_rate, 2),
        base_plus_plate_rate_pct=round(outcome_pct.get("hit_target", 0.0) + outcome_pct.get("hit_base", 0.0), 2),
        outcome_counts=outcomes,
        outcome_pct=outcome_pct,
        all_episodes_cep_cm=round(float(np.median(all_md)), 2),
        all_episodes_mean_dist_cm=round(float(all_md.mean()), 2),
        all_episodes_mean_abs_dxyz_cm=[
            round(float(all_dx.mean()), 2),
            round(float(all_dy.mean()), 2),
            round(float(all_dz.mean()), 2),
        ],
        miss_geometry=miss_geo,
        top_failure_drivers=feature_stats,
        quantile_hit_rates=buckets_out,
    )


def _print_report(report: dict):
    print("\n" + "=" * 78)
    print("  LARGE-SAMPLE DIAGNOSTIC & FAILURE ROOT-CAUSE REPORT")
    print("=" * 78)
    print(
        f"  Total Episodes : {report['total_episodes']:,} | "
        f"Plate Hit: {report['hits']:,} ({report['plate_hit_rate_pct']:.2f}%) | "
        f"Base+Plate: {report['base_plus_plate_rate_pct']:.2f}%"
    )
    print(
        f"  Outcomes (%)   : {report['outcome_pct']} | "
        f"CEP={report['all_episodes_cep_cm']:.2f} cm | "
        f"|dXYZ|={report['all_episodes_mean_abs_dxyz_cm']} cm"
    )
    mg = report.get("miss_geometry", {})
    if mg:
        print("-" * 78)
        print(
            f"  Misses ({mg['count']:,}) : med_dist={mg['median_min_dist_cm']:.2f} cm, "
            f"p90={mg['p90_min_dist_cm']:.2f} cm | "
            f"<12cm near-miss={mg['near_miss_under_12cm_pct']:.1f}%, <18cm={mg['near_miss_under_18cm_pct']:.1f}%"
        )
        print(
            f"  Miss Bias (cm) : dX={mg['mean_dx_cm']:+.2f} (|dX|={mg['mean_abs_dx_cm']:.2f}), "
            f"dY={mg['mean_dy_cm']:+.2f} (|dY|={mg['mean_abs_dy_cm']:.2f}), "
            f"dZ={mg['mean_dz_cm']:+.2f} (|dZ|={mg['mean_abs_dz_cm']:.2f})"
        )
        print(
            f"  Miss Direction : Low(dZ<-3cm)={mg['too_low_pct']:.1f}% | High(dZ>+3cm)={mg['too_high_pct']:.1f}% | "
            f"Left(dX<-5.5)={mg['left_miss_pct']:.1f}% | Right(dX>+5.5)={mg['right_miss_pct']:.1f}%"
        )
        print(
            f"  Miss Act Sat   : Lateral Sat={mg['miss_act_x_sat_mean_pct']:.1f}% | "
            f"Vertical Sat={mg['miss_act_y_sat_mean_pct']:.1f}%"
        )
    print("-" * 78)
    print("  Top Failure Drivers (sorted by |Cohen's d| or tail extremity):")
    for row in report["top_failure_drivers"][:12]:
        feat = row["feature"]
        qs = report["quantile_hit_rates"][feat]
        q_str = " | ".join([f"[{b['range'][0]:.2f},{b['range'][1]:.2f}]:{b['plate_hit_pct']:.1f}%" for b in qs])
        print(
            f"    {feat:18s} d={row['cohen_d']:+.3f} tail={row['tail_extreme_diff']:+.3f} "
            f"(hit={row['hit_mean']:.3f}, miss={row['miss_mean']:.3f}) -> {q_str}"
        )
    print("=" * 78 + "\n", flush=True)


@torch.no_grad()
def collect_hits(
    ckpt_path: str | Path,
    target_hits: int = 10000,
    curriculum: float = 1.0,
    n_envs: int = 1024,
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
    ep_obs_buf = torch.zeros((B, max_ep_steps, env.actor_dim), device=device, dtype=torch.float32)
    ep_act_buf = torch.zeros((B, max_ep_steps, 2), device=device, dtype=torch.float32)
    ep_step_ptr = torch.zeros(B, device=device, dtype=torch.long)
    ep_vis_steps = torch.zeros(B, device=device, dtype=torch.long)
    ep_last_vis_t = torch.zeros(B, device=device, dtype=torch.float32)
    ep_sat_x_steps = torch.zeros(B, device=device, dtype=torch.long)
    ep_sat_y_steps = torch.zeros(B, device=device, dtype=torch.long)

    nom_mass = float(env.env.m_base_0 + env.env.m_fins_0)

    def _snap_init(ids: torch.Tensor):
        e = env.env
        R0 = _quat_to_mat_t(e.q_bw[ids])
        nose0 = -R0[:, :, 2]
        muzzle0 = e.rail_start_pos[ids] + e.rail_L[ids, None] * e.rail_dir[ids]
        rel_g = e.green_world.unsqueeze(0) - muzzle0
        dist0 = torch.hypot(rel_g[:, 0], rel_g[:, 1])
        # Horizontal unit vector toward target & lateral right unit vector
        u_fwd = rel_g[:, :2] / dist0.clamp(min=1e-6).unsqueeze(-1)
        u_right = torch.stack((u_fwd[:, 1], -u_fwd[:, 0]), dim=-1)
        w_xy = e.wind_mean[ids, :2]
        w_along = (w_xy * u_fwd).sum(dim=-1)
        w_cross = (w_xy * u_right).sum(dim=-1)
        w_spd = torch.hypot(w_xy[:, 0], w_xy[:, 1])

        ang_n = torch.atan2(-nose0[:, 0], nose0[:, 1])
        ang_g = torch.atan2(-rel_g[:, 0], rel_g[:, 1])
        yaw_e = ((ang_n - ang_g + math.pi) % (2.0 * math.pi) - math.pi) * (180.0 / math.pi)
        pitch_d = torch.asin(nose0[:, 2].clamp(-1.0, 1.0)) * (180.0 / math.pi)
        work0 = 0.5 * e.rail_f_peak[ids] * e.rail_L[ids]
        v0 = torch.sqrt(((work0 - e.rail_f_resist[ids] * e.rail_L[ids]) / (0.5 * e.rail_m_tot[ids] * 1.012)).clamp(min=1.0))

        # Recover camera pitch & yaw offset from R_cam_in_body
        R_cb = e.R_cam_in_body[ids].clone()
        if e.invert_180:
            R_cb[:, 0, :] *= -1.0
            R_cb[:, 1, :] *= -1.0
        cam_p_deg = torch.asin((-R_cb[:, 1, 2]).clamp(-1.0, 1.0)) * (180.0 / math.pi)
        cam_y_deg = torch.atan2(R_cb[:, 0, 2], R_cb[:, 2, 2]) * (180.0 / math.pi)

        mass_s = (e.rail_m_tot[ids] - 0.045) / max(nom_mass, 1e-6)
        trim_rad = e.fin_neutral_rad[ids] - e.fin_neutral_base_rad.unsqueeze(0)
        if e.backend == "warp" and e.fin_neutral_mode != "flow_aligned":
            trim_rad = trim_rad - e.fin_qpos0
        trim_max_deg = trim_rad.abs().max(dim=-1).values * (180.0 / math.pi)

        return torch.stack(
            (
                dist0,                 # 0
                pitch_d,               # 1
                yaw_e,                 # 2
                v0,                    # 3
                e.wind_mean[ids, 0],   # 4
                e.wind_mean[ids, 1],   # 5
                w_along,               # 6
                w_cross,               # 7
                w_spd,                 # 8
                e.aero_cl_scale[ids],  # 9
                e.aero_cd_scale[ids],  # 10
                mass_s,                # 11
                cam_p_deg,             # 12
                cam_y_deg,             # 13
                trim_max_deg,          # 14
            ),
            dim=-1,
        )

    obs = env.reset_all()
    init_meta = _snap_init(env.env.b_idx)

    collected_obs: list[torch.Tensor] = []
    collected_act: list[torch.Tensor] = []
    hit_rows: list[dict] = []
    miss_rows: list[dict] = []
    total_episodes = 0
    t0 = time.perf_counter()

    print(
        f"[CollectAll] Source={ckpt_path.name} ({'Teacher' if obs_key=='critic' else 'Student'} v{fv}) | "
        f"target={target_hits} hits (+ all misses) @ cur={curriculum:.2f}, B={B}",
        flush=True,
    )

    while len(hit_rows) < target_hits:
        pol_in = torch.clamp((obs[obs_key] - mean) / std, -10.0, 10.0)
        act = torch.clamp(net.action_net(net.policy_net(pol_in)), -1.0, 1.0)

        # Record onboard actor_obs, expert action, vision lock & action saturation for free-flight steps
        on_r = env.env.rail_on
        rec_m = (~on_r) & (ep_step_ptr < max_ep_steps)
        if rec_m.any():
            r_ids = torch.nonzero(rec_m, as_tuple=False).squeeze(-1)
            p_idx = ep_step_ptr[r_ids]
            ep_obs_buf[r_ids, p_idx] = obs["actor"][r_ids]
            ep_act_buf[r_ids, p_idx] = act[r_ids]
            ep_step_ptr[r_ids] = p_idx + 1

            det_m = env.env.vis_det[r_ids] > 0.5
            ep_vis_steps[r_ids] += det_m.long()
            ep_last_vis_t[r_ids] = torch.where(det_m, env.env.sim_time[r_ids], ep_last_vis_t[r_ids])
            ep_sat_x_steps[r_ids] += (act[r_ids, 0].abs() > 0.92).long()
            ep_sat_y_steps[r_ids] += (act[r_ids, 1].abs() > 0.92).long()

        obs, _, dones, info = env.step(act)

        if dones.any() and "ep_term_codes" in info:
            d_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            codes = info["ep_term_codes"]
            min_ds = info["ep_min_dists"]
            c_xyzs = info["ep_closest_rel_xyz_m"]
            t_times = info["ep_term_time"]
            ep_rews = info["ep_rewards"]
            total_episodes += int(d_ids.numel())

            for k in range(int(d_ids.numel())):
                if len(hit_rows) >= target_hits:
                    break
                eid = int(d_ids[k].item())
                code = int(codes[k])
                L = int(ep_step_ptr[eid].item())
                im = init_meta[eid].cpu().numpy()
                cxyz = c_xyzs[k] * 100.0
                ft = float(t_times[k])
                v_steps = int(ep_vis_steps[eid].item())
                last_vt = float(ep_last_vis_t[eid].item())
                vis_pct = 100.0 * v_steps / max(L, 1)
                blind_s = max(0.0, ft - last_vt) if v_steps > 0 else ft
                sat_x_pct = 100.0 * int(ep_sat_x_steps[eid].item()) / max(L, 1)
                sat_y_pct = 100.0 * int(ep_sat_y_steps[eid].item()) / max(L, 1)

                row = dict(
                    episode_id=total_episodes - int(d_ids.numel()) + k + 1,
                    outcome=OUTCOME_MAP.get(code, f"code_{code}"),
                    curriculum=round(float(curriculum), 2),
                    reward=round(float(ep_rews[k]), 2),
                    dist_m=round(float(im[0]), 3),
                    pitch_deg=round(float(im[1]), 2),
                    yaw_err_deg=round(float(im[2]), 3),
                    launch_speed_m_s=round(float(im[3]), 3),
                    wind_x_m_s=round(float(im[4]), 3),
                    wind_y_m_s=round(float(im[5]), 3),
                    wind_along_m_s=round(float(im[6]), 3),
                    wind_cross_m_s=round(float(im[7]), 3),
                    wind_speed_m_s=round(float(im[8]), 3),
                    aero_cl_scale=round(float(im[9]), 4),
                    aero_cd_scale=round(float(im[10]), 4),
                    mass_scale=round(float(im[11]), 4),
                    cam_pitch_off_deg=round(float(im[12]), 3),
                    cam_yaw_off_deg=round(float(im[13]), 3),
                    fin_trim_max_deg=round(float(im[14]), 3),
                    vis_lock_pct=round(vis_pct, 1),
                    blind_time_s=round(blind_s, 3),
                    act_x_sat_pct=round(sat_x_pct, 1),
                    act_y_sat_pct=round(sat_y_pct, 1),
                    flight_time_s=round(ft, 3),
                    min_dist_cm=round(float(min_ds[k]) * 100.0, 2),
                    closest_dx_cm=round(float(cxyz[0]), 2),
                    closest_dy_cm=round(float(cxyz[1]), 2),
                    closest_dz_cm=round(float(cxyz[2]), 2),
                    steps=L,
                )

                if code == 1:  # Top landing plate hit!
                    if L > 5:
                        collected_obs.append(ep_obs_buf[eid, :L].cpu().clone())
                        collected_act.append(ep_act_buf[eid, :L].cpu().clone())
                        row["hit_id"] = len(hit_rows) + 1
                        hit_rows.append(row)
                else:
                    row["miss_id"] = len(miss_rows) + 1
                    miss_rows.append(row)

            ep_step_ptr[d_ids] = 0
            ep_vis_steps[d_ids] = 0
            ep_last_vis_t[d_ids] = 0.0
            ep_sat_x_steps[d_ids] = 0
            ep_sat_y_steps[d_ids] = 0
            init_meta[d_ids] = _snap_init(d_ids)

            if total_episodes % (B * 2) < B:
                el = time.perf_counter() - t0
                rate = 100.0 * len(hit_rows) / max(len(hit_rows) + len(miss_rows), 1)
                print(
                    f"  [CollectAll] {len(hit_rows):5d}/{target_hits} hits | {len(miss_rows):4d} misses "
                    f"(plate_rate={rate:.2f}%, {el:.1f}s)",
                    flush=True,
                )

    all_obs = torch.cat(collected_obs, dim=0)
    all_act = torch.cat(collected_act, dim=0)
    elapsed = time.perf_counter() - t0
    effective_total = len(hit_rows) + len(miss_rows)

    # Save hit CSV & JSON
    hit_csv = out_dir / "hit_target_seeds.csv"
    with hit_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hit_rows[0].keys()))
        w.writeheader()
        w.writerows(hit_rows)

    # Save miss CSV & JSON
    if miss_rows:
        miss_csv = out_dir / "miss_target_seeds.csv"
        with miss_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(miss_rows[0].keys()))
            w.writeheader()
            w.writerows(miss_rows)

    report = _analyze_failures(hit_rows, miss_rows, effective_total)
    report["created_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report["source_ckpt"] = str(ckpt_path)
    report["curriculum"] = float(curriculum)
    report["elapsed_s"] = round(elapsed, 2)
    (out_dir / "failure_analysis_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _print_report(report)

    hit_summary = dict(
        created_utc=report["created_utc"],
        source_ckpt=str(ckpt_path),
        source_type="privileged_teacher" if obs_key == "critic" else "onboard_student",
        outer_feature_version=fv,
        curriculum=float(curriculum),
        hits_collected=len(hit_rows),
        misses_collected=len(miss_rows),
        total_episodes=effective_total,
        plate_hit_rate_pct=report["plate_hit_rate_pct"],
        total_transitions=int(all_obs.shape[0]),
        actor_dim=int(env.actor_dim),
        elapsed_s=round(elapsed, 2),
        hits=hit_rows,
    )
    (out_dir / "hit_target_seeds.json").write_text(
        json.dumps(hit_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    miss_summary = dict(
        created_utc=report["created_utc"],
        source_ckpt=str(ckpt_path),
        curriculum=float(curriculum),
        misses_collected=len(miss_rows),
        total_episodes=effective_total,
        plate_hit_rate_pct=report["plate_hit_rate_pct"],
        misses=miss_rows,
    )
    (out_dir / "miss_target_seeds.json").write_text(
        json.dumps(miss_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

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
        f"[CollectAll DONE] {len(hit_rows):,} hits + {len(miss_rows):,} misses "
        f"({all_obs.shape[0]:,} hit transitions) in {elapsed:.1f}s "
        f"(plate_rate={report['plate_hit_rate_pct']:.2f}%) -> {out_dir}",
        flush=True,
    )
    del env
    torch.cuda.empty_cache()
    return report


def main():
    p = argparse.ArgumentParser(description="Collect 10,000+ top-plate hits & all misses with root-cause analysis")
    p.add_argument("--ckpt", type=str, required=True, help="Path to best_outer_loop.pt or best_teacher_loop.pt")
    p.add_argument("--target-hits", type=int, default=10000)
    p.add_argument("--curriculum", type=float, default=1.0)
    p.add_argument("--n-envs", type=int, default=1024)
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
