"""Batch evaluation script for trained PPO checkpoints (hit rate, CEP miss distance, breakdown)."""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from dart_rl_env import DartGlideEnv
from hit_data_collector import record_step_row, save_hit_episode, snapshot_env_randomization
import train_rl  # noqa: F401 - register AsymmetricActorCriticPolicy for PPO.load()


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained DartGlideEnv PPO checkpoint")
    parser.add_argument("run_dir", type=str, help="Training run directory (e.g., runs/rl_ppo_...)")
    parser.add_argument("--tag", choices=("best", "latest"), default="best", help="Checkpoint tag to load")
    parser.add_argument("--episodes", type=int, default=30, help="Number of randomized evaluation episodes")
    parser.add_argument("--curriculum", type=float, default=1.0, help="Domain randomization strength [0..1]")
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    tag = args.tag
    if tag == "best" and not (run_dir / "best_model.zip").exists():
        print("best_model.zip not found; falling back to latest_model.zip")
        tag = "latest"

    model_path = run_dir / f"{tag}_model.zip"
    norm_path = run_dir / f"{tag}_vecnorm.pkl"
    if not model_path.exists() or not norm_path.exists():
        raise FileNotFoundError(f"Missing {model_path.name} or {norm_path.name} in {run_dir}")

    raw_env = DummyVecEnv([
        lambda: DartGlideEnv(
            control_hz=50.0,
            max_flight_s=3.5,
            curriculum_level=args.curriculum,
            use_rail=True,
            domain_randomization=True,
            seed=args.seed,
        )
    ])
    vec_env = VecNormalize.load(str(norm_path), raw_env)
    vec_env.training = False
    vec_env.norm_reward = False
    model = PPO.load(str(model_path), env=vec_env, device="cpu")

    rewards, min_dists, flight_times = [], [], []
    abs_dx, abs_dy, abs_dz = [], [], []
    max_rolls, vis_pcts = [], []
    term_counts = Counter()
    hits = 0
    base_hits = 0

    raw_dart_env = raw_env.envs[0]
    for ep in range(args.episodes):
        vec_env.seed(args.seed + ep)
        obs = vec_env.reset()
        init_snap = snapshot_env_randomization(raw_dart_env, args.seed + ep, args.curriculum, source=f"eval_rl:{run_dir.name}/{tag}")
        ts_rows = []
        done = False
        ep_rew = 0.0
        last_info = {}
        free_steps = 0
        vis_steps = 0
        max_roll = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, dones, infos = vec_env.step(action)
            ep_rew += float(rew[0])
            done = bool(dones[0])
            last_info = infos[0]
            if not done:
                ts_rows.append(record_step_row(raw_dart_env, action[0], last_info))
            if not last_info.get("on_rail", False):
                free_steps += 1
                if last_info.get("vision_detected", False):
                    vis_steps += 1
                r_deg = abs(float(np.degrees(float(last_info.get("roll_rate_rad_s", 0.0)))))
                if r_deg > max_roll:
                    max_roll = r_deg
        rewards.append(ep_rew)
        min_dists.append(float(last_info.get("min_dist_to_target", 99.0)))
        rel_xyz = last_info.get("closest_rel_xyz", [0.0, 0.0, 0.0])
        abs_dx.append(abs(float(rel_xyz[0])))
        abs_dy.append(abs(float(rel_xyz[1])))
        abs_dz.append(abs(float(rel_xyz[2])))
        max_rolls.append(max_roll)
        vis_pcts.append(100.0 * vis_steps / max(free_steps, 1))
        flight_times.append(float(last_info.get("sim_time_s", 0.0)))
        term = str(last_info.get("termination", "unknown"))
        term_counts[term] += 1
        if term == "hit_target":
            hits += 1
            base_hits += 1
            try:
                save_hit_episode(init_snap, ts_rows, last_info, ep_rew)
            except Exception:
                pass
        elif term == "hit_base":
            base_hits += 1

    vec_env.close()
    n_ep = max(args.episodes, 1)
    print(f"=== Evaluation: {model_path.name} ({args.episodes} episodes, curriculum={args.curriculum:.2f}) ===")
    print(f"  Target Plate Hit Rate : {hits}/{args.episodes} ({100.0 * hits / n_ep:.1f}%)")
    print(f"  Base+Plate Hit Rate   : {base_hits}/{args.episodes} ({100.0 * base_hits / n_ep:.1f}%)")
    print(f"  Nose MinDist Mean/CEP : {np.mean(min_dists):.2f} m / {np.median(min_dists):.2f} m (min={np.min(min_dists):.2f} m)")
    print(f"  Axis Err |dX|/|dY|/|dZ|: {np.mean(abs_dx):.2f} / {np.mean(abs_dy):.2f} / {np.mean(abs_dz):.2f} m")
    print(f"  Max Roll / Vision Lock: {np.mean(max_rolls):.0f} deg/s / {np.mean(vis_pcts):.1f}%")
    print(f"  Episode Reward Mean   : {np.mean(rewards):.1f} +/- {np.std(rewards):.1f}")
    print(f"  Mean Flight Time      : {np.mean(flight_times):.2f} s")
    print(f"  Termination Breakdown : {dict(term_counts)}")


if __name__ == "__main__":
    main()
