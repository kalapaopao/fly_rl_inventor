"""Resumable PPO training script for the 4-fin guided spacecraft (RTX 5060 CUDA + multi-core VecEnv).

Features:
- Multi-process parallel environment sampling (SubprocVecEnv) feeding GPU PPO (PyTorch CUDA).
- VecNormalize (obs + reward normalization) saved atomically alongside every checkpoint.
- Automatic periodic checkpoints + Ctrl+C safe checkpointing + seamless `--resume <run_dir>`.
- 3-stage automatic domain-randomization curriculum (0.25 -> 1.0).
- Compact 2x128 Actor MLP ready for <0.5 ms inference on LicheeRV Nano.

Examples:
  # Start a new training run (1M steps, 8 parallel CPU workers + RTX 5060 GPU):
  ~/.venvs/licheerv-sim/bin/python -B train_rl.py --total-timesteps 1000000 --n-envs 8

  # Stop anytime with Ctrl+C (auto-saves latest checkpoint) and resume later (even after reboot):
  ~/.venvs/licheerv-sim/bin/python -B train_rl.py --resume runs/rl_ppo_20261211_213000 --total-timesteps 2000000
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from dart_rl_env import DartGlideEnv, build_fast_scene_bundle
from hit_data_collector import record_step_row, save_hit_episode, snapshot_env_randomization

CURRICULUM_STAGES = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25]
FULL_DIFFICULTY_LEVEL = 1.00


def is_full_difficulty(cur: float) -> bool:
    """True at the target full-randomization stage (curriculum exactly 1.0)."""
    return abs(float(cur) - FULL_DIFFICULTY_LEVEL) <= 1e-6


def full_difficulty_eval_key(metrics: dict) -> tuple[float, float]:
    """Best-model ordering for the 3D replay: plate hit rate first, CEP second."""
    return (float(metrics.get("hit_rate_pct", 0.0)),
            -float(metrics.get("median_min_dist_m", float("inf"))))


def is_better_full_difficulty_eval(metrics: dict, previous: dict | None, previous_cur) -> bool:
    """Compare a new full-difficulty evaluation with the stored best.

    A legacy best (no curriculum recorded) is deliberately NOT compared: it may
    have been selected at an easier curriculum under the old mean-reward rule.
    """
    if previous is None or previous_cur is None or not is_full_difficulty(previous_cur):
        return True
    return full_difficulty_eval_key(metrics) > full_difficulty_eval_key(previous)


class AsymmetricMlpExtractor(nn.Module):
    """Splits combined [actor, critic] features so Actor ONLY sees real onboard
    sensors (obs['actor']) while Critic sees privileged physics (obs['critic'])."""

    def __init__(self, actor_dim: int, critic_dim: int):
        super().__init__()
        self.actor_dim = int(actor_dim)
        self.critic_dim = int(critic_dim)
        self.latent_dim_pi = 128
        self.latent_dim_vf = 256
        self.policy_net = nn.Sequential(
            nn.Linear(self.actor_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.value_net = nn.Sequential(
            nn.Linear(self.critic_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(features[:, : self.actor_dim])

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(features[:, self.actor_dim : self.actor_dim + self.critic_dim])


class AsymmetricActorCriticPolicy(MultiInputActorCriticPolicy):
    """SB3 PPO policy with strict Sim2Real Actor (66-dim) and Privileged Critic (78-dim)."""

    def _build_mlp_extractor(self) -> None:
        actor_dim = int(self.observation_space["actor"].shape[0])
        critic_dim = int(self.observation_space["critic"].shape[0])
        self.mlp_extractor = AsymmetricMlpExtractor(actor_dim, critic_dim)

RUNS_ROOT = _REPO_ROOT / "runs"
RL_MODELS_ROOT = RUNS_ROOT / "rl_models"
LIVE_TRAIN_STATUS_PATH = RUNS_ROOT / "live_train_status.json"
STOP_FLAG_PATH = RUNS_ROOT / "rl_train_stop.flag"


def write_live_status(payload: dict):
    try:
        LIVE_TRAIN_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = LIVE_TRAIN_STATUS_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(LIVE_TRAIN_STATUS_PATH)
    except Exception:
        pass


class CurriculumMonitor(Monitor):
    def set_curriculum_level(self, level: float):
        self.env.set_curriculum_level(level)


def make_env(rank: int, seed: int, curriculum_level: float, use_rail: bool, domain_rand: bool, scene_bundle: dict | None = None):
    def _init():
        env = DartGlideEnv(
            control_hz=50.0,
            max_flight_s=3.5,
            curriculum_level=curriculum_level,
            use_rail=use_rail,
            domain_randomization=domain_rand,
            seed=seed + rank * 1000,
            scene_bundle=scene_bundle,
        )
        return CurriculumMonitor(env, info_keywords=("is_success", "is_base_hit", "min_dist_to_target", "termination"))
    return _init


def save_training_curves(run_dir: Path):
    """Render and save both core 2x2 curves (training_curves.png) and 2x2 engineering
    diagnostics (diagnostic_curves.png) inside <run_dir>/."""
    hp = run_dir / "metrics_history.jsonl"
    if not hp.exists():
        return
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        hr = {"step": [], "rew": [], "succ": [], "base_succ": [], "ev": [], "std": []}
        he = {
            "step": [], "rew": [], "hit": [], "base_hit": [], "cep": [], "mean_d": [], "cur": [],
            "base_only": [], "ground": [], "overshot": [],
            "dx": [], "dy": [], "dz": [], "act_rms": [], "roll_max": [], "vis_pct": [],
        }
        has_diag = False
        for line in hp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("type") == "eval":
                he["step"].append(int(rec["step"]))
                he["rew"].append(float(rec["mean_reward"]))
                hit_v = float(rec["hit_rate_pct"])
                he["hit"].append(hit_v)
                he["base_hit"].append(float(rec.get("base_hit_rate_pct", hit_v)))
                he["cep"].append(float(rec["median_min_dist_m"]))
                he["mean_d"].append(float(rec["mean_min_dist_m"]))
                he["cur"].append(float(rec.get("curriculum", 0.0)))
                if "ground_rate_pct" in rec or "mean_abs_dx_m" in rec:
                    has_diag = True
                he["base_only"].append(float(rec.get("base_only_rate_pct", float("nan"))))
                he["ground"].append(float(rec.get("ground_rate_pct", float("nan"))))
                he["overshot"].append(float(rec.get("overshot_rate_pct", float("nan"))))
                he["dx"].append(float(rec.get("mean_abs_dx_m", float("nan"))))
                he["dy"].append(float(rec.get("mean_abs_dy_m", float("nan"))))
                he["dz"].append(float(rec.get("mean_abs_dz_m", float("nan"))))
                he["act_rms"].append(float(rec.get("mean_act_rms", float("nan"))))
                he["roll_max"].append(float(rec.get("mean_max_roll_deg_s", float("nan"))))
                he["vis_pct"].append(float(rec.get("mean_vis_pct", float("nan"))))
            elif rec.get("type") == "rollout":
                hr["step"].append(int(rec["step"]))
                hr["rew"].append(float(rec["ep_rew_mean"]) if rec.get("ep_rew_mean") is not None else float("nan"))
                hr["succ"].append(float(rec.get("success_rate", 0.0)) * 100.0)
                hr["base_succ"].append(float(rec["base_hit_rate"]) * 100.0 if rec.get("base_hit_rate") is not None else float("nan"))
                hr["ev"].append(float(rec["explained_variance"]) if rec.get("explained_variance") is not None else float("nan"))
                hr["std"].append(float(rec["std"]) if rec.get("std") is not None else float("nan"))

        if not hr["step"] and not he["step"]:
            return

        xr = [s / 1000.0 for s in hr["step"]]
        xe = [s / 1000.0 for s in he["step"]]

        # --- Figure 1: Core Training Curves (training_curves.png) ---
        fig = Figure(figsize=(11.0, 6.2), dpi=130, facecolor="#f8f9fa")
        FigureCanvasAgg(fig)
        ax_rew = fig.add_subplot(2, 2, 1)
        ax_hit = fig.add_subplot(2, 2, 2)
        ax_cep = fig.add_subplot(2, 2, 3)
        ax_hlth = fig.add_subplot(2, 2, 4)

        if xr:
            ax_rew.plot(xr, hr["rew"], color="#1976d2", lw=1.3, alpha=0.85, label="Rollout Rew")
        if xe:
            ax_rew.plot(xe, he["rew"], color="#e65100", lw=1.8, marker="o", ms=3, label="Eval Rew")
        ax_rew.set_title("Reward (higher is better)", fontsize=10)
        ax_rew.set_xlabel("Steps (k)", fontsize=8)
        ax_rew.grid(True, alpha=0.3)
        if xr or xe:
            ax_rew.legend(fontsize=8, loc="upper left")

        if xr:
            ax_hit.plot(xr, hr["succ"], color="#81c784", lw=1.0, alpha=0.65, label="Train Plate %")
        if xe:
            ax_hit.plot(xe, he["base_hit"], color="#1565c0", lw=1.8, marker="s", ms=3, label="Eval Base+Plate %")
            ax_hit.plot(xe, he["hit"], color="#1b5e20", lw=1.8, marker="o", ms=3, label="Eval Plate %")
            ax_hit.plot(xe, [c * 100.0 for c in he["cur"]], color="#6a1b9a", lw=1.3, ls="--", label="Curriculum %")
        ax_hit.axhline(45.0, color="#1b5e20", ls=":", lw=1.0, alpha=0.7)
        ax_hit.set_ylim(-2, 105)
        ax_hit.set_title("Hit Rates (3-eval avg Plate>=45% & Base>=85%)", fontsize=9.5)
        ax_hit.set_xlabel("Steps (k)", fontsize=8)
        ax_hit.grid(True, alpha=0.3)
        if xr or xe:
            ax_hit.legend(fontsize=7.5, loc="upper left")

        if xe:
            ax_cep.plot(xe, he["cep"], color="#c62828", lw=1.8, marker="o", ms=3, label="Nose CEP Median (m)")
            ax_cep.plot(xe, he["mean_d"], color="#ef9a9a", lw=1.2, ls="--", label="Nose Mean Dist (m)")
        ax_cep.axhline(0.25, color="#2e7d32", ls=":", lw=1.0, label="0.25m Target")
        ax_cep.set_title("Nose-Tip Miss Distance CEP (m, lower is better)", fontsize=10)
        ax_cep.set_xlabel("Steps (k)", fontsize=8)
        ax_cep.grid(True, alpha=0.3)
        if xe:
            ax_cep.legend(fontsize=8, loc="upper right")

        if xr:
            ax_hlth.plot(xr, hr["ev"], color="#00838f", lw=1.5, label="Explained Var (Critic)")
            ax_hlth.plot(xr, hr["std"], color="#ad1457", lw=1.5, label="Action Std (Explore)")
        ax_hlth.axhline(0.18, color="#ad1457", ls=":", lw=0.9, alpha=0.6, label="Std Floor (0.18)")
        ax_hlth.set_ylim(-0.1, 1.15)
        ax_hlth.set_title("PPO Health (Critic EV -> 1.0, Std >= 0.18)", fontsize=10)
        ax_hlth.set_xlabel("Steps (k)", fontsize=8)
        ax_hlth.grid(True, alpha=0.3)
        if xr:
            ax_hlth.legend(fontsize=8, loc="best")

        fig.suptitle(f"RL PPO Training Curves — {run_dir.name}", fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(str(run_dir / "training_curves.png"), dpi=130)

        # --- Figure 2: Engineering Diagnostic Curves (diagnostic_curves.png) ---
        if xe and has_diag:
            fig_d = Figure(figsize=(11.0, 6.2), dpi=130, facecolor="#f8f9fa")
            FigureCanvasAgg(fig_d)
            ax_term = fig_d.add_subplot(2, 2, 1)
            ax_xyz = fig_d.add_subplot(2, 2, 2)
            ax_ctrl = fig_d.add_subplot(2, 2, 3)
            ax_vis = fig_d.add_subplot(2, 2, 4)

            ax_term.plot(xe, he["hit"], color="#1b5e20", lw=1.8, marker="o", ms=3, label="Plate (hit_target)")
            ax_term.plot(xe, he["base_only"], color="#1976d2", lw=1.6, marker="s", ms=3, label="Base Body (hit_base)")
            ax_term.plot(xe, he["ground"], color="#d84315", lw=1.4, ls="--", label="Ground (hit_ground)")
            ax_term.plot(xe, he["overshot"], color="#757575", lw=1.3, ls=":", label="Overshot / Timeout")
            ax_term.set_ylim(-2, 105)
            ax_term.set_title("Termination Breakdown (%)", fontsize=10)
            ax_term.set_xlabel("Steps (k)", fontsize=8)
            ax_term.grid(True, alpha=0.3)
            ax_term.legend(fontsize=7.5, loc="upper right")

            ax_xyz.plot(xe, he["dx"], color="#1976d2", lw=1.6, marker="o", ms=3, label="|dX| Lateral (m)")
            ax_xyz.plot(xe, he["dy"], color="#e65100", lw=1.6, marker="s", ms=3, label="|dY| Range (m)")
            ax_xyz.plot(xe, he["dz"], color="#2e7d32", lw=1.6, marker="^", ms=3, label="|dZ| Altitude (m)")
            ax_xyz.axhline(0.08, color="#9e9e9e", ls=":", lw=0.9)
            ax_xyz.set_title("Per-Axis Closest Nose Error (m)", fontsize=10)
            ax_xyz.set_xlabel("Steps (k)", fontsize=8)
            ax_xyz.grid(True, alpha=0.3)
            ax_xyz.legend(fontsize=8, loc="upper right")

            l1 = ax_ctrl.plot(xe, he["act_rms"], color="#6a1b9a", lw=1.6, marker="o", ms=3, label="Action RMS")
            ax_ctrl.set_ylabel("Action RMS", color="#6a1b9a", fontsize=8)
            ax_ctrl.set_ylim(0.0, 1.05)
            ax_ctrl.grid(True, alpha=0.3)
            ax_ctrl2 = ax_ctrl.twinx()
            l2 = ax_ctrl2.plot(xe, he["roll_max"], color="#c62828", lw=1.6, ls="--", marker="x", ms=4, label="Max Roll (deg/s)")
            ax_ctrl2.set_ylabel("Max Roll Rate (deg/s)", color="#c62828", fontsize=8)
            ax_ctrl.set_title("Control Effort & Roll Stability", fontsize=10)
            ax_ctrl.set_xlabel("Steps (k)", fontsize=8)
            lines = l1 + l2
            ax_ctrl.legend(lines, [ln.get_label() for ln in lines], fontsize=7.5, loc="upper right")

            ax_vis.plot(xe, he["vis_pct"], color="#00897b", lw=1.8, marker="o", ms=3, label="Vision Lock %")
            ax_vis.set_ylim(-2, 105)
            ax_vis.set_title("Green Beacon Vision Lock Coverage (%)", fontsize=10)
            ax_vis.set_xlabel("Steps (k)", fontsize=8)
            ax_vis.grid(True, alpha=0.3)
            ax_vis.legend(fontsize=8, loc="lower right")

            fig_d.suptitle(f"RL PPO Engineering Diagnostics — {run_dir.name}", fontsize=11, fontweight="bold")
            fig_d.tight_layout(rect=[0, 0, 1, 0.96])
            fig_d.savefig(str(run_dir / "diagnostic_curves.png"), dpi=130)
    except Exception:
        pass


def save_checkpoint(model: PPO, vec_env: VecNormalize, run_dir: Path, tag: str, state: dict):
    """Save model weights, optimizer state, VecNormalize stats, metadata, and 4-panel training curves."""
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path = run_dir / f"{tag}_model.zip"
    norm_path = run_dir / f"{tag}_vecnorm.pkl"
    state_path = run_dir / "train_state.json"

    # Atomic save so concurrent 3D playback never reads a half-written checkpoint
    tmp_model = run_dir / f".{tag}_model.tmp.zip"
    tmp_norm = run_dir / f".{tag}_vecnorm.tmp.pkl"
    model.save(str(tmp_model))
    tmp_model.replace(model_path)
    vec_env.save(str(tmp_norm))
    tmp_norm.replace(norm_path)
    state_copy = dict(state)
    state_copy["num_timesteps"] = int(model.num_timesteps)
    state_copy["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state_copy, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(state_path)
    save_training_curves(run_dir)


def evaluate_policy_quick(model: PPO, train_vec_env: VecNormalize, n_episodes: int, seed: int, curriculum_level: float, use_rail: bool, scene_bundle: dict | None = None):
    """Run deterministic evaluation episodes using frozen VecNormalize statistics and collect rich diagnostics."""
    eval_env = DummyVecEnv([make_env(0, seed + 99999, curriculum_level, use_rail, True, scene_bundle=scene_bundle)])
    eval_env = VecNormalize(eval_env, training=False, norm_obs=True, norm_reward=False)
    eval_env.obs_rms = train_vec_env.obs_rms
    raw_dart_env = eval_env.venv.envs[0].env

    rewards = []
    reward_diagnostics = []
    min_dists = []
    abs_dx, abs_dy, abs_dz = [], [], []
    ep_act_rms, ep_max_roll_deg_s, ep_vis_pct = [], [], []
    hits = 0
    base_hits = 0
    base_only = 0
    grounds = 0
    overshots = 0
    for ep in range(n_episodes):
        obs = eval_env.reset()
        init_snap = snapshot_env_randomization(raw_dart_env, int(raw_dart_env._episode_seed), curriculum_level, source="train_eval")
        ts_rows = []
        done = False
        ep_rew = 0.0
        reward_totals = {}
        last_visible = None
        last_info = {}
        act_sq_sum = 0.0
        free_steps = 0
        vis_steps = 0
        max_roll = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, rew, dones, infos = eval_env.step(action)
            ep_rew += float(rew[0])
            done = bool(dones[0])
            last_info = infos[0]
            for key, value in last_info["reward_terms"].items():
                reward_totals[key] = reward_totals.get(key, 0.0) + float(value)
            if last_info["vision_detected"] and not last_info["on_rail"]:
                last_visible = dict(time_s=last_info["sim_time_s"], dx=last_info["vis_dx"], dy=last_info["vis_dy"])
            if not done:
                ts_rows.append(record_step_row(raw_dart_env, action[0], last_info))
            if not last_info.get("on_rail", False):
                free_steps += 1
                act_sq_sum += float(np.mean(np.asarray(action[0], dtype=float) ** 2))
                if last_info.get("vision_detected", False):
                    vis_steps += 1
                r_deg = abs(math.degrees(float(last_info.get("roll_rate_rad_s", 0.0))))
                if r_deg > max_roll:
                    max_roll = r_deg
        rewards.append(ep_rew)
        min_dists.append(float(last_info.get("min_dist_to_target", 99.0)))
        rel_xyz = last_info.get("closest_rel_xyz", [0.0, 0.0, 0.0])
        abs_dx.append(abs(float(rel_xyz[0])))
        abs_dy.append(abs(float(rel_xyz[1])))
        abs_dz.append(abs(float(rel_xyz[2])))
        ep_act_rms.append(math.sqrt(act_sq_sum / max(free_steps, 1)))
        ep_max_roll_deg_s.append(max_roll)
        ep_vis_pct.append(100.0 * vis_steps / max(free_steps, 1))
        term = str(last_info.get("termination", "unknown"))
        reward_diagnostics.append(dict(
            seed=init_snap["episode_seed"],
            termination=term,
            entered_red_zone=last_info["entered_red_zone"],
            base_reward_branch=last_info.get("base_reward_branch"),
            first_contact_geoms=last_info["first_contact_geoms"],
            terminal_time_s=last_info["sim_time_s"],
            terminal_nose_rel_xyz_m=last_info["terminal_nose_rel_xyz_m"],
            last_visible=last_visible,
            episode_reward=ep_rew,
            reward_terms_total=reward_totals,
            servo=init_snap["servo_and_perception"],
        ))
        if term == "hit_target":
            hits += 1
            base_hits += 1
            try:
                save_hit_episode(init_snap, ts_rows, last_info, ep_rew)
            except Exception:
                pass
        elif term == "hit_base":
            base_only += 1
            base_hits += 1
        elif term == "hit_ground":
            grounds += 1
        else:
            overshots += 1
    eval_env.close()
    n_ep = max(n_episodes, 1)
    return dict(
        episodes=n_episodes,
        hit_rate_pct=100.0 * hits / n_ep,
        base_hit_rate_pct=100.0 * base_hits / n_ep,
        base_only_rate_pct=100.0 * base_only / n_ep,
        ground_rate_pct=100.0 * grounds / n_ep,
        overshot_rate_pct=100.0 * overshots / n_ep,
        mean_reward=float(np.mean(rewards)),
        mean_min_dist_m=float(np.mean(min_dists)),
        median_min_dist_m=float(np.median(min_dists)),
        mean_abs_dx_m=float(np.mean(abs_dx)),
        mean_abs_dy_m=float(np.mean(abs_dy)),
        mean_abs_dz_m=float(np.mean(abs_dz)),
        mean_act_rms=float(np.mean(ep_act_rms)),
        mean_max_roll_deg_s=float(np.mean(ep_max_roll_deg_s)),
        mean_vis_pct=float(np.mean(ep_vis_pct)),
        reward_diagnostics=reward_diagnostics,
    )


class ResumableCurriculumCallback(BaseCallback):
    """Handles 3-stage curriculum ramping, periodic checkpoints, and best-model evaluation."""

    def __init__(
        self,
        run_dir: Path,
        state: dict,
        total_target_steps: int,
        save_freq: int,
        eval_freq: int,
        eval_episodes: int,
        use_curriculum: bool,
        use_rail: bool,
        seed: int,
        scene_bundle: dict | None = None,
    ):
        super().__init__(verbose=1)
        self.run_dir = run_dir
        self.state = state
        self.total_target_steps = max(1, int(total_target_steps))
        self.save_freq = max(1000, int(save_freq))
        self.eval_freq = max(1000, int(eval_freq))
        self.eval_episodes = int(eval_episodes)
        self.use_curriculum = bool(use_curriculum)
        self.use_rail = bool(use_rail)
        self.seed = int(seed)
        self.scene_bundle = scene_bundle
        self._last_save_step = int(state.get("num_timesteps", 0))
        self._last_eval_step = int(state.get("num_timesteps", 0))
        self._t0 = time.perf_counter()
        self._step0 = int(state.get("num_timesteps", 0))
        self._last_status_t = 0.0

    def _next_curriculum_stage(self, cur: float) -> float:
        for s in CURRICULUM_STAGES:
            if s > cur + 1e-6:
                return float(s)
        return float(CURRICULUM_STAGES[-1])

    def _on_rollout_start(self) -> None:
        """Enforce exploration Std >= 0.18 after every PPO gradient update so policy never freezes."""
        if hasattr(self.model.policy, "log_std"):
            with torch.no_grad():
                self.model.policy.log_std.clamp_(min=math.log(0.18))

    def _on_rollout_end(self) -> None:
        """Persist rollout reward, hit rates, critic EV, and action std to metrics_history.jsonl."""
        try:
            ep_buf = list(self.model.ep_info_buffer)
            if not ep_buf:
                return
            ep_rew = float(np.mean([e["r"] for e in ep_buf if "r" in e]))
            succ_vals = [float(e["is_success"]) for e in ep_buf if "is_success" in e]
            succ_rate = float(np.mean(succ_vals)) if succ_vals else 0.0
            base_vals = [float(e["is_base_hit"]) for e in ep_buf if "is_base_hit" in e]
            base_rate = float(np.mean(base_vals)) if base_vals else succ_rate
            ev = float(self.model.logger.name_to_value.get("train/explained_variance", float("nan")))
            std_val = float(torch.exp(self.model.policy.log_std).mean().item()) if hasattr(self.model.policy, "log_std") else float("nan")
            rec = dict(
                type="rollout",
                step=int(self.num_timesteps),
                ep_rew_mean=round(ep_rew, 3),
                success_rate=round(succ_rate, 4),
                base_hit_rate=round(base_rate, 4),
                explained_variance=round(ev, 4) if np.isfinite(ev) else None,
                std=round(std_val, 4) if np.isfinite(std_val) else None,
            )
            with (self.run_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _on_step(self) -> bool:
        step = int(self.num_timesteps)

        # Check graceful stop request from rl_train_panel.py
        if STOP_FLAG_PATH.exists():
            print(f"\n[Panel Stop] Graceful stop requested at step {step:,} — saving checkpoint...", flush=True)
            save_checkpoint(self.model, self.training_env, self.run_dir, "latest", self.state)
            try:
                STOP_FLAG_PATH.unlink()
            except OSError:
                pass
            return False

        cur = float(self.state.get("curriculum_level", 0.0 if self.use_curriculum else 1.0))

        now = time.perf_counter()
        if now - self._last_status_t >= 1.0:
            self._last_status_t = now
            elapsed = max(now - self._t0, 1e-6)
            fps = (step - self._step0) / elapsed
            write_live_status(dict(
                running=True,
                run_dir=str(self.run_dir),
                step=step,
                total_steps=self.total_target_steps,
                curriculum=round(cur, 3),
                fps=round(fps, 1),
                last_eval=self.state.get("last_eval"),
                best_eval=self.state.get("best_eval_metrics"),
                wall_time=time.time(),
            ))

        # 2. Periodic checkpoint save
        if step - self._last_save_step >= self.save_freq:
            self._last_save_step = step
            save_checkpoint(self.model, self.training_env, self.run_dir, "latest", self.state)
            elapsed = max(time.perf_counter() - self._t0, 1e-6)
            fps = (step - self._step0) / elapsed
            print(
                f"[Checkpoint] step={step:,}/{self.total_target_steps:,} | "
                f"curriculum={cur:.2f} | FPS={fps:.0f} | saved -> {self.run_dir / 'latest_model.zip'}",
                flush=True,
            )

        # 3. Periodic deterministic evaluation, best-model tracking & performance-gated curriculum promotion
        if step - self._last_eval_step >= self.eval_freq:
            self._last_eval_step = step
            metrics = evaluate_policy_quick(
                self.model, self.training_env, self.eval_episodes, self.seed, cur, self.use_rail,
                scene_bundle=self.scene_bundle,
            )
            reward_diagnostics = metrics.pop("reward_diagnostics")
            self.state["last_eval"] = metrics
            try:
                hist_rec = dict(
                    type="eval",
                    step=int(step),
                    curriculum=round(cur, 3),
                    hit_rate_pct=round(float(metrics["hit_rate_pct"]), 2),
                    base_hit_rate_pct=round(float(metrics["base_hit_rate_pct"]), 2),
                    base_only_rate_pct=round(float(metrics["base_only_rate_pct"]), 2),
                    ground_rate_pct=round(float(metrics["ground_rate_pct"]), 2),
                    overshot_rate_pct=round(float(metrics["overshot_rate_pct"]), 2),
                    mean_min_dist_m=round(float(metrics["mean_min_dist_m"]), 3),
                    median_min_dist_m=round(float(metrics["median_min_dist_m"]), 3),
                    mean_abs_dx_m=round(float(metrics["mean_abs_dx_m"]), 3),
                    mean_abs_dy_m=round(float(metrics["mean_abs_dy_m"]), 3),
                    mean_abs_dz_m=round(float(metrics["mean_abs_dz_m"]), 3),
                    mean_act_rms=round(float(metrics["mean_act_rms"]), 3),
                    mean_max_roll_deg_s=round(float(metrics["mean_max_roll_deg_s"]), 1),
                    mean_vis_pct=round(float(metrics["mean_vis_pct"]), 1),
                    mean_reward=round(float(metrics["mean_reward"]), 2),
                    reward_diagnostics=reward_diagnostics,
                )
                with (self.run_dir / "metrics_history.jsonl").open("a", encoding="utf-8") as hf:
                    hf.write(json.dumps(hist_rec, ensure_ascii=False) + "\n")
            except Exception:
                pass
            print(
                f"[Eval @ {step:,} | cur={cur:.2f}] hit_rate={metrics['hit_rate_pct']:.1f}% "
                f"(base+plate={metrics['base_hit_rate_pct']:.1f}%) | "
                f"mean_min_dist={metrics['mean_min_dist_m']:.2f}m (CEP={metrics['median_min_dist_m']:.2f}m) | "
                f"dXYZ=({metrics['mean_abs_dx_m']:.2f},{metrics['mean_abs_dy_m']:.2f},{metrics['mean_abs_dz_m']:.2f})m | "
                f"roll_max={metrics['mean_max_roll_deg_s']:.0f}deg/s | vis={metrics['mean_vis_pct']:.0f}% | "
                f"mean_rew={metrics['mean_reward']:.1f}",
                flush=True,
            )
            if is_full_difficulty(cur) and is_better_full_difficulty_eval(
                    metrics, self.state.get("best_eval_metrics"), self.state.get("best_eval_curriculum")):
                self.state["best_eval_reward"] = metrics["mean_reward"]
                self.state["best_eval_metrics"] = metrics
                self.state["best_eval_step"] = int(step)
                self.state["best_eval_curriculum"] = round(float(cur), 3)
                save_checkpoint(self.model, self.training_env, self.run_dir, "best", self.state)
                print(
                    f"  -> New FULL-DIFFICULTY BEST saved! (plate={metrics['hit_rate_pct']:.1f}%, "
                    f"CEP={metrics['median_min_dist_m']:.2f}m, base+plate={metrics['base_hit_rate_pct']:.1f}%, "
                    f"step={step:,}, cur={cur:.2f})",
                    flush=True,
                )

            # Scientific 3-eval rolling-window curriculum promotion (difficulty-adaptive stepped thresholds)
            if self.use_curriculum and cur < CURRICULUM_STAGES[-1] - 1e-6:
                win = list(self.state.get("cur_eval_window", []))
                win.append(dict(
                    plate=float(metrics["hit_rate_pct"]),
                    base=float(metrics["base_hit_rate_pct"]),
                    cep=float(metrics["median_min_dist_m"]),
                ))
                win = win[-3:]
                self.state["cur_eval_window"] = win
                if cur < 0.125:
                    req_plate, req_last, req_base, req_cep = 45.0, 40.0, 85.0, 0.22
                elif cur < 0.375:
                    req_plate, req_last, req_base, req_cep = 30.0, 25.0, 85.0, 0.22
                elif cur < 0.625:
                    req_plate, req_last, req_base, req_cep = 25.0, 20.0, 80.0, 0.25
                else:
                    # cur=0.75 -> 1.00 and cur=1.00 -> 1.25 (Stage 6 Mixed 1-5 Fusion)
                    req_plate, req_last, req_base, req_cep = 25.0, 20.0, 80.0, 0.25
                if len(win) >= 3:
                    m_plate = sum(x["plate"] for x in win) / 3.0
                    m_base = sum(x["base"] for x in win) / 3.0
                    m_cep = sum(x["cep"] for x in win) / 3.0
                    if m_plate >= req_plate and win[-1]["plate"] >= req_last and m_base >= req_base and m_cep <= req_cep:
                        self.state["cur_eval_window"] = []
                        new_cur = self._next_curriculum_stage(cur)
                        self.state["curriculum_level"] = round(new_cur, 3)
                        self.training_env.env_method("set_curriculum_level", new_cur)
                        std_note = ""
                        if hasattr(self.model.policy, "log_std"):
                            with torch.no_grad():
                                min_log_std = math.log(0.35)
                                cur_std = float(torch.exp(self.model.policy.log_std).mean().item())
                                if cur_std < 0.35:
                                    self.model.policy.log_std.clamp_(min=min_log_std)
                                    std_note = f", lifted Std {cur_std:.2f} -> 0.35"
                        print(
                            f"  >>> [Curriculum PROMOTED (3-eval avg)] {cur:.2f} -> {new_cur:.2f} "
                            f"(avg3 plate={m_plate:.1f}%, base={m_base:.1f}%, CEP={m_cep:.2f}m{std_note})",
                            flush=True,
                        )

        return True


def main():
    parser = argparse.ArgumentParser(description="Resumable PPO trainer for 4-fin guided spacecraft")
    parser.add_argument("--total-timesteps", type=int, default=1_000_000, help="Target cumulative training timesteps")
    parser.add_argument("--n-envs", type=int, default=8, help="Number of parallel CPU environment workers")
    parser.add_argument("--batch-size", type=int, default=256, help="PPO minibatch size (128/256/512)")
    parser.add_argument("--cpu-threads", type=int, default=4, help="PyTorch intra-op CPU threads")
    parser.add_argument("--nice", type=int, default=5, help="Process niceness (0=full priority, 10=low background priority)")
    parser.add_argument("--device", default="cuda", help="PyTorch device (cuda or cpu)")
    parser.add_argument("--save-freq", type=int, default=50_000, help="Save latest checkpoint every N steps")
    parser.add_argument("--eval-freq", type=int, default=50_000, help="Evaluate & update best checkpoint every N steps")
    parser.add_argument("--eval-episodes", type=int, default=15, help="Episodes per evaluation")
    parser.add_argument("--resume", type=str, default=None, help="Existing run directory to resume from")
    parser.add_argument("--run-name", type=str, default=None, help="Optional custom run folder name under runs/")
    parser.add_argument("--no-curriculum", action="store_true", help="Disable curriculum (start at full randomization)")
    parser.add_argument("--no-rail", action="store_true", help="Disable 0.5m launch rail")
    parser.add_argument("--lr", type=float, default=3e-4, help="PPO learning rate (default: 3e-4)")
    parser.add_argument("--ent-coef", type=float, default=0.008, help="PPO entropy coefficient (default: 0.008)")
    parser.add_argument("--reset-std", type=float, default=0.0, help="If >0, force-reset policy action Std to this value on start/resume (e.g. 0.5)")
    parser.add_argument("--init-curriculum", type=float, default=-1.0, help="If >=0, override initial/resumed curriculum level in [0.0, 1.0]")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Apply CPU thread limit and process niceness so user can tune background impact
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

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU.")
        device = "cpu"
    elif device == "cuda":
        print(f"Using GPU: {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})", flush=True)

    use_rail = not args.no_rail
    use_curriculum = not args.no_curriculum

    if args.resume:
        run_dir = Path(args.resume).resolve()
        model_zip = run_dir / "latest_model.zip"
        norm_pkl = run_dir / "latest_vecnorm.pkl"
        state_json = run_dir / "train_state.json"
        if not model_zip.exists() or not norm_pkl.exists():
            raise FileNotFoundError(f"Cannot resume: missing latest_model.zip or latest_vecnorm.pkl in {run_dir}")
        state = json.loads(state_json.read_text(encoding="utf-8")) if state_json.exists() else {}
        init_cur = float(state.get("curriculum_level", 1.0))
        if args.init_curriculum >= 0.0:
            init_cur = float(np.clip(args.init_curriculum, 0.0, 1.0))
            state["curriculum_level"] = round(init_cur, 3)
        prev_steps = int(state.get("num_timesteps", 0))
        print(f"Resuming run from {run_dir} (previous steps={prev_steps:,}, curriculum={init_cur:.2f})", flush=True)
    else:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        name = args.run_name or f"rl_ppo_{stamp}"
        run_dir = (RL_MODELS_ROOT / name).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        init_cur = (0.0 if use_curriculum else 1.0) if args.init_curriculum < 0.0 else float(np.clip(args.init_curriculum, 0.0, 1.0))
        prev_steps = 0
        state = dict(
            run_dir=str(run_dir),
            seed=args.seed,
            n_envs=args.n_envs,
            use_rail=use_rail,
            use_curriculum=use_curriculum,
            curriculum_level=init_cur,
            action_space="x_decoupled_4dof",
            num_timesteps=0,
            best_eval_reward=-1e9,
            best_eval_step=-1,
            best_eval_curriculum=-1.0,
        )
        print(f"Starting new PPO run in {run_dir} (n_envs={args.n_envs}, curriculum={init_cur:.2f})", flush=True)

    # Pre-build stripped fast-physics XML & in-memory mesh assets ONCE in main process
    # so SubprocVecEnv workers never hit concurrent WSL2 /mnt/e 9P disk read errors.
    print("Preparing fast-physics scene bundle in main process...", flush=True)
    scene_bundle = build_fast_scene_bundle(use_rail=use_rail)
    env_fns = [make_env(i, args.seed, init_cur, use_rail, True, scene_bundle=scene_bundle) for i in range(args.n_envs)]
    raw_vec = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)

    if args.resume:
        vec_env = VecNormalize.load(str(run_dir / "latest_vecnorm.pkl"), raw_vec)
        vec_env.training = True
        vec_env.norm_reward = True
        model = PPO.load(str(run_dir / "latest_model.zip"), env=vec_env, device=device)
        # Apply live PPO hyperparameter overrides on resume
        model.learning_rate = float(args.lr)
        model.lr_schedule = lambda _progress, lr=float(args.lr): lr
        for pg in model.policy.optimizer.param_groups:
            pg["lr"] = float(args.lr)
        model.ent_coef = float(args.ent_coef)
        if args.reset_std > 0.0 and hasattr(model.policy, "log_std"):
            with torch.no_grad():
                model.policy.log_std.fill_(math.log(float(args.reset_std)))
            print(f"[Override] Force-reset policy Action Std -> {args.reset_std:.3f} (lr={args.lr:g}, ent_coef={args.ent_coef:g})", flush=True)
        remaining = max(0, int(args.total_timesteps) - int(model.num_timesteps))
        if remaining <= 0:
            print(f"Model already reached {model.num_timesteps:,} >= {args.total_timesteps:,} steps. Increase --total-timesteps to train further.")
            vec_env.close()
            return
    else:
        vec_env = VecNormalize(raw_vec, norm_obs=True, norm_reward=True, clip_obs=10.0)
        # Compact 2x128 Sim2Real Actor (66-dim stacked onboard sensors) + 2x256 Privileged Critic (78-dim)
        n_steps_per_env = max(256, 2048 // max(args.n_envs, 1))
        tb_dir = str(run_dir / "tb") if importlib.util.find_spec("tensorboard") is not None else None
        model = PPO(
            AsymmetricActorCriticPolicy,
            vec_env,
            learning_rate=float(args.lr),
            n_steps=n_steps_per_env,
            batch_size=int(args.batch_size),
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=float(args.ent_coef),
            vf_coef=0.5,
            max_grad_norm=0.5,
            tensorboard_log=tb_dir,
            device=device,
            seed=args.seed,
            verbose=1,
        )
        if args.reset_std > 0.0 and hasattr(model.policy, "log_std"):
            with torch.no_grad():
                model.policy.log_std.fill_(math.log(float(args.reset_std)))
        remaining = int(args.total_timesteps)

    cb = ResumableCurriculumCallback(
        run_dir=run_dir,
        state=state,
        total_target_steps=args.total_timesteps,
        save_freq=args.save_freq,
        eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes,
        use_curriculum=use_curriculum,
        use_rail=use_rail,
        seed=args.seed,
        scene_bundle=scene_bundle,
    )

    try:
        model.learn(total_timesteps=remaining, callback=cb, reset_num_timesteps=not bool(args.resume))
        save_checkpoint(model, vec_env, run_dir, "latest", state)
        print(f"Training completed at {model.num_timesteps:,} steps. Saved to {run_dir}", flush=True)
    except KeyboardInterrupt:
        print("\n[Ctrl+C] Interrupt received — saving safe checkpoint before exit...", flush=True)
        save_checkpoint(model, vec_env, run_dir, "latest", state)
        print(f"Safe checkpoint saved at {model.num_timesteps:,} steps! Resume later with:\n"
              f"  ~/.venvs/licheerv-sim/bin/python -B train_rl.py --resume {run_dir} --total-timesteps {args.total_timesteps}",
              flush=True)
    finally:
        write_live_status(dict(
            running=False,
            run_dir=str(run_dir),
            step=int(model.num_timesteps),
            total_steps=int(args.total_timesteps),
            curriculum=float(state.get("curriculum_level", 1.0)),
            fps=0.0,
            last_eval=state.get("last_eval"),
            best_eval=state.get("best_eval_metrics"),
            wall_time=time.time(),
        ))
        vec_env.close()


if __name__ == "__main__":
    main()
