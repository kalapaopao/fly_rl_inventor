"""Overnight 6.5-Hour Automated Hierarchical Training Pipeline (MuJoCo Warp GPU).

Phase 1 (~6-7 min): Train High-Agility Stage 1 Overload Inner Loop (15M steps, B=8192, Full DR=1.0).
Phase 2 (~6.2 hrs): Train Stage 2 v2 Visual Guidance Outer Loop (650M steps, cur=1.25 mixed 0.0~1.0,
                    B=8192, Batch=4096, 100-ep cur=1.00 eval every 5M steps, 256x256 onboard memory Actor).
Phase 3 (~2 min)  : Full 5-stage (cur=0.00/0.25/0.50/0.75/1.00, 200 eps each) morning acceptance report.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = _REPO_ROOT
RUNS_ROOT = ROOT / "runs"
MODELS_ROOT = RUNS_ROOT / "rl_models"
REPORT_PATH = RUNS_ROOT / "overnight_morning_report.txt"
STOP_FLAG = RUNS_ROOT / "rl_train_stop.flag"
PY = sys.executable


def _run_step(cmd: list[str], title: str) -> int:
    print(f"\n{'='*72}\n[{datetime.datetime.now().strftime('%H:%M:%S')}] {title}\nCMD: {' '.join(cmd)}\n{'='*72}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=sys.stdout, stderr=subprocess.STDOUT)
    return int(proc.wait())


def _latest_dir(prefix: str) -> Path:
    cands = sorted(MODELS_ROOT.glob(f"{prefix}*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"No directory matching {prefix}* under {MODELS_ROOT}")
    return cands[0].resolve()


def _run_morning_benchmark(outer_dir: Path, inner_dir: Path):
    from outer_loop_env import OuterLoopGuidedEnv
    from train_rl_gpu import GpuAsymmetricActorCritic, TorchRunningMeanStd, build_fast_scene_bundle

    ckpt_path = outer_dir / "best_outer_loop.pt"
    if not ckpt_path.exists():
        ckpt_path = outer_dir / "latest_outer_loop.pt"
    ckpt = torch.load(str(ckpt_path), map_location="cuda")
    bundle = build_fast_scene_bundle(use_rail=True)
    hid = int(ckpt.get("outer_hidden_dim", 256))
    fv = int(ckpt.get("outer_feature_version", 2))
    net = GpuAsymmetricActorCritic(int(ckpt["actor_dim"]), int(ckpt["critic_dim"]), 2, actor_hidden=hid).to("cuda")
    net.policy_net.load_state_dict(ckpt["policy_net_state_dict"])
    net.action_net.load_state_dict(ckpt["action_net_state_dict"])
    net.eval()
    rms = TorchRunningMeanStd((int(ckpt["actor_dim"]),), device="cuda")
    rms.mean.copy_(ckpt["actor_mean"].to("cuda"))
    rms.var.copy_(ckpt["actor_var"].to("cuda"))
    rms.count = float(ckpt.get("actor_count", 1e5))

    lines = [
        f"Overnight Training Morning Report ({datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})",
        f"Stage 1 Inner Loop : {inner_dir}",
        f"Stage 2 Outer Loop : {outer_dir} ({ckpt_path.name}, steps={int(ckpt.get('num_timesteps', 0)):,})",
        "",
    ]
    ir_path = inner_dir / "inner_loop_report.json"
    if ir_path.exists():
        ir = json.loads(ir_path.read_text(encoding="utf-8"))
        lines.append("=== Stage 1 High-Agility Inner Loop Step Responses ===")
        for k, v in ir.get("step_responses", {}).items():
            lines.append(
                f"  {k:22s}: actual=({v['ax_mean']:+5.2f}, {v['ay_mean']:+5.2f}) m/s^2 | "
                f"MAE=({v['ax_mae']:.2f}, {v['ay_mae']:.2f}) | roll={v['roll_mae_dps']:.1f} deg/s"
            )
        lines.append("")

    lines.append("=== Stage 2 v2 Multi-Difficulty Acceptance (N=200 episodes each, Full Warp GPU) ===")
    N = 200
    for cur in (0.00, 0.25, 0.50, 0.75, 1.00):
        env = OuterLoopGuidedEnv(
            inner_ckpt_path=ckpt["inner_ckpt"],
            num_envs=N,
            device="cuda",
            curriculum_level=cur,
            use_rail=True,
            domain_randomization=(cur > 0.0),
            seed=20261220,
            scene_bundle=bundle,
            outer_obs_stack=int(ckpt.get("obs_stack", 10)),
            feature_version=fv,
        )
        obs = env.reset_all()
        done = np.zeros(N, dtype=bool)
        codes = np.zeros(N, dtype=int)
        rels = np.zeros((N, 3))
        mind = np.zeros(N)
        vis_s = np.zeros(N)
        free_s = np.zeros(N)
        with torch.no_grad():
            for _ in range(180):
                a = torch.clamp(net.action_net(net.policy_net(rms.normalize(obs["actor"]))), -1.0, 1.0)
                act_m = (~done) & (~env.env.rail_on.cpu().numpy())
                free_s += act_m
                vis_s += act_m & (env.env.vis_det.cpu().numpy() > 0.5)
                obs, _, dones, info = env.step(a)
                if dones.any():
                    for i, b in enumerate(torch.nonzero(dones, as_tuple=False).squeeze(-1).cpu().numpy()):
                        if not done[b]:
                            done[b] = True
                            codes[b] = int(info["ep_term_codes"][i])
                            rels[b] = info["ep_closest_rel_xyz_m"][i]
                            mind[b] = float(info["ep_min_dists"][i])
                if done.all():
                    break
        plate = 100.0 * (codes == 1).mean()
        base = 100.0 * ((codes == 1) | (codes == 2)).mean()
        gnd = 100.0 * (codes >= 3).mean()
        dx, dy, dz = np.abs(rels[:, 0]).mean() * 100, np.abs(rels[:, 1]).mean() * 100, np.abs(rels[:, 2]).mean() * 100
        m3 = np.median(mind) * 100
        vp = (100.0 * vis_s / np.maximum(1.0, free_s)).mean()
        row = f"  cur={cur:.2f} | Plate={plate:5.1f}% | Base+Plate={base:5.1f}% | Gnd={gnd:4.1f}% | med3D={m3:4.1f}cm | dXYZ=({dx:4.1f},{dy:4.1f},{dz:4.1f})cm | vis={vp:4.1f}%"
        lines.append(row)
        print(row, flush=True)
        del env
        torch.cuda.empty_cache()

    report_text = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(f"\n[Morning Report Saved] {REPORT_PATH}", flush=True)


def main():
    t_start = time.perf_counter()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    inner_name = f"inner_overload_agile_{stamp}"
    outer_name = f"outer_hier_overnight_{stamp}"

    # Clear stale stop flag before Phase 1
    if STOP_FLAG.exists():
        try:
            STOP_FLAG.unlink()
        except OSError:
            pass

    # Phase 1: High-Agility Stage 1 Inner Loop (15M steps, ~6-7 min)
    rc1 = _run_step([
        PY, "-B", "-u", "rl/train_inner_loop_gpu.py",
        "--total-timesteps", "15000000",
        "--n-envs", "8192",
        "--batch-size", "4096",
        "--lr", "0.0003",
        "--lr-min", "0.00005",
        "--ent-coef", "0.002",
        "--run-name", inner_name,
    ], "Phase 1/3: Training High-Agility Stage 1 Inner Loop (15M steps, ~6-7 min)")
    if rc1 != 0:
        print(f"[ERROR] Phase 1 failed with rc={rc1}", flush=True)
        sys.exit(rc1)

    inner_dir = (MODELS_ROOT / inner_name).resolve()
    inner_ckpt = inner_dir / "best_inner_loop.pt"
    if not inner_ckpt.exists():
        raise FileNotFoundError(f"Expected {inner_ckpt} after Phase 1")

    # Phase 2: 6.2-Hour Overnight Stage 2 v2 (650M steps, cur=1.25 mixed 0.0~1.0)
    rc2 = _run_step([
        PY, "-B", "-u", "rl/train_outer_loop_gpu.py",
        "--inner-ckpt", str(inner_ckpt),
        "--total-timesteps", "650000000",
        "--n-envs", "8192",
        "--batch-size", "4096",
        "--init-curriculum", "1.25",
        "--no-curriculum",
        "--save-freq", "5000000",
        "--eval-freq", "5000000",
        "--eval-episodes", "100",
        "--lr", "0.0003",
        "--lr-min", "0.00005",
        "--ent-coef", "0.0015",
        "--seed", "42",
        "--run-name", outer_name,
    ], "Phase 2/3: Training Stage 2 v2 Overnight (650M steps, cur=1.25 mixed, ~6.2 hours)")
    if rc2 != 0:
        print(f"[WARN] Phase 2 exited with rc={rc2}; still running morning benchmark on saved checkpoint.", flush=True)

    # Phase 3: Full 5-stage 200-episode Morning Report
    outer_dir = (MODELS_ROOT / outer_name).resolve()
    if outer_dir.exists():
        print("\n=== Phase 3/3: Running 5-Difficulty Morning Acceptance Benchmark ===", flush=True)
        _run_morning_benchmark(outer_dir, inner_dir)

    hrs = (time.perf_counter() - t_start) / 3600.0
    print(f"\n[OVERNIGHT PIPELINE COMPLETE] Total elapsed: {hrs:.2f} hours.", flush=True)


if __name__ == "__main__":
    main()
