"""Verification & benchmark suite for DartGlideEnv (Gymnasium Sim2Real RL environment)."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import time
import numpy as np
from gymnasium.utils.env_checker import check_env

from dart_rl_env import DartGlideEnv


def main():
    t_init0 = time.perf_counter()
    env = DartGlideEnv(control_hz=50.0, max_flight_s=3.5, curriculum_level=1.0, use_rail=True, domain_randomization=True)
    t_init = (time.perf_counter() - t_init0) * 1000.0
    print(f"Env compile-once init time: {t_init:.1f} ms")

    # 1. Official Gymnasium API check
    check_env(env, skip_render_check=True)
    print("PASS: gymnasium.utils.env_checker.check_env()")

    # 2. Benchmark in-memory reset() speed
    t_r0 = time.perf_counter()
    for i in range(20):
        obs, info = env.reset(seed=100 + i)
        assert obs.shape == (22,) and np.isfinite(obs).all()
    t_reset_ms = (time.perf_counter() - t_r0) * 1000.0 / 20.0
    print(f"PASS: Mean in-memory reset() time: {t_reset_ms:.3f} ms")

    # 3. Benchmark 5 full episodes with random 4-fin actions
    total_ctrl_steps = 0
    vis_detected_steps = 0
    t_s0 = time.perf_counter()
    for ep in range(5):
        obs, info = env.reset(seed=200 + ep)
        done = False
        ep_steps = 0
        while not done:
            act = env.action_space.sample() * 0.2
            obs, rew, term, trunc, sinfo = env.step(act)
            assert np.isfinite(obs).all() and np.isfinite(rew)
            if sinfo["vision_detected"]:
                vis_detected_steps += 1
            ep_steps += 1
            done = term or trunc
        total_ctrl_steps += ep_steps
        print(
            f"  Ep {ep+1}: steps={ep_steps:3d}, sim_t={sinfo['sim_time_s']:.2f}s, "
            f"min_dist={sinfo['min_dist_to_target']:.2f}m, end={sinfo['termination']}"
        )

    dt_s = time.perf_counter() - t_s0
    ctrl_fps = total_ctrl_steps / max(dt_s, 1e-9)
    phys_hz = ctrl_fps * 20.0
    print(
        f"PASS: 5 episodes ({total_ctrl_steps} ctrl steps) in {dt_s:.2f}s -> "
        f"{ctrl_fps:.1f} ctrl steps/s ({phys_hz:.0f} physics Hz, single core), "
        f"vision_detected={vis_detected_steps}/{total_ctrl_steps}"
    )
    assert vis_detected_steps > 0, "FastPinholeVision never detected green target!"
    print("ALL RL ENV CHECKS PASSED.")


if __name__ == "__main__":
    main()
