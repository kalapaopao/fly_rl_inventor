"""Verify all 4 full-flight domain randomization groups physically mutate MuJoCo & remain stable across 10 seeds."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import json
from pathlib import Path
import sys
import time
import mujoco
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT))

from flight_aerodynamics import configure, initialize_fins, settings as aero_settings
from ship_launch_trial import release_scene
from simulation_randomization import (
    apply_aero_and_tipoff_randomization,
    apply_model_domain_randomization,
    sample_domain_randomization,
    settings as random_settings,
)


def main():
    out = _PROJECT_ROOT / "runs" / time.strftime("domain_randomization_check_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    cfg = random_settings()

    # 1. Seed reproducibility & distinctness
    s42_a = sample_domain_randomization(cfg, 42)
    s42_b = sample_domain_randomization(cfg, 42)
    s43 = sample_domain_randomization(cfg, 43)
    assert s42_a == s42_b, "same seed must reproduce identical domain randomization"
    assert s42_a["body_dynamics"]["mass_scale"] != s43["body_dynamics"]["mass_scale"]
    assert s42_a["aero_uncertainty"]["fin_trim_offsets_deg"] != s43["aero_uncertainty"]["fin_trim_offsets_deg"]
    assert s42_a["launch_tip_off"]["roll_rate_deg_s"] != s43["launch_tip_off"]["roll_rate_deg_s"]

    # 2. Verify parameters physically mutate MuJoCo model & aero config
    xml_raw, direction, _ = release_scene(42, randomization=cfg)
    f_base = aero_settings()
    f_rand = aero_settings()
    apply_aero_and_tipoff_randomization(f_rand, s42_a)
    assert f_rand["panel_strip"]["moving_fin"]["cl_alpha_per_rad"] != f_base["panel_strip"]["moving_fin"]["cl_alpha_per_rad"]
    assert f_rand["fin_neutral_offsets_deg"] != f_base["fin_neutral_offsets_deg"]
    assert f_rand["initial_angular_velocity_body_deg_s"] != [0.0, 0.0, 0.0]

    xml_b, _ = configure(xml_raw, f_base)
    xml_r, meta_r = configure(xml_raw, f_rand)
    m_base = mujoco.MjModel.from_xml_string(xml_b)
    m_rand = mujoco.MjModel.from_xml_string(xml_r)
    apply_model_domain_randomization(m_rand, s42_a)

    bid = m_base.body("base_link").id
    assert not np.isclose(m_rand.body_mass[bid], m_base.body_mass[bid])
    assert not np.allclose(m_rand.body_ipos[bid], m_base.body_ipos[bid])
    assert not np.allclose(m_rand.body_inertia[bid], m_base.body_inertia[bid])
    gid = mujoco.mj_name2id(m_base, mujoco.mjtObj.mjOBJ_GEOM, "base_landing_plate")
    assert not np.isclose(m_rand.geom_friction[gid, 0], m_base.geom_friction[gid, 0])
    cid = mujoco.mj_name2id(m_base, mujoco.mjtObj.mjOBJ_BODY, "gc4653_mount")
    assert not np.allclose(m_rand.body_quat[cid], m_base.body_quat[cid])

    # 3. 10-seed stability sweep (full free-flight + contact landing, zero warnings / NaN)
    seed_results = []
    for seed in range(10):
        dom = sample_domain_randomization(cfg, seed)
        x_raw, dir_s, _ = release_scene(seed, randomization=cfg)
        f_s = aero_settings()
        apply_aero_and_tipoff_randomization(f_s, dom)
        x_s, meta_s = configure(x_raw, f_s)
        m_s = mujoco.MjModel.from_xml_string(x_s)
        apply_model_domain_randomization(m_s, dom)
        d_s = mujoco.MjData(m_s)
        initialize_fins(m_s, d_s, meta_s["config"])
        d_s.qvel[:3] = 20.0 * dir_s
        d_s.qvel[3:6] = np.radians(meta_s["config"]["initial_angular_velocity_body_deg_s"])
        for _ in range(2500):  # 2.5 s covering launch, glide, and impact
            mujoco.mj_step(m_s, d_s)
            assert np.isfinite(d_s.qpos).all() and np.isfinite(d_s.qvel).all()
            assert not any(w.number for w in d_s.warning), f"warning on seed {seed}"
        seed_results.append(dict(
            seed=seed,
            mass_scale=round(dom["body_dynamics"]["mass_scale"], 4),
            com_z_mm=round(dom["body_dynamics"]["com_offset_z_m"] * 1e3, 2),
            cl_scale=round(dom["aero_uncertainty"]["cl_alpha_scale"], 3),
            tip_roll_deg_s=round(dom["launch_tip_off"]["roll_rate_deg_s"], 1),
            final_pos_m=np.round(d_s.qpos[:3], 3).tolist(),
        ))

    report = dict(status="PASSED", output_dir=str(out), seeds_tested=len(seed_results), samples=seed_results)
    (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
