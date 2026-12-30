"""Automatic flight-recorder collector for top-plate hits (base_landing_plate).

Whenever a real MuJoCo evaluation episode hits `base_landing_plate` (`termination == "hit_target"`),
automatically saves a self-contained folder under `E:/study/rl_LicheeRV_nano/seed/`:
  - `randomization_config.json`: ALL randomized scene, weather/wind, body/aero, rail, servo, and vision parameters
  - `flight_timeseries.csv`: 50 Hz full-flight telemetry including all 4 tail-fin command & actual angles (deg),
    RL 4-channel actions, 3D position/nose/velocity, IMU gyro/accel/gravity, AoA, vision lock, and live wind.
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import csv
import datetime
import json
import math
from pathlib import Path
import shutil
import numpy as np

from flight_aerodynamics import FINS, _get_solver

SEED_OUT_ROOT = _REPO_ROOT / "seed"
MAX_SAVED_HITS = 200


def snapshot_env_randomization(env, seed: int, curriculum: float, source: str = "") -> dict:
    """Capture ALL initial randomized parameters of a DartGlideEnv right after reset()."""
    m, d = env.m, env.d
    tgt = np.asarray(env.target_world, dtype=float)
    r = env.rail
    if r is not None:
        mpos = np.asarray(r.muzzle_ship_pos, dtype=float)
        d_vec = np.asarray(r.direction, dtype=float)
        launch_speed = float(r.target_exit_speed)
        pitch_deg = float(r.meta["pitch_deg"])
        rail_info = dict(
            enabled=True,
            rail_length_m=float(r.L),
            front_support_height_m=r.meta.get("front_support_height_m"),
            slider_mass_kg=float(r.slider_mass_kg),
            rail_friction_mu=float(r.mu),
            band_peak_force_N=float(r.band_peak_force_n),
            muzzle_ship_pos_m=mpos.tolist(),
            start_ship_pos_m=np.asarray(r.start_ship_pos, dtype=float).tolist(),
        )
    else:
        mpos = d.xpos[env.body_id].copy()
        vel0 = d.qvel[env.dof_adr : env.dof_adr + 3]
        launch_speed = float(np.linalg.norm(vel0))
        d_vec = vel0 / max(launch_speed, 1e-8)
        pitch_deg = float(math.degrees(math.asin(np.clip(d_vec[2], -1.0, 1.0))))
        rail_info = dict(enabled=False)

    radius_m = float(np.hypot(mpos[0] - tgt[0], mpos[1] - tgt[1]))
    yaw_deg = float(math.degrees(math.atan2(-d_vec[0], d_vec[1])))
    ref_yaw_deg = float(math.degrees(math.atan2(-(tgt[0] - mpos[0]), tgt[1] - mpos[1])))
    yaw_err_deg = float((yaw_deg - ref_yaw_deg + 180.0) % 360.0 - 180.0)

    w = env.weather
    weather_info = dict(
        temperature_C=float(getattr(w, "temperature_C", 22.0)),
        relative_humidity_pct=float(getattr(w, "relative_humidity_pct", 55.0)),
        pressure_Pa=float(getattr(w, "pressure_Pa", 101325.0)),
        air_density_kg_m3=float(m.opt.density),
        dynamic_viscosity_Pa_s=float(m.opt.viscosity),
        mean_wind_world_m_s=np.asarray(getattr(w, "mean_wind", [0, 0, 0]), dtype=float).tolist(),
        gust_amplitude_world_m_s=np.asarray(getattr(w, "amplitude", [0, 0, 0]), dtype=float).tolist(),
        gust_frequency_hz=np.asarray(getattr(w, "frequency", [0, 0, 0]), dtype=float).tolist(),
        gust_phase_rad=np.asarray(getattr(w, "phase", [0, 0, 0]), dtype=float).tolist(),
        gust_pulse_vec_m_s=np.asarray(getattr(w, "pulse_vec", [0, 0, 0]), dtype=float).tolist(),
        gust_pulse_start_s=float(getattr(w, "pulse_start_s", 0.0)),
        gust_pulse_dur_s=float(getattr(w, "pulse_dur_s", 0.0)),
    )

    solver = _get_solver(m)
    aero_info = dict(
        fin_neutral_deg=np.degrees(env.fin_neutral_rad).tolist(),
        fuselage_cd_axial=float(solver.cfg["fuselage"]["cd_axial_form"]) if solver else None,
        fuselage_cd_crossflow=float(solver.cfg["fuselage"]["cd_crossflow"]) if solver else None,
        fixed_wing_cl_alpha=float(solver.cfg["fixed_wing"]["cl_alpha_per_rad"]) if solver else None,
        fixed_wing_cd0=float(solver.cfg["fixed_wing"]["cd0"]) if solver else None,
        fixed_wing_stall_deg=float(solver.cfg["fixed_wing"]["stall_angle_deg"]) if solver else None,
        moving_fin_cl_alpha=float(solver.cfg["moving_fin"]["cl_alpha_per_rad"]) if solver else None,
        moving_fin_cd0=float(solver.cfg["moving_fin"]["cd0"]) if solver else None,
        moving_fin_stall_deg=float(solver.cfg["moving_fin"]["stall_angle_deg"]) if solver else None,
        moving_fin_cp_attached=float(solver.cfg["moving_fin"]["cp_attached_fraction"]) if solver else None,
    )

    body_info = dict(
        total_ship_mass_kg=float(sum(m.body_mass[i] for i in env.ship_bodies)),
        base_link_mass_kg=float(m.body_mass[env.body_id]),
        base_link_inertia=m.body_inertia[env.body_id].tolist(),
        base_link_ipos_m=m.body_ipos[env.body_id].tolist(),
        tip_off_deg_s=np.asarray(env.tip_off_deg_s, dtype=float).tolist(),
        plate_friction=float(m.geom_friction[env.plate_geom_id, 0]) if env.plate_geom_id >= 0 else None,
    )

    servo_link_info = dict(
        servo_limit_deg=float(env.servos.limit_deg),
        servo_rate_deg_s=float(env.servos.rate_deg_s),
        servo_lag_ms=float(env.servos.lag_s * 1000.0),
        cmd_delay_ms=float(env.cmd_delay_s * 1000.0),
        cmd_jitter_ms=float(env.cmd_jitter_s * 1000.0),
        cmd_drop_prob=float(env.cmd_drop_prob),
        imu_uplink_delay_ms=float(env.imu_uplink_delay_s * 1000.0),
        vis_base_delay_ms=float(env.vision.base_delay_ms),
        vis_detect_load_ms=float(env.vision.detect_load_ms),
        vis_pixel_jitter_px=float(env.vision.pixel_jitter_px),
        vis_dropout_prob=float(env.vision.dropout_prob),
        camera_width=int(env.vision.width),
        camera_height=int(env.vision.height),
    )

    return dict(
        seed=int(seed),
        episode_seed=int(getattr(env, "_episode_seed", seed)),
        curriculum_level=float(curriculum),
        source=str(source),
        launch=dict(
            launch_speed_m_s=round(launch_speed, 4),
            radius_m=round(radius_m, 4),
            launch_height_m=round(float(mpos[2]), 4),
            pitch_deg=round(pitch_deg, 3),
            yaw_deg=round(yaw_deg, 3),
            yaw_err_deg=round(yaw_err_deg, 3),
            target_world_m=tgt.tolist(),
            landing_plate_world_m=np.asarray(env.landing_target_world, dtype=float).tolist(),
        ),
        launch_rail=rail_info,
        weather=weather_info,
        body_dynamics=body_info,
        aero_uncertainty=aero_info,
        servo_and_perception=servo_link_info,
    )


def record_step_row(env, action: np.ndarray, step_info: dict) -> dict:
    """Record 1 control-step (50 Hz) row including all 4 tail-fin command & actual angles."""
    m, d = env.m, env.d
    pos = d.xpos[env.body_id]
    R = d.xmat[env.body_id].reshape(3, 3)
    nose = pos + R @ np.array([0.0, 0.0, -0.095], dtype=float)
    vel = d.qvel[env.dof_adr : env.dof_adr + 3]
    spd = float(np.linalg.norm(vel))
    wind = np.asarray(m.opt.wind, dtype=float)

    fin_cmd_deg = np.asarray(env.servos.command_deg, dtype=float)
    fin_act_deg = np.asarray([
        math.degrees(float(d.qpos[int(m.jnt_qposadr[m.joint(n + "_joint").id])])) for n in FINS
    ], dtype=float)
    act = np.asarray(action, dtype=float).reshape(4)
    g_deg = np.degrees(np.asarray(env.last_gyro, dtype=float))
    acc = np.asarray(env.last_accel, dtype=float)
    gb = np.asarray(env.last_g_body, dtype=float)
    vis = env.last_vis

    return dict(
        t_s=round(float(d.time), 4),
        on_rail=int(bool(step_info.get("on_rail", False))),
        act_pitch=round(float(act[0]), 4),
        act_yaw=round(float(act[1]), 4),
        act_roll=round(float(act[2]), 4),
        act_warp=round(float(act[3]), 4),
        fin1_cmd_deg=round(float(fin_cmd_deg[0]), 2),
        fin2_cmd_deg=round(float(fin_cmd_deg[1]), 2),
        fin3_cmd_deg=round(float(fin_cmd_deg[2]), 2),
        fin4_cmd_deg=round(float(fin_cmd_deg[3]), 2),
        fin1_actual_deg=round(float(fin_act_deg[0]), 2),
        fin2_actual_deg=round(float(fin_act_deg[1]), 2),
        fin3_actual_deg=round(float(fin_act_deg[2]), 2),
        fin4_actual_deg=round(float(fin_act_deg[3]), 2),
        pos_x_m=round(float(pos[0]), 4),
        pos_y_m=round(float(pos[1]), 4),
        pos_z_m=round(float(pos[2]), 4),
        nose_x_m=round(float(nose[0]), 4),
        nose_y_m=round(float(nose[1]), 4),
        nose_z_m=round(float(nose[2]), 4),
        vel_x_m_s=round(float(vel[0]), 3),
        vel_y_m_s=round(float(vel[1]), 3),
        vel_z_m_s=round(float(vel[2]), 3),
        speed_m_s=round(spd, 3),
        dist_to_plate_m=round(float(np.linalg.norm(nose - env.landing_target_world)), 4),
        gyro_x_deg_s=round(float(g_deg[0]), 2),
        gyro_y_deg_s=round(float(g_deg[1]), 2),
        gyro_z_deg_s=round(float(g_deg[2]), 2),
        accel_x_m_s2=round(float(acc[0]), 3),
        accel_y_m_s2=round(float(acc[1]), 3),
        accel_z_m_s2=round(float(acc[2]), 3),
        g_body_x=round(float(gb[0]), 4),
        g_body_y=round(float(gb[1]), 4),
        g_body_z=round(float(gb[2]), 4),
        aoa_deg=round(float(step_info.get("aoa_deg", 0.0)), 2),
        vis_detected=int(bool(vis.get("detected", 0.0) > 0.5)),
        vis_dx=round(float(vis.get("dx", 0.0)), 4),
        vis_dy=round(float(vis.get("dy", 0.0)), 4),
        vis_vdx=round(float(vis.get("vdx", 0.0)), 4),
        vis_vdy=round(float(vis.get("vdy", 0.0)), 4),
        vis_r_norm=round(float(vis.get("r_norm", 0.0)), 4),
        wind_x_m_s=round(float(wind[0]), 3),
        wind_y_m_s=round(float(wind[1]), 3),
        wind_z_m_s=round(float(wind[2]), 3),
    )


def _prune_old_hits(out_root: Path, max_keep: int = MAX_SAVED_HITS):
    try:
        hit_dirs = sorted(
            [p for p in out_root.iterdir() if p.is_dir() and p.name.startswith("hit_")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in hit_dirs[max_keep:]:
            shutil.rmtree(old, ignore_errors=True)
    except Exception:
        pass


def save_hit_episode(
    init_snapshot: dict,
    timeseries_rows: list[dict],
    last_info: dict,
    ep_reward: float,
    out_root: Path = SEED_OUT_ROOT,
) -> Path:
    """Persist a top-plate hit episode (full randomization JSON + 50 Hz fin/flight CSV)."""
    out_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
    ep_seed = int(init_snapshot.get("episode_seed", init_snapshot.get("seed", 0)))
    cur = float(init_snapshot.get("curriculum_level", 0.0))
    folder = out_root / f"hit_{stamp}_seed{ep_seed}_cur{cur:.2f}"
    folder.mkdir(parents=True, exist_ok=True)

    payload = dict(init_snapshot)
    payload["result"] = dict(
        termination=str(last_info.get("termination", "hit_target")),
        min_dist_to_target_m=round(float(last_info.get("min_dist_to_target", 0.0)), 4),
        closest_rel_xyz_m=[round(float(x), 4) for x in last_info.get("closest_rel_xyz", [0.0, 0.0, 0.0])],
        flight_time_s=round(float(last_info.get("sim_time_s", 0.0)), 4),
        episode_reward=round(float(ep_reward), 2),
        num_steps=len(timeseries_rows),
    )
    (folder / "randomization_config.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if timeseries_rows:
        with (folder / "flight_timeseries.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(timeseries_rows[0].keys()))
            w.writeheader()
            w.writerows(timeseries_rows)

    _prune_old_hits(out_root)
    return folder
