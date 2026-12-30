"""Verify and visualize mid-air steering authority (Pitch UP/DOWN, Yaw LEFT/RIGHT, Roll) via 4 X-tail fins."""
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

from flight_aerodynamics import FINS, configure, flight_angles, initialize_fins, settings
from ship_launch_trial import release_scene
from stm32_flight_controller import DigitalServoBank330Hz, x_tail_mix


def run_maneuver(model, cfg, direction, virtual_cmd_deg, speed=20.0, duration=1.75):
    """Simulate a gliding flight with 330Hz servo dynamics applying virtual_cmd_deg from t=0.2s..1.4s."""
    d = mujoco.MjData(model)
    initialize_fins(model, d, cfg)
    d.qvel[:3] = speed * direction
    neutral_rad = np.radians(cfg["resolved_fin_neutral_deg"])
    actuators = [model.actuator(name + "_joint_position").id for name in FINS]
    servos = DigitalServoBank330Hz(dict(angle_limit_deg=25.0, servo_rate_deg_s=180.0, servo_lag_ms=35.0))

    # Forward horizontal unit vector and left horizontal unit vector at launch
    fwd_xy = np.array([direction[0], direction[1], 0.0], dtype=float)
    fwd_xy /= np.linalg.norm(fwd_xy)
    left_xy = np.array([-fwd_xy[1], fwd_xy[0], 0.0], dtype=float)  # 90 deg CCW = LEFT of flight path
    p0 = d.qpos[:3].copy()

    rows = []
    steps = round(duration / model.opt.timestep)
    for step in range(steps + 1):
        t = float(d.time)
        if 0.20 <= t <= 1.40:
            fin_cmd = x_tail_mix(*virtual_cmd_deg, limit_deg=15.0)
        else:
            fin_cmd = np.zeros(4)
        servos.set_command_deg(fin_cmd)
        defl_rad = np.radians(servos.step(t, model.opt.timestep))
        d.ctrl[actuators] = neutral_rad + defl_rad
        if step % 5 == 0:
            mujoco.mj_forward(model, d)
            dp = d.qpos[:3] - p0
            ang = flight_angles(model, d)
            rows.append(dict(
                t=t,
                along_m=float(dp @ fwd_xy),
                left_m=float(dp @ left_xy),
                alt_m=float(d.qpos[2]),
                nose_elev_deg=ang["nose_elevation_deg"],
                roll_rate_deg_s=ang["roll_rate_nose_deg_s"],
                servo_deg=servos.actual_deg.tolist(),
            ))
        if step < steps:
            mujoco.mj_step(model, d)
            assert not any(w.number for w in d.warning), "physics warning during steering check"
    return rows


def main():
    out = _PROJECT_ROOT / "runs" / time.strftime("fin_steering_authority_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    xml_raw, direction, _ = release_scene(42)
    cfg = settings()
    xml, meta = configure(xml_raw, cfg)
    cfg = meta["config"]
    m = mujoco.MjModel.from_xml_string(xml)

    cases = {
        "Neutral (0°)": (0.0, 0.0, 0.0),
        "Pitch UP (+10°)": (+10.0, 0.0, 0.0),
        "Pitch DOWN (-10°)": (-10.0, 0.0, 0.0),
        "Yaw LEFT (+10°)": (0.0, +10.0, 0.0),
        "Yaw RIGHT (-10°)": (0.0, -10.0, 0.0),
        "Roll CCW (+8°)": (0.0, 0.0, +8.0),
    }
    trajs = {label: run_maneuver(m, cfg, direction, cmd) for label, cmd in cases.items()}

    # Quantitative steering authority assertions at t = 1.60 s (before ground contact)
    def at_t(label, t_target=1.60):
        return min(trajs[label], key=lambda r: abs(r["t"] - t_target))

    n_ref = at_t("Neutral (0°)")
    p_up = at_t("Pitch UP (+10°)")
    p_dn = at_t("Pitch DOWN (-10°)")
    y_lt = at_t("Yaw LEFT (+10°)")
    y_rt = at_t("Yaw RIGHT (-10°)")
    roll_peak = max(abs(r["roll_rate_deg_s"]) for r in trajs["Roll CCW (+8°)"] if r["t"] <= 1.40)

    dz_up = p_up["alt_m"] - n_ref["alt_m"]
    dz_dn = p_dn["alt_m"] - n_ref["alt_m"]
    dlat_lt = y_lt["left_m"] - n_ref["left_m"]
    dlat_rt = y_rt["left_m"] - n_ref["left_m"]

    assert dz_up > 0.30, f"Pitch UP failed to gain altitude: dz={dz_up:.3f} m"
    assert dz_dn < -0.30, f"Pitch DOWN failed to lose altitude: dz={dz_dn:.3f} m"
    assert dlat_lt > 0.30, f"Yaw LEFT failed to turn left: dlat={dlat_lt:.3f} m"
    assert dlat_rt < -0.30, f"Yaw RIGHT failed to turn right: dlat={dlat_rt:.3f} m"
    assert roll_peak > 60.0, f"Roll command failed to roll ship: peak={roll_peak:.1f} deg/s"

    # Plot 2x2 steering authority proof figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    # Top-down XY turn
    for label, col, ls in [("Neutral (0°)", "#475569", ":"), ("Yaw LEFT (+10°)", "#0284C7", "-"), ("Yaw RIGHT (-10°)", "#DC2626", "-")]:
        rs = trajs[label]
        axes[0, 0].plot([r["along_m"] for r in rs], [r["left_m"] for r in rs], lw=2.3, ls=ls, color=col, label=label)
    axes[0, 0].set_title("Top-Down Lateral Turn Authority (Left / Right)")
    axes[0, 0].set_xlabel("Forward Distance (m)")
    axes[0, 0].set_ylabel("Lateral Deviation Left (+m) / Right (-m)")
    axes[0, 0].grid(True, alpha=0.35)
    axes[0, 0].legend()

    # Side-view pitch climb/dive
    for label, col, ls in [("Neutral (0°)", "#475569", ":"), ("Pitch UP (+10°)", "#16A34A", "-"), ("Pitch DOWN (-10°)", "#EA580C", "-")]:
        rs = trajs[label]
        axes[0, 1].plot([r["along_m"] for r in rs], [r["alt_m"] for r in rs], lw=2.3, ls=ls, color=col, label=label)
    axes[0, 1].set_title("Side-View Pitch Climb / Dive Authority (Up / Down)")
    axes[0, 1].set_xlabel("Forward Distance (m)")
    axes[0, 1].set_ylabel("Altitude Z (m)")
    axes[0, 1].grid(True, alpha=0.35)
    axes[0, 1].legend()

    # Nose pitch elevation vs time
    for label, col, ls in [("Neutral (0°)", "#475569", ":"), ("Pitch UP (+10°)", "#16A34A", "-"), ("Pitch DOWN (-10°)", "#EA580C", "-")]:
        rs = trajs[label]
        axes[1, 0].plot([r["t"] for r in rs], [r["nose_elev_deg"] for r in rs], lw=2.2, ls=ls, color=col, label=label)
    axes[1, 0].axvspan(0.20, 1.40, color="#FEF3C7", alpha=0.45, label="Fin command active")
    axes[1, 0].set_title("Nose Pitch Attitude Response")
    axes[1, 0].set_xlabel("Flight Time (s)")
    axes[1, 0].set_ylabel("Nose Elevation (deg)")
    axes[1, 0].grid(True, alpha=0.35)
    axes[1, 0].legend(fontsize=8.5)

    # Roll rate + 330Hz servo response
    rs_roll = trajs["Roll CCW (+8°)"]
    rs_neut = trajs["Neutral (0°)"]
    axes[1, 1].plot([r["t"] for r in rs_neut], [r["roll_rate_deg_s"] for r in rs_neut], lw=2.0, ls=":", color="#475569", label="Neutral roll rate")
    axes[1, 1].plot([r["t"] for r in rs_roll], [r["roll_rate_deg_s"] for r in rs_roll], lw=2.3, color="#7C3AED", label="Roll CCW (+8°) roll rate")
    axes[1, 1].axvspan(0.20, 1.40, color="#FEF3C7", alpha=0.45)
    axes[1, 1].set_title("Axial Roll Authority About Nose")
    axes[1, 1].set_xlabel("Flight Time (s)")
    axes[1, 1].set_ylabel("Axial Roll Rate (deg/s)")
    axes[1, 1].grid(True, alpha=0.35)
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(out / "fin_steering_authority.png", dpi=140)
    docs_img = _PROJECT_ROOT / "docs" / "images" / "fin_steering_authority.png"
    docs_img.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(docs_img, dpi=140)
    plt.close(fig)

    summary = dict(
        status="PASSED",
        output_dir=str(out),
        at_t_1_60s=dict(
            pitch_up_delta_altitude_m=round(dz_up, 3),
            pitch_down_delta_altitude_m=round(dz_dn, 3),
            yaw_left_delta_lateral_m=round(dlat_lt, 3),
            yaw_right_delta_lateral_m=round(dlat_rt, 3),
            roll_ccw_peak_rate_deg_s=round(roll_peak, 2),
        ),
    )
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
