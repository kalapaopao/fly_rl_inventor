"""Comprehensive physical & performance verification of the CAD nonlinear panel/strip aerodynamics model."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import copy
import json
from pathlib import Path
import sys
import time
import mujoco
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT))

from flight_aerodynamics import (
    FINS,
    configure,
    evaluate_aerodynamics,
    flight_angles,
    initialize_fins,
    settings,
)
from ship_launch_trial import release_scene


def main():
    out = _PROJECT_ROOT / "runs" / time.strftime("nonlinear_aero_check_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    xml_raw, direction, info = release_scene(42)
    cfg_panel = settings()
    assert cfg_panel["model_type"] == "panel_strip", "default model_type must be panel_strip"
    xml_panel, meta_panel = configure(xml_raw, cfg_panel)
    cfg_panel = meta_panel["config"]

    cfg_ellip = settings()
    cfg_ellip["model_type"] = "ellipsoid"
    xml_ellip, meta_ellip = configure(xml_raw, cfg_ellip)
    cfg_ellip = meta_ellip["config"]

    m_panel = mujoco.MjModel.from_xml_string(xml_panel)
    m_ellip = mujoco.MjModel.from_xml_string(xml_ellip)
    m_vac = mujoco.MjModel.from_xml_string(xml_raw)

    # 1. CAD Geometry Extraction & Four-Fold Symmetry Audit
    elements = meta_panel["elements"]
    fuse_elems = [e for e in elements if e["kind"] == "fuselage_segment"]
    wing_elems = [e for e in elements if e["kind"] == "fixed_wing_strip"]
    fin_elems = [e for e in elements if e["kind"] == "moving_fin_strip"]
    assert len(fuse_elems) == 8 and len(wing_elems) == 12 and len(fin_elems) == 12
    fin_areas = [sum(e["area_m2"] for e in fin_elems if e["fin_index"] == j) for j in range(4)]
    assert max(fin_areas) - min(fin_areas) < 1e-6, f"asymmetric CAD fin areas: {fin_areas}"
    arm_areas = [sum(e["area_m2"] for e in wing_elems if e["arm_id"] == j) for j in range(4)]
    assert (max(arm_areas) - min(arm_areas)) / np.mean(arm_areas) < 0.03, f"asymmetric CAD X-wing arms: {arm_areas}"

    # 2. Energy Passivity Invariant in Still Air (200 random 3D velocities, spins, AoAs, fin angles)
    rng = np.random.default_rng(20261210)
    max_power_W = -np.inf
    d = mujoco.MjData(m_panel)
    m_panel.opt.wind[:] = 0.0
    for _ in range(200):
        mujoco.mj_resetData(m_panel, d)
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        d.qpos[3:7] = quat
        d.qpos[7:11] = rng.uniform(-0.5, 0.5, size=4)
        d.qvel[0:3] = rng.uniform(-25.0, 25.0, size=3)
        d.qvel[3:6] = rng.uniform(-8.0, 8.0, size=3)
        d.qvel[6:10] = rng.uniform(-5.0, 5.0, size=4)
        mujoco.mj_forward(m_panel, d)
        # Generalized mechanical power injected by passive aerodynamics: qfrc_passive . qvel
        power_W = float(d.qfrc_passive @ d.qvel)
        max_power_W = max(max_power_W, power_W)
        assert power_W <= 1e-10, f"energy passivity violated: power={power_W} W"

    # 3. Single-Flap Stall, L/D Collapse, Dynamic 25%->50% CP Shift, and Aerodynamic Hinge Blowback Torque
    # Place ship in level attitude (identity quaternion: nose along -Z_world), flying forward at 20 m/s along -Z_world
    flap_sweep = []
    for defl_deg in np.linspace(-30.0, 30.0, 61):
        d = mujoco.MjData(m_panel)
        d.qpos[0:3] = [0.0, 0.0, 5.0]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        initialize_fins(m_panel, d, cfg_panel)
        j0 = m_panel.joint(FINS[0] + "_joint").id
        qadr0 = m_panel.jnt_qposadr[j0]
        d.qpos[qadr0] += np.radians(defl_deg)
        d.ctrl[0] = d.qpos[qadr0]
        d.qvel[0:3] = [0.0, 0.0, -20.0]  # 20 m/s forward along nose (-Z)
        mujoco.mj_forward(m_panel, d)
        diag = evaluate_aerodynamics(m_panel, d)
        # Also evaluate single-strip section curve from solver directly for pure section polar
        flap_sweep.append(dict(
            deflection_deg=float(defl_deg),
            fin0_alpha_deg=diag["fin_mean_alpha_deg"][0],
            fin0_stall_fraction=diag["fin_stall_fractions"][0],
            fin0_cp_fraction=diag["fin_cp_fractions"][0],
            fin0_hinge_torque_Nm=diag["fin_hinge_torque_Nm"][0],
            ship_drag_N=diag["drag_N"],
            ship_roll_torque_z_Nm=float(d.qfrc_passive[5]),
        ))

    by_deg = {round(r["deflection_deg"]): r for r in flap_sweep}
    # Check CP shift: near 25% chord at 5 deg, shifting toward ~50% chord at 28 deg
    assert by_deg[5]["fin0_cp_fraction"] < 0.27, by_deg[5]
    assert by_deg[28]["fin0_cp_fraction"] > 0.48, by_deg[28]
    # Check stall indicator: attached (<0.15) at 10 deg, stalled (>0.90) at 25 deg
    assert by_deg[10]["fin0_stall_fraction"] < 0.15, by_deg[10]
    assert by_deg[25]["fin0_stall_fraction"] > 0.90, by_deg[25]
    # Check aerodynamic hinge blowback torque strictly opposes positive & negative fin deflection!
    assert by_deg[20]["fin0_hinge_torque_Nm"] * (+20.0) < -1e-5, by_deg[20]
    assert by_deg[-20]["fin0_hinge_torque_Nm"] * (-20.0) < -1e-5, by_deg[-20]
    # Post-stall CP shift amplifies hinge torque nonlinearly (> 4x from 10 deg to 25 deg!)
    hinge_ratio_25_to_10 = abs(by_deg[25]["fin0_hinge_torque_Nm"]) / max(abs(by_deg[10]["fin0_hinge_torque_Nm"]), 1e-12)
    assert hinge_ratio_25_to_10 > 3.5, hinge_ratio_25_to_10

    # Pure moving-fin section lift/drag polar sweep (0..35 deg)
    from flight_aerodynamics import _get_solver
    solver = _get_solver(m_panel)
    alphas_deg = np.linspace(0.0, 35.0, 141)
    u_test = np.column_stack((np.zeros_like(alphas_deg), 20.0 * np.sin(np.radians(alphas_deg)), 20.0 * np.cos(np.radians(alphas_deg))))
    n_test = np.tile([0.0, 1.0, 0.0], (len(alphas_deg), 1))
    c_test = np.tile([0.0, 0.0, 1.0], (len(alphas_deg), 1))
    le_test = np.zeros((len(alphas_deg), 3))
    te_test = np.tile([0.0, 0.0, 0.02], (len(alphas_deg), 1))
    f_sec, _, _, w_sep_sec, cp_sec = solver._strip_forces(
        u_test, n_test, c_test, le_test, te_test,
        np.ones(len(alphas_deg)), np.ones(len(alphas_deg)),
        1.225, 1.81e-5, np.full(len(alphas_deg), 0.02), cfg_panel["panel_strip"]["moving_fin"]
    )
    q_ref = 0.5 * 1.225 * 400.0
    u_hat_test = u_test / 20.0
    l_hat_test = np.column_stack((np.zeros_like(alphas_deg), np.cos(np.radians(alphas_deg)), -np.sin(np.radians(alphas_deg))))
    cl_curve = np.einsum("ij,ij->i", f_sec, l_hat_test) / q_ref
    cd_curve = np.einsum("ij,ij->i", f_sec, u_hat_test) / q_ref
    ld_curve = cl_curve / np.maximum(cd_curve, 1e-9)

    idx_peak = int(np.argmax(cl_curve[:100]))  # peak before 25 deg
    idx_22 = int(np.argmin(np.abs(alphas_deg - 22.0)))
    idx_30 = int(np.argmin(np.abs(alphas_deg - 30.0)))
    assert 12.0 <= alphas_deg[idx_peak] <= 16.0, f"unexpected stall peak AoA: {alphas_deg[idx_peak]}"
    assert cl_curve[idx_22] < cl_curve[idx_peak] - 0.08, "must exhibit post-stall lift drop-off"
    assert ld_curve[idx_30] < 0.35 * np.max(ld_curve), "L/D must collapse sharply past stall"

    # 4. Fuselage Wake Shadowing Asymmetry at High Pitch AoA (-25..+25 deg body AoA)
    # Remember +Y_body is UP (dorsal), -Y_body is DOWN (belly); link_004 & link_005 are dorsal (+Y_body), link_001 & link_003 are ventral (-Y_body)!
    wake_sweep = []
    for body_aoa_deg in np.linspace(-25.0, 25.0, 51):
        d = mujoco.MjData(m_panel)
        d.qpos[0:3] = [0.0, 0.0, 5.0]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        initialize_fins(m_panel, d, cfg_panel)
        a_rad = np.radians(body_aoa_deg)
        # Positive AoA = nose pitched UP relative to velocity -> ship moves along (-Y_body * sin(a) - Z_body * cos(a))
        d.qvel[0:3] = [0.0, -20.0 * np.sin(a_rad), -20.0 * np.cos(a_rad)]
        mujoco.mj_forward(m_panel, d)
        diag = evaluate_aerodynamics(m_panel, d)
        wake_sweep.append(dict(
            body_aoa_deg=float(body_aoa_deg),
            measured_aoa_deg=flight_angles(m_panel, d)["angle_of_attack_deg"],
            wake_factors=diag["fin_wake_factors"],
            ship_lift_N=diag["lift_N"],
            ship_drag_N=diag["drag_N"],
        ))

    w_pos22 = min(wake_sweep, key=lambda r: abs(r["body_aoa_deg"] - 22.0))
    w_zero = min(wake_sweep, key=lambda r: abs(r["body_aoa_deg"] - 0.0))
    w_neg22 = min(wake_sweep, key=lambda r: abs(r["body_aoa_deg"] + 22.0))
    # At 0 AoA, all 4 fins are outside wake -> wake factor == 1.0
    assert all(abs(w - 1.0) < 1e-6 for w in w_zero["wake_factors"]), w_zero
    # At +22 deg nose-up AoA, dorsal leeward fins (link_004=idx2, link_005=idx3) are shadowed by fuselage wake (< 0.85),
    # while ventral windward fins (link_001=idx0, link_003=idx1) see clean freestream (== 1.0)!
    assert w_pos22["wake_factors"][2] < 0.85 and w_pos22["wake_factors"][3] < 0.85, w_pos22
    assert w_pos22["wake_factors"][0] > 0.99 and w_pos22["wake_factors"][1] > 0.99, w_pos22
    # At -22 deg nose-down AoA, ventral fins (idx 0, 1) become leeward shadowed!
    assert w_neg22["wake_factors"][0] < 0.85 and w_neg22["wake_factors"][1] < 0.85, w_neg22

    # 5. Real-Time Throughput Benchmark (> 1000 Hz requirement) & Trajectory Comparison (Vacuum vs Ellipsoid vs PanelStrip)
    def run_flight(model, cfg, speed=19.0, seconds=2.2):
        d_sim = mujoco.MjData(model)
        if cfg is not None:
            initialize_fins(model, d_sim, cfg)
        d_sim.qvel[:3] = speed * direction
        steps = round(seconds / model.opt.timestep)
        traj = []
        t0 = time.perf_counter()
        for step in range(steps):
            if step % 5 == 0:
                mujoco.mj_forward(model, d_sim)
                ang = flight_angles(model, d_sim)
                diag = evaluate_aerodynamics(model, d_sim)
                traj.append(dict(
                    t=float(d_sim.time),
                    pos=d_sim.qpos[:3].copy(),
                    nose_elev=ang["nose_elevation_deg"],
                    vel_elev=ang["velocity_elevation_deg"],
                    aoa=ang["angle_of_attack_deg"],
                    roll_rate=ang["roll_rate_nose_deg_s"],
                    ld=diag["lift_to_drag"] if diag else 0.0,
                ))
            mujoco.mj_step(model, d_sim)
            assert not any(w.number for w in d_sim.warning)
        elapsed = time.perf_counter() - t0
        # Pure mj_step throughput test without Python dict logging
        d_fast = mujoco.MjData(model)
        if cfg is not None:
            initialize_fins(model, d_fast, cfg)
        d_fast.qvel[:3] = speed * direction
        t1 = time.perf_counter()
        for _ in range(2000):
            mujoco.mj_step(model, d_fast)
        pure_elapsed = time.perf_counter() - t1
        hz = 2000.0 / pure_elapsed
        return traj, hz, elapsed

    traj_vac, hz_vac, _ = run_flight(m_vac, None)
    traj_ell, hz_ell, _ = run_flight(m_ellip, cfg_ellip)
    traj_pan, hz_pan, _ = run_flight(m_panel, cfg_panel)

    assert hz_pan > 1200.0, f"panel_strip step rate below 1000 Hz real-time: {hz_pan:.1f} Hz"

    # Measure pure PanelStripSolver callback time per call (excluding MuJoCo broadphase C step)
    d_bench = mujoco.MjData(m_panel)
    initialize_fins(m_panel, d_bench, cfg_panel)
    d_bench.qvel[:3] = 19.0 * direction
    mujoco.mj_forward(m_panel, d_bench)
    t_cb = time.perf_counter()
    for _ in range(2000):
        solver.evaluate(m_panel, d_bench, apply_passive=True)
    aero_solver_us = (time.perf_counter() - t_cb) * 1e6 / 2000.0

    # 6. Generate Diagnostic & Comparison Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: Fin Section Aerodynamic Polar, Stall, L/D, Dynamic CP & Hinge Blowback Torque
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    axes[0, 0].plot(alphas_deg, cl_curve, lw=2.2, color="#0284C7", label="Lift coeff $C_L(\\alpha)$")
    axes[0, 0].plot(alphas_deg, cd_curve, lw=2.2, color="#DC2626", label="Drag coeff $C_D(\\alpha)$")
    axes[0, 0].axvline(15.0, ls="--", color="#64748B", label="Flap stall angle (15°)")
    axes[0, 0].set_title("Moving Flap Section Nonlinear Stall Polar")
    axes[0, 0].set_xlabel("Local Angle of Attack α (deg)")
    axes[0, 0].set_ylabel("Coefficient")
    axes[0, 0].grid(True, alpha=0.35)
    axes[0, 0].legend()

    axes[0, 1].plot(alphas_deg, ld_curve, lw=2.2, color="#16A34A", label="Section $L/D$")
    ax_cp = axes[0, 1].twinx()
    ax_cp.plot(alphas_deg, cp_sec * 100.0, lw=2.0, ls="--", color="#9333EA", label="Center of Pressure (% chord)")
    axes[0, 1].axvline(15.0, ls="--", color="#64748B")
    axes[0, 1].set_title("Aerodynamic Efficiency Collapse & 25%→50% CP Shift")
    axes[0, 1].set_xlabel("Local Angle of Attack α (deg)")
    axes[0, 1].set_ylabel("Lift-to-Drag Ratio (L/D)", color="#16A34A")
    ax_cp.set_ylabel("CP Location (% chord from LE)", color="#9333EA")
    axes[0, 1].grid(True, alpha=0.35)

    defls = [r["deflection_deg"] for r in flap_sweep]
    htorq_mNm = [r["fin0_hinge_torque_Nm"] * 1000.0 for r in flap_sweep]
    axes[1, 0].plot(defls, htorq_mNm, lw=2.2, color="#B45309")
    axes[1, 0].axvline(15.0, ls="--", color="#64748B")
    axes[1, 0].axvline(-15.0, ls="--", color="#64748B", label="±15° stall boundary")
    axes[1, 0].axhline(0.0, lw=1.0, color="#94A3B8")
    axes[1, 0].set_title("Fin 0 Aerodynamic Hinge Restoring Torque (@ 20 m/s)")
    axes[1, 0].set_xlabel("Fin Deflection δ (deg)")
    axes[1, 0].set_ylabel("Hinge Aero Torque (mN·m)")
    axes[1, 0].grid(True, alpha=0.35)
    axes[1, 0].legend()

    aoas_b = [r["body_aoa_deg"] for r in wake_sweep]
    for j, (fname, col, ls) in enumerate(zip(FINS, ["#0284C7", "#0EA5E9", "#DC2626", "#F97316"], ["-", "--", "-", "--"])):
        role = "ventral" if j < 2 else "dorsal"
        axes[1, 1].plot(aoas_b, [r["wake_factors"][j] for r in wake_sweep], lw=2.0, ls=ls, color=col, label=f"{fname} ({role})")
    axes[1, 1].set_title("Fuselage Wake Dynamic-Pressure Shadowing η_wake")
    axes[1, 1].set_xlabel("Ship Body Angle of Attack (deg)")
    axes[1, 1].set_ylabel("Wake Dynamic-Pressure Factor η_wake")
    axes[1, 1].set_ylim(0.50, 1.05)
    axes[1, 1].grid(True, alpha=0.35)
    axes[1, 1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out / "nonlinear_aero_physics.png", dpi=140)
    plt.close(fig)

    # Figure 2: Free-Flight Trajectory & Attitude Comparison (Vacuum vs Old 7-Ellipsoid vs New 32-Element CAD Panel/Strip)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    series = [
        (traj_vac, "Vacuum (--no-aero)", "#64748B", ":"),
        (traj_ell, "Legacy 7-Ellipsoid", "#F59E0B", "--"),
        (traj_pan, "New 32-Element CAD Panel/Strip", "#15803D", "-"),
    ]
    for tr, label, col, ls in series:
        p = np.array([r["pos"] for r in tr])
        horiz = np.linalg.norm(p[:, :2] - p[0, :2], axis=1)
        t = [r["t"] for r in tr]
        axes[0, 0].plot(horiz, p[:, 2], lw=2.2, ls=ls, color=col, label=label)
        axes[0, 1].plot(t, [r["nose_elev"] for r in tr], lw=2.2, ls=ls, color=col, label=label)
        axes[1, 0].plot(t, [r["aoa"] for r in tr], lw=2.2, ls=ls, color=col, label=label)
        axes[1, 1].plot(t, [r["roll_rate"] for r in tr], lw=2.2, ls=ls, color=col, label=label)

    for ax, title, xl, yl in zip(
        axes.flat,
        ["Free-Flight Glide Trajectory (19 m/s, seed 42)", "Nose Pitch Elevation vs Time", "Air-Relative Angle of Attack α vs Time", "Axial Roll Rate About Nose vs Time"],
        ["Horizontal Distance (m)", "Time (s)", "Time (s)", "Time (s)"],
        ["Altitude Z (m)", "Nose Elevation (deg)", "Angle of Attack α (deg)", "Axial Roll Rate (deg/s)"],
    ):
        ax.set_title(title)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out / "flight_model_comparison.png", dpi=140)
    plt.close(fig)

    report = dict(
        status="PASSED",
        output_dir=str(out),
        cad_geometry_summary=meta_panel["summary"],
        fin_planform_areas_cm2=[round(a * 1e4, 3) for a in fin_areas],
        fixed_xwing_arm_areas_cm2=[round(a * 1e4, 3) for a in arm_areas],
        resolved_flow_neutral_deg=[round(v, 4) for v in cfg_panel["resolved_fin_neutral_deg"]],
        energy_passivity_200_random_states_max_power_W=max_power_W,
        stall_verification=dict(
            peak_cl_aoa_deg=float(alphas_deg[idx_peak]),
            peak_cl=float(cl_curve[idx_peak]),
            cl_at_22_deg=float(cl_curve[idx_22]),
            max_L_over_D=float(np.max(ld_curve)),
            L_over_D_at_30_deg=float(ld_curve[idx_30]),
            cp_fraction_at_5_deg=round(by_deg[5]["fin0_cp_fraction"], 4),
            cp_fraction_at_28_deg=round(by_deg[28]["fin0_cp_fraction"], 4),
            hinge_torque_mNm_at_10_deg=round(by_deg[10]["fin0_hinge_torque_Nm"] * 1000.0, 4),
            hinge_torque_mNm_at_25_deg=round(by_deg[25]["fin0_hinge_torque_Nm"] * 1000.0, 4),
            hinge_torque_ratio_25_to_10=round(hinge_ratio_25_to_10, 3),
        ),
        wake_shadowing_verification=dict(
            aoa_0_deg_wake_factors=[round(v, 4) for v in w_zero["wake_factors"]],
            aoa_plus22_deg_wake_factors=[round(v, 4) for v in w_pos22["wake_factors"]],
            aoa_minus22_deg_wake_factors=[round(v, 4) for v in w_neg22["wake_factors"]],
        ),
        throughput_benchmark=dict(
            vacuum_steps_per_sec=round(hz_vac, 1),
            legacy_ellipsoid_steps_per_sec=round(hz_ell, 1),
            new_panel_strip_steps_per_sec=round(hz_pan, 1),
            realtime_multiplier_at_1ms_timestep=round(hz_pan / 1000.0, 2),
            pure_aero_solver_cost_us_per_step=round(aero_solver_us, 1),
        ),
    )
    (out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
