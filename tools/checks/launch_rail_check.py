"""Verification check for the 0.5 m inclined hook-slider launch rail."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np

from ship_launch_trial import release_scene, strip_visual_meshes_for_fast_physics
from flight_aerodynamics import settings as aero_settings, configure as configure_aero, disable_passive_callback
from launch_rail import add_launch_rail_to_xml, LaunchRailCatapult
from launch_session import LaunchSession
from imu_sensor import load_config as load_imu_config
import png_io


def run_check(render_path: str | None = None):
    xml, direction, info = release_scene(42)
    fcfg = aero_settings()
    xml, aero = configure_aero(xml, fcfg)
    fcfg = aero["config"]

    root = ET.fromstring(xml)
    ship = root.find("worldbody/body[@name='base_link']")
    muzzle_pos = np.fromstring(ship.get("pos"), sep=" ")
    muzzle_quat = np.fromstring(ship.get("quat"), sep=" ")
    xml_rail, rail_meta = add_launch_rail_to_xml(xml, muzzle_pos, muzzle_quat)

    # 1. Render visual close-up of the ship hooked on the 0.5 m rail at READY (s = 0)
    if render_path:
        m_vis = mujoco.MjModel.from_xml_string(xml_rail)
        d_vis = mujoco.MjData(m_vis)
        disable_passive_callback()
        mujoco.mj_forward(m_vis, d_vis)
        r = mujoco.Renderer(m_vis, height=540, width=960)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        mid_rail = 0.5 * (np.array(rail_meta["start_ship_pos"]) + np.array(rail_meta["muzzle_ship_pos"]))
        cam.lookat[:] = mid_rail
        cam.distance = 1.05
        cam.elevation = -12.0
        # Side view perpendicular to rail yaw
        yaw_rad = math.atan2(direction[1], direction[0])
        cam.azimuth = math.degrees(yaw_rad) - 90.0
        r.update_scene(d_vis, camera=cam)
        img = r.render()
        png_io.write_png(render_path, img)
        r.close()
        print(f"Saved rail close-up: {render_path}")

    # 2. Fast-physics full catapult + free-flight check
    xml_fast = strip_visual_meshes_for_fast_physics(xml_rail)
    m = mujoco.MjModel.from_xml_string(xml_fast)
    d = mujoco.MjData(m)
    disable_passive_callback()

    target_speed = 15.0
    imu = load_imu_config()
    session = LaunchSession(
        m, d, direction, target_speed, 2.5, imu, info, xml_fast,
        flight_config=fcfg, rail_meta=rail_meta,
    )
    session._explicit_aero = True

    assert session.phase == "READY"
    assert session.rail is not None
    assert abs(session.rail.L - 0.50) < 1e-6
    assert abs(session.rail.s) < 1e-9

    session.start()
    assert session.phase == "LAUNCHING", f"expected LAUNCHING, got {session.phase}"

    released_at = None
    while session.active:
        prev_phase = session.phase
        session.tick()
        if prev_phase == "LAUNCHING" and session.phase == "FLYING":
            released_at = (float(d.time), float(session.rail.exit_speed_m_s), d.xpos[session.body].copy())

    assert released_at is not None, "Ship never unhooked from rail!"
    t_rel, v_exit, pos_rel = released_at
    rs = session.rail.summary()

    print(
        f"PASS: Rail L={rs['rail_length_m']:.2f}m, muzzle H={rs['muzzle_height_m']:.3f}m, "
        f"pitch={rs['pitch_deg']:.2f} deg"
    )
    print(
        f"      Catapult F_peak={rs['band_peak_force_n']:.1f}N ({rs['band_peak_force_kgf']:.1f}kgf), "
        f"F_avg={rs['band_avg_force_n']:.1f}N ({rs['band_avg_force_kgf']:.1f}kgf)"
    )
    print(
        f"      Unhooked at t={t_rel:.4f}s, v_exit={v_exit:.3f} m/s (target {target_speed:.2f}), "
        f"release_z={pos_rel[2]:.3f}m"
    )
    print(
        f"      Flight horiz_dist={session.horiz_dist_m:.2f}m, max_alt={session.max_altitude_m:.2f}m, "
        f"first_contact={session.first}"
    )

    assert abs(v_exit - target_speed) / target_speed < 0.03, f"v_exit mismatch: {v_exit} vs {target_speed}"
    assert abs(pos_rel[2] - rs["muzzle_height_m"]) < 0.015, f"release height mismatch: {pos_rel[2]}"
    assert session.horiz_dist_m > 12.0, f"flight range too short: {session.horiz_dist_m}"
    print("ALL LAUNCH RAIL CHECKS PASSED.")


if __name__ == "__main__":
    out_img = str(Path(__file__).resolve().parents[2] / "docs" / "images" / "launch_rail_hook_setup.png")
    Path(out_img).parent.mkdir(parents=True, exist_ok=True)
    run_check(render_path=out_img)
