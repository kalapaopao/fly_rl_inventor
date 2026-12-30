"""0.5 m inclined launch rail with hook-engaged slider and elastic catapult physics.

Models the real mechanical launch sequence:
1. READY: The spacecraft is docked at the bottom (cocked) end of the 0.5 m rail,
   with its two dorsal nose hooks (base_link_visual_2, local y≈+23.5 mm, z≈-58 mm)
   hooked onto the slider cross-pin.
2. LAUNCHING: On release, linear elastic bands (Hooke's law F(s) = F_peak*(1 - s/L))
   accelerate the slider + spacecraft together up the ~33° inclined 0.5 m rail,
   overcoming slope gravity, rail friction, slider inertia, and axial air drag.
3. UNHOOK & FLYING: At s >= L (muzzle height ~0.7 m), the slider hits the front stop
   and halts; the two backward-facing hooks slide cleanly off the pin and the ship
   transitions seamlessly into 6-DOF free gliding flight with realistic hook-offset
   release dynamics.
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

G_ACCEL = 9.80665
SUPPORT_FOOT_Z_M = 0.006
SUPPORT_END_OFFSET_M = 0.030
SUPPORT_BEAM_OFFSET_M = 0.036
SUPPORT_SIDE_BAR_M = 0.06

# Exact crook center of the two nose hooks on base_link_visual_2 in base_link frame
# (measured from CAD STL vertices: x in [-10.2, +8.8] mm, y in [23.3, 26.4] mm, z in [-64.9, -54.0] mm).
DEFAULT_HOOK_POS_BODY_M = (-0.0007, 0.0235, -0.0580)


def front_support_offset_body(hook_pos_body_m, invert_180: bool) -> np.ndarray:
    """Offset from the muzzle ship origin to the top of the high right leg."""
    side = 0.0 if invert_180 else SUPPORT_SIDE_BAR_M
    return np.asarray(hook_pos_body_m, dtype=float) + [side, SUPPORT_BEAM_OFFSET_M, -SUPPORT_END_OFFSET_M]


def default_rail_config() -> dict:
    return {
        "enabled": True,
        "invert_ship_180": True,
        "rail_length_m": 0.50,
        "slider_mass_kg": 0.045,
        "rail_friction_mu": 0.06,
        "hook_pos_body_m": list(DEFAULT_HOOK_POS_BODY_M),
        "hook_tip_off_gain": 0.08,
    }


def _quat_from_rot(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return q


def _rot_from_quat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9, dtype=float)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=float))
    return R.reshape(3, 3)


def _fmt(arr) -> str:
    return " ".join(f"{float(v):.6f}" for v in arr)


def add_launch_rail_to_xml(
    xml: str,
    muzzle_ship_pos,
    muzzle_ship_quat,
    rail_config: dict | None = None,
    *,
    front_support_height_m: float | None = None,
) -> tuple[str, dict]:
    """Embed the 0.5 m inclined rail, movable slider, support legs, and elastic bands into MJCF.

    Also shifts the ship's initial pose back by ``rail_length_m`` along the rail axis
    so the ship starts cocked at s = 0 with its two hooks seated on the slider pin.
    """
    cfg = default_rail_config()
    if rail_config:
        cfg.update(rail_config)

    L = float(cfg["rail_length_m"])
    invert_180 = bool(cfg.get("invert_ship_180", True))
    hook_local = np.asarray(cfg["hook_pos_body_m"], dtype=float)
    muzzle_pos = np.array(muzzle_ship_pos, dtype=float, copy=True)
    muzzle_quat = np.asarray(muzzle_ship_quat, dtype=float)
    if invert_180:
        # Roll base_link 180 deg around its nose axis (Z_body) so the two hooks (+Y_body)
        # face DOWN toward the ground, hooking onto the slider below the ship on top of the rail.
        q_flip = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        q_rolled = np.empty(4, dtype=float)
        mujoco.mju_mulQuat(q_rolled, muzzle_quat, q_flip)
        muzzle_quat = q_rolled
    R_ship = _rot_from_quat(muzzle_quat)
    support_offset_z = float(R_ship[2] @ front_support_offset_body(hook_local, invert_180))
    if front_support_height_m is not None:
        muzzle_pos[2] = SUPPORT_FOOT_Z_M + front_support_height_m - support_offset_z

    # In base_link frame: nose is -Z, ship-right is +X, hook side is +Y (downward when inverted 180 deg).
    direction = -R_ship[:, 2]
    direction = direction / np.linalg.norm(direction)
    ship_right = R_ship[:, 0]
    ship_hook_dir = R_ship[:, 1]

    # Rail frame: +X = ship_right, +Y = direction (up the rail), +Z = ship_hook_dir (toward rail from hooks).
    R_rail = np.column_stack([ship_right, direction, ship_hook_dir])
    rail_quat = _quat_from_rot(R_rail)

    # Ship starts cocked at s = 0 (shifted back by L along -direction).
    start_ship_pos = muzzle_pos - L * direction
    hook_world_muzzle = muzzle_pos + R_ship @ hook_local
    hook_world_start = hook_world_muzzle - L * direction

    root = ET.fromstring(xml)
    worldbody = root.find("worldbody")

    # Move ship initial pose to cocked start position on the rail.
    ship = worldbody.find("body[@name='base_link']")
    if ship is not None:
        ship.set("pos", _fmt(start_ship_pos))
        ship.set("quat", _fmt(muzzle_quat))
        if invert_180:
            # Keep nose camera image upright (sky up, ground down) and rot90 camera exactly 90 deg from it.
            for cname in ("gc4653_front", "gc4653_front_rot90"):
                cam = ship.find(f".//camera[@name='{cname}']")
                if cam is not None:
                    if cam.get("quat") is not None:
                        cq = np.fromstring(cam.get("quat"), sep=" ")
                        cq_new = np.empty(4, dtype=float)
                        mujoco.mju_mulQuat(cq_new, cq, np.array([0.0, 0.0, 0.0, 1.0], dtype=float))
                        cam.set("quat", _fmt(cq_new))
                    elif cam.get("xyaxes") is not None:
                        xy = np.fromstring(cam.get("xyaxes"), sep=" ")
                        xy[:6] = -xy[:6]
                        cam.set("xyaxes", _fmt(xy))
                    else:
                        cam.set("quat", "0 0 0 1")

    # Build the rail assembly body anchored at hook_world_start.
    rail_body = ET.SubElement(
        worldbody,
        "body",
        name="launch_rail_assembly",
        pos=_fmt(hook_world_start),
        quat=_fmt(rail_quat),
    )

    # Main 0.5 m aluminum rail beam (runs slightly beyond [0, L] for end blocks).
    beam_len = L + 0.08
    beam_center_y = 0.5 * L
    ET.SubElement(
        rail_body,
        "geom",
        name="launch_rail_beam",
        type="box",
        pos=_fmt([0.0, beam_center_y, 0.028]),
        size=_fmt([0.011, 0.5 * beam_len, 0.008]),
        rgba="0.72 0.76 0.82 1",
        contype="0",
        conaffinity="0",
    )
    # Center guide slot strip on underside of rail beam.
    ET.SubElement(
        rail_body,
        "geom",
        name="launch_rail_slot",
        type="box",
        pos=_fmt([0.0, beam_center_y, 0.0195]),
        size=_fmt([0.004, 0.5 * L + 0.01, 0.002]),
        rgba="0.18 0.20 0.24 1",
        contype="0",
        conaffinity="0",
    )
    # Front muzzle stop block (at s = L, height ~ 0.7 m).
    ET.SubElement(
        rail_body,
        "geom",
        name="launch_rail_muzzle_stop",
        type="box",
        pos=_fmt([0.0, L + 0.032, 0.022]),
        size=_fmt([0.018, 0.012, 0.016]),
        rgba="0.90 0.26 0.16 1",
        contype="0",
        conaffinity="0",
    )
    # Rear cocking block (at s = 0).
    ET.SubElement(
        rail_body,
        "geom",
        name="launch_rail_rear_block",
        type="box",
        pos=_fmt([0.0, -0.032, 0.022]),
        size=_fmt([0.016, 0.012, 0.015]),
        rgba="0.24 0.27 0.32 1",
        contype="0",
        conaffinity="0",
    )
    # Elastic band front anchors at the muzzle block.
    ET.SubElement(
        rail_body,
        "site",
        name="rail_band_muzzle_l",
        pos=_fmt([-0.017, L + 0.026, 0.015]),
        size="0.0025",
        rgba="0.95 0.72 0.12 1",
    )
    ET.SubElement(
        rail_body,
        "site",
        name="rail_band_muzzle_r",
        pos=_fmt([0.017, L + 0.026, 0.015]),
        size="0.0025",
        rgba="0.95 0.72 0.12 1",
    )

    # Movable slider carriage + cross-pin that engages the ship's two hooks.
    slider = ET.SubElement(rail_body, "body", name="rail_slider", pos="0 0 0")
    ET.SubElement(
        slider,
        "inertial",
        pos="0 0 0.014",
        mass=f"{float(cfg['slider_mass_kg']):.4f}",
        diaginertia="0.00002 0.00002 0.00002",
    )
    ET.SubElement(
        slider,
        "joint",
        name="rail_slider_slide",
        type="slide",
        axis="0 1 0",
        range=f"0 {L:.6f}",
        limited="true",
        damping="0.0",
    )
    # Cross-pin seated inside the crook of the two dorsal nose hooks.
    ET.SubElement(
        slider,
        "geom",
        name="rail_slider_pin",
        type="capsule",
        fromto="-0.014 0 0 0.014 0 0",
        size="0.0022",
        rgba="0.95 0.55 0.12 1",
        contype="0",
        conaffinity="0",
    )
    # Left & right cheek arms linking the cross-pin to the slider carriage above.
    for side, sx in (("l", -0.013), ("r", 0.013)):
        ET.SubElement(
            slider,
            "geom",
            name=f"rail_slider_arm_{side}",
            type="box",
            pos=_fmt([sx, 0.0, 0.008]),
            size="0.0022 0.007 0.009",
            rgba="0.88 0.45 0.12 1",
            contype="0",
            conaffinity="0",
        )
    # Slider carriage riding on the rail beam.
    ET.SubElement(
        slider,
        "geom",
        name="rail_slider_carriage",
        type="box",
        pos="0 0 0.017",
        size="0.0155 0.020 0.007",
        rgba="0.92 0.48 0.12 1",
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        slider,
        "site",
        name="rail_band_slider_l",
        pos="-0.017 0.012 0.015",
        size="0.0025",
        rgba="0.95 0.72 0.12 1",
    )
    ET.SubElement(
        slider,
        "site",
        name="rail_band_slider_r",
        pos="0.017 0.012 0.015",
        size="0.0025",
        rgba="0.95 0.72 0.12 1",
    )

    # Ground support legs (in world coordinates so they stand cleanly on z = 0).
    # When invert_180 is True, +Z_rail points downward, so front_base/rear_base are directly
    # on the underside of the rail beam and legs drop cleanly to the floor below the rail.
    stand = ET.SubElement(worldbody, "body", name="launch_rail_stand", pos="0 0 0")
    front_base = hook_world_start + R_rail @ np.array([0.0, L + SUPPORT_END_OFFSET_M, SUPPORT_BEAM_OFFSET_M])
    rear_base = hook_world_start + R_rail @ np.array([0.0, -SUPPORT_END_OFFSET_M, SUPPORT_BEAM_OFFSET_M])
    side_span = 0.11 if invert_180 else 0.16
    for idx, top_pt in enumerate((front_base, rear_base)):
        for sgn, tag in ((-1.0, "l"), (1.0, "r")):
            foot = np.array([top_pt[0] + sgn * side_span * ship_right[0],
                             top_pt[1] + sgn * side_span * ship_right[1],
                             SUPPORT_FOOT_Z_M], dtype=float)
            if invert_180:
                ET.SubElement(
                    stand,
                    "geom",
                    name=f"rail_stand_leg_{idx}_{tag}",
                    type="capsule",
                    fromto=_fmt(top_pt) + " " + _fmt(foot),
                    size="0.007",
                    rgba="0.28 0.31 0.36 1",
                    contype="0",
                    conaffinity="0",
                )
            else:
                knee = top_pt + sgn * SUPPORT_SIDE_BAR_M * ship_right
                ET.SubElement(
                    stand,
                    "geom",
                    name=f"rail_stand_bar_{idx}_{tag}",
                    type="capsule",
                    fromto=_fmt(top_pt) + " " + _fmt(knee),
                    size="0.006",
                    rgba="0.32 0.35 0.40 1",
                    contype="0",
                    conaffinity="0",
                )
                ET.SubElement(
                    stand,
                    "geom",
                    name=f"rail_stand_leg_{idx}_{tag}",
                    type="capsule",
                    fromto=_fmt(knee) + " " + _fmt(foot),
                    size="0.007",
                    rgba="0.28 0.31 0.36 1",
                    contype="0",
                    conaffinity="0",
                )
    # Ground base skids connecting front and rear feet + crossbars.
    for sgn, tag in ((-1.0, "l"), (1.0, "r")):
        f_foot = np.array([front_base[0] + sgn * side_span * ship_right[0],
                           front_base[1] + sgn * side_span * ship_right[1],
                           SUPPORT_FOOT_Z_M], dtype=float)
        r_foot = np.array([rear_base[0] + sgn * side_span * ship_right[0],
                           rear_base[1] + sgn * side_span * ship_right[1],
                           SUPPORT_FOOT_Z_M], dtype=float)
        ET.SubElement(
            stand,
            "geom",
            name=f"rail_stand_skid_{tag}",
            type="capsule",
            fromto=_fmt(r_foot) + " " + _fmt(f_foot),
            size="0.008",
            rgba="0.22 0.24 0.28 1",
            contype="0",
            conaffinity="0",
        )
    for idx, top_pt in enumerate((front_base, rear_base)):
        fl = np.array([top_pt[0] - side_span * ship_right[0], top_pt[1] - side_span * ship_right[1], SUPPORT_FOOT_Z_M], dtype=float)
        fr = np.array([top_pt[0] + side_span * ship_right[0], top_pt[1] + side_span * ship_right[1], SUPPORT_FOOT_Z_M], dtype=float)
        ET.SubElement(
            stand,
            "geom",
            name=f"rail_stand_cross_{idx}",
            type="capsule",
            fromto=_fmt(fl) + " " + _fmt(fr),
            size="0.007",
            rgba="0.22 0.24 0.28 1",
            contype="0",
            conaffinity="0",
        )

    # Visual elastic bands (spatial tendons, stiffness=0 so LaunchRailPhysics drives exact forces).
    tendon = root.find("tendon")
    if tendon is None:
        tendon = ET.SubElement(root, "tendon")
    for side in ("l", "r"):
        sp = ET.SubElement(
            tendon,
            "spatial",
            name=f"rail_elastic_band_{side}",
            width="0.0028",
            rgba="0.96 0.74 0.14 0.95",
        )
        ET.SubElement(sp, "site", site=f"rail_band_muzzle_{side}")
        ET.SubElement(sp, "site", site=f"rail_band_slider_{side}")

    pitch_deg = math.degrees(math.asin(float(np.clip(direction[2], -1.0, 1.0))))
    rail_meta = {
        "enabled": True,
        "invert_ship_180": invert_180,
        "rail_length_m": L,
        "muzzle_height_m": float(muzzle_pos[2]),
        "front_support_height_m": float(muzzle_pos[2] + support_offset_z - SUPPORT_FOOT_Z_M),
        "start_height_m": float(start_ship_pos[2]),
        "pitch_deg": float(pitch_deg),
        "muzzle_ship_pos": muzzle_pos.tolist(),
        "start_ship_pos": start_ship_pos.tolist(),
        "muzzle_ship_quat": muzzle_quat.tolist(),
        "direction": direction.tolist(),
        "hook_pos_body_m": hook_local.tolist(),
        "slider_mass_kg": float(cfg["slider_mass_kg"]),
        "rail_friction_mu": float(cfg["rail_friction_mu"]),
        "hook_tip_off_gain": float(cfg["hook_tip_off_gain"]),
    }
    return ET.tostring(root, encoding="unicode"), rail_meta


class LaunchRailCatapult:
    """Deterministic 1-D constrained catapult solver for the 0.5 m hook-slider rail."""

    def __init__(self, model, rail_meta: dict, target_exit_speed: float, ship_mass_kg: float):
        self.m = model
        self.meta = dict(rail_meta)
        self.L = float(rail_meta["rail_length_m"])
        self.target_exit_speed = float(target_exit_speed)
        self.ship_mass_kg = float(ship_mass_kg)
        self.slider_mass_kg = float(rail_meta["slider_mass_kg"])
        self.total_mass_kg = self.ship_mass_kg + self.slider_mass_kg
        self.mu = float(rail_meta["rail_friction_mu"])
        self.hook_tip_off_gain = float(rail_meta.get("hook_tip_off_gain", 0.08))

        self.start_ship_pos = np.asarray(rail_meta["start_ship_pos"], dtype=float)
        self.muzzle_ship_pos = np.asarray(rail_meta["muzzle_ship_pos"], dtype=float)
        self.ship_quat = np.asarray(rail_meta["muzzle_ship_quat"], dtype=float)
        self.direction = np.asarray(rail_meta["direction"], dtype=float)
        self.direction /= np.linalg.norm(self.direction)
        self.sin_pitch = float(self.direction[2])
        self.cos_pitch = float(math.sqrt(max(0.0, 1.0 - self.sin_pitch * self.sin_pitch)))

        self.ship_joint_id = model.joint("trial_free").id
        self.ship_qpos_adr = int(model.jnt_qposadr[self.ship_joint_id])
        self.ship_dof_adr = int(model.jnt_dofadr[self.ship_joint_id])
        self.slider_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "rail_slider_slide")
        self.slider_qpos_adr = int(model.jnt_qposadr[self.slider_joint_id]) if self.slider_joint_id >= 0 else -1
        self.slider_dof_adr = int(model.jnt_dofadr[self.slider_joint_id]) if self.slider_joint_id >= 0 else -1

        # Work-energy sizing for linear elastic band F(s) = F_peak * (1 - s/L):
        # 0.5 * F_peak * L = 0.5 * m_tot * v_target^2 + m_tot * g * L * (sin(theta) + mu * cos(theta))
        # Add a tiny ~1.2% drag compensation so actual exit speed matches v_target closely.
        resistive_force = self.total_mass_kg * G_ACCEL * (self.sin_pitch + self.mu * self.cos_pitch)
        work_needed = 0.5 * self.total_mass_kg * (self.target_exit_speed ** 2) * 1.012 + resistive_force * self.L
        self.band_peak_force_n = 2.0 * work_needed / max(self.L, 1e-6)
        self.band_avg_force_n = 0.5 * self.band_peak_force_n
        self.band_energy_j = work_needed

        self.reset()

    def reset(self):
        self.s = 0.0
        self.v = 0.0
        self.on_rail = True
        self.released = False
        self.release_time_s = None
        self.exit_speed_m_s = None
        self.current_band_force_n = self.band_peak_force_n

    def dock(self, data):
        """Place ship and slider cleanly at the cocked start position (s = 0)."""
        self.reset()
        self._write_state(data)

    def _write_state(self, data):
        pos = self.start_ship_pos + self.s * self.direction
        vel = self.v * self.direction
        data.qpos[self.ship_qpos_adr : self.ship_qpos_adr + 3] = pos
        data.qpos[self.ship_qpos_adr + 3 : self.ship_qpos_adr + 7] = self.ship_quat
        data.qvel[self.ship_dof_adr : self.ship_dof_adr + 3] = vel
        data.qvel[self.ship_dof_adr + 3 : self.ship_dof_adr + 6] = 0.0
        if self.slider_qpos_adr >= 0:
            data.qpos[self.slider_qpos_adr] = min(self.s, self.L)
            data.qvel[self.slider_dof_adr] = self.v if self.on_rail else 0.0

    def step_on_rail(self, data, dt: float) -> bool:
        """Advance the constrained 0.5 m rail acceleration by one timestep ``dt``.

        Returns True on the exact step when the ship reaches s >= L and unhooks.
        """
        if not self.on_rail:
            if self.slider_qpos_adr >= 0:
                data.qpos[self.slider_qpos_adr] = self.L
                data.qvel[self.slider_dof_adr] = 0.0
            return False

        # Hooke's law band tension + slope gravity + rail friction + simple axial drag estimate.
        frac = max(0.0, 1.0 - self.s / max(self.L, 1e-6))
        f_band = self.band_peak_force_n * frac
        f_resist = self.total_mass_kg * G_ACCEL * (self.sin_pitch + self.mu * self.cos_pitch)
        f_drag = 0.5 * 1.2 * 0.0022 * (self.v ** 2)
        accel = (f_band - f_resist - f_drag) / self.total_mass_kg

        # Semi-implicit Euler integration on the 1-D rail coordinate.
        v_next = max(0.0, self.v + accel * dt)
        s_next = self.s + 0.5 * (self.v + v_next) * dt
        self.v = v_next
        self.s = s_next
        self.current_band_force_n = f_band

        if self.s >= self.L:
            self.s = self.L
            self.on_rail = False
            self.released = True
            self.release_time_s = float(data.time)
            self.exit_speed_m_s = float(self.v)
            self.current_band_force_n = 0.0
            self._write_state(data)
            return True

        self._write_state(data)
        return False

    def keep_slider_parked(self, data):
        """Hold the unloaded slider parked at the front muzzle stop after unhooking."""
        if self.slider_qpos_adr >= 0:
            data.qpos[self.slider_qpos_adr] = self.L
            data.qvel[self.slider_dof_adr] = 0.0

    def hook_release_pitch_rate_deg_s(self) -> float:
        """Small physical pitch-up/down tip-off rate caused by hook offset (+23.5 mm above CG)."""
        # Hook is on +Y_b (above CG); as slider stops and hook slides off, slight nose-down/up kick.
        hook_y = float(self.meta["hook_pos_body_m"][1])
        return float(-self.hook_tip_off_gain * (hook_y / 0.0235) * (self.v / 16.0) * 18.0)

    def summary(self) -> dict:
        return {
            "enabled": True,
            "rail_length_m": self.L,
            "muzzle_height_m": float(self.muzzle_ship_pos[2]),
            "start_height_m": float(self.start_ship_pos[2]),
            "pitch_deg": float(self.meta["pitch_deg"]),
            "slider_mass_kg": self.slider_mass_kg,
            "rail_friction_mu": self.mu,
            "band_peak_force_n": float(self.band_peak_force_n),
            "band_peak_force_kgf": float(self.band_peak_force_n / G_ACCEL),
            "band_avg_force_n": float(self.band_avg_force_n),
            "band_avg_force_kgf": float(self.band_avg_force_n / G_ACCEL),
            "band_energy_j": float(self.band_energy_j),
            "exit_speed_m_s": self.exit_speed_m_s,
            "release_time_s": self.release_time_s,
        }
