"""STM32 flight-controller software twin: 330 Hz digital servos, X-tail mixer, IMU rate loop, and vision guidance.

Hardware specifications referenced from reference/3.2.5.3 技术方案设计.pdf:
  - Digital servo: PTK 7350MG-D, 330 Hz PWM refresh (~3.03 ms control period)
  - Onboard IMU: 200 Hz 6-axis gyro/accel
  - UART v2 link: receives CMD 0x01 (vision target, 50 Hz) from LicheeRV Nano,
    transmits CMD 0x02 (attitude/gyro/state, 100 Hz) back to Nano.
  - X-tail 4-fin mixer (link_001, link_003, link_004, link_005) verified against
    the 32-element CAD aerodynamic torque matrix in base_link frame (+X right, +Y up, -Z nose).
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import math
import struct
import numpy as np

from uart_v2_frames import CMD_MCU, CMD_TARGET, FrameParser, build

SERVO_PWM_HZ = 330.0
SERVO_PWM_DT_S = 1.0 / SERVO_PWM_HZ
MCU_TX_HZ = 100.0

STATE_IDLE = 0
STATE_LAUNCH_STABILIZE = 1
STATE_VISION_GUIDED = 2
STATE_GLIDE_HOLD = 3
STATE_SWEEP_TEST = 4

STATE_NAMES = {
    STATE_IDLE: "IDLE",
    STATE_LAUNCH_STABILIZE: "LAUNCH_STAB",
    STATE_VISION_GUIDED: "VISION_GUIDED",
    STATE_GLIDE_HOLD: "GLIDE_HOLD",
    STATE_SWEEP_TEST: "SWEEP_TEST",
}

# Verified X-tail mixer rows for [link_001, link_003, link_004, link_005]
# Columns: [pitch_up (+tau_X), yaw_left (+tau_Y), roll_ccw (+tau_Z)]
X_MIXER = np.array([
    [+1.0, -1.0, -1.0],  # link_001 (bottom-right)
    [-1.0, -1.0, -1.0],  # link_003 (bottom-left)
    [-1.0, +1.0, -1.0],  # link_004 (top-left)
    [+1.0, +1.0, -1.0],  # link_005 (top-right)
], dtype=float)

# Nullspace vector of X_MIXER (produces zero net pitch/yaw/roll torque, used for symmetric centering)
X_NULLSPACE = np.array([+1.0, -1.0, +1.0, -1.0], dtype=float)


def x_tail_mix(pitch_deg, yaw_deg, roll_deg, limit_deg=18.0):
    """Map virtual [pitch_up, yaw_left, roll_ccw] commands (deg) to 4 X-tail fin deflections (deg).

    Applies nullspace common-mode centering to maximize saturation margin, followed by
    proportional desaturation if any channel still exceeds +/-limit_deg.
    """
    raw = X_MIXER @ np.array([float(pitch_deg), float(yaw_deg), float(roll_deg)], dtype=float)
    # Nullspace centering: shift along [+1, -1, +1, -1] to minimize max(|raw|)
    even_mid = 0.5 * (max(raw[0], raw[2]) + min(raw[0], raw[2]))
    odd_mid = 0.5 * (max(raw[1], raw[3]) + min(raw[1], raw[3]))
    lam = 0.5 * (odd_mid - even_mid)
    centered = raw + lam * X_NULLSPACE
    peak = float(np.max(np.abs(centered)))
    if peak > limit_deg and peak > 1e-9:
        centered = centered * (limit_deg / peak)
    return centered


class DigitalServoBank330Hz:
    """Realistic 4-channel digital servo model (PTK 7350MG-D): 330 Hz PWM latch, slew limit, 1st-order lag, deadband."""

    def __init__(self, link_config, pwm_hz=SERVO_PWM_HZ, deadband_deg=0.15):
        self.limit_deg = float(link_config.get("angle_limit_deg", 30.0))
        self.rate_deg_s = float(link_config.get("servo_rate_deg_s", 180.0))
        self.lag_s = max(float(link_config.get("servo_lag_ms", 40.0)) / 1000.0, 1e-4)
        self.pwm_hz = float(pwm_hz)
        self.pwm_dt_s = 1.0 / self.pwm_hz
        self.deadband_deg = float(deadband_deg)
        self.reset()

    def reset(self):
        self.command_deg = np.zeros(4, dtype=float)   # latest MCU target
        self.latched_deg = np.zeros(4, dtype=float)   # latched at 330 Hz PWM boundary
        self.rate_limited_deg = np.zeros(4, dtype=float)
        self.actual_deg = np.zeros(4, dtype=float)    # physical output angle after 1st-order lag
        self.next_pwm_time_s = 0.0
        self.pwm_updates = 0

    def set_command_deg(self, target_deg):
        self.command_deg = np.clip(np.asarray(target_deg, dtype=float), -self.limit_deg, self.limit_deg)

    def apply_live_config(self, cfg):
        if "angle_limit_deg" in cfg:
            self.limit_deg = float(np.clip(float(cfg["angle_limit_deg"]), 1.0, 60.0))
        if "servo_rate_deg_s" in cfg:
            self.rate_deg_s = float(np.clip(float(cfg["servo_rate_deg_s"]), 10.0, 720.0))
        if "servo_lag_ms" in cfg:
            self.lag_s = max(float(np.clip(float(cfg["servo_lag_ms"]), 0.0, 200.0)) / 1000.0, 1e-4)
        if "servo_pwm_hz" in cfg:
            self.pwm_hz = float(np.clip(float(cfg["servo_pwm_hz"]), 20.0, 1000.0))
            self.pwm_dt_s = 1.0 / self.pwm_hz

    def step(self, sim_time_s, dt_s):
        """Advance servo internal dynamics by dt_s (typically 1 ms MuJoCo step)."""
        if sim_time_s + 1e-9 >= self.next_pwm_time_s:
            delta_cmd = self.command_deg - self.latched_deg
            update_mask = np.abs(delta_cmd) >= self.deadband_deg
            self.latched_deg = np.where(update_mask, self.command_deg, self.latched_deg)
            self.pwm_updates += 1
            while self.next_pwm_time_s <= sim_time_s + 1e-9:
                self.next_pwm_time_s += self.pwm_dt_s

        max_step = self.rate_deg_s * float(dt_s)
        diff = self.latched_deg - self.rate_limited_deg
        self.rate_limited_deg += np.clip(diff, -max_step, max_step)

        alpha = 1.0 - math.exp(-float(dt_s) / self.lag_s)
        self.actual_deg += alpha * (self.rate_limited_deg - self.actual_deg)
        self.actual_deg = np.clip(self.actual_deg, -self.limit_deg, self.limit_deg)
        return self.actual_deg.copy()


def decode_target_payload(payload):
    """Decode real 21-byte CMD 0x01 payload (Nano -> STM32)."""
    detected, yaw, pitch, vyaw, vpitch, dist = struct.unpack("<B5f", payload)
    return dict(
        detected=bool(detected),
        yaw_deg=float(yaw),
        pitch_deg=float(pitch),
        vyaw_deg_s=float(vyaw),
        vpitch_deg_s=float(vpitch),
        dist_m=float(dist),
    )


def encode_mcu_telemetry(seq, state, flags, roll_deg, pitch_deg, yaw_deg, gx_deg_s, gy_deg_s, gz_deg_s):
    """Encode real 33-byte CMD 0x02 frame (STM32 -> Nano, 100 Hz)."""
    payload = struct.pack(
        "<BB6f",
        int(state) & 0xFF,
        int(flags) & 0xFF,
        float(roll_deg),
        float(pitch_deg),
        float(yaw_deg),
        float(gx_deg_s),
        float(gy_deg_s),
        float(gz_deg_s),
    )
    return build(CMD_MCU, int(seq) & 0xFF, payload)


class Stm32FlightController:
    """STM32 onboard flight controller: UART v2 parser, 200 Hz IMU rate loop, outer vision guidance, 330 Hz servos."""

    def __init__(self, link_config, mode="guided", guidance_limit_deg=15.0):
        if mode not in ("sweep", "stabilize", "guided"):
            raise ValueError("invalid STM32 controller mode: " + str(mode))
        self.mode = mode
        self.link_config = dict(link_config)
        self.watchdog_s = float(link_config.get("watchdog_ms", 200.0)) / 1000.0
        self.guidance_limit_deg = min(float(guidance_limit_deg), float(link_config.get("angle_limit_deg", 30.0)))
        self.servos = DigitalServoBank330Hz(link_config)
        self.parser = FrameParser()

        # Inner 3-axis angular-rate PID gains (deg fin per deg/s body rate)
        self.kp_pitch_rate = 0.28
        self.kp_yaw_rate = 0.28
        self.kp_roll_rate = 0.35
        self.kp_roll_angle = 0.65

        # Outer vision proportional guidance gains (desired body rate deg/s per deg LOS error)
        self.kp_vis_yaw = 4.5
        self.kd_vis_yaw = 0.25
        self.kp_vis_pitch = 4.5
        self.kd_vis_pitch = 0.25
        self.max_cmd_rate_deg_s = 160.0
        self.camera_inverted_180 = bool(link_config.get("camera_inverted_180", False))
        self.reset()

    def reset(self):
        self.servos.reset()
        self.parser = FrameParser()
        self.state = STATE_SWEEP_TEST if self.mode == "sweep" else STATE_LAUNCH_STABILIZE
        self.last_rx_seq = -1
        self.last_rx_time_s = -1e9
        self.latest_vision = None
        self.rx_valid_frames = 0
        self.rx_duplicate_seq = 0
        self.rx_unknown_cmd = 0
        self.watchdog_trips = 0
        self.watchdog_active = False
        self.tx_seq = 0
        self.next_tx_time_s = 0.0
        self.est_roll_deg = 0.0
        self.est_pitch_deg = 0.0
        self.est_yaw_deg = 0.0
        self.last_imu_time_s = 0.0
        self.last_virtual_cmd_deg = np.zeros(3, dtype=float)
        self.last_fin_target_deg = np.zeros(4, dtype=float)

    def feed_uart_bytes(self, raw_bytes, sim_time_s):
        """Parse incoming UART v2 bytes from LicheeRV Nano (CMD 0x01)."""
        if not raw_bytes:
            return 0
        accepted = 0
        for cmd, seq, payload in self.parser.feed(raw_bytes):
            if cmd != CMD_TARGET:
                self.rx_unknown_cmd += 1
                continue
            if seq == self.last_rx_seq:
                self.rx_duplicate_seq += 1
                continue
            self.last_rx_seq = seq
            self.last_rx_time_s = float(sim_time_s)
            self.latest_vision = decode_target_payload(payload)
            self.rx_valid_frames += 1
            self.watchdog_active = False
            accepted += 1
        return accepted

    def _sweep_command(self, sim_time_s):
        """Structured 4-fin X-mixer self-test: Pitch UP -> Pitch DOWN -> Yaw LEFT -> Yaw RIGHT -> Roll -> Neutral."""
        t = float(sim_time_s)
        amp = min(12.0, self.guidance_limit_deg)
        if 0.15 <= t < 0.45:
            return amp, 0.0, 0.0
        if 0.45 <= t < 0.75:
            return -amp, 0.0, 0.0
        if 0.75 <= t < 1.05:
            return 0.0, amp, 0.0
        if 1.05 <= t < 1.35:
            return 0.0, -amp, 0.0
        if 1.35 <= t < 1.65:
            return 0.0, 0.0, amp
        return 0.0, 0.0, 0.0

    def update_control(self, sim_time_s, gyro_body_rad_s):
        """Run STM32 control law at IMU rate (200 Hz) using measured body gyro [gx_pitch, gy_yaw, gz_roll]."""
        dt = max(0.0, float(sim_time_s) - self.last_imu_time_s)
        self.last_imu_time_s = float(sim_time_s)
        gx_deg_s, gy_deg_s, gz_deg_s = np.degrees(gyro_body_rad_s)
        self.est_roll_deg += gz_deg_s * dt
        self.est_pitch_deg += gx_deg_s * dt
        self.est_yaw_deg += gy_deg_s * dt

        if self.mode == "sweep":
            self.state = STATE_SWEEP_TEST
            pitch_cmd, yaw_cmd, roll_cmd = self._sweep_command(sim_time_s)
        else:
            vision_fresh = (
                self.latest_vision is not None
                and (float(sim_time_s) - self.last_rx_time_s) <= self.watchdog_s
            )
            if self.mode == "guided" and self.latest_vision is not None and not vision_fresh and not self.watchdog_active:
                self.watchdog_active = True
                self.watchdog_trips += 1

            # Desired body angular rates (deg/s)
            des_pitch_rate = 0.0
            des_yaw_rate = 0.0
            des_roll_rate = -self.kp_roll_angle * np.clip(self.est_roll_deg, -30.0, 30.0)

            if self.mode == "stabilize":
                self.state = STATE_LAUNCH_STABILIZE
            elif sim_time_s < 0.12:
                self.state = STATE_LAUNCH_STABILIZE
            elif vision_fresh and self.latest_vision["detected"]:
                self.state = STATE_VISION_GUIDED
                # Vision convention: yaw_deg > 0 = target to RIGHT, pitch_deg > 0 = target ABOVE.
                # When base_link is rolled 180 deg (hooks downward) and camera is kept upright,
                # body +X/+Y axes flip relative to the upright image frame.
                vis_sign = -1.0 if self.camera_inverted_180 else 1.0
                des_yaw_rate = np.clip(
                    -vis_sign * (self.kp_vis_yaw * self.latest_vision["yaw_deg"] + self.kd_vis_yaw * self.latest_vision["vyaw_deg_s"]),
                    -self.max_cmd_rate_deg_s,
                    self.max_cmd_rate_deg_s,
                )
                des_pitch_rate = np.clip(
                    +vis_sign * (self.kp_vis_pitch * self.latest_vision["pitch_deg"] + self.kd_vis_pitch * self.latest_vision["vpitch_deg_s"]),
                    -self.max_cmd_rate_deg_s,
                    self.max_cmd_rate_deg_s,
                )
            else:
                self.state = STATE_GLIDE_HOLD

            # Inner 3-axis angular-rate proportional damping/tracking loop
            pitch_cmd = self.kp_pitch_rate * (des_pitch_rate - gx_deg_s)
            yaw_cmd = self.kp_yaw_rate * (des_yaw_rate - gy_deg_s)
            roll_cmd = self.kp_roll_rate * (des_roll_rate - gz_deg_s)

        self.last_virtual_cmd_deg = np.array([pitch_cmd, yaw_cmd, roll_cmd], dtype=float)
        fin_targets = x_tail_mix(pitch_cmd, yaw_cmd, roll_cmd, limit_deg=self.guidance_limit_deg)
        self.last_fin_target_deg = fin_targets.copy()
        self.servos.set_command_deg(fin_targets)
        return fin_targets

    def step_servos(self, sim_time_s, dt_s):
        """Step 330 Hz digital servos by dt_s; returns 4-fin deflection from neutral in radians."""
        actual_deg = self.servos.step(sim_time_s, dt_s)
        return np.radians(actual_deg)

    def apply_live_config(self, cfg):
        if "watchdog_ms" in cfg:
            self.watchdog_s = float(np.clip(float(cfg["watchdog_ms"]), 20.0, 2000.0)) / 1000.0
        if "angle_limit_deg" in cfg:
            self.guidance_limit_deg = min(self.guidance_limit_deg, float(cfg["angle_limit_deg"]))
        self.servos.apply_live_config(cfg)
        for k in ("angle_limit_deg", "servo_rate_deg_s", "servo_lag_ms", "servo_pwm_hz", "watchdog_ms"):
            if k in cfg:
                self.link_config[k] = float(cfg[k])

    def poll_telemetry_frame(self, sim_time_s, gyro_body_rad_s):
        """Emit a 33-byte CMD 0x02 telemetry frame at 100 Hz (STM32 -> Nano)."""
        if sim_time_s + 1e-9 < self.next_tx_time_s:
            return None
        while self.next_tx_time_s <= sim_time_s + 1e-9:
            self.next_tx_time_s += 1.0 / MCU_TX_HZ
        self.tx_seq = (self.tx_seq + 1) % 256
        gx, gy, gz = np.degrees(gyro_body_rad_s)
        flags = 0x07  # IMU_VALID | BIAS_READY | ACC_VALID
        return encode_mcu_telemetry(
            self.tx_seq, self.state, flags,
            self.est_roll_deg, self.est_pitch_deg, self.est_yaw_deg,
            gx, gy, gz,
        )

    def stats(self):
        return dict(
            mode=self.mode,
            state=STATE_NAMES.get(self.state, str(self.state)),
            rx_valid_frames=self.rx_valid_frames,
            rx_crc_errors=self.parser.crc_errors,
            rx_len_errors=self.parser.len_errors,
            rx_duplicate_seq=self.rx_duplicate_seq,
            rx_unknown_cmd=self.rx_unknown_cmd,
            watchdog_trips=self.watchdog_trips,
            servo_pwm_updates=self.servos.pwm_updates,
            servo_pwm_hz=self.servos.pwm_hz,
            servo_rate_deg_s=self.servos.rate_deg_s,
            servo_lag_ms=round(self.servos.lag_s * 1000.0, 2),
        )
