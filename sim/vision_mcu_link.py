"""Realistic LicheeRV Nano <-> STM32 UART v2 communication link and closed-loop vision-to-MCU bridge.

Simulates the full hardware chain in deterministic simulation time:
  GC4653 FrontCamera -> GreenLightDetector -> Vision Processing Latency ->
  UART v2 CMD 0x01 (28-byte binary frame, CRC16, delay/jitter/drop/corruption) ->
  STM32 Flight Controller (200 Hz IMU inner loop + X-tail mixer + 330 Hz PTK7350MG-D servos) ->
  4 Tail Fins (link_001, link_003, link_004, link_005).
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from collections import deque
import heapq
import json
import math
from pathlib import Path
import time
import numpy as np

from uart_v2_frames import CMD_MCU, FrameParser, corrupt, decode_mcu, encode_target
from stm32_flight_controller import Stm32FlightController, STATE_NAMES

VISION_TX_HZ = 50.0
RUNS_DIR = _REPO_ROOT / "runs"
LIVE_STATE_PATH = RUNS_DIR / "live_link_state.json"
LIVE_OVERRIDE_PATH = RUNS_DIR / "live_link_overrides.json"


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class SimulatedUartChannel:
    """Deterministic simulation-time byte channel with delay, jitter, drop, and 1-bit line corruption."""

    def __init__(self, link_config, seed=0, extra_processing_delay_ms=0.0):
        self.delay_s = float(link_config.get("link_delay_ms", 3.0)) / 1000.0
        self.jitter_s = float(link_config.get("link_jitter_ms", 1.0)) / 1000.0
        self.extra_delay_s = float(extra_processing_delay_ms) / 1000.0
        self.drop_prob = float(link_config.get("drop_probability", 0.0))
        self.corrupt_prob = float(link_config.get("corrupt_probability", 0.0))
        self._seed = int(seed)
        self.reset()

    def reset(self):
        self._rng = np.random.default_rng(self._seed)
        self._queue = []  # min-heap of (deliver_time_s, counter, payload_bytes)
        self._counter = 0
        self.tx_frames = 0
        self.dropped_frames = 0
        self.corrupted_frames = 0
        self.delivered_frames = 0
        self.total_latency_s = 0.0

    def send(self, frame_bytes, sim_time_s, extra_delay_s=None):
        self.tx_frames += 1
        if self.drop_prob > 0.0 and self._rng.random() < self.drop_prob:
            self.dropped_frames += 1
            return False
        payload = bytes(frame_bytes)
        if self.corrupt_prob > 0.0 and self._rng.random() < self.corrupt_prob and len(payload) >= 3:
            payload = corrupt(payload, self._rng)
            self.corrupted_frames += 1
        jitter = float(self._rng.uniform(-self.jitter_s, self.jitter_s)) if self.jitter_s > 0.0 else 0.0
        proc_delay = self.extra_delay_s if extra_delay_s is None else max(0.0, float(extra_delay_s))
        latency = max(0.0, proc_delay + self.delay_s + jitter)
        self.total_latency_s += latency
        self._counter += 1
        heapq.heappush(self._queue, (float(sim_time_s) + latency, self._counter, payload))
        return True

    def receive(self, sim_time_s):
        chunks = []
        t = float(sim_time_s)
        while self._queue and self._queue[0][0] <= t + 1e-9:
            _, _, payload = heapq.heappop(self._queue)
            chunks.append(payload)
            self.delivered_frames += 1
        return b"".join(chunks)

    def stats(self):
        sent_ok = max(self.tx_frames - self.dropped_frames, 1)
        return dict(
            tx_frames=self.tx_frames,
            delivered_frames=self.delivered_frames,
            dropped_frames=self.dropped_frames,
            corrupted_frames=self.corrupted_frames,
            in_flight=len(self._queue),
            mean_latency_ms=round(self.total_latency_s / sent_ok * 1000.0, 2) if self.tx_frames > self.dropped_frames else 0.0,
        )

    def apply_live_config(self, cfg, include_extra=False):
        if "link_delay_ms" in cfg:
            self.delay_s = float(np.clip(float(cfg["link_delay_ms"]), 0.0, 200.0)) / 1000.0
        if "link_jitter_ms" in cfg:
            self.jitter_s = float(np.clip(float(cfg["link_jitter_ms"]), 0.0, 100.0)) / 1000.0
        if "drop_probability" in cfg:
            self.drop_prob = float(np.clip(float(cfg["drop_probability"]), 0.0, 0.95))
        if "corrupt_probability" in cfg:
            self.corrupt_prob = float(np.clip(float(cfg["corrupt_probability"]), 0.0, 0.95))
        if include_extra and "vision_delay_ms" in cfg:
            self.extra_delay_s = float(np.clip(float(cfg["vision_delay_ms"]), 0.0, 200.0)) / 1000.0


class NanoVisionNode:
    """LicheeRV Nano vision node: load-dependent dynamic capture FPS (~80Hz nominal), detection, 50Hz CMD 0x01 TX."""

    def __init__(self, camera, detector, tx_hz=VISION_TX_HZ, camera_fps=80.0, base_delay_ms=11.0, detect_load_ms=6.0,
                 pixel_jitter_px=0.0, dropout_prob=0.0, seed=0, external_source=None):
        self.camera = camera
        self.detector = detector
        self.external_source = external_source
        self.tx_hz = float(tx_hz)
        self.tx_dt_s = 1.0 / self.tx_hz
        self.nominal_camera_fps = float(camera_fps)
        self.base_delay_ms = float(base_delay_ms)
        self.detect_load_ms = float(detect_load_ms)
        self.pixel_jitter_px = float(pixel_jitter_px)
        self.dropout_prob = float(dropout_prob)
        self._seed = int(seed)

        # Camera intrinsics in cropped or native image coordinates
        if camera is not None:
            sensor_cfg = camera.config.get("sensor", {})
            intr = sensor_cfg.get("intrinsics", {})
            self.fx = float(intr.get("fx", 1023.2))
            self.fy = float(intr.get("fy", 1022.2))
            full_w = int(camera.config.get("width", 1280))
            crop_w = int(sensor_cfg.get("crop_width", full_w)) if sensor_cfg.get("enabled", True) else full_w
            crop_left = (full_w - crop_w) // 2
            self.cx = float(intr.get("cx", full_w / 2.0)) - crop_left
            self.cy = float(intr.get("cy", int(camera.config.get("height", 720)) / 2.0))
        else:
            # Shared non-blocking FrontCameraWindow native 1280x720 view
            self.fx, self.fy, self.cx, self.cy = 1023.2, 1022.2, 640.0, 360.0
        self.reset()

    def reset(self):
        self._rng = np.random.default_rng(self._seed)
        self.seq = 0
        self.next_capture_time_s = 0.0
        self.next_tx_time_s = 0.0
        self.prev_detected = False
        self.prev_yaw_deg = 0.0
        self.prev_pitch_deg = 0.0
        self.prev_time_s = 0.0
        self.parser = FrameParser()
        self.rx_mcu_frames = 0
        self.latest_mcu = None
        self.last_detection = None
        self.effective_camera_fps = self.nominal_camera_fps
        self.last_proc_delay_ms = self.base_delay_ms
        self.capture_frames = 0
        self.load_overrun_frames = 0

    def compute_dynamic_frame_load(self, detected, area_px=0.0):
        """Model realistic SoC frame processing time & FPS drop when target is detected / larger."""
        # Small OS/ISP scheduling jitter (~ +/-1.2 ms)
        jitter_ms = float(self._rng.uniform(-1.0, 1.5))
        if detected:
            # Extra connected-component + tracking + OSD compute grows mildly with sqrt(blob_area)
            area_scale = min(1.8, 0.75 + 0.04 * math.sqrt(max(float(area_px), 0.0)))
            proc_ms = max(2.0, self.base_delay_ms + self.detect_load_ms * area_scale + jitter_ms)
        else:
            proc_ms = max(2.0, self.base_delay_ms + jitter_ms)
        nominal_period_ms = 1000.0 / max(self.nominal_camera_fps, 5.0)
        actual_period_ms = max(nominal_period_ms, proc_ms)
        if proc_ms > nominal_period_ms:
            self.load_overrun_frames += 1
        inst_fps = 1000.0 / actual_period_ms
        # Smooth EMA for readable live FPS display
        self.effective_camera_fps = 0.75 * self.effective_camera_fps + 0.25 * inst_fps
        self.last_proc_delay_ms = proc_ms
        return proc_ms, actual_period_ms / 1000.0

    def poll_vision_frame(self, data, sim_time_s):
        """Update dynamic-rate camera capture & emit 50 Hz CMD 0x01 frame; returns (frame_bytes, proc_delay_s) or None."""
        # 1. Dynamic-rate capture + detection (non-blocking when sharing FrontCameraWindow worker!)
        if sim_time_s + 1e-9 >= self.next_capture_time_s:
            if self.external_source is not None:
                det = self.external_source() or {"detected": False, "center_px": None, "area_px": 0.0}
            else:
                packet = self.camera.sample(data)
                rgb = packet["rgb"] if packet is not None else self.camera.read(data)
                det = self.detector.detect(rgb)
            self.last_detection = det
            self.capture_frames += 1
            _, next_dt_s = self.compute_dynamic_frame_load(bool(det.get("detected")), det.get("area_px", 0.0))
            self.next_capture_time_s = float(sim_time_s) + next_dt_s

        # 2. UART TX schedule (default 50 Hz)
        if sim_time_s + 1e-9 < self.next_tx_time_s:
            return None
        while self.next_tx_time_s <= sim_time_s + 1e-9:
            self.next_tx_time_s += self.tx_dt_s

        det = self.last_detection or {}
        detected = bool(det.get("detected", False))
        # Simulate real-world false-negative frame dropout (motion blur / glare / occlusion)
        if detected and self.dropout_prob > 0.0 and self._rng.random() < self.dropout_prob:
            detected = False
        if detected and det.get("center_px") is not None:
            px, py = det["center_px"]
            if self.pixel_jitter_px > 0.0:
                px = float(px) + float(self._rng.normal(0.0, self.pixel_jitter_px))
                py = float(py) + float(self._rng.normal(0.0, self.pixel_jitter_px))
            # Real protocol convention: yaw right positive, pitch up positive
            yaw_deg = math.degrees(math.atan2(px - self.cx, self.fx))
            pitch_deg = math.degrees(math.atan2(self.cy - py, self.fy))
            dt = float(sim_time_s) - self.prev_time_s
            if self.prev_detected and dt > 1e-4:
                vyaw = (yaw_deg - self.prev_yaw_deg) / dt
                vpitch = (pitch_deg - self.prev_pitch_deg) / dt
            else:
                vyaw, vpitch = 0.0, 0.0
            self.prev_detected = True
            self.prev_yaw_deg, self.prev_pitch_deg, self.prev_time_s = yaw_deg, pitch_deg, float(sim_time_s)
            dist_m = -1.0
        else:
            yaw_deg = pitch_deg = vyaw = vpitch = 0.0
            dist_m = -1.0
            self.prev_detected = False

        self.seq = (self.seq + 1) % 256
        frame = encode_target(self.seq, detected, yaw_deg, pitch_deg, vyaw, vpitch, dist_m)
        return frame, self.last_proc_delay_ms / 1000.0

    def feed_mcu_bytes(self, raw_bytes):
        if not raw_bytes:
            return 0
        count = 0
        for cmd, seq, payload in self.parser.feed(raw_bytes):
            if cmd == CMD_MCU:
                self.latest_mcu = decode_mcu(payload)
                self.rx_mcu_frames += 1
                count += 1
        return count

    def apply_live_config(self, cfg):
        if "vision_tx_hz" in cfg:
            self.tx_hz = float(np.clip(float(cfg["vision_tx_hz"]), 5.0, 120.0))
            self.tx_dt_s = 1.0 / self.tx_hz
        if "camera_fps" in cfg:
            self.nominal_camera_fps = float(np.clip(float(cfg["camera_fps"]), 15.0, 120.0))
        if "vision_delay_ms" in cfg:
            self.base_delay_ms = float(np.clip(float(cfg["vision_delay_ms"]), 0.0, 100.0))
        if "detect_load_ms" in cfg:
            self.detect_load_ms = float(np.clip(float(cfg["detect_load_ms"]), 0.0, 60.0))


class Stm32ImuSpiReceiver:
    """Models ICM-42688-P hardware 50 Hz DLPF + SPI/DMA transfer & ISR scheduling delay into STM32."""

    def __init__(self, delay_ms=3.5, jitter_ms=0.5, dlpf_hz=50.0, seed=0):
        self.delay_ms = float(delay_ms)
        self.jitter_ms = float(jitter_ms)
        self.dlpf_hz = float(dlpf_hz)
        self.seed = int(seed)
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self._queue = deque()
        self._filt = None
        self._last_in_t = None
        self.samples_in = 0
        self.samples_delivered = 0
        self.last_effective_delay_ms = self.delay_ms

    def push(self, sim_time_s, gyro_rad_s):
        g = np.asarray(gyro_rad_s, dtype=float)
        t = float(sim_time_s)
        if self._filt is None or self.dlpf_hz <= 0.0:
            self._filt = g.copy()
        else:
            dt = max(1e-4, t - self._last_in_t) if self._last_in_t is not None else 0.005
            tau = 1.0 / (2.0 * math.pi * self.dlpf_hz)
            alpha = dt / (tau + dt)
            self._filt = self._filt + alpha * (g - self._filt)
        self._last_in_t = t
        jit = float(self.rng.uniform(-self.jitter_ms, self.jitter_ms)) if self.jitter_ms > 0.0 else 0.0
        eff_delay_ms = max(0.0, self.delay_ms + jit)
        self.last_effective_delay_ms = eff_delay_ms
        deliver_t = t + eff_delay_ms / 1000.0
        self._queue.append((deliver_t, self._filt.copy()))
        self.samples_in += 1

    def poll(self, sim_time_s):
        """Return latest IMU sample whose SPI/DMA transfer has completed by sim_time_s, else None."""
        t = float(sim_time_s)
        delivered = None
        while self._queue and self._queue[0][0] <= t + 1e-12:
            _, delivered = self._queue.popleft()
            self.samples_delivered += 1
        return delivered


class VisionMcuFlightLoop:
    """Complete closed-loop hardware-in-the-loop software twin: Nano Vision <-> UART v2 <-> STM32 <-> 330Hz Servos."""

    def __init__(self, link_config, mode="guided", seed=0, camera=None, detector=None, vision_delay_ms=12.0, external_vision_source=None):
        self.mode = mode
        self.link_config = dict(link_config)
        self.mcu = Stm32FlightController(link_config, mode=mode)
        self.imu_spi = Stm32ImuSpiReceiver(
            delay_ms=float(link_config.get("imu_delay_ms", 3.5)),
            jitter_ms=0.5,
            dlpf_hz=50.0,
            seed=int(seed) + 404,
        )
        self.downlink = SimulatedUartChannel(link_config, seed=int(seed) + 101, extra_processing_delay_ms=vision_delay_ms)
        self.uplink = SimulatedUartChannel(link_config, seed=int(seed) + 202, extra_processing_delay_ms=0.0)
        self.vision = (
            NanoVisionNode(
                camera, detector, base_delay_ms=vision_delay_ms,
                pixel_jitter_px=float(link_config.get("vision_pixel_jitter_px", 0.0)),
                dropout_prob=float(link_config.get("vision_dropout_prob", 0.0)),
                seed=int(seed) + 303,
                external_source=external_vision_source,
            )
            if ((camera is not None and detector is not None) or external_vision_source is not None) else None
        )
        self.live_effective_fps = float(link_config.get("camera_fps", 80.0))
        self.live_proc_delay_ms = float(vision_delay_ms)
        self.live_load_overruns = 0
        self.reset()

    def reset(self):
        self.mcu.reset()
        self.imu_spi.reset()
        self.downlink.reset()
        self.uplink.reset()
        if self.vision is not None:
            self.vision.reset()

    def step(self, model, data, sim_time_s, dt_s, imu_row=None):
        """Advance Nano vision, bidirectional UART v2 channels, STM32 control, and 330Hz servos.

        Returns 4-fin deflection relative to neutral (radians).
        """
        # 1. Nano vision node -> CMD 0x01 over realistic downlink UART (with dynamic target-load processing latency)
        if self.mode == "guided" and self.vision is not None:
            polled = self.vision.poll_vision_frame(data, sim_time_s)
            self.live_effective_fps = self.vision.effective_camera_fps
            self.live_proc_delay_ms = self.vision.last_proc_delay_ms
            self.live_load_overruns = self.vision.load_overrun_frames
            if polled is not None:
                frame_01, proc_delay_s = polled
                self.downlink.send(frame_01, sim_time_s, extra_delay_s=proc_delay_s)

        # 2. Deliver arrived downlink bytes to STM32 UART parser
        rx_down = self.downlink.receive(sim_time_s)
        if rx_down:
            self.mcu.feed_uart_bytes(rx_down, sim_time_s)

        # 3. Push 200 Hz IMU sample into ICM-42688-P DLPF + SPI/DMA delay receiver,
        #    and run STM32 inner/outer control when the delayed SPI sample arrives.
        if imu_row is not None:
            gyro_meas = np.array([
                imu_row["measured_gyro_x"],
                imu_row["measured_gyro_y"],
                imu_row["measured_gyro_z"],
            ], dtype=float)
            self.imu_spi.push(sim_time_s, gyro_meas)
        gyro_rx = self.imu_spi.poll(sim_time_s)
        if gyro_rx is not None:
            self.mcu.update_control(sim_time_s, gyro_rx)
            frame_02 = self.mcu.poll_telemetry_frame(sim_time_s, gyro_rx)
            if frame_02 is not None:
                self.uplink.send(frame_02, sim_time_s)

        # 4. Deliver arrived uplink bytes to Nano
        rx_up = self.uplink.receive(sim_time_s)
        if rx_up and self.vision is not None:
            self.vision.feed_mcu_bytes(rx_up)

        # 5. Step 330 Hz digital servo bank at 1 ms physics rate
        return self.mcu.step_servos(sim_time_s, dt_s)

    def telemetry(self):
        v = self.mcu.latest_vision
        return dict(
            ctrl_mode=self.mode,
            mcu_state=STATE_NAMES.get(self.mcu.state, str(self.mcu.state)),
            mcu_virtual_cmd_deg=self.mcu.last_virtual_cmd_deg.tolist(),
            mcu_fin_target_deg=self.mcu.last_fin_target_deg.tolist(),
            servo_actual_deg=self.mcu.servos.actual_deg.tolist(),
            vision_detected=bool(v["detected"]) if v is not None else False,
            vision_yaw_deg=float(v["yaw_deg"]) if v is not None else None,
            vision_pitch_deg=float(v["pitch_deg"]) if v is not None else None,
            uart_rx_valid=self.mcu.rx_valid_frames,
            uart_rx_crc_errors=self.mcu.parser.crc_errors,
            uart_dropped=self.downlink.dropped_frames,
            uart_watchdog_trips=self.mcu.watchdog_trips,
            imu_spi_delay_ms=round(self.imu_spi.last_effective_delay_ms, 2),
        )

    def summary(self):
        return dict(
            mode=self.mode,
            link_config=self.link_config,
            mcu=self.mcu.stats(),
            downlink_nano_to_stm32=self.downlink.stats(),
            uplink_stm32_to_nano=self.uplink.stats(),
            nano_rx_mcu_frames=self.vision.rx_mcu_frames if self.vision is not None else 0,
        )

    def apply_live_config(self, cfg):
        self.downlink.apply_live_config(cfg, include_extra=True)
        self.uplink.apply_live_config(cfg, include_extra=False)
        self.mcu.apply_live_config(cfg)
        if "imu_delay_ms" in cfg:
            self.imu_spi.delay_ms = float(np.clip(float(cfg["imu_delay_ms"]), 0.0, 25.0))
        if self.vision is not None:
            self.vision.apply_live_config(cfg)
        for k, v in cfg.items():
            if isinstance(v, (int, float)):
                self.link_config[k] = float(v)

    def live_snapshot(self, sim_time_s, phase="FLYING", source="ship_launch_trial"):
        v = self.mcu.latest_vision
        return dict(
            wall_time_s=time.time(),
            sim_time_s=float(sim_time_s),
            phase=phase,
            source=source,
            mode=self.mode,
            config=dict(
                camera_fps=self.vision.nominal_camera_fps if self.vision is not None else float(self.link_config.get("camera_fps", 80.0)),
                detect_load_ms=self.vision.detect_load_ms if self.vision is not None else float(self.link_config.get("detect_load_ms", 6.0)),
                vision_tx_hz=self.vision.tx_hz if self.vision is not None else float(self.link_config.get("vision_tx_hz", VISION_TX_HZ)),
                vision_delay_ms=round(self.downlink.extra_delay_s * 1000.0, 2),
                link_delay_ms=round(self.downlink.delay_s * 1000.0, 2),
                link_jitter_ms=round(self.downlink.jitter_s * 1000.0, 2),
                drop_probability=round(self.downlink.drop_prob, 4),
                corrupt_probability=round(self.downlink.corrupt_prob, 4),
                watchdog_ms=round(self.mcu.watchdog_s * 1000.0, 1),
                imu_delay_ms=round(self.imu_spi.delay_ms, 2),
                servo_pwm_hz=round(self.mcu.servos.pwm_hz, 1),
                servo_rate_deg_s=round(self.mcu.servos.rate_deg_s, 1),
                servo_lag_ms=round(self.mcu.servos.lag_s * 1000.0, 1),
                angle_limit_deg=round(self.mcu.servos.limit_deg, 1),
            ),
            nano=dict(
                nominal_camera_fps=self.vision.nominal_camera_fps if self.vision is not None else float(self.link_config.get("camera_fps", 80.0)),
                effective_camera_fps=round(self.live_effective_fps, 1),
                proc_delay_ms=round(self.live_proc_delay_ms, 1),
                load_overruns=int(self.live_load_overruns),
                tx_hz=self.vision.tx_hz if self.vision is not None else float(self.link_config.get("vision_tx_hz", VISION_TX_HZ)),
                tx_frames=self.downlink.tx_frames,
                rx_mcu_frames=self.vision.rx_mcu_frames if self.vision is not None else 0,
                detected=bool(v["detected"]) if v is not None else False,
                yaw_deg=round(float(v["yaw_deg"]), 2) if v is not None else None,
                pitch_deg=round(float(v["pitch_deg"]), 2) if v is not None else None,
            ),
            downlink=self.downlink.stats(),
            uplink=self.uplink.stats(),
            stm32=dict(
                **self.mcu.stats(),
                imu_hz=200.0,
                imu_delay_ms=round(self.imu_spi.last_effective_delay_ms, 2),
                imu_dlpf_hz=self.imu_spi.dlpf_hz,
                tx_hz=100.0,
                virtual_cmd_deg=[round(float(x), 2) for x in self.mcu.last_virtual_cmd_deg],
                fin_target_deg=[round(float(x), 2) for x in self.mcu.last_fin_target_deg],
                servo_actual_deg=[round(float(x), 2) for x in self.mcu.servos.actual_deg],
            ),
        )
