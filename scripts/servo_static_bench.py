"""Fixed-body, four-tail link demonstration with the real serial frame format.

Upper side (this process) -> real-format frames over local TCP -> lower side
(virtual_servo_lower.py: clamp, speed limit, watchdog) -> MuJoCo hinges, with a
first-order servo response lag. Every limit, delay and fault rate is drawn from
simulation_randomization.json `servo_link` for this run and shown on screen.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from dart_base_scene import patch_dart_xml
from flight_aerodynamics import FINS
from simulation_randomization import settings as random_settings, resolve_seed, sample_servo_link
from uart_v2_frames import FrameParser, encode_servo, decode_servo_ack, CMD_SERVO_ACK
from virtual_servo_lower import HOST

ROOT = _REPO_ROOT
TICK_S = 0.01


def static_model():
    root = ET.fromstring(patch_dart_xml())
    body = root.find(".//body[@name='base_link']")
    for joint in list(body.findall("freejoint")):
        body.remove(joint)
    for keyframe in root.findall("keyframe"):
        root.remove(keyframe)
    # Bench isolates hinge motion from contact forces and gravity.
    for geom in root.iter("geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
    root.find("option").set("gravity", "0 0 0")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model


@contextlib.contextmanager
def lower_connection(config, seed, stats_path, timeout_s):
    process = subprocess.Popen(
        [sys.executable, "-B", str(ROOT / "sim" / "virtual_servo_lower.py"),
         "--config", json.dumps(config), "--seed", str(seed), "--port", "0", "--stats", str(stats_path)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    ready = queue.Queue()
    lines = []

    def consume_output():
        for line in process.stdout:
            lines.append(line.strip())
            if line.startswith("SERVO_LOWER_READY "):
                ready.put(line.strip())
    reader = threading.Thread(target=consume_output, daemon=True)
    reader.start()
    try:
        try:
            line = ready.get(timeout=10)
        except queue.Empty:
            raise RuntimeError(f"lower process failed to become ready, rc={process.poll()}")
        port = int(line.rsplit(":", 1)[1])
        with socket.create_connection((HOST, port), timeout=2) as connection:
            connection.settimeout(timeout_s)
            print(f"UPPER PID {os.getpid()} -> LOWER PID {process.pid} TCP {port}", flush=True)
            yield connection
    finally:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        reader.join(timeout=1)
        process.stdout.close()
        for line in lines:
            if line.startswith("SERVO_LOWER_STATS"):
                print(line, flush=True)


class UpperLink:
    """Sends fin commands as frames; applies a reply only when it is intact and current."""

    def __init__(self, connection):
        self.socket, self.parser, self.seq = connection, FrameParser(), 0
        self.stale_replies = self.missing_replies = 0

    def command(self, deflection_deg):
        """Returns (target_deg, actual_deg, rtt_ms) or None when no valid reply arrived in time."""
        self.seq = (self.seq + 1) % 256
        frame = encode_servo(self.seq, TICK_S * 1000, deflection_deg)
        started = time.perf_counter()
        self.socket.sendall(frame)
        pending = b''
        while True:
            for cmd, seq, payload in self.parser.feed(pending):
                if cmd != CMD_SERVO_ACK:
                    continue
                reply = decode_servo_ack(payload)
                if reply['ack'] != self.seq:
                    self.stale_replies += 1       # late reply to an earlier command: never applied
                    continue
                return reply['target_deg'], reply['actual_deg'], (time.perf_counter() - started) * 1000
            try:
                pending = self.socket.recv(4096)
            except socket.timeout:
                self.missing_replies += 1
                return None
            if not pending:
                raise RuntimeError("lower side closed the connection")


def motion_targets(limit_deg):
    angle = min(12.0, limit_deg)
    yield "neutral", np.zeros(4)
    for index, name in enumerate(FINS):
        for sign in (1, -1):
            values = np.zeros(4)
            values[index] = sign * angle
            yield f"{name} {sign*angle:+.0f} deg", values
        yield f"{name} return", np.zeros(4)
    yield "combined", np.array([12, -12, 12, -12], dtype=float) * (angle / 12)
    yield "final neutral", np.zeros(4)


def panel(config):
    """On-screen table: each link parameter, its range and the value drawn for this run."""
    labels, values = ['SERVO LINK  (ranges: simulation_randomization.json)', 'randomized'], []
    values += ['P: hide/show', 'yes' if config['randomization_enabled'] else 'no (fixed values)']
    for key, spec in config['ranges'].items():
        lo, hi = spec['range']
        labels.append(f'{key} [{lo:g},{hi:g}] {spec["unit"]}')
        values.append(f'{config[key]:.3f}')
    return '\n'.join(labels), '\n'.join(values)


def run(viewer=False, seed=None, delay_ms=None, out=None):
    config = random_settings(None)
    seed = resolve_seed(seed, config)
    link = sample_servo_link(config, seed)
    if delay_ms is not None:  # command-line override: fixed delay, everything else as sampled
        link['link_delay_ms'], link['link_jitter_ms'] = float(delay_ms), 0.0
    margin = 2 * (link['link_delay_ms'] + link['link_jitter_ms']) + 60
    model = static_model()
    data = mujoco.MjData(model)
    actuators = [model.actuator(name + "_joint_position").id for name in FINS]
    addresses = [model.jnt_qposadr[model.joint(name + "_joint").id] for name in FINS]
    out = Path(out) if out else ROOT / "runs" / ("servo_static_" + uuid.uuid4().hex[:10])
    out.mkdir(parents=True, exist_ok=True)
    results, counts = [], dict(ticks=0, no_reply=0, stale_replies=0)
    labels, values = panel(link)
    print(labels + '\n' + values, flush=True)
    context = contextlib.nullcontext(None)
    if viewer:
        from mujoco import viewer as viewer_module
        context = viewer_module.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
    applied = np.zeros(4)  # hinge command after the first-order servo response
    last_text = 0.0
    with lower_connection(link, seed + 1, out / "lower_stats.txt", margin / 1000) as stream, \
            context as window, (out / "messages.jsonl").open("w") as log:
        if window:
            window.cam.lookat[:] = model.body_pos[model.body("base_link").id]
            window.cam.distance = 0.45
            window.cam.elevation = -25
            window.opt.geomgroup[:] = 0
            window.opt.geomgroup[2] = 1
            window.opt.sitegroup[:] = 0
        upper = UpperLink(stream)
        tau = max(link['servo_lag_ms'], 1e-3) / 1000.0
        for label, targets in motion_targets(link['angle_limit_deg']):
            for tick in range(100):
                if window and not window.is_running():
                    raise RuntimeError("static test window closed before completion")
                wall = time.perf_counter()
                reply = upper.command(targets.tolist())
                counts['ticks'] += 1
                if reply is None:
                    counts['no_reply'] += 1       # hold the last applied command; never reuse an old reply
                else:
                    _, actual, rtt = reply
                    log.write(json.dumps(dict(seq=upper.seq, target_deg=np.asarray(targets, dtype=float).tolist(),
                                              lower_target_deg=reply[0], lower_actual_deg=actual, rtt_ms=rtt, phase=label)) + "\n")
                    # Servo response: first-order approach to the angle reported by the lower side.
                    applied += (np.asarray(actual) - applied) * min(1.0, TICK_S / tau)
                    data.ctrl[actuators] = np.radians(applied)
                for _ in range(round(TICK_S / model.opt.timestep)):
                    mujoco.mj_step(model, data)
                measured = data.qpos[addresses].copy()
                if not np.isfinite(measured).all() or any(w.number for w in data.warning):
                    raise RuntimeError("MuJoCo state invalid or warning present")
                if window:
                    window.sync()  # same usage as the flight trial: sync every tick, texts at most 10 Hz
                    if time.perf_counter() - last_text >= 0.1:
                        last_text = time.perf_counter()
                        with window.lock():
                            window.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT, labels, values),
                                              (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                                               'phase | ticks without reply | stale replies dropped', f'{label} | {counts["no_reply"]} | {upper.stale_replies}')])
                    time.sleep(max(0, TICK_S - (time.perf_counter() - wall)))
            error = np.max(np.abs(np.degrees(measured) - np.asarray(targets, dtype=float)))
            if error > 0.5:
                raise RuntimeError(f"{label}: joint error {error:.3f} deg")
            results.append(dict(phase=label, measured_deg=np.degrees(measured).tolist(), error_deg=float(error)))
            print(f"PASS {label}: measured {np.round(np.degrees(measured), 2)} deg", flush=True)
        counts['stale_replies'] = upper.stale_replies
    report = dict(status="passed", seed=seed, servo_link=link, ticks=counts['ticks'], upper_counts=counts,
                  phases=results, model="fixed base_link, gravity zero, contacts off",
                  protocol="real A5 5A frames with CRC16; fin commands are the simulation-only CMD 0x03 extension",
                  angle_reference="deflection from the exported CAD joint zero, degrees")
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PASS protocol and four-tail static motion. Report: {out}", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--delay-ms", type=float, default=None, help="fixed link delay override (no jitter)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.delay_ms is not None and (not math.isfinite(args.delay_ms) or not 0 <= args.delay_ms < 100):
        parser.error("--delay-ms must be within 0..100")
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # run the cleanup that stops the lower-side process
    run(args.viewer, args.seed, args.delay_ms, args.out)
