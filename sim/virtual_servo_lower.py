"""Host-side STM32/servo stand-in for software-only simulation.

Transport is the real serial frame format (uart_v2_frames.py): A5 5A | LEN | SEQ | CMD |
payload | CRC16. Fin deflections arrive as the simulation-only CMD 0x03 extension, because
the real Nano <-> STM32 protocol carries no fin command.

Receiver behaviour follows the real parser's documented rules instead of dropping the
connection: a frame with a bad CRC or unknown command is discarded and counting continues;
the last valid command stays in effect. Repeated SEQ is ignored. When no valid command
arrives for `watchdog_ms`, the servos return to neutral (the protocol's own "stop and
recentre" guidance). Every limit comes from simulation_randomization.json `servo_link`.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import json
import math
import signal
import socket
import sys
import time
import numpy as np

from uart_v2_frames import FrameParser, CMD_SERVO, decode_servo, encode_servo_ack, corrupt

CHANNELS = 4
HOST = "127.0.0.1"
PORT = 18766


class VirtualServoBank:
    """Four independent position servos: angle clamp, speed limit, watchdog recentre."""

    def __init__(self, config, initial=None):
        self.limit = float(config['angle_limit_deg'])
        self.rate = float(config['servo_rate_deg_s'])
        self.position = list([0.0] * CHANNELS if initial is None else initial)  # degrees from neutral
        self.target = self.position.copy()
        self.watchdog_trips = 0

    def accept(self, seq, deflection_deg, dt_ms):
        self.target = [max(-self.limit, min(self.limit, float(a))) for a in deflection_deg]
        return self.step(dt_ms)

    def recentre(self):
        """Watchdog: no valid command for watchdog_ms -> command neutral, keep moving at servo speed."""
        self.target = [0.0] * CHANNELS
        self.watchdog_trips += 1

    def step(self, dt_ms):
        max_step = self.rate * dt_ms / 1000.0
        for index, target in enumerate(self.target):
            delta = target - self.position[index]
            self.position[index] += max(-max_step, min(max_step, delta))
        return self.position.copy()


def serve_connection(connection, config, rng):
    """Serve one upper-side connection with the sampled link faults applied in both directions."""
    down = config['drop_probability']
    damage = config['corrupt_probability']
    delay, jitter = config['link_delay_ms'] / 1000.0, config['link_jitter_ms'] / 1000.0
    bank = VirtualServoBank(config)
    parser = FrameParser()
    stats = dict(received=0, crc_errors=0, dropped=0, downlink_damaged=0, duplicate_seq=0, unknown_cmd=0,
                 replies_dropped=0, replies_damaged=0, watchdog_trips=0)
    last_seq = -1
    last_valid = time.perf_counter()
    connection.settimeout(0.02)
    while True:
        if time.perf_counter() - last_valid > config['watchdog_ms'] / 1000.0 and bank.target != [0.0] * CHANNELS:
            bank.recentre()
        try:
            chunk = connection.recv(4096)
        except socket.timeout:
            continue
        except OSError:
            break
        if not chunk:
            break
        if damage and rng.random() < damage and len(chunk) >= 3:
            chunk = corrupt(chunk, rng)           # line error on the way down: CRC rejects it
            stats['downlink_damaged'] += 1
        for cmd, seq, payload in parser.feed(chunk):
            stats['received'] += 1
            stats['crc_errors'] = parser.crc_errors
            if cmd != CMD_SERVO:
                stats['unknown_cmd'] += 1          # CRC was valid: ignore, keep serving
                continue
            if seq == last_seq:
                stats['duplicate_seq'] += 1
                continue
            if rng.random() < down:               # frame lost on the way down
                stats['dropped'] += 1
                continue
            time.sleep(max(0.0, delay + rng.uniform(-jitter, jitter)))
            message = decode_servo(payload)
            actual = bank.accept(seq, message['deflection_deg'], message['dt_ms'])
            last_seq, last_valid = seq, time.perf_counter()
            reply = encode_servo_ack(seq, bank.target, actual)
            if rng.random() < down:               # reply lost on the way up
                stats['replies_dropped'] += 1
                continue
            if rng.random() < damage:             # reply hits a line error; the upper side must reject it
                stats['replies_damaged'] += 1
                reply = corrupt(reply, rng)
            time.sleep(max(0.0, delay + rng.uniform(-jitter, jitter)))  # reply travels back over the same link
            connection.sendall(reply)
        stats['crc_errors'] = parser.crc_errors   # includes frames damaged before a valid one arrived
    stats['watchdog_trips'] = bank.watchdog_trips
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="sampled servo_link values as JSON text")
    parser.add_argument("--seed", type=int, default=0, help="stream position of the link fault generator")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--stats", default=None, help="write the receiver statistics here when the session ends")
    args = parser.parse_args()
    config = json.loads(args.config)
    rng = np.random.default_rng(args.seed)
    stats = None
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # let the session statistics be written
    try:
        with socket.create_server((HOST, args.port), backlog=1) as server:
            print(f"SERVO_LOWER_READY {HOST}:{server.getsockname()[1]}", flush=True)
            while True:
                connection, address = server.accept()
                print(f"CONNECTED {address[0]}:{address[1]}", flush=True)
                with connection:
                    stats = serve_connection(connection, config, rng)
                print("SERVO_LOWER_STATS " + json.dumps(stats), flush=True)
                if args.stats:
                    with open(args.stats, "w", encoding="utf-8") as handle:
                        json.dump(stats, handle)
    finally:
        if args.stats and stats is not None:
            with open(args.stats, "w", encoding="utf-8") as handle:
                json.dump(stats, handle)


if __name__ == "__main__":
    main()
