"""Exercise the fin-command link faults, then the fixed-body four-tail test."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import json
import math
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import uart_v2_frames
from servo_static_bench import UpperLink, lower_connection, run
from simulation_randomization import sample_servo_link

BASE = sample_servo_link({'servo_link': dict(json.loads((ROOT / 'simulation_randomization.json').read_text(encoding='utf-8'))['servo_link'],
                                             randomization_enabled=False)}, 0)


def fixed(**changes):
    """Fixed (non-random) link values with selected overrides."""
    return dict(BASE, **changes)


def protocol_checks(tmp):
    def session(config, seed=0):
        return lower_connection(config, seed, tmp / f'lower_{time.perf_counter_ns()}.json', 1.0)

    with session(fixed()) as stream:
        link = UpperLink(stream)
        target, actual, rtt = link.command([12, -12, 45, 0])
        assert target == [12, -12, 30, 0], target                    # clamped to the configured angle limit
        assert math.isclose(actual[0], 1.2, abs_tol=1e-6), actual    # 120 deg/s for one 10 ms step
        print("PASS clamp and speed limit")
        # Damaged frame: CRC fails on the lower side, which drops it and keeps serving.
        stream.sendall(uart_v2_frames.corrupt(uart_v2_frames.encode_servo(5, 10, [1, 0, 0, 0]), __import__('numpy').random.default_rng(1)))
        target, actual, _ = link.command([0, 0, 0, 0])
        assert target == [0, 0, 0, 0]
        print("PASS corrupted command frame rejected, link continues")
        # Repeated SEQ is ignored: the next valid command still gets its own reply.
        stream.sendall(uart_v2_frames.encode_servo(link.seq, 10, [30, 30, 30, 30]))
        target, _, _ = link.command([0, 0, 0, 0])
        assert target == [0, 0, 0, 0]
        print("PASS repeated sequence number ignored")
        # Unknown but CRC-valid command is ignored.
        stream.sendall(uart_v2_frames.encode_target(link.seq, False, 0, 0, 0, 0, -1.0))
        assert link.command([0, 0, 0, 0]) is not None
        print("PASS real CMD 0x01 vision frame ignored by the servo receiver")
    with session(fixed(link_delay_ms=20, link_jitter_ms=0)) as stream:
        _, _, rtt = UpperLink(stream).command([0, 0, 0, 0])
        assert rtt >= 38, rtt
        print(f"PASS injected delay: RTT {rtt:.1f} ms (down 20 + up 20)")
    with session(fixed(drop_probability=1.0)) as stream:
        link = UpperLink(stream)
        assert link.command([0, 0, 0, 0]) is None and link.missing_replies == 1
        print("PASS lost command/reply detected as a missing reply, nothing applied")
    with session(fixed(corrupt_probability=1.0)) as stream:
        link = UpperLink(stream)
        assert link.command([0, 0, 0, 0]) is None and link.missing_replies == 1
        print("PASS command damaged on the line: lower rejects it by CRC, upper applies nothing")
    # With every frame damaged the loss may hit either direction; both must end as "nothing applied".
    stats = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(tmp.glob('lower_*.json'))]  # names carry a nanosecond counter
    assert stats[-1]['crc_errors'] >= 1 or stats[-1]['replies_damaged'] >= 1, stats[-1]
    print("PASS lower-side statistics record the damaged frames")
    import queue
    import numpy as np
    replies = queue.Queue()

    class FakeSocket:
        def sendall(self, frame):
            pass

        def recv(self, _):
            return replies.get()

    rng = np.random.default_rng(3)
    replies.put(uart_v2_frames.corrupt(uart_v2_frames.encode_servo_ack(1, [1, 0, 0, 0], [0, 0, 0, 0]), rng))
    replies.put(uart_v2_frames.encode_servo_ack(1, [1, 0, 0, 0], [0, 0, 0, 0]))
    link = UpperLink(FakeSocket())
    assert link.command([1, 0, 0, 0]) is not None and link.parser.crc_errors == 1
    print("PASS damaged reply rejected by CRC on the upper side, intact reply applied")
    with session(fixed(watchdog_ms=60, servo_rate_deg_s=60)) as stream:
        link = UpperLink(stream)
        link.command([12, 0, 0, 0])
        time.sleep(0.25)                                              # no valid command for longer than the watchdog
        _, actual, _ = link.command([0, 0, 0, 0])
        assert actual[0] < 12, actual                                  # already recentring when the next command lands
        print("PASS watchdog recentres the servos after silence")


if __name__ == "__main__":
    out = ROOT / "runs" / "servo_link_checks"
    out.mkdir(parents=True, exist_ok=True)
    protocol_checks(out)
    run(out=out / f"static_{time.strftime('%H%M%S')}")
