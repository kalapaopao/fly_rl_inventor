#!/usr/bin/env python3
"""Exercise bench_link.py: normal acknowledgement, missing acknowledgement, no listener.

Each case starts its own lower side on a free local port so repeated runs do not
collide. Expected results:

* ``ack``     - upper prints ``ACK 7`` and exits 0;
* ``silence`` - lower accepts the request but never replies, upper prints
  ``TIMEOUT`` and exits 2;
* ``refused`` - nothing is listening, upper prints ``ERROR`` and exits 1.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

# Standalone tool: preserve project imports after directory organization.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_PROJECT_ROOT / "tools" / "model"))
_sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
import os
import socket
import subprocess
import sys

SCRIPT = os.path.join(str(_PROJECT_ROOT), "bench_link.py")
PYTHON = sys.executable


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def start_lower(port, silence=False, timeout=20):
    command = [PYTHON, "-B", SCRIPT, "lower", "--port", str(port)]
    if silence:
        command.append("--silence")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = process.stdout.readline().strip()
    if not line.startswith("READY"):
        process.kill()
        raise RuntimeError(f"lower side did not report READY, got {line!r}")
    return process


def run_upper(port, timeout=20):
    return subprocess.run(
        [PYTHON, "-B", SCRIPT, "upper", "--port", str(port)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def finish(process, timeout=15):
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        return None


def case_ack(recorder):
    port = free_port()
    lower = start_lower(port)
    try:
        upper = run_upper(port)
    finally:
        lower_code = finish(lower)
    ok = upper.returncode == 0 and upper.stdout.strip() == "ACK 7" and lower_code == 0
    recorder("ack", ok,
             f"upper rc={upper.returncode} stdout={upper.stdout.strip()!r} stderr={upper.stderr.strip()!r} "
             f"lower rc={lower_code}")


def case_silence(recorder):
    port = free_port()
    lower = start_lower(port, silence=True)
    try:
        upper = run_upper(port)
    finally:
        lower_code = finish(lower)
    # The lower side may finish first (its own 2 s receive timeout) and exit 2;
    # the contract under test is the upper side's TIMEOUT/2.
    ok = upper.returncode == 2 and upper.stderr.strip() == "TIMEOUT" and lower_code in (0, 2)
    recorder("silence", ok,
             f"upper rc={upper.returncode} stderr={upper.stderr.strip()!r} lower rc={lower_code}")


def case_refused(recorder):
    port = free_port()
    upper = run_upper(port)
    ok = upper.returncode == 1 and upper.stderr.strip().startswith("ERROR")
    recorder("refused", ok, f"upper rc={upper.returncode} stderr={upper.stderr.strip()!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", help="write the case results as JSON to this path")
    args = parser.parse_args(argv)
    if not os.path.isfile(SCRIPT):
        print(f"[FAIL] missing script: {SCRIPT}")
        return 1

    rows = []

    def recorder(name, ok, detail):
        rows.append({"case": name, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    print(f"python {sys.version.split()[0]}  script {SCRIPT}")
    for runner in (case_ack, case_silence, case_refused):
        try:
            runner(recorder)
        except Exception as exc:  # keep going and report the failure
            recorder(runner.__name__, False, f"{type(exc).__name__}: {exc}")

    passed = sum(1 for row in rows if row["ok"])
    print(f"summary: {passed}/{len(rows)} cases passed")
    if args.json:
        import json

        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"python": sys.version, "cases": rows}, handle, indent=2)
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
