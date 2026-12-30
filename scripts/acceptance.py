#!/usr/bin/env python3
"""Run the full desktop acceptance sequence and write one log directory per run.

Every step is a child process of this interpreter:

1. ``capture``        - build the scene, step physics, render both cameras, write frames;
2. ``replay``         - offline check of the frames against the manifest;
3. ``replay_render``  - the same check plus a pixel comparison against a fresh render;
4. ``missing_record`` - a manifest record removed, must be reported as incomplete;
5. ``missing_image``  - one frame file removed, must be reported as incomplete;
6. ``hash_mismatch``  - one frame altered on disk, must be reported as a mismatch;
7. ``link``           - bench_link.py with ack, silence/timeout and refused connection.

A run owns a brand new directory. ``--work`` is refused when the path already
exists, the default name is timestamped (with a numeric suffix) so short
successive runs never collide, and the three broken samples are only ever
written into copies created inside this run. When ``capture`` fails, the
dependent steps are marked ``NOT RUN`` and the summary is still written.

Exit codes: 0 every step passed, 1 a step failed or could not be executed,
2 invalid arguments or an existing work directory.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import time

import png_io

ROOT = str(_REPO_ROOT)
RUNS_ROOT = os.path.join(ROOT, "runs")
PYTHON = sys.executable
CAPTURE_SCRIPT = os.path.join(ROOT, "sim", "mujoco_desktop_scene.py")
REPLAY_SCRIPT = os.path.join(ROOT, "replay_check.py")
LINK_SCRIPT = os.path.join(ROOT, "bench_link_check.py")

# The broken-sample cases below drop frame 0/fixed, remove frame 1/fixed and
# alter frame 3/turntable, so a capture must contain at least four frames.
MIN_FRAMES = 4
EXPECT = {
    "capture": 0,
    "replay": 0,
    "replay_render": 0,
    "missing_record": 2,
    "missing_image": 2,
    "hash_mismatch": 1,
    "link": 0,
}
CAPTURE_DEPENDENT = ("replay", "replay_render", "missing_record", "missing_image", "hash_mismatch")
VICTIM_RECORD_IMAGE = "frames/0000_fixed.png"
VICTIM_MISSING_IMAGE = "frames/0001_fixed.png"
VICTIM_ALTERED_IMAGE = "frames/0003_turntable.png"


def unique_run_dir(prefix):
    """Create and return a fresh ``runs/<prefix>_<timestamp>`` directory."""
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = os.path.join(RUNS_ROOT, f"{prefix}_{stamp}")
    suffix = 0
    while True:
        try:
            os.makedirs(candidate, exist_ok=False)
            return candidate
        except FileExistsError:
            suffix += 1
            candidate = os.path.join(RUNS_ROOT, f"{prefix}_{stamp}_{suffix:02d}")


def run_step(name, command, log_dir):
    started = time.time()
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    elapsed = time.time() - started
    output = (process.stdout or "") + (process.stderr or "")
    log_path = os.path.join(log_dir, f"{name}.log")
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(command)}\n\n{output}")
    return process.returncode, output, elapsed, log_path


def first_problem(output):
    """Return the first line that looks like the failure, for the summary."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        if line.startswith("[FAIL]") or line.startswith("Traceback") or "Error:" in line:
            return line[:240]
    return lines[-1][:240] if lines else "no output"


def copy_run(source, destination):
    """Copy a capture directory into a path that must not exist yet."""
    if os.path.exists(destination):
        raise FileExistsError(f"refusing to overwrite {destination}")
    shutil.copytree(source, destination)


def drop_manifest_record(case_dir, frame_id, camera):
    """Remove one record from a copied manifest; return the image path it named."""
    manifest = os.path.join(case_dir, "manifest.jsonl")
    with open(manifest, "r", encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]
    kept = []
    dropped = None
    for line in lines:
        entry = json.loads(line)
        if dropped is None and entry["frame_id"] == frame_id and entry["camera"] == camera:
            dropped = entry["image"]
            continue
        kept.append(line)
    with open(manifest, "w", encoding="utf-8") as handle:
        handle.writelines(kept)
    return dropped, len(lines), len(kept)


def write_summary(work, environment, rows):
    steps = [row for row in rows if row["status"] in ("PASS", "FAIL", "NOT RUN")]
    passed = sum(1 for row in steps if row["status"] == "PASS")
    failures = [row for row in steps if row["status"] != "PASS"]
    first_failure = failures[0]["step"] if failures else None
    summary = {
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": environment,
        "work_dir": work,
        "steps": rows,
        "passed": passed,
        "total": len(steps),
        "first_failure": first_failure,
    }
    with open(os.path.join(work, "acceptance.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    with open(os.path.join(work, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("# 验收执行摘要\n\n")
        handle.write(f"- 生成时间：{summary['generated_at']}\n")
        handle.write(f"- 工作目录：`{work}`\n")
        handle.write(f"- 解释器：`{environment['interpreter']}`\n")
        handle.write(f"- 虚拟环境：`{environment['venv']}`\n")
        handle.write(f"- MuJoCo：{environment['mujoco']}\n")
        handle.write(f"- Python：{environment['python']}\n")
        handle.write(f"- 平台：`{environment['platform']}`\n")
        handle.write(f"- 首个失败步骤：{first_failure or '无'}\n\n")
        handle.write("| 步骤 | 结果 | 耗时(s) | 说明 |\n|---|---|---|---|\n")
        for row in rows:
            handle.write(f"| {row['step']} | {row['status']} | {row['seconds']} | {row['detail']} |\n")
        skipped = [row["step"] for row in steps if row["status"] == "NOT RUN"]
        if skipped:
            handle.write(f"\n未执行（依赖采集）：{', '.join(skipped)}。\n")
        handle.write(f"\n合计：{passed}/{len(steps)} 通过。\n")

    print(f"summary: {passed}/{len(steps)} steps passed -> {work}")
    if first_failure:
        failed = failures[0]
        print(f"first failure: {failed['step']} -- {failed['detail']}")
        print(f"failed or skipped steps: {', '.join(row['step'] for row in failures)}")
        return 1
    if not steps:
        print("no steps were executed")
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", default=None,
                        help="output directory for this run. A relative path is resolved against the current "
                             "working directory and the path must not exist yet. Omitted: a new timestamped "
                             f"directory under {RUNS_ROOT} is created and printed.")
    parser.add_argument("--frames", type=int, default=12,
                        help=f"frames per camera for the capture step (at least {MIN_FRAMES})")
    args = parser.parse_args(argv)

    if args.frames < MIN_FRAMES:
        parser.error(f"--frames must be at least {MIN_FRAMES}; the broken-sample cases need "
                     f"{VICTIM_RECORD_IMAGE}, {VICTIM_MISSING_IMAGE} and {VICTIM_ALTERED_IMAGE}")

    if args.work is None:
        work = unique_run_dir("acceptance")
    else:
        work = os.path.abspath(args.work)
        if os.path.exists(work):
            print(f"work directory already exists: {work}", file=sys.stderr)
            print("refusing to reuse an existing directory; pass a new --work path", file=sys.stderr)
            return 2
        try:
            os.makedirs(work, exist_ok=False)
        except OSError as exc:
            print(f"cannot create work directory {work}: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2

    log_dir = os.path.join(work, "logs")
    os.makedirs(log_dir, exist_ok=False)
    print(f"work dir: {work}")

    rows = []

    def record(name, status, detail, seconds):
        rows.append({"step": name, "status": status, "detail": detail, "seconds": round(seconds, 2)})
        print(f"[{status}] {name} ({seconds:.1f}s): {detail}")

    environment = {
        "interpreter": PYTHON,
        "venv": sys.prefix,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "mujoco": "unknown",
        "work_dir": work,
        "frames": args.frames,
    }
    try:
        import mujoco

        environment["mujoco"] = mujoco.__version__
        print(f"interpreter {PYTHON}\nvenv        {sys.prefix}")
        print(f"mujoco      {mujoco.__version__}  python {platform.python_version()}  {platform.platform()}")
        record("environment", "INFO", f"mujoco {mujoco.__version__} in {sys.prefix}", 0.0)
    except Exception as exc:  # e.g. an unusable MUJOCO_GL setting
        environment["mujoco"] = f"unavailable: {type(exc).__name__}: {exc}"
        print(f"mujoco      unavailable: {type(exc).__name__}: {exc}")
        record("environment", "WARN", f"mujoco import failed: {type(exc).__name__}: {exc}", 0.0)

    capture_dir = os.path.join(work, "capture")
    capture_ok = False
    try:
        code, output, seconds, log = run_step(
            "capture",
            [PYTHON, "-B", CAPTURE_SCRIPT, "--out", capture_dir, "--frames", str(args.frames)],
            log_dir,
        )
        capture_ok = code == EXPECT["capture"]
        if capture_ok:
            record("capture", "PASS", f"exit 0, frames in {capture_dir}, log {log}", seconds)
        else:
            record("capture", "FAIL",
                   f"exit {code} (expected {EXPECT['capture']}); first problem: {first_problem(output)}; log {log}",
                   seconds)

        if not capture_ok:
            for name in CAPTURE_DEPENDENT:
                record(name, "NOT RUN", "capture failed, this step was not executed", 0.0)
        else:
            for name, extra in (("replay", []), ("replay_render", ["--verify-render"])):
                code, output, seconds, log = run_step(
                    name,
                    [PYTHON, "-B", REPLAY_SCRIPT, capture_dir,
                     "--json", os.path.join(log_dir, f"{name}.json")] + extra,
                    log_dir,
                )
                ok = code == EXPECT[name]
                detail = f"exit {code} (expected {EXPECT[name]}), log {log}"
                if not ok:
                    detail += f"; first problem: {first_problem(output)}"
                record(name, "PASS" if ok else "FAIL", detail, seconds)

            cases = os.path.join(work, "cases")
            os.makedirs(cases, exist_ok=False)

            # (a) one camera record removed from the manifest of a fresh copy
            case_dir = os.path.join(cases, "missing_record")
            copy_run(capture_dir, case_dir)
            dropped, before, after = drop_manifest_record(case_dir, 0, "fixed")
            if dropped != VICTIM_RECORD_IMAGE:
                record("missing_record", "FAIL",
                       f"expected to drop {VICTIM_RECORD_IMAGE}, manifest had {dropped!r}", 0.0)
            else:
                code, output, seconds, log = run_step(
                    "missing_record", [PYTHON, "-B", REPLAY_SCRIPT, case_dir], log_dir)
                signals = {
                    f"exit {EXPECT['missing_record']}": code == EXPECT["missing_record"],
                    "camera_coverage 0:fixed": "[MISSING] camera_coverage" in output and "0:fixed" in output,
                    "fixed_camera_records": "[MISSING] fixed_camera_records" in output,
                }
                record("missing_record", "PASS" if all(signals.values()) else "FAIL",
                       f"dropped {dropped} ({before}->{after} records); signals: {signals}; log {log}", seconds)

            # (b) one frame file removed from a fresh copy
            case_dir = os.path.join(cases, "missing_image")
            copy_run(capture_dir, case_dir)
            victim = os.path.join(case_dir, VICTIM_MISSING_IMAGE)
            if not os.path.isfile(victim):
                record("missing_image", "FAIL", f"{VICTIM_MISSING_IMAGE} not present in the capture copy", 0.0)
            else:
                os.remove(victim)
                code, output, seconds, log = run_step(
                    "missing_image", [PYTHON, "-B", REPLAY_SCRIPT, case_dir], log_dir)
                signals = {
                    f"exit {EXPECT['missing_image']}": code == EXPECT["missing_image"],
                    "image_files MISSING": "[MISSING] image_files" in output,
                    "removed file named": VICTIM_MISSING_IMAGE in output,
                    "hash not blamed": "[FAIL] image_hash" not in output,
                }
                record("missing_image", "PASS" if all(signals.values()) else "FAIL",
                       f"removed {VICTIM_MISSING_IMAGE}; signals: {signals}; log {log}", seconds)

            # (c) one frame re-encoded with a changed pixel in a fresh copy
            case_dir = os.path.join(cases, "hash_mismatch")
            copy_run(capture_dir, case_dir)
            victim = os.path.join(case_dir, VICTIM_ALTERED_IMAGE)
            if not os.path.isfile(victim):
                record("hash_mismatch", "FAIL", f"{VICTIM_ALTERED_IMAGE} not present in the capture copy", 0.0)
            else:
                altered = png_io.read_png(victim).copy()
                altered[0, 0] = 255 - altered[0, 0]
                png_io.write_png(victim, altered)
                code, output, seconds, log = run_step(
                    "hash_mismatch", [PYTHON, "-B", REPLAY_SCRIPT, case_dir], log_dir)
                signals = {
                    f"exit {EXPECT['hash_mismatch']}": code == EXPECT["hash_mismatch"],
                    "image_hash FAIL": "[FAIL] image_hash" in output,
                    "altered file named": VICTIM_ALTERED_IMAGE in output,
                    "not reported as missing": "[MISSING]" not in output,
                }
                record("hash_mismatch", "PASS" if all(signals.values()) else "FAIL",
                       f"altered {VICTIM_ALTERED_IMAGE}; signals: {signals}; log {log}", seconds)

        # The synthetic link bench does not depend on the capture.
        code, output, seconds, log = run_step(
            "link", [PYTHON, "-B", LINK_SCRIPT, "--json", os.path.join(log_dir, "link.json")], log_dir)
        ok = code == EXPECT["link"]
        detail = f"exit {code} (expected {EXPECT['link']}), log {log}"
        if not ok:
            detail += f"; first problem: {first_problem(output)}"
        record("link", "PASS" if ok else "FAIL", detail, seconds)
    except Exception as exc:  # keep the summary even if a step could not be prepared
        record("internal_error", "FAIL", f"{type(exc).__name__}: {exc}", 0.0)
    finally:
        exit_code = write_summary(work, environment, rows)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
