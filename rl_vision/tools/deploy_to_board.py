#!/usr/bin/env python3
"""Deploy unified greenTarget-style RL camera bundle + exported RL policy (.rlp)
+ boot auto-start service (/etc/init.d/S99rl_vision) to LicheeRV Nano.
"""

from __future__ import annotations

import argparse
import threading
import time
import urllib.request
from pathlib import Path

import paramiko


def main() -> int:
    ap = argparse.ArgumentParser(description="Deploy & verify rl_vision unified camera on LicheeRV Nano")
    ap.add_argument("--host", default="10.56.73.1")
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default="root")
    ap.add_argument("--remote-dir", default="/root/rl_vision_deploy")
    ap.add_argument("--root", default="rl_vision")
    ap.add_argument("--install-autostart", action="store_true",
                    help="Install /etc/init.d/S99rl_vision for power-on auto-start")
    ap.add_argument("--start-autostart", action="store_true",
                    help="Start /etc/init.d/S99rl_vision after deployment")
    ap.add_argument("--live-camera-sec", type=int, default=0,
                    help="If >0, run sh start.sh --recording <sec> and verify HTTP :8081 snapshot + AVI")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    bin_files = [
        (root / "build_riscv" / "camera", "camera", True),
        (root / "build_riscv" / "pty_stm32_sim", "pty_stm32_sim", True),
        (root / "build_riscv" / "test_rl_vision", "test_rl_vision", True),
        (root / "build_riscv" / "rl_policy_comm_verify", "rl_policy_comm_verify", True),
        (root / "models" / "rm2027_base.rlp", "rm2027_base.rlp", False),
        (root / "models" / "rm2027_base_parity.bin", "rm2027_base_parity.bin", False),
        (root / "models" / "rm2027_outpost.rlp", "rm2027_outpost.rlp", False),
        (root / "models" / "rm2027_outpost_parity.bin", "rm2027_outpost_parity.bin", False),
        (root / "models" / "best_hier_v3.rlp", "best_hier_v3.rlp", False),
        (root / "models" / "best_hier_v3_parity.bin", "best_hier_v3_parity.bin", False),
    ]
    text_files = [
        (root / "board_app" / "config.yaml", "config.yaml", False),
        (root / "board_app" / "config_boot.yaml", "config_boot.yaml", False),
        (root / "board_app" / "start.sh", "start.sh", True),
        (root / "board_app" / "stop.sh", "stop.sh", True),
        (root / "board_app" / "S99rl_vision", "S99rl_vision", True),
    ]

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print(f"[deploy] Connecting to {args.user}@{args.host} ...")
    ssh.connect(args.host, username=args.user, password=args.password, timeout=10)

    def run_cmd(cmd: str) -> int:
        print(f"\n$ {cmd}")
        _, stdout, stderr = ssh.exec_command(cmd, timeout=120)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        rc = stdout.channel.recv_exit_status()
        if out:
            print(out, end="")
        if err:
            print(err, end="")
        return rc

    # Stop any running camera instance first so binary upload never hits ETXTBSY
    run_cmd(f"if [ -f {args.remote_dir}/stop.sh ]; then sh {args.remote_dir}/stop.sh; fi")
    run_cmd(f"mkdir -p {args.remote_dir}")

    sftp = ssh.open_sftp()
    for src, name, is_exec in bin_files:
        if not src.exists():
            continue
        dst = f"{args.remote_dir}/{name}"
        print(f"[deploy] Uploading {name} ({src.stat().st_size // 1024} KB) -> {dst}")
        sftp.put(str(src), dst)
        if is_exec:
            sftp.chmod(dst, 0o755)
    for src, name, is_exec in text_files:
        if not src.exists():
            continue
        dst = f"{args.remote_dir}/{name}"
        raw = src.read_bytes().replace(b"\r\n", b"\n")
        if name == "S99rl_vision" and args.remote_dir != "/root/rl_vision_deploy":
            raw = raw.replace(b"ROOT=/root/rl_vision_deploy", f"ROOT={args.remote_dir}".encode("utf-8"))
        with sftp.open(dst, "wb") as rf:
            rf.write(raw)
        sftp.chmod(dst, 0o755 if is_exec else 0o644)
        print(f"[deploy] Uploading {name} (LF normalized) -> {dst}")
        if name == "S99rl_vision" and args.install_autostart:
            init_dst = "/etc/init.d/S99rl_vision"
            with sftp.open(init_dst, "wb") as rf:
                rf.write(raw)
            sftp.chmod(init_dst, 0o755)
            print(f"[deploy] Installed boot auto-start -> {init_dst}")
    sftp.close()
    run_cmd("sync")

    rc_cfg = run_cmd(
        f"sh {args.remote_dir}/start.sh --check-config && "
        f"AUTO_BOOT=1 sh {args.remote_dir}/start.sh --check-config"
    )
    rc_live = 0
    if args.live_camera_sec > 0:
        snap_res = []
        def _probe_http():
            time.sleep(8.0)
            try:
                r = urllib.request.urlopen(f"http://{args.host}:8081/snapshot.jpg", timeout=5)
                b = r.read()
                snap_res.append((len(b), b[:2].hex()))
            except Exception as exc:
                snap_res.append(("ERR", str(exc)))

        th = threading.Thread(target=_probe_http)
        th.start()
        rc_live = run_cmd(f"sh {args.remote_dir}/start.sh --recording {args.live_camera_sec}")
        th.join()
        print(f"[HTTP :8081/snapshot.jpg] {snap_res}")
        run_cmd(f"ls -lh {args.remote_dir}/recordings/ | tail -n 5")

    if args.start_autostart:
        run_cmd("/etc/init.d/S99rl_vision restart && sleep 8 && /etc/init.d/S99rl_vision status")

    ssh.close()
    return 0 if (rc_cfg == 0 and rc_live == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
