#!/usr/bin/env python3
"""Deploy cross-compiled rl_vision binaries + exported RL policy (.rlp) to LicheeRV Nano via SFTP/SSH
and run live on-board verification (PyTorch parity, 80Hz Vision -> 50Hz RL -> UART v2 latency).
"""

from __future__ import annotations

import argparse
import os
import stat
from pathlib import Path

import paramiko


def main() -> int:
    ap = argparse.ArgumentParser(description="Deploy & verify rl_vision on LicheeRV Nano")
    ap.add_argument("--host", default="10.56.73.1")
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default="root")
    ap.add_argument("--remote-dir", default="/root/rl_vision_deploy")
    ap.add_argument("--root", default="rl_vision")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    files = [
        (root / "build_riscv" / "test_rl_vision", "test_rl_vision", True),
        (root / "build_riscv" / "nano_rl_vision_demo", "nano_rl_vision_demo", True),
        (root / "build_riscv" / "rl_policy_comm_verify", "rl_policy_comm_verify", True),
        (root / "build_riscv" / "dataset_recorder_v4l2", "dataset_recorder_v4l2", True),
        (root / "models" / "best_hier_v3.rlp", "best_hier_v3.rlp", False),
        (root / "models" / "best_hier_v3_parity.bin", "best_hier_v3_parity.bin", False),
    ]
    for src, _, _ in files:
        if not src.exists():
            raise FileNotFoundError(f"Missing artifact: {src}")

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print(f"[deploy] Connecting to {args.user}@{args.host} ...")
    ssh.connect(args.host, username=args.user, password=args.password, timeout=8)

    def run_cmd(cmd: str) -> int:
        print(f"\n$ {cmd}")
        _, stdout, stderr = ssh.exec_command(cmd, timeout=60)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        rc = stdout.channel.recv_exit_status()
        if out:
            print(out, end="")
        if err:
            print(err, end="")
        return rc

    run_cmd(f"mkdir -p {args.remote_dir} && uname -a && ls -l /dev/ttyS* 2>/dev/null || true")

    sftp = ssh.open_sftp()
    for src, name, is_exec in files:
        dst = f"{args.remote_dir}/{name}"
        print(f"[deploy] Uploading {src.name} ({src.stat().st_size // 1024} KB) -> {dst}")
        sftp.put(str(src), dst)
        if is_exec:
            sftp.chmod(dst, 0o755)
    sftp.close()

    rc1 = run_cmd(f"{args.remote_dir}/test_rl_vision")
    rc2 = run_cmd(f"{args.remote_dir}/rl_policy_comm_verify {args.remote_dir}/best_hier_v3.rlp {args.remote_dir}/best_hier_v3_parity.bin")
    rc3 = run_cmd(f"{args.remote_dir}/nano_rl_vision_demo")

    ssh.close()
    return 0 if (rc1 == 0 and rc2 == 0 and rc3 == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
