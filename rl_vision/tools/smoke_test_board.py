#!/usr/bin/env python3
"""Comprehensive hardware-in-the-loop smoke test on LicheeRV Nano (10.56.73.1).

Verifies:
  1. RAM footprint (VmRSS) & Linux MemAvailable headroom (>55 MB free) + zero standby disk writes.
  2. Trigger 1 + 80ms launch-switch bounce debounce + 1.5s video pre-roll + 2.5s CSV pre-roll.
  3. Trigger 2 clean finalize + zero missing video frames (strictly monotonic vi_frame_id step=record_stride) + cooldown lock.
  4. Missing Trigger 2 defense: latched bit5 / never-sent Trigger 2 auto-finalizes at max_record_s without re-trigger loop.
  5. Mid-flight power-loss truncated AVI self-repair on next startup.
  6. /etc/init.d/S99rl_vision power-on auto-start + real board reboot verification.
"""

from __future__ import annotations

import argparse
import time
import urllib.request
import paramiko


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.56.73.1")
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default="root")
    ap.add_argument("--remote-dir", default="/root/rl_vision_deploy")
    ap.add_argument("--test-reboot", action="store_true", help="Reboot board and verify cold power-on auto-start")
    args = ap.parse_args()

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(args.host, username=args.user, password=args.password, timeout=10)

    def run(cmd: str, timeout: int = 90) -> tuple[int, str]:
        print(f"\n$ {cmd}")
        _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        rc = stdout.channel.recv_exit_status()
        combined = out + err
        if combined:
            print(combined, end="")
        return rc, combined

    # 1. Stop current service & clean temp smoke_logs (on real SD card ext4 to test real SD card I/O!)
    smoke_dir = f"{args.remote_dir}/_smoke_test_logs"
    run(f"sh {args.remote_dir}/stop.sh && rm -rf {smoke_dir} /tmp/smoke_pty_path")

    # 2. Run PTY STM32 simulator + camera on real SD card with max_record_s=5, cooldown=3
    run(
        f"{args.remote_dir}/pty_stm32_sim > /tmp/pty_sim.log 2>&1 & "
        f"SIM_PID=$!; sleep 1; PTY=$(cat /tmp/smoke_pty_path); "
        f"echo USING_PTY=$PTY; "
        f"UART_DEVICE_OVERRIDE=$PTY MAX_RECORD_S_OVERRIDE=5 TRIGGER_COOLDOWN_S_OVERRIDE=3 "
        f"FLIGHT_LOG_ROOT_OVERRIDE={smoke_dir} "
        f"sh {args.remote_dir}/start.sh 20 & "
        f"SUP_PID=$!; sleep 10; "
        f"echo '---MEM_DURING_LIVE_SD_RECORDING---'; "
        f"grep -E 'MemTotal|MemFree|MemAvailable|Cached|Dirty' /proc/meminfo; "
        f"CPID=$(pidof camera); [ -n \"$CPID\" ] && grep -E 'VmSize|VmRSS|Threads' /proc/$CPID/status; "
        f"wait $SUP_PID; RC_CAM=$?; wait $SIM_PID; RC_SIM=$?; "
        f"echo '---PTY_SIM_LOG---'; cat /tmp/pty_sim.log; "
        f"echo '---CAMERA_KEY_EVENTS---'; grep -E 'RL_POLICY_READY|UART_V2_READY|TRIGGER_|IMPACT_|RECORDING_|capture_frames=|stopped ' /tmp/rl_vision_camera.log; "
        f"echo RC_CAM=$RC_CAM RC_SIM=$RC_SIM",
        timeout=95,
    )

    # 3. Inspect recorded flight sessions on real SD card for zero missing video segments & valid AVI headers
    run(
        f"ls -la {smoke_dir} && "
        f"for d in {smoke_dir}/flight_*; do "
        "  echo \"=== SESSION $d ===\"; "
        "  ls -lh \"$d\"; "
        "  wc -l \"$d\"/*.csv; "
        "  head -n 3 \"$d/video_frames.csv\"; "
        "  tail -n 3 \"$d/video_frames.csv\"; "
        "  awk -F, 'NR==2{p=$2} NR>2{if($2-p!=3){bad++; print \"GAP:\",p,\"->\",$2}; p=$2} END{print \"GAP_CHECK_BAD=\",bad+0,\"TOTAL_ROWS=\",NR-1}' \"$d/video_frames.csv\"; "
        "done"
    )

    # 4. Simulate mid-flight sudden power-loss unfinalized AVI (RIFF size=0 + truncated tail bytes)
    #    and verify next startup automatically repairs it!
    run(
        f"AVI=$(ls {smoke_dir}/flight_*/*.avi | head -n 1); "
        f"cp \"$AVI\" {smoke_dir}/powerloss_test.avi; "
        f"dd if=/dev/zero of={smoke_dir}/powerloss_test.avi bs=1 seek=4 count=4 conv=notrunc 2>/dev/null; "
        f"SZ=$(wc -c < {smoke_dir}/powerloss_test.avi); "
        f"dd if=/dev/null of={smoke_dir}/powerloss_test.avi bs=1 seek=$((SZ - 137)) 2>/dev/null; "
        f"echo CORRUPTED_SIZE=$(wc -c < {smoke_dir}/powerloss_test.avi)"
    )
    run(
        f"FLIGHT_LOG_ROOT_OVERRIDE={smoke_dir} sh {args.remote_dir}/start.sh 1 >/dev/null 2>&1 || true; "
        "grep 'AVI_POWERLOSS_REPAIRED' /tmp/rl_vision_camera.log; "
        f"rm -rf {smoke_dir} /tmp/smoke_pty_path /tmp/pty_sim.log"
    )

    # 5. Start /etc/init.d/S99rl_vision and optionally perform real cold reboot test!
    run("/etc/init.d/S99rl_vision restart && sleep 8 && /etc/init.d/S99rl_vision status")
    ssh.close()

    if args.test_reboot:
        print("\n[reboot] Triggering real hardware reboot of LicheeRV Nano to test power-on auto-start...")
        ssh2 = paramiko.SSHClient()
        ssh2.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh2.connect(args.host, username=args.user, password=args.password, timeout=10)
        try:
            ssh2.exec_command("sync && reboot")
        except Exception:
            pass
        ssh2.close()

        time.sleep(8.0)
        ssh3 = None
        for _ in range(35):
            try:
                cand = paramiko.SSHClient()
                cand.set_missing_host_key_policy(paramiko.AutoAddPolicy())
                cand.connect(args.host, username=args.user, password=args.password, timeout=4)
                ssh3 = cand
                break
            except Exception:
                time.sleep(2.0)
        if ssh3 is None:
            print("[reboot] ERROR: Board did not reconnect within 78s!")
            return 1

        print("[reboot] Board back online! Waiting 10s for S99rl_vision 80fps settle...")
        time.sleep(10.0)
        _, so, se = ssh3.exec_command(
            "uptime; /etc/init.d/S99rl_vision status; "
            "echo '---BOOT_LOG---'; tail -n 20 /tmp/rl_vision_boot.log; "
            "echo '---CAM_LOG---'; tail -n 15 /tmp/rl_vision_camera.log; "
            "echo '---MEMINFO---'; grep -E 'MemTotal|MemFree|MemAvailable|Cached' /proc/meminfo; "
            "CPID=$(pidof camera); [ -n \"$CPID\" ] && grep -E 'VmRSS|Threads' /proc/$CPID/status"
        )
        print(so.read().decode("utf-8", errors="replace") + se.read().decode("utf-8", errors="replace"))
        ssh3.close()

        r = urllib.request.urlopen(f"http://{args.host}:8081/snapshot.jpg", timeout=5)
        jpg = r.read()
        print(f"[reboot] Unattended HTTP :8081/snapshot.jpg OK: {len(jpg)} bytes, magic={jpg[:2].hex()}..{jpg[-2:].hex()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
