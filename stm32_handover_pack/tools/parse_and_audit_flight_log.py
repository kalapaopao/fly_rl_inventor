"""Unpack STM32 binary flight telemetry (.bin) to CSV and print a Sim2Real Gap Audit Report.

Usage:
    python parse_and_audit_flight_log.py flight_log.bin --out flight_log.csv
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import struct
import numpy as np

# Exact match to FlightLogRecord_t (#pragma pack(1), little-endian)
RECORD_FMT = "<4BIHBBHBBHH4f3f3f3f3f2f4f4f4f4HH"
RECORD_SIZE = struct.calcsize(RECORD_FMT)
SYNC = b"\xAA\x55"

CSV_HEADER = [
    "flight_state", "t_us", "infer_us", "rail_on", "watchdog_active",
    "uart_rx_age_ms", "uart_rx_seq", "vis_detected", "uart_crc_err", "uart_drop_cnt",
    "cmd_ax", "cmd_ay", "vis_yaw_deg", "vis_pitch_deg",
    "gx_rad_s", "gy_rad_s", "gz_rad_s",
    "ax_m_s2", "ay_m_s2", "az_m_s2",
    "g_bx", "g_by", "g_bz",
    "roll_deg", "pitch_deg", "yaw_deg",
    "v_launch_est", "drag_decel_ema",
    "act0", "act1", "act2", "act3",
    "fin_deg0", "fin_deg1", "fin_deg2", "fin_deg3",
    "fin_fb0", "fin_fb1", "fin_fb2", "fin_fb3",
    "pwm0_us", "pwm1_us", "pwm2_us", "pwm3_us",
]


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def parse_binary_log(path: Path) -> tuple[list[tuple], int]:
    raw = path.read_bytes()
    rows = []
    bad_crc = 0
    pos = 0
    n = len(raw)
    while pos + RECORD_SIZE <= n:
        idx = raw.find(SYNC, pos)
        if idx < 0 or idx + RECORD_SIZE > n:
            break
        chunk = raw[idx : idx + RECORD_SIZE]
        fields = struct.unpack(RECORD_FMT, chunk)
        calc_crc = crc16_ccitt(chunk[:-2])
        if calc_crc == fields[-1]:
            # Strip sync0, sync1, version (first 3) and crc16 (last 1)
            rows.append(fields[3:-1])
            pos = idx + RECORD_SIZE
        else:
            bad_crc += 1
            pos = idx + 1
    return rows, bad_crc


def print_sim2real_audit(rows: list[tuple], bad_crc: int) -> None:
    if not rows:
        print("[ERROR] No valid frames decoded!")
        return

    col = {name: i for i, name in enumerate(CSV_HEADER)}
    arr = np.array(rows, dtype=np.float64)
    free = arr[arr[:, col["rail_on"]] < 0.5]
    if len(free) == 0:
        print("[WARN] No free-flight frames (rail_on == 0); auditing all frames.")
        free = arr

    dt_ms = np.diff(free[:, col["t_us"]]) / 1000.0
    infer_us = free[:, col["infer_us"]]
    age_ms = free[:, col["uart_rx_age_ms"]]
    wd_pct = 100.0 * np.mean(free[:, col["watchdog_active"]] > 0.5)

    g_norm = np.linalg.norm(free[:, col["g_bx"] : col["g_bz"] + 1], axis=1)
    v_launch = float(np.max(arr[:, col["v_launch_est"]]))
    drag_mean = float(np.mean(free[:, col["drag_decel_ema"]]))

    ax_err = np.abs(free[:, col["ax_m_s2"]] - free[:, col["cmd_ax"]])
    ay_err = np.abs(free[:, col["ay_m_s2"]] - free[:, col["cmd_ay"]])
    roll_dps = np.abs(free[:, col["gz_rad_s"]]) * (180.0 / math.pi)
    fin_abs = np.abs(free[:, col["fin_deg0"] : col["fin_deg3"] + 1])
    sat_pct = 100.0 * np.mean(np.max(fin_abs, axis=1) >= 24.5)

    print("\n================ Sim2Real 实飞核对报告 ================")
    print(f"总有效帧数: {len(rows)} (自由飞行 {len(free)} 帧, 损坏丢弃帧 {bad_crc})")
    if len(dt_ms) > 0:
        print(f"[1. 实时性] 控制周期 dt: mean={np.mean(dt_ms):.2f} ms, max={np.max(dt_ms):.2f} ms (目标 20.0 ms)")
    print(f"            推理耗时 infer_us: mean={np.mean(infer_us):.0f} us, max={np.max(infer_us):.0f} us")
    print(f"[2. 通信链路] Nano延迟 age_ms: mean={np.mean(age_ms):.1f} ms, p95={np.percentile(age_ms, 95):.1f} ms")
    print(f"              看门狗触发占比: {wd_pct:.1f}% | 累计CRC错: {int(arr[-1, col['uart_crc_err']])} | 累计丢包: {int(arr[-1, col['uart_drop_cnt']])}")
    print(f"[3. 环境与重力] g_body 模长: mean={np.mean(g_norm):.4f} (应≈1.000)")
    print(f"                估算离轨初速 v_launch_est: {v_launch:.2f} m/s (仿真训练区间 12.0~19.2 m/s)")
    print(f"                估算轴向空气阻力 drag_decel_ema: {drag_mean:+.2f} m/s^2")
    print(f"[4. 尾流板与过载跟踪] ax MAE={np.mean(ax_err):.2f} m/s^2, ay MAE={np.mean(ay_err):.2f} m/s^2")
    print(f"                      滚转角速度 |gz| mean={np.mean(roll_dps):.1f} deg/s (仿真基准 ~20 deg/s)")
    print(f"                      尾舵最大偏角 max={np.max(fin_abs):.1f} deg, 接近饱和占比={sat_pct:.1f}%")
    print("=======================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse STM32 flight telemetry .bin and run Sim2Real audit")
    parser.add_argument("bin_file", type=Path, help="Input binary telemetry file (.bin)")
    parser.add_argument("--out", type=Path, default=None, help="Output CSV path")
    args = parser.parse_args()

    rows, bad_crc = parse_binary_log(args.bin_file)
    out_csv = args.out or args.bin_file.with_suffix(".csv")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_csv} (record_size={RECORD_SIZE} bytes)")
    print_sim2real_audit(rows, bad_crc)


if __name__ == "__main__":
    main()
