#!/usr/bin/env python3
"""Repair unfinalized MJPEG AVI files created if power was cut mid-flight before idx1/header patch."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path


def repair_avi(path: Path, fps: float = 26.667) -> bool:
    data = bytearray(path.read_bytes())
    if len(data) <= 232 or data[:4] != b"RIFF" or data[8:12] != b"AVI " or data[220:224] != b"movi":
        return False
    riff_sz = struct.unpack_from("<I", data, 4)[0]
    if riff_sz != 0:
        print(f"[skip] {path.name}: already finalized (RIFF={riff_sz})")
        return False

    pos = 224
    entries: list[tuple[int, int]] = []
    max_frame = 0
    while pos + 8 <= len(data):
        tag = bytes(data[pos:pos + 4])
        length = struct.unpack_from("<I", data, pos + 4)[0]
        nxt = pos + 8 + length + (length & 1)
        if tag != b"00dc" or length == 0 or length > 2_000_000 or nxt > len(data):
            break
        entries.append((pos - 220, length))
        if length > max_frame:
            max_frame = length
        pos = nxt

    if not entries:
        print(f"[warn] {path.name}: no intact 00dc JPEG frames found")
        return False

    del data[pos:]
    movi_size = pos - 220
    data.extend(b"idx1")
    data.extend(struct.pack("<I", len(entries) * 16))
    for off, sz in entries:
        data.extend(b"00dc")
        data.extend(struct.pack("<III", 0x10, off, sz))

    rate = int(fps * 1000.0 + 0.5)
    struct.pack_into("<I", data, 216, movi_size)
    struct.pack_into("<I", data, 32, int(1_000_000.0 / fps + 0.5))
    struct.pack_into("<I", data, 36, int(max_frame * fps))
    struct.pack_into("<I", data, 48, len(entries))
    struct.pack_into("<I", data, 128, rate)
    struct.pack_into("<I", data, 136, len(entries))
    struct.pack_into("<I", data, 4, len(data) - 8)
    path.write_bytes(data)
    print(f"[repaired] {path}: {len(entries)} frames @ {fps:.2f} fps ({len(data) // 1024} KB)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Repair power-loss MJPEG AVI recordings")
    ap.add_argument("target", help="AVI file or flight_logs directory")
    ap.add_argument("--fps", type=float, default=26.667)
    args = ap.parse_args()
    p = Path(args.target)
    files = [p] if p.is_file() else sorted(p.rglob("*.avi"))
    repaired = sum(1 for f in files if repair_avi(f, args.fps))
    print(f"Done. Checked {len(files)} file(s), repaired {repaired}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
