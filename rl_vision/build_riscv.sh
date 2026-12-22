#!/bin/bash
# Cross-compile rl_vision (vision + RL policy runner + UART v2 + dataset recorder) for LicheeRV Nano (SG2002).
# Zero files stored in WSL: reuses the existing Windows-side Xuantie-900 musl toolchain directly.
#
# Usage (from Windows PowerShell):
#   wsl -e bash /mnt/e/study/rl_LicheeRV_nano/rl_vision/build_riscv.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$REPO/build_riscv"
: "${COMPILER:=/mnt/e/study/LicheeRV/env/toolchain/host-tools/gcc/riscv64-linux-musl-x86_64/bin}"
CXX="$COMPILER/riscv64-unknown-linux-musl-g++"

echo "=== Toolchain ==="
echo "CXX = $CXX"
[ -x "$CXX" ] || { echo "ERROR: Missing cross-compiler at $CXX"; exit 1; }
"$CXX" --version | head -1

mkdir -p "$OUT"

# Match greenTarget C906 architecture flags (-march=rv64imafdcv0p7xthead)
CXXFLAGS="-std=c++17 -O3 -march=rv64imafdcv0p7xthead -pthread -Wall -Wextra -Wpedantic -I$REPO/include"
LIB_SRCS=(
    "$REPO/src/green_beacon_detector.cpp"
    "$REPO/src/beacon_kalman_tracker.cpp"
    "$REPO/src/yolo_gate.cpp"
    "$REPO/src/rl_vision_frontend.cpp"
    "$REPO/src/rl_policy_runner.cpp"
    "$REPO/src/uart_v2_codec.cpp"
)

echo "=== Building RISC-V 64 binaries (static-linked for zero board-lib issues) ==="
"$CXX" $CXXFLAGS -static "${LIB_SRCS[@]}" "$REPO/tests/test_rl_vision.cpp" -o "$OUT/test_rl_vision" -lm
"$CXX" $CXXFLAGS -static "${LIB_SRCS[@]}" "$REPO/examples/nano_rl_vision_demo.cpp" -o "$OUT/nano_rl_vision_demo" -lm
"$CXX" $CXXFLAGS -static "${LIB_SRCS[@]}" "$REPO/examples/rl_policy_comm_verify.cpp" -o "$OUT/rl_policy_comm_verify" -lm
"$CXX" -std=c++17 -O2 -march=rv64imafdcv0p7xthead -static -Wall -Wextra "$REPO/tools/dataset_recorder_v4l2.cpp" -o "$OUT/dataset_recorder_v4l2"

echo "=== Artifacts ==="
ls -lh "$OUT/test_rl_vision" "$OUT/nano_rl_vision_demo" "$OUT/rl_policy_comm_verify" "$OUT/dataset_recorder_v4l2"
file "$OUT/rl_policy_comm_verify"
echo "BUILD_RISCV_OK"
