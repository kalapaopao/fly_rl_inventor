#!/bin/bash
# Cross-compile rl_camera (80fps GC4653 VI + rl_vision + best_hier_v3.rlp + UART v2) for LicheeRV Nano.
# Reuses Windows-side Xuantie-900 toolchain and sipeed-sdk-build (zero files stored in WSL).
#
# Usage (Windows PowerShell):
#   wsl -e bash /mnt/e/study/rl_LicheeRV_nano/rl_vision/board_app/build_board_app.sh
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$APP_DIR/.." && pwd)"
OUT="$REPO/build_riscv"
OBJ="$OUT/obj_board"

: "${COMPILER:=/mnt/e/study/LicheeRV/env/toolchain/host-tools/gcc/riscv64-linux-musl-x86_64/bin}"
: "${SDK_ROOT:=/mnt/e/study/LicheeRV/env/sipeed-sdk-build}"

CC="$COMPILER/riscv64-unknown-linux-musl-gcc"
CXX="$COMPILER/riscv64-unknown-linux-musl-g++"

[ -x "$CXX" ] || { echo "ERROR: Missing cross-compiler at $CXX"; exit 1; }
[ -d "$SDK_ROOT/include" ] || { echo "ERROR: Missing SDK at $SDK_ROOT/include"; exit 1; }

mkdir -p "$OBJ"

COMMON_FLAGS=(
    -D__CV181X__ -DARCH_CV181X -O3 -ffunction-sections -fdata-sections
    -march=rv64imafdcv0p7xthead -DSENSOR_GCORE_GC4653
    -D_MIDDLEWARE_V2_ -DC906 -DUSE_TPU_IVE -fsigned-char
    -Wno-format-truncation
    -I"$REPO/include"
    -I"$APP_DIR"
    -I"$APP_DIR/sdk_port/common"
    -I"$APP_DIR/sdk_port/sensor"
    -I"$SDK_ROOT/include"
    -I"$SDK_ROOT/include/sample"
    -I"$SDK_ROOT/kernel_include"
    -I"$SDK_ROOT/kernel_include/linux"
)

C_SRCS=(
    "$APP_DIR/sdk_port/sensor/gc4653_cmos.c"
    "$APP_DIR/sdk_port/sensor/gc4653_sensor_ctl.c"
    "$APP_DIR/sdk_port/common/sample_common_bin.c"
    "$APP_DIR/sdk_port/common/sample_common_isp.c"
    "$APP_DIR/sdk_port/common/sample_common_platform.c"
    "$APP_DIR/sdk_port/common/sample_common_sensor.c"
    "$APP_DIR/sdk_port/common/sample_common_sys.c"
    "$APP_DIR/sdk_port/common/sample_common_vi.c"
    "$APP_DIR/sdk_port/common/sample_common_vpss.c"
    "$APP_DIR/sdk_port/common/atomic_compat.c"
)

CXX_SRCS=(
    "$REPO/src/green_beacon_detector.cpp"
    "$REPO/src/beacon_kalman_tracker.cpp"
    "$REPO/src/yolo_gate.cpp"
    "$REPO/src/rl_vision_frontend.cpp"
    "$REPO/src/rl_policy_runner.cpp"
    "$REPO/src/uart_v2_codec.cpp"
    "$APP_DIR/camera.cpp"
)

OBJS=()
echo "=== Compiling C SDK port (${#C_SRCS[@]} files) ==="
for src in "${C_SRCS[@]}"; do
    base="$(basename "$src" .c)"
    obj="$OBJ/${base}.o"
    OBJS+=("$obj")
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then
        "$CC" -std=gnu11 "${COMMON_FLAGS[@]}" -c "$src" -o "$obj"
    fi
done

echo "=== Compiling C++17 rl_vision + unified camera (${#CXX_SRCS[@]} files) ==="
for src in "${CXX_SRCS[@]}"; do
    base="$(basename "$src" .cpp)"
    obj="$OBJ/${base}.o"
    OBJS+=("$obj")
    if [ "$base" = "camera" ] || [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then
        "$CXX" -std=c++17 "${COMMON_FLAGS[@]}" -Wall -Wextra -c "$src" -o "$obj"
    fi
done

echo "=== Linking unified camera ==="
"$CXX" "${OBJS[@]}" -o "$OUT/camera" \
    -L"$SDK_ROOT/lib_dyn" -L"$SDK_ROOT/lib" -L"$SDK_ROOT/lib/3rd" \
    -Wl,--gc-sections \
    -Wl,-rpath,/mnt/system/usr/lib:/mnt/system/usr/lib/3rd:/usr/bin/lib \
    -lsys -lvpu -lvenc -lisp -lisp_algo -lae -lawb -laf \
    -lcvi_bin -lcvi_bin_isp -lini -lpthread -latomic -lm

ls -lh "$OUT/camera"
file "$OUT/camera"

echo "=== Building on-board PTY STM32 HIL smoke-test simulator ==="
"$CXX" -std=c++17 "${COMMON_FLAGS[@]}" -Wall -Wextra \
    "$APP_DIR/pty_stm32_sim.cpp" "$REPO/src/uart_v2_codec.cpp" \
    -o "$OUT/pty_stm32_sim" -Wl,--gc-sections -lutil -lm
ls -lh "$OUT/pty_stm32_sim"
echo "BUILD_BOARD_APP_OK"
