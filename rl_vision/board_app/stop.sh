#!/bin/sh
# Safe stop and stale-lock recovery for rl_vision camera.
set -eu
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOCK="$ROOT/.camera.lock"
REG=0x030028c4
ORIG=0x00200001
TARGET=0x00210001
MODE=${1:-stop}

for p in $(pidof camera 2>/dev/null || :); do
    if [ "$MODE" = "--recover" ]; then
        echo "CAMERA_ALREADY_RUNNING pid=$p"
        exit 3
    fi
    echo "STOPPING camera pid=$p"
    kill -TERM "$p" 2>/dev/null || :
    i=0
    while [ "$i" -lt 10 ] && kill -0 "$p" 2>/dev/null; do sleep 1; i=$((i+1)); done
done

current=$(devmem "$REG" 32 2>/dev/null || echo "$ORIG")
if [ "$current" = "$TARGET" ]; then
    devmem "$REG" 32 "$ORIG" || true
fi

if [ -d "$LOCK" ]; then
    rm -f "$LOCK/supervisor.pid" "$LOCK/camera.pid" "$LOCK/guard.pid"
    rmdir "$LOCK" 2>/dev/null || true
fi
echo "CAMERA_STOPPED clock=$(devmem "$REG" 32 2>/dev/null || echo unknown) lock=free"
