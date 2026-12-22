#!/bin/sh
# Safe stop and stale-lock recovery for rl_vision camera (also stops S99rl_vision watchdog if active).
set -eu
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOCK="$ROOT/.camera.lock"
AUTOSTART_PID_FILE=/tmp/rl_vision_autostart.pid
REG=0x030028c4
ORIG=0x00200001
TARGET=0x00210001
MODE=${1:-stop}

if [ "$MODE" != "--recover" ] && [ -f "$AUTOSTART_PID_FILE" ]; then
    wpid=$(cat "$AUTOSTART_PID_FILE" 2>/dev/null || :)
    rm -f "$AUTOSTART_PID_FILE"
    if [ -n "$wpid" ] && kill -0 "$wpid" 2>/dev/null; then
        kill -TERM "$wpid" 2>/dev/null || :
    fi
fi

if [ "$MODE" != "--recover" ] && [ -f "$LOCK/supervisor.pid" ]; then
    spid=$(cat "$LOCK/supervisor.pid" 2>/dev/null || :)
    if [ -n "$spid" ] && [ "$spid" != "$$" ] && kill -0 "$spid" 2>/dev/null; then
        kill -TERM "$spid" 2>/dev/null || :
    fi
fi

for p in $(pidof camera 2>/dev/null || :); do
    if [ "$MODE" = "--recover" ]; then
        echo "CAMERA_ALREADY_RUNNING pid=$p"
        exit 3
    fi
    echo "STOPPING camera pid=$p"
    kill -TERM "$p" 2>/dev/null || :
    i=0
    while [ "$i" -lt 10 ] && kill -0 "$p" 2>/dev/null; do sleep 1; i=$((i+1)); done
    if kill -0 "$p" 2>/dev/null; then
        kill -KILL "$p" 2>/dev/null || :
        sleep 1
    fi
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
