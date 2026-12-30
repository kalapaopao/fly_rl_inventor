#!/usr/bin/env bash
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
python_bin=${LICHEERV_SIM_PYTHON:-"$HOME/.venvs/licheerv-sim/bin/python"}
if ! command -v -- "$python_bin" >/dev/null 2>&1; then
    printf 'Python not found: %s\n' "$python_bin" >&2
    exit 2
fi
# No CPU dynamics fallback. Unsupported legacy options are rejected by argparse.
exec "$python_bin" -B -u sim/warp_simulation_viewer.py --viewer "$@"
