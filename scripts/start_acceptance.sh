#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin=${LICHEERV_SIM_PYTHON:-"$HOME/.venvs/licheerv-sim/bin/python"}
case "${1:-help}" in
  sim) shift; exec bash scripts/start_simulation.sh "$@" ;;
  diagnostic) shift; exec bash scripts/start_simulation.sh --collision-view "$@" ;;
  init) exec "$python_bin" -B ui/initialization_editor.py ;;
  link) exec "$python_bin" -B ui/link_monitor_panel.py ;;
  train-panel) exec "$python_bin" -B ui/rl_train_panel.py ;;
  check) shift; exec "$python_bin" -B tools/checks/warp_panel_acceptance.py "$@" ;;
  help|-h|--help)
    cat <<'EOF'
Usage: bash start_acceptance.sh [sim|diagnostic|init|link|train-panel|check]

The GUI launcher menu is retired. Open only the window you need:
  sim         Warp single-flight preview
  diagnostic  simplified collision diagnostic view (visual proxy only)
  init        environment parameter panel
  link        communication/link panel
  train-panel RL resource/training panel (does not train until started there)
  check       automated acceptance checks (can be resource-intensive)

See docs/WARP_USAGE.md for standalone WSL commands and resource notes.
EOF
    exit 0 ;;
  *) printf '%s\n' 'Unknown or retired option. Run: bash start_acceptance.sh --help'; exit 2 ;;
esac
