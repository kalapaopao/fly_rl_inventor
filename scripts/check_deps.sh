#!/bin/bash
# 依赖检查：训练所需的 python 包（只读操作，不安装任何东西）
PY="$HOME/.venvs/licheerv-sim/bin/python"
echo "== python ==" 
"$PY" -c 'import sys; print(sys.version)'
for mod in mujoco gymnasium stable_baselines3 torch numpy; do
  "$PY" -c "import $mod; print('$mod', getattr($mod, '__version__', '?'))" 2>/dev/null || echo "$mod MISSING"
done
