#!/usr/bin/env python3
"""Probe the exported dart MJCF: load it, measure bounding boxes, joint layout.

Read-only diagnostic for scene design; prints everything needed to place the
dart and the base in a new scene.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

# Standalone tool: preserve project imports after directory organization.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_PROJECT_ROOT / "tools" / "model"))
_sys.path.insert(0, str(_PROJECT_ROOT))
import os
import sys

import mujoco
import numpy as np
import re as _re

XML = os.path.join(str(_PROJECT_ROOT), "mod", "generated_robot-mjcf", "robot.xml")

with open(XML, "r", encoding="utf-8") as f:
    xml_text = f.read()
# exported meshes are thin shells; default mesh-inertia computation fails on
# tiny volumes ("mesh volume is too small"). Every link already carries an
# explicit <inertial> block from the exporter, so mark all meshes
# inertia="shell" (MuJoCo's documented remedy) to pass the volume check.
xml_text = _re.sub(
    r'<mesh name="([^"]+)" file="([^"]+)" scale="([^"]+)" />',
    r'<mesh name="\1" file="\2" scale="\3" inertia="shell" />',
    xml_text,
)
# write next to the original so relative mesh paths resolve
_patched = XML + ".probe_tmp"
with open(_patched, "w", encoding="utf-8") as f:
    f.write(xml_text)
try:
    model = mujoco.MjModel.from_xml_path(_patched)
finally:
    os.remove(_patched)
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)  # "home"
mujoco.mj_forward(model, data)

print("nq =", model.nq, " nv =", model.nv, " nu =", model.nu, " ngeom =", model.ngeom)
print("timestep =", model.opt.timestep)
print("total mass =", sum(model.body_mass))
print("qpos0 (home keyframe):", data.qpos[:7])
print("free joint root body:", model.body(1).name)

# world-frame bounding box of all geoms (visual group included)
lo = np.full(3, np.inf)
hi = np.full(3, -np.inf)
for i in range(model.ngeom):
    x = data.geom_xpos[i]
    rb = model.geom_rbound[i]
    lo = np.minimum(lo, x - rb)
    hi = np.maximum(hi, x + rb)
print("conservative bbox (xpos±rbound):")
print("  lo", lo, "\n  hi", hi)
print("size (m):", hi - lo)

# per-body mesh extents of the root (base_link) via subtree com / body frame
bid = model.body("base_link").id
print("base_link id:", bid, "mass:", model.body_mass[bid])
print("base_link subtree_com:", data.subtree_com[bid])

# wing hinge axes in world (home pose)
for name in ("link_001", "link_003", "link_004", "link_005"):
    b = model.body(name)
    j = model.joint(name + "_joint")
    print(f"{name}: body_pos={model.body_pos[b.id]}, axis_world={data.xaxis[j.id]}")

# actuator list
for a in range(model.nu):
    print("actuator", a, model.actuator(a).name, "ctrlrange", model.actuator_ctrlrange[a])

print("\n--- 100 free-fall steps from home (gravity check, no control) ---")
for _ in range(100):
    mujoco.mj_step(model, data)
print("qpos after 0.1 s:", np.round(data.qpos[:7], 4))
print("root xpos:", np.round(data.xpos, 4))
