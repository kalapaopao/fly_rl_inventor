"""Area-uniform launcher initialization in a base-relative annular sector."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from rail_pitch import green_center, append_line


DEFAULT_CONFIG = _REPO_ROOT / "configs" / "position_randomization.json"


class LauncherPositionRandomizer:
    """Call reset(model, data, seed=...) from a scene or an RL reset method.

    reset(seed=integer) restarts the sequence. reset() advances it. Position
    randomness has its own stream, separate from the angle sampler.
    """

    def __init__(self, model, data, config_path=DEFAULT_CONFIG, seed=None, config=None):
        self.config = json.loads(Path(config_path).read_text(encoding="utf-8")) if config is None else json.loads(json.dumps(config))
        c = self.config
        for key in ("enabled", "show_region"):
            if type(c[key]) is not bool:
                raise ValueError(f"{key} must be true or false")
        values = [float(c[key]) for key in ("inner_radius_m", "outer_radius_m",
                                             "reference_radius_m", "sector_angle_deg")]
        if not np.all(np.isfinite(values)):
            raise ValueError("sector dimensions must be finite")
        self.inner, self.outer, self.reference, self.angle = values
        self.center_deg = float(c.get("sector_center_deg", 0.0))
        if not 0 <= self.inner < self.outer or not self.inner <= self.reference <= self.outer:
            raise ValueError("require 0 <= inner < outer and inner <= reference <= outer")
        if not 0 < self.angle <= 360:
            raise ValueError("sector_angle_deg must be in (0, 360]")
        self.body = model.body("field_rack").id
        self.nominal = model.body_pos[self.body, :2].copy()
        self.height_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'rail_yaw_stage')
        self.nominal_height = float(model.body_pos[self.height_body, 2]) if self.height_body >= 0 else 1.1
        self.height_config = c.get('height', {'enabled': False})
        h = self.height_config
        if type(h['enabled']) is not bool:
            raise ValueError('height.enabled must be true or false')
        if h['enabled']:
            if not np.isfinite([h['min_m'], h['max_m']]).all() or not 0 < h['min_m'] <= h['max_m']:
                raise ValueError('require 0 < height.min_m <= height.max_m')
            if self.height_body < 0:
                raise ValueError('height randomization requires rail_yaw_stage')
        mujoco.mj_forward(model, data)
        self.center = data.xpos[model.body("field_base").id, :2].copy()
        # Undo MuJoCo's mesh inertia-frame rotation to recover the CAD frame.
        # The scene maps CAD +Y upward and CAD +Z to the base front.
        geom = model.geom("field_base_mesh").id
        mesh = model.geom_dataid[geom]
        mesh_rotation = np.empty(9)
        mujoco.mju_quat2Mat(mesh_rotation, model.mesh_quat[mesh])
        cad_rotation = data.geom_xmat[geom].reshape(3, 3) @ mesh_rotation.reshape(3, 3).T
        front = cad_rotation[:, 2]
        front_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'field_base_front')
        if front_site >= 0:
            front = data.site_xpos[front_site] - data.xpos[model.body('field_base').id]
        length = np.linalg.norm(front[:2])
        if length < 1e-10:
            raise ValueError("base front must have a horizontal direction")
        self.front = front[:2] / length
        if np.dot(self.front, (green_center(model, data)[:2] - self.center)) < 0:
            self.front = -self.front
        self.side = np.array([-self.front[1], self.front[0]])
        self._reseed(c["seed"] if c["seed"] is not None else seed)

    def _reseed(self, seed):
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError("position seed must be a non-negative integer or null")
        sequence = None if seed is None else np.random.SeedSequence([seed, 0x504F53])
        self.rng = np.random.default_rng(sequence)
        height_sequence = None if seed is None else np.random.SeedSequence([seed, 0x484754])
        self.height_rng = np.random.default_rng(height_sequence)

    def sample(self):
        """Return one continuous-area sample, without mutating the scene."""
        if self.config["enabled"]:
            radius = math.sqrt(self.rng.uniform(self.inner ** 2, self.outer ** 2))
            theta = math.radians(self.center_deg + self.rng.uniform(-self.angle / 2, self.angle / 2))
            xy = self.center + radius * (math.cos(theta) * self.front + math.sin(theta) * self.side)
        else:
            xy = self.nominal.copy()
        delta = xy - self.center
        radius = float(np.linalg.norm(delta))
        theta = math.degrees(math.atan2(np.dot(delta, self.side), np.dot(delta, self.front)))
        height = (float(self.height_rng.uniform(self.height_config['min_m'], self.height_config['max_m']))
                  if self.height_config['enabled'] else self.nominal_height)
        return {"xy_m": xy.tolist(), "radius_m": radius, "sector_offset_deg": theta,
                "randomized": self.config["enabled"], "height_m": height,
                "height_randomized": self.height_config['enabled']}

    def reset(self, model, data, seed=None):
        """Reset the scene and translate the whole launcher; keep the base fixed."""
        if seed is not None:
            self._reseed(seed)
        info = self.sample()
        model.body_pos[self.body, :2] = info["xy_m"]
        if self.height_body >= 0:
            model.body_pos[self.height_body, 2] = info['height_m']
        mujoco.mj_resetData(model, data)
        # Support both the current fixed fixture and the merged-mesh free body.
        if model.body_jntnum[self.body]:
            joint = model.body_jntadr[self.body]
            if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
                address = model.jnt_qposadr[joint]
                data.qpos[address:address + 2] = info["xy_m"]
        mujoco.mj_forward(model, data)
        return info

    def draw(self, scene):
        """Append nonphysical ground lines to a viewer or renderer scene."""
        if not self.config["show_region"]:
            return

        def point(radius, theta):
            xy = self.center + radius * (math.cos(theta) * self.front + math.sin(theta) * self.side)
            return np.array([xy[0], xy[1], 0.012])

        half = math.radians(self.angle / 2)
        angles = np.linspace(-half, half, 81)
        for radius in sorted(set([self.inner, self.outer, self.reference,
                                  (self.inner + self.outer) / 2])):
            boundary = radius in (self.inner, self.outer)
            color = [0.95, 0.72, 0.25, 1] if radius == self.reference else [0.78, 0.80, 0.82, 1]
            for a, b in zip(angles[:-1], angles[1:]):
                append_line(scene, point(radius, a), point(radius, b), color, 3 if boundary else 1.5)
        for theta in np.linspace(-half, half, 21):
            boundary = abs(abs(theta) - half) < 1e-9
            append_line(scene, point(self.inner, theta), point(self.outer, theta),
                 [0.72, 0.74, 0.76, 1], 3 if boundary else 1)
