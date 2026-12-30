"""Body-fixed optical frame: looks along -Z, image up +Y, right +X.

RPY is Rz(yaw) @ Ry(pitch) @ Rx(roll), in degrees in the body frame.
No mass or collision geometry is introduced by this sensor.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

CONFIG = _REPO_ROOT / 'configs' / 'front_camera.json'
NAME = 'gc4653_front'


def settings(sensor_overrides=None):
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    if sensor_overrides is not None:cfg['sensor'].update(sensor_overrides)
    for flag in ('enabled', 'show_marker'):
        if type(cfg[flag]) is not bool:
            raise ValueError(f'{flag} must be boolean')
    for key in ('width', 'height'):
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= 4096:
            raise ValueError(f'{key} must be an integer in [1, 4096]')
    if not 0 < cfg['fovy_deg'] < 180:
        raise ValueError('fovy_deg must be between 0 and 180')
    for key in ('position_m', 'rpy_deg'):
        if np.asarray(cfg[key]).shape != (3,) or not np.isfinite(cfg[key]).all():
            raise ValueError(f'{key} must contain three finite numbers')
    housing = cfg.get('housing', {'enabled': False})
    sensor = cfg.get('sensor', {'enabled': False})
    if type(sensor['enabled']) is not bool:
        raise ValueError('sensor.enabled must be boolean')
    if sensor['enabled']:
        for key in ('capture_fps', 'fx', 'fy'):
            if not np.isfinite(sensor[key]) or sensor[key] <= 0:
                raise ValueError(f'sensor.{key} must be positive and finite')
        if not np.isfinite([sensor['cx'], sensor['cy'], sensor['noise_std_rgb']]).all() or sensor['noise_std_rgb'] < 0:
            raise ValueError('invalid sensor principal point or noise')
        crop = sensor['crop_width']
        if type(crop) is not int or crop % 64 or not 64 <= crop <= cfg['width']:
            raise ValueError('sensor.crop_width must be a multiple of 64 within image width')
        if cfg['width'] % 2 or cfg['height'] % 2:
            raise ValueError('sensor YUV420 requires even image dimensions')
        for key in ('detect_stride', 'detect_sample_steps'):
            if type(sensor[key]) is not int or sensor[key] < 1:
                raise ValueError(f'sensor.{key} must be a positive integer')
        validate_timing(sensor)
    if type(housing['enabled']) is not bool:
        raise ValueError('housing.enabled must be boolean')
    if housing['enabled']:
        radii = np.asarray(housing['opening_radii_m'], dtype=float)
        distance = housing['distance_m']
        if radii.shape != (2,) or not np.isfinite(radii).all() or np.any(radii <= 0):
            raise ValueError('housing.opening_radii_m must contain two positive finite radii')
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError('housing.distance_m must be positive and finite')
    return cfg


def validate_timing(sensor):
    fps = sensor.get('capture_fps', 80.)
    interval = sensor.get('fps_range')
    if not np.isfinite(fps) or not 0 < fps <= 1000:
        raise ValueError('capture_fps must be in (0, 1000]')
    if interval is not None:
        values = np.asarray(interval, dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or not 0 < values[0] <= values[1] <= 1000:
            raise ValueError('fps_range must be null or [min, max] within (0, 1000]')
    for key in ('interval_jitter_fraction', 'drop_probability'):
        value = sensor.get(key, 0.)
        if not np.isfinite(value) or not 0 <= value < 1:
            raise ValueError(f'{key} must be in [0, 1)')


class CaptureClock:
    """Seeded episode FPS, per-frame interval jitter and independent frame loss."""
    def __init__(self, sensor):
        validate_timing(sensor)
        self.config = sensor
        self.reset()

    def reset(self):
        # A separate stream prevents image noise settings changing capture times.
        self.rng = np.random.default_rng(np.random.SeedSequence([self.config.get('seed', 0), 0x4653]))
        limits = self.config.get('fps_range')
        self.fps = float(self.rng.uniform(*limits) if limits is not None else self.config.get('capture_fps', 80.))
        self.next_time = 0.
        self.slot = -1
        self.last_time = -1.
        self.dropped = 0
        self.skipped = 0

    def poll(self, time_s):
        if time_s < self.last_time:
            self.reset()
        self.last_time = float(time_s)
        due = []
        while self.next_time <= time_s + 1e-9:
            self.slot += 1
            scheduled = self.next_time
            jitter = self.config.get('interval_jitter_fraction', 0.)
            self.next_time += (1 + self.rng.uniform(-jitter, jitter)) / self.fps
            due.append((self.slot, scheduled))
        if not due:
            return None
        # Never fabricate historical images after a caller skips simulation steps.
        self.skipped += len(due)-1
        if self.rng.random() < self.config.get('drop_probability', 0.):
            self.dropped += 1
            return None
        return due[-1]


def add_camera(xml):
    cfg = settings()
    if not cfg['enabled']:
        return xml
    root = ET.fromstring(xml)
    body = root.find(".//body[@name='base_link']")
    r, p, y = np.radians(cfg['rpy_deg'])
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rotation = np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                         [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                         [-sp, cp*sr, cp*cr]])
    fmt = lambda values: ' '.join(map(str, values))
    mount = ET.SubElement(body, 'body', name='gc4653_mount', pos=fmt(cfg['position_m']),
                          xyaxes=fmt(np.r_[rotation[:, 0], rotation[:, 1]]))
    ET.SubElement(mount, 'camera', name=NAME, mode='fixed', fovy=str(cfg['fovy_deg']),
                  resolution=f"{cfg['width']} {cfg['height']}")
    ET.SubElement(mount, 'camera', name=NAME + '_rot90', mode='fixed', fovy=str(cfg['fovy_deg']),
                  resolution=f"{cfg['width']} {cfg['height']}", quat='0.70710678 0 0 0.70710678')
    ET.SubElement(mount, 'site', name='gc4653_marker', type='sphere', size='0.002',
                  rgba='0 1 1 0.8' if cfg['show_marker'] else '0 1 1 0', group='4')
    housing = cfg.get('housing', {'enabled': False})
    if housing['enabled']:
        # An opaque annular plate in optical coordinates, shared by all render paths.
        # Triangle meshes render the hole; collision is deliberately disabled.
        vertices, faces = [], []
        rx, ry = housing['opening_radii_m']
        for i in range(128):
            angle = 2 * np.pi * i / 128
            for scale in (1., 4.):
                vertices.extend((scale * rx * np.cos(angle), scale * ry * np.sin(angle), 0))
            j, k = 2*i, 2*((i+1) % 128)
            faces.extend((j, j+1, k, k, j+1, k+1))
        ET.SubElement(root.find('asset'), 'mesh', name='gc4653_housing_mesh',
                      vertex=fmt(vertices), face=fmt(faces), inertia='shell')
        ET.SubElement(mount, 'geom', name='gc4653_housing', type='mesh',
                      mesh='gc4653_housing_mesh', pos=f"0 0 {-housing['distance_m']}",
                      rgba='0.018 0.018 0.02 1', mass='0', contype='0', conaffinity='0',
                      group='1')
    return ET.tostring(root, encoding='unicode')


class FrontCamera:
    """RGB uint8 HxWx3 observations; create after the model, close when done."""
    def __init__(self, model, sensor_overrides=None, *, native_view=False):
        import mujoco
        self.config = settings(sensor_overrides=sensor_overrides)
        if not self.config['enabled']:
            raise ValueError('front camera is disabled')
        self.renderer = mujoco.Renderer(model, height=self.config['height'], width=self.config['width'])
        self.sensor = self.config.get('sensor', {'enabled': False})
        self.native_view = native_view
        self.rng = np.random.default_rng(self.sensor.get('seed', 0))
        self.reset()

    def reset(self):
        self.frame_index = -1
        self.last_slot = -1
        self.last_time = -1.
        self.latest = None
        self.rng = np.random.default_rng(self.sensor.get('seed', 0))
        self.clock = CaptureClock(self.sensor)

    def read(self, data):
        import mujoco
        option = mujoco.MjvOption()
        if self.native_view:
            option.geomgroup[:2] = 1
            option.geomgroup[2:] = 0
        else:
            option.geomgroup[2:4] = 0
        option.sitegroup[:] = 0  # debug markers must not contaminate observations
        self.renderer.update_scene(data, camera=NAME, scene_option=option)
        if self.sensor['enabled'] and not self.native_view:
            s = self.sensor
            w, h = self.config['width'], self.config['height']
            for camera in self.renderer.scene.camera:
                near = camera.frustum_near
                camera.frustum_top = s['cy'] / s['fy'] * near
                camera.frustum_bottom = -(h-s['cy']) / s['fy'] * near
                camera.frustum_width = w / s['fx'] * near
                camera.frustum_center = (w/2-s['cx']) / s['fx'] * near
        return self.renderer.render().copy()

    def sample(self, data):
        """Return a new timestamped observation or None between capture ticks.

        Caller must step physics often enough; missed slots are dropped, never
        backfilled using the current pose. Time is simulation time, not wall time.
        """
        if data.time < self.last_time:
            self.reset()
        self.last_time = float(data.time)
        tick = self.clock.poll(float(data.time))
        if tick is None:
            return None
        slot, scheduled = tick
        skipped = max(0, slot-self.last_slot-1)
        self.last_slot = slot
        self.frame_index += 1
        rgb = self.read(data)
        s = self.sensor
        if s['enabled'] and not self.native_view:
            if s['noise_std_rgb']:
                rgb = np.clip(rgb.astype(float) + self.rng.normal(0, s['noise_std_rgb'], rgb.shape), 0, 255).astype(np.uint8)
            if s['yuv420']:
                # Approximate limited-range BT.601 NV12 colour loss; no ISP model.
                f = rgb.astype(np.float32)
                y = np.clip(np.rint(16 + .257*f[:,:,0] + .504*f[:,:,1] + .098*f[:,:,2]),16,235)
                u = 128 - .148*f[:,:,0] - .291*f[:,:,1] + .439*f[:,:,2]
                v = 128 + .439*f[:,:,0] - .368*f[:,:,1] - .071*f[:,:,2]
                def subsample(channel):
                    h,w = channel.shape
                    small = np.clip(np.rint(channel.reshape(h//2,2,w//2,2).mean(axis=(1,3))),16,240)
                    return small.repeat(2,0).repeat(2,1)-128
                u,v = subsample(u),subsample(v)
                y = 1.164*(y-16)
                rgb = np.clip(np.rint(np.stack((y+1.596*v,y-.392*u-.813*v,y+2.017*u),axis=-1)),0,255).astype(np.uint8)
            left = (rgb.shape[1]-s['crop_width'])//2
            rgb = rgb[:,left:left+s['crop_width']].copy()
        self.latest = dict(rgb=rgb, frame_index=self.frame_index, capture_time_s=float(data.time),
                           scheduled_time_s=scheduled, skipped_slots=skipped,
                           nominal_fps=self.clock.fps, dropped_total=self.clock.dropped,
                           caller_skipped_total=self.clock.skipped,
                           detection_due=(slot % s.get('detect_stride',1) == 0))
        return self.latest

    def close(self):
        self.renderer.close()
