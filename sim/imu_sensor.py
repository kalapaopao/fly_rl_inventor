"""ICM-42688-P-inspired six-axis model, not a register/ISP emulation."""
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

CONFIG = _REPO_ROOT / 'configs' / 'imu_config.json'
G = 9.80665


def load_config(path=CONFIG, noise_overrides=None):
    c = json.loads(Path(path).read_text(encoding='utf-8'))
    if noise_overrides is not None:c.update(noise_overrides)
    for key in ('enabled', 'noise_enabled', 'quantize_16bit', 'ship_install_enabled'):
        if type(c[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    for key in ('mount_position_m', 'mount_rpy_deg', 'ship_mount_position_m', 'ship_mount_rpy_deg', 'accel_bias_m_s2', 'gyro_bias_rad_s'):
        if np.asarray(c[key]).shape != (3,) or not np.isfinite(c[key]).all():
            raise ValueError(f'{key}: expected three finite values')
    if c['accel_range_g'] not in (2,4,8,16) or c['gyro_range_dps'] not in (15.625,31.25,62.5,125,250,500,1000,2000):
        raise ValueError('unsupported ICM full-scale range')
    if type(c['sample_rate_hz']) is not int or not 1 <= c['sample_rate_hz'] <= 1000:
        raise ValueError('bench sample_rate_hz must be integer 1..1000')
    for key in ('noise_bandwidth_hz','accel_noise_density_ug_sqrt_hz','gyro_noise_density_mdps_sqrt_hz'):
        if not np.isfinite(c[key]) or c[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if c['noise_bandwidth_hz'] > c['sample_rate_hz']/2:
        raise ValueError('noise bandwidth exceeds Nyquist')
    if type(c['seed']) is not int or c['seed'] < 0:
        raise ValueError('seed must be nonnegative integer')
    for key,default in (('ship_axis_length_m',.14),('ship_axis_radius_m',.002)):
        if not np.isfinite(c.get(key,default)) or c.get(key,default)<=0:
            raise ValueError(f'{key} must be positive and finite')
    return c


def add_imu(root, body, config, ship=False):
    """Attach a massless fixed frame and exact MuJoCo sensors to a parent body."""
    if not config['enabled']:
        return
    prefix = 'ship_' if ship else ''
    r,p,y = np.radians(config[prefix+'mount_rpy_deg'])
    cr,sr,cp,sp,cy,sy = np.cos(r),np.sin(r),np.cos(p),np.sin(p),np.cos(y),np.sin(y)
    rotation = np.array([[cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
                         [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],[-sp,cp*sr,cp*cr]])
    fmt = lambda v:' '.join(map(str,v))
    mount = ET.SubElement(body,'body',name='icm42688_mount',pos=fmt(config[prefix+'mount_position_m']),
                          xyaxes=fmt(np.r_[rotation[:,0],rotation[:,1]]))
    ET.SubElement(mount,'site',name='icm42688_site',size='.002',rgba='1 .8 0 1',group='4')
    length=config.get('ship_axis_length_m',.14) if ship else .06
    radius=config.get('ship_axis_radius_m',.002) if ship else .001
    for label,axis,color in zip('xyz',np.eye(3),('1 0 0 1','0 1 0 1','0 0 1 1')):
        ET.SubElement(mount,'site',name=f'icm42688_axis_{label}',type='capsule',
                      fromto=fmt(np.r_[np.zeros(3),axis*length]),
                      size=str(radius),rgba=color,group='4')
    sensors = root.find('sensor')
    if sensors is None:sensors=ET.SubElement(root,'sensor')
    ET.SubElement(sensors,'accelerometer',name='icm42688_accel_truth',site='icm42688_site')
    ET.SubElement(sensors,'gyro',name='icm42688_gyro_truth',site='icm42688_site')


class ImuSampler:
    def __init__(self, model, config):
        self.model,self.config=model,config
        self.rng=np.random.default_rng(config['seed'])
        self.next_index=0

    def sample(self,data):
        c=self.config
        if data.time+1e-10 < self.next_index/c['sample_rate_hz']:return None
        index=self.next_index
        skipped=max(0,int(np.floor(data.time*c['sample_rate_hz']+1e-8))-index)
        self.next_index=index+skipped+1
        a=data.sensor('icm42688_accel_truth').data.copy()
        w=data.sensor('icm42688_gyro_truth').data.copy()
        sid=self.model.site('icm42688_site').id
        rotation=data.site_xmat[sid].reshape(3,3)
        limits=np.r_[np.repeat(c['accel_range_g']*G,3),np.repeat(np.radians(c['gyro_range_dps']),3)]
        truth=np.r_[a,w]
        bias=np.r_[c['accel_bias_m_s2'],c['gyro_bias_rad_s']]
        sigma=np.r_[np.repeat(c['accel_noise_density_ug_sqrt_hz']*1e-6*G,3),
                    np.repeat(np.radians(c['gyro_noise_density_mdps_sqrt_hz']*.001),3)]*np.sqrt(c['noise_bandwidth_hz'])
        measured=truth+bias
        if c['noise_enabled']:measured+=self.rng.normal(size=6)*sigma
        saturated=bool(np.any(np.abs(measured)>=limits))
        measured=np.clip(measured,-limits,limits)
        if c['quantize_16bit']:
            lsb=limits/32768
            measured=np.clip(np.rint(measured/lsb),-32768,32767)*lsb
        row=dict(frame_id=index,sim_time_s=float(data.time),scheduled_time_s=index/c['sample_rate_hz'],
                 valid=bool(np.isfinite(measured).all() and not saturated),saturated=saturated,skipped_samples=skipped,
                 frame='icm42688_site',accel_unit='m/s^2 (specific force)',gyro_unit='rad/s')
        for prefix,values in [('truth_accel',a),('truth_gyro',w),('measured_accel',measured[:3]),('measured_gyro',measured[3:]),
                              ('truth_linear_accel_world',rotation@a+self.model.opt.gravity)]:
            for axis,value in zip('xyz',values):row[f'{prefix}_{axis}']=float(value)
        for key,value in [('truth_qpos',data.qpos),('truth_qvel',data.qvel),('truth_rotation_world_from_imu',rotation.ravel())]:
            row[key]=value.tolist()
        return row
