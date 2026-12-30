"""Shared validated configuration for Warp preview/training link timing.

No file is changed by reading settings. UART bytes/firmware are NOT executed by
the batched Warp environment: it models command delivery and sensor timing.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import math

RUNTIME_DEFAULTS = dict(vision_tx_hz=50., vision_delay_ms=12., detect_load_ms=6., servo_pwm_hz=330.)
BOUNDS = dict(camera_fps=(20.,100.), vision_tx_hz=(10.,100.), vision_delay_ms=(0.,60.),
              detect_load_ms=(0.,35.), servo_pwm_hz=(50.,500.), link_delay_ms=(0.,50.),
              link_jitter_ms=(0.,20.), drop_probability=(0.,.5), corrupt_probability=(0.,.2),
              watchdog_ms=(20.,1000.), servo_rate_deg_s=(10.,720.), servo_lag_ms=(0.,200.),
              angle_limit_deg=(1.,60.))

def validate_params(params, complete=True):
    if not isinstance(params, dict): raise ValueError('link parameters must be an object')
    if set(params)-set(BOUNDS): raise ValueError('unknown link parameter: '+str(set(params)-set(BOUNDS)))
    if complete and set(params)!=set(BOUNDS): raise ValueError('missing link parameter')
    out={}
    for key,value in params.items():
        lo,hi=BOUNDS[key]
        if type(value) not in (int,float) or not math.isfinite(value) or not lo<=value<=hi:
            raise ValueError(f'{key} must be finite within [{lo}, {hi}]')
        out[key]=float(value)
    return out

def runtime_config(config):
    raw=config.get('link_runtime',{})
    if not isinstance(raw,dict) or set(raw)-set(RUNTIME_DEFAULTS): raise ValueError('invalid link_runtime keys')
    result=dict(RUNTIME_DEFAULTS,**raw)
    return validate_params(result,complete=False)

def nominal_params(config):
    p=runtime_config(config)
    p['camera_fps']=float(config['camera_randomization'].get('capture_fps',80.))
    for key in set(BOUNDS)-set(p): p[key]=float(config['servo_link'][key]['value'])
    return validate_params(p)

def validate_warp_config(config):
    runtime_config(config)
    cam=config['camera_randomization']
    fps=float(cam.get('capture_fps',80.))
    if not math.isfinite(fps) or not 20<=fps<=100: raise ValueError('Warp capture_fps must be in [20,100]')
    if cam.get('fps_range') is not None or any(float(cam.get(k,0))!=0 for k in ('interval_jitter_fraction','drop_probability','noise_std_rgb')):
        raise NotImplementedError('Warp analytic vision: use perception_and_contact jitter/dropout; RGB and capture jitter are not implemented')
    for section in ('position','attitude','weather'):
        if config[section].get('seed') is not None:
            raise NotImplementedError('Warp uses one root seed; section-specific seed is not implemented: '+section)
    rail=config.get('launch_rail',{})
    for key in ('enabled','invert_ship_180'):
        if key in rail and type(rail[key]) is not bool:raise ValueError('launch_rail.'+key+' must be bool')
    for key,default in [('rail_length_m',.5),('slider_mass_kg',.045),('hook_tip_off_gain',.08)]:
        value=rail.get(key,default)
        if type(value) not in (int,float) or not math.isfinite(value) or value<0 or (key=='rail_length_m' and value==0):
            raise ValueError('invalid launch_rail.'+key)
    hook=rail.get('hook_pos_body_m',[0.,0.,0.])
    if len(hook)!=3 or not all(type(v) in (int,float) and math.isfinite(v) for v in hook):raise ValueError('invalid rail hook position')
    friction=rail.get('rail_friction_mu',.06)
    values=[friction] if not isinstance(friction,dict) else [friction['value'],*friction['range']]
    if not all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in values):raise ValueError('invalid rail friction')
    if isinstance(friction,dict) and friction['range'][0]>friction['range'][1]:raise ValueError('invalid rail friction range')
    if config.get('launch_rail',{}).get('enabled',True):
        stroke=float(config['launch_speed'].get('stroke_m',.5))
        length=float(config.get('launch_rail',{}).get('rail_length_m',.5))
        if abs(stroke-length)>1e-8: raise ValueError('launch_speed.stroke_m must equal launch_rail.rail_length_m for Warp rail')
    return config
