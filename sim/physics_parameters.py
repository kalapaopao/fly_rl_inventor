"""Independent parameter sampling. Acceleration is derived, never randomized."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import json
from pathlib import Path
import numpy as np

CONFIG=_REPO_ROOT/'configs'/'physics_parameters.json'


def load_config(path=CONFIG):
    c=json.loads(Path(path).read_text(encoding='utf-8'))
    if c['mode'] not in ('initial_velocity','force_pulse'):raise ValueError('invalid mode')
    if type(c['randomization_enabled']) is not bool:raise ValueError('randomization_enabled must be boolean')
    if type(c['seed']) is not int or c['seed']<0:raise ValueError('seed must be nonnegative integer')
    for key in ('mass_kg','initial_speed_m_s','force_N','force_duration_s'):
        value=c[key]['value'];limits=np.asarray(c[key]['range'],float)
        if limits.shape!=(2,) or not np.isfinite(limits).all() or not np.isfinite(value):raise ValueError(f'invalid {key}')
        minimum=0 if key in ('initial_speed_m_s','force_N') else np.nextafter(0.,1.)
        if value<minimum or limits[0]<minimum or limits[1]<limits[0]:raise ValueError(f'invalid {key} bounds')
    for key in ('direction_world','initial_position_m','gravity_m_s2'):
        if np.asarray(c[key]).shape!=(3,) or not np.isfinite(c[key]).all():raise ValueError(f'invalid {key}')
    if np.linalg.norm(c['direction_world'])<1e-9:raise ValueError('direction must not be zero')
    if not np.isfinite(c['timestep_s']) or not 0<c['timestep_s']<=.002:raise ValueError('timestep must be in (0,.002]')
    if not np.isfinite(c['seconds']) or c['seconds']<=0:raise ValueError('seconds must be positive')
    if c['initial_position_m'][2]<=.04:raise ValueError('body must start above the desktop')
    return c


def sample(c):
    values={}
    for i,key in enumerate(('mass_kg','initial_speed_m_s','force_N','force_duration_s')):
        rng=np.random.default_rng(np.random.SeedSequence([c['seed'],0x50485953,i]))
        values[key]=float(rng.uniform(*c[key]['range']) if c['randomization_enabled'] else c[key]['value'])
    direction=np.asarray(c['direction_world'],float);direction/=np.linalg.norm(direction)
    if c['mode']=='initial_velocity':
        values['force_N']=0.;values['force_duration_s']=0.
    else:
        values['initial_speed_m_s']=0.
    requested=values['force_duration_s']
    steps=max(1,int(np.floor(requested/c['timestep_s']+.5))) if requested else 0
    values.update(mode=c['mode'],direction_world=direction.tolist(),duration_requested_s=requested,
                  force_steps=steps,force_duration_s=steps*c['timestep_s'])
    values['external_acceleration_m_s2']=values['force_N']/values['mass_kg']
    values['impulse_N_s']=values['force_N']*values['force_duration_s']
    values['force_delta_speed_m_s']=values['impulse_N_s']/values['mass_kg']
    return values
