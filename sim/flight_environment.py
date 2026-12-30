"""Seeded mild ambient conditions and continuous bounded wind, in SI units."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import copy
import json
import math
from pathlib import Path
import numpy as np

CONFIG=_REPO_ROOT/'configs'/'flight_environment.json'


def air_properties(temperature_C,relative_humidity_pct,pressure_Pa):
    t,rh,p=map(float,(temperature_C,relative_humidity_pct,pressure_Pa))
    if not np.isfinite([t,rh,p]).all() or not 0<=t<=40 or not 0<=rh<=100 or not 50000<=p<=110000:
        raise ValueError('air approximation requires 0..40 C, 0..100% RH, 50000..110000 Pa')
    kelvin=t+273.15
    saturation=611.21*math.exp((18.678-t/234.5)*t/(257.14+t))
    vapor=rh*.01*saturation
    if vapor>=p:raise ValueError('water-vapor pressure must be below ambient pressure')
    density=(p-vapor)/(287.05*kelvin)+vapor/(461.495*kelvin)
    # Dry-air approximation; humidity correction of viscosity is not modelled.
    viscosity=1.716e-5*(kelvin/273.)**1.5*(273.+111.)/(kelvin+111.)
    return dict(air_density_kg_m3=density,dynamic_viscosity_Pa_s=viscosity,water_vapor_pressure_Pa=vapor)


def settings(path=None,config=None):
    c=json.loads(Path(path or CONFIG).read_text(encoding='utf-8')) if config is None else copy.deepcopy(config)
    for value in (c['enabled'],c['randomization_enabled'],c['wind']['gust']['enabled']):
        if type(value) is not bool:raise ValueError('environment switches must be boolean')
    if c['seed'] is not None and (type(c['seed']) is not int or c['seed']<0):raise ValueError('invalid environment seed')
    for node in [c['temperature_C'],c['relative_humidity_pct'],c['pressure_Pa'],c['wind']['mean_speed_m_s'],c['wind']['direction_world_deg']]:
        bounds=np.asarray(node['range'],float)
        if bounds.shape!=(2,) or not np.isfinite([node['value'],*bounds]).all() or not bounds[0]<=node['value']<=bounds[1]:
            raise ValueError('invalid environment value/range')
    # Check every thermodynamic corner of the configured range, even if randomization is off.
    for t in c['temperature_C']['range']:
        for rh in c['relative_humidity_pct']['range']:
            for p in c['pressure_Pa']['range']:air_properties(t,rh,p)
    wind=c['wind'];gust=wind['gust'];amp=np.asarray(gust['amplitude_world_m_s'],float);freq=np.asarray(gust['frequency_hz_range'],float)
    if amp.shape!=(3,) or not np.isfinite(amp).all() or np.any(amp<0):raise ValueError('invalid gust amplitude')
    if freq.shape!=(2,) or not np.isfinite(freq).all() or not 0<freq[0]<=freq[1]:raise ValueError('invalid gust frequency')
    maximum=float(wind['max_total_speed_m_s'])
    if not np.isfinite(maximum) or maximum<=0 or wind['mean_speed_m_s']['range'][0]<0:raise ValueError('invalid wind speed bound')
    pulse=wind.get('gust_pulse')
    pulse_max=0.0
    if pulse and pulse.get('enabled'):
        pr=np.asarray(pulse['peak_speed_m_s']['range'],float)
        if pr.shape!=(2,) or not np.isfinite(pr).all() or pr[0]<0 or pr[0]>pr[1]:raise ValueError('invalid gust_pulse peak_speed_m_s')
        pulse_max=float(pr[1])
    if wind['mean_speed_m_s']['range'][1]+(np.linalg.norm(amp) if gust['enabled'] else 0)+pulse_max>maximum:
        raise ValueError('mean wind plus gust bound exceeds configured maximum; reduce amplitudes or increase maximum explicitly')
    return c


class FlightEnvironment:
    def __init__(self,config,seed=None,air_enabled=True):
        self.config=copy.deepcopy(config);c=self.config
        self.active=c['enabled'] and air_enabled
        chosen=c['seed'] if c['seed'] is not None else seed
        if chosen is None:chosen=int(np.random.SeedSequence().entropy)
        if type(chosen) is not int or chosen<0:raise ValueError('invalid environment seed')
        self.seed=chosen
        streams=[np.random.default_rng(s) for s in np.random.SeedSequence([chosen,0x454E56]).spawn(7)]
        def sample(node,index):
            return float(streams[index].uniform(*node['range'])) if c['randomization_enabled'] else float(node['value'])
        self.temperature_C=sample(c['temperature_C'],0);self.relative_humidity_pct=sample(c['relative_humidity_pct'],1)
        self.pressure_Pa=sample(c['pressure_Pa'],2)
        self.properties=air_properties(self.temperature_C,self.relative_humidity_pct,self.pressure_Pa)
        speed=sample(c['wind']['mean_speed_m_s'],3);angle=math.radians(sample(c['wind']['direction_world_deg'],4))
        self.mean_wind=np.array([speed*math.cos(angle),speed*math.sin(angle),0.])
        gust=c['wind']['gust'];self.amplitude=np.asarray(gust['amplitude_world_m_s'],float) if gust['enabled'] else np.zeros(3)
        self.frequency=(streams[5].uniform(*gust['frequency_hz_range'],size=3) if c['randomization_enabled'] else np.full(3,np.mean(gust['frequency_hz_range'])))
        self.phase=streams[5].uniform(0,2*np.pi,3) if c['randomization_enabled'] else np.zeros(3)
        pulse=c['wind'].get('gust_pulse')
        if pulse and pulse.get('enabled'):
            p_rng=streams[6]
            p_spd=float(p_rng.uniform(*pulse['peak_speed_m_s']['range'])) if c['randomization_enabled'] else float(pulse['peak_speed_m_s']['value'])
            p_az=float(p_rng.uniform(0,2*np.pi)) if c['randomization_enabled'] else 0.0
            self.pulse_vec=np.array([p_spd*math.cos(p_az),p_spd*math.sin(p_az),0.0])
            self.pulse_start_s=float(p_rng.uniform(*pulse['start_s_range'])) if c['randomization_enabled'] else float(np.mean(pulse['start_s_range']))
            self.pulse_dur_s=float(p_rng.uniform(*pulse['duration_s_range'])) if c['randomization_enabled'] else float(np.mean(pulse['duration_s_range']))
        else:
            self.pulse_vec=np.zeros(3);self.pulse_start_s=0.0;self.pulse_dur_s=1.0

    def wind_at(self,time_s):
        t=float(time_s)
        w=self.mean_wind+self.amplitude*np.sin(2*np.pi*self.frequency*t+self.phase)
        if np.any(self.pulse_vec) and self.pulse_start_s<=t<=self.pulse_start_s+self.pulse_dur_s:
            tau=(t-self.pulse_start_s)/max(self.pulse_dur_s,1e-6)
            w=w+self.pulse_vec*(0.5*(1.0-math.cos(2.0*math.pi*tau)))
        return w

    def override_aero(self,config):
        if self.active:
            config.update({k:self.properties[k] for k in ('air_density_kg_m3','dynamic_viscosity_Pa_s')})
            config['wind_world_m_s']=self.wind_at(0).tolist()
            config['air_property_source']='flight_environment'

    def apply(self,model,time_s):
        if self.active:
            model.opt.density=self.properties['air_density_kg_m3'];model.opt.viscosity=self.properties['dynamic_viscosity_Pa_s']
            model.opt.wind[:]=self.wind_at(time_s)

    def metadata(self):
        return dict(config=self.config,applied_to_physics=self.active,effective_seed=self.seed,
                    temperature_C=self.temperature_C,relative_humidity_pct=self.relative_humidity_pct,pressure_Pa=self.pressure_Pa,
                    **self.properties,mean_wind_world_m_s=self.mean_wind.tolist(),gust_amplitude_world_m_s=self.amplitude.tolist(),
                    gust_frequency_hz=self.frequency.tolist(),gust_phase_rad=self.phase.tolist(),
                    formula_sources=['https://www.eol.ucar.edu/data-software/conventions-and-standards/water-vapor-pressure-formulations',
                                     'https://www.grc.nasa.gov/WWW/winddocs/user/keywords/viscosity.html',
                                     'https://doc.comsol.com/6.3/doc/com.comsol.help.cfd/cfd_ug_fluidflow_high_mach.08.43.html'])

    def observation(self,model,time_s):
        return dict(environment_applied=self.active,ambient_temperature_C=self.temperature_C,
                    ambient_relative_humidity_pct=self.relative_humidity_pct,ambient_pressure_Pa=self.pressure_Pa,
                    air_density_kg_m3=float(model.opt.density),air_dynamic_viscosity_Pa_s=float(model.opt.viscosity),
                    wind_world_m_s=model.opt.wind.tolist())
