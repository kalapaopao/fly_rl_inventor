"""Thermodynamic consistency, bounded wind and reproducible native-air trials."""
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
import copy
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from flight_environment import settings,FlightEnvironment,air_properties
from flight_aerodynamics import settings as air_settings,configure,initialize_fins
from ship_launch_trial import release_scene


def integrate(model,environment,direction,flight,seconds):
    d=mujoco.MjData(model);initialize_fins(model,d,flight);d.qvel[:3]=16*direction
    for _ in range(round(seconds/model.opt.timestep)):
        environment.apply(model,d.time);mujoco.mj_step(model,d)
        assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
        assert not any(w.number for w in d.warning)
    environment.apply(model,d.time);mujoco.mj_forward(model,d)
    return d


def main():
    from mujoco_desktop_scene import unique_run_dir,RUNS_ROOT
    out=Path(unique_run_dir(RUNS_ROOT,'environment_check'));c=settings();checks=[]
    dry=air_properties(20,0,101325);wet=air_properties(20,50,101325)
    assert abs(dry['air_density_kg_m3']-1.2041)<1e-4
    assert abs(wet['water_vapor_pressure_Pa']-1169.17)<1.
    assert abs(dry['dynamic_viscosity_Pa_s']-1.814e-5)<1e-7
    assert wet['air_density_kg_m3']<dry['air_density_kg_m3']
    assert air_properties(25,0,101325)['air_density_kg_m3']<dry['air_density_kg_m3']
    assert air_properties(20,0,100000)['air_density_kg_m3']<dry['air_density_kg_m3']
    assert air_properties(25,0,101325)['dynamic_viscosity_Pa_s']>dry['dynamic_viscosity_Pa_s']
    checks.append('reference properties and T/RH/P trends')
    for bad in [(20,-1,101325),(20,101,101325),(float('nan'),50,101325),(50,50,101325)]:
        try:air_properties(*bad)
        except ValueError:pass
        else:raise AssertionError('invalid weather accepted')
    checks.append('invalid thermodynamic inputs rejected')
    for seed in range(1000):
        env=FlightEnvironment(c,seed=seed)
        for key in ('temperature_C','relative_humidity_pct','pressure_Pa'):
            lo,hi=c[key]['range'];assert lo<=getattr(env,key)<=hi
        assert np.linalg.norm(env.mean_wind)+np.linalg.norm(env.amplitude)<=c['wind']['max_total_speed_m_s']
    checks.append('1000 seeded ambient samples and analytical wind bound')
    env=FlightEnvironment(c,seed=42);times=np.linspace(0,10,10001);winds=np.array([env.wind_at(t) for t in times])
    assert np.linalg.norm(winds,axis=1).max()<1.
    assert np.abs(np.diff(winds,axis=0)).max()<.0003
    same=FlightEnvironment(c,seed=42);np.testing.assert_array_equal(winds,np.array([same.wind_at(t) for t in times]))
    np.testing.assert_array_equal(env.wind_at(.25),env.wind_at(.25))
    assert env.metadata()==same.metadata()
    assert not np.array_equal(env.wind_at(1),FlightEnvironment(c,seed=43).wind_at(1))
    checks.append('continuous wind, same seed reproducibility and independent time evaluation')
    xml,direction,_=release_scene(42);flight=air_settings();env.override_aero(flight);x,meta=configure(xml,flight)
    m=mujoco.MjModel.from_xml_string(x);a=integrate(m,env,direction,meta['config'],1.5)
    b=integrate(m,same,direction,meta['config'],1.5)
    np.testing.assert_array_equal(a.qpos,b.qpos);np.testing.assert_array_equal(a.qvel,b.qvel)
    np.testing.assert_array_equal(m.opt.gravity,[0,0,-9.81]);checks.append('identical seeded trajectories and unchanged gravity')
    off=copy.deepcopy(c);off['enabled']=False;disabled=FlightEnvironment(off,seed=42)
    baseline=air_settings();saved=copy.deepcopy(baseline);disabled.override_aero(baseline);assert baseline==saved
    x,meta=configure(xml,baseline);bm=mujoco.MjModel.from_xml_string(x)
    before=(bm.opt.density,bm.opt.viscosity,bm.opt.wind.copy());disabled.apply(bm,3)
    assert (bm.opt.density,bm.opt.viscosity)==before[:2];np.testing.assert_array_equal(bm.opt.wind,before[2])
    noair=FlightEnvironment(c,seed=42,air_enabled=False);noair.apply(bm,3)
    np.testing.assert_array_equal(bm.opt.wind,before[2]);checks.append('disabled environment and no-aero leave native options untouched')
    landing=[]
    for seed in (0,7):
        x,direction,_=release_scene(seed);e=FlightEnvironment(c,seed=seed);f=air_settings();e.override_aero(f);x,meta=configure(x,f)
        mm=mujoco.MjModel.from_xml_string(x);d=integrate(mm,e,direction,meta['config'],10)
        speed=float(np.linalg.norm(d.qvel[:3]));assert speed<.02
        landing.append(dict(seed=seed,final_speed_m_s=speed,warnings={}))
    checks.append('two seeded complete landings without warnings')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot(times,winds);axes[0].set_title('Seed 42 mild wind XYZ (m/s)');axes[0].set_xlabel('Simulation time (s)')
    temperatures=np.linspace(18,28,100)
    for rh in (40,55,65):axes[1].plot(temperatures,[air_properties(t,rh,101325)['air_density_kg_m3'] for t in temperatures],label=f'RH {rh}%')
    axes[1].set_title('Moist-air density (kg/m3)');axes[1].set_xlabel('Temperature (C)');axes[1].legend()
    for ax in axes:ax.grid()
    fig.tight_layout();fig.savefig(out/'environment.png');plt.close(fig)
    result=dict(checks=checks,count=len(checks),properties_at_20C=dry,seed42=env.metadata(),max_sampled_wind_m_s=float(np.linalg.norm(winds,axis=1).max()),landings=landing)
    (out/'results.json').write_text(json.dumps(result,indent=2));print(out,json.dumps(result),flush=True)


if __name__=='__main__':main()
