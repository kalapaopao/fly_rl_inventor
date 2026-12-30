"""Unified-source routing, counts, seeds and live record consistency checks."""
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
import mujoco
import numpy as np
from simulation_randomization import settings,resolve_seed,sensor_seed,catalog
from flight_environment import FlightEnvironment,settings as weather_settings
from ship_launch_trial import release_scene
from imu_sensor import load_config
from front_camera import settings as camera_settings,CaptureClock


def main():
    from mujoco_desktop_scene import unique_run_dir,RUNS_ROOT
    out=Path(unique_run_dir(RUNS_ROOT,'randomization_check'));c=settings();checks=[]
    xml,direction,initial=release_scene(42,randomization=c)
    old_xml,old_direction,old_initial=release_scene(42)
    np.testing.assert_array_equal(direction,old_direction);assert initial==old_initial
    checks.append('unified defaults preserve scene sampling from legacy files')
    weather=FlightEnvironment(weather_settings(config=c['weather']),seed=42)
    imu=load_config(noise_overrides=c['imu_noise'])
    data=catalog(c,initial,weather,imu)
    assert data['environment_inputs_defined']==data['environment_inputs_active']==16
    assert data['counts_by_group']==dict(initial=5,weather=5,gust=6)
    assert data['measurement_noise_channels_per_imu_sample']==6
    assert not any(data['camera_random_options'].values())
    assert not {'air_density_kg_m3','dynamic_viscosity_Pa_s','launch_x','launch_y'}&{r['key'] for r in data['environment_scalar_inputs']}
    checks.append('16 independent inputs; derived values excluded; sensor noise separate')
    fixed=copy.deepcopy(c);fixed['seed']=71
    assert resolve_seed(42,fixed)==42 and resolve_seed(None,fixed)==71
    fresh=[resolve_seed(None,c) for _ in range(2)];assert all(type(v) is int and 0<=v<2**32 for v in fresh)
    assert sensor_seed(42,0x494D55)!=sensor_seed(42,0x43414D)
    assert sensor_seed(42,0x494D55)==sensor_seed(42,0x494D55)
    checks.append('CLI/config seeds and independent reproducible sensor streams')
    changed=copy.deepcopy(c);changed['position']['height'].update(min_m=.6,max_m=.6)
    changed['attitude']['randomize_on_start']=False
    _,_,other=release_scene(42,randomization=changed)
    assert abs(other['position']['height_m']-.6)<1e-12 and other['pitch_deg']==33 and other['yaw_offset_deg']==0
    changed['weather']['temperature_C'].update(value=24,range=[24,24])
    e=FlightEnvironment(weather_settings(config=changed['weather']),seed=42)
    assert e.temperature_C==24
    checks.append('single-file height, attitude and temperature edits reach active sampling')
    overrides=copy.deepcopy(c['camera_randomization']);overrides.update(fps_range=[20,30],seed=sensor_seed(42,0x43414D))
    cam=camera_settings(sensor_overrides=overrides);clock=CaptureClock(cam['sensor']);same=CaptureClock(cam['sensor'])
    assert 20<=clock.fps<=30 and clock.fps==same.fps
    checks.append('single-file camera random FPS override and repeatability')
    from trial_overlays import draw
    m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    before=d.qpos.copy();overlay=mujoco.MjvScene(m,maxgeom=1000);draw(overlay,m,d,c['position'],direction)
    assert overlay.ngeom>250;np.testing.assert_array_equal(before,d.qpos)
    checks.append('helper overlays draw without changing physical state')
    report=dict(checks=checks,count=len(checks),fresh_start_seeds=fresh,counts=data['counts_by_group'])
    (out/'results.json').write_text(json.dumps(report,indent=2));print(out,json.dumps(report),flush=True)


if __name__=='__main__':main()
