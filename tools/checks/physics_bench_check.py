"""Analytic checks for the independent free-body bench, without target aiming."""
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
import csv
import json
from pathlib import Path
import mujoco
import numpy as np
from physics_parameters import load_config,sample
from physics_bench import build_model,initialize,force_at_step,main as run
from imu_sensor import load_config as load_imu
from mujoco_desktop_scene import unique_run_dir,RUNS_ROOT


def simulate(c,end):
    p=sample(c);imu=load_imu();imu.update(mount_position_m=[0,0,0],noise_enabled=False,quantize_16bit=False)
    m=mujoco.MjModel.from_xml_string(build_model(c,p,imu));d=mujoco.MjData(m);initialize(m,d,c,p)
    body=m.body('test_body').id
    for i in range(round(end/m.opt.timestep)):
        d.xfrc_applied[body,:3]=force_at_step(p,i);mujoco.mj_step(m,d)
    d.xfrc_applied[body,:3]=force_at_step(p,round(end/m.opt.timestep));mujoco.mj_forward(m,d)
    return m,d,p


def main():
    results={}
    def check(name,condition):
        results[name]=bool(condition)
        if not condition:raise AssertionError(name)
    c=load_config();c['mode']='initial_velocity';m,d,p=simulate(c,.2)
    check('initial_velocity_free_motion',np.allclose(d.qvel[:3],[1,0,-1.962],atol=1e-8))
    expected=np.asarray(c['initial_position_m'])+np.array([1,0,0])*.2+.5*np.asarray(c['gravity_m_s2'])*.2**2
    check('ballistic_position_timestep_error',np.max(abs(d.qpos[:3]-expected))<.0011)
    check('freefall_imu_specific_force_zero',np.allclose(d.sensor('icm42688_accel_truth').data,0,atol=1e-8))
    check('inactive_force_zero',p['force_N']==0 and p['force_steps']==0)
    c['mode']='force_pulse';m,d,p=simulate(c,.05)
    check('force_mass_acceleration',np.allclose(d.qacc[:3],[4,0,-9.81]))
    check('imu_measures_specific_force',np.allclose(d.sensor('icm42688_accel_truth').data,[4,0,0]))
    check('force_at_com_no_rotation',np.allclose(d.qvel[3:],0,atol=1e-8))
    m,d,p=simulate(c,.2)
    check('finite_impulse_velocity',np.isclose(d.qvel[0],p['impulse_N_s']/p['mass_kg'],atol=1e-9))
    check('pulse_switch_off',np.allclose(d.xfrc_applied,0) and np.allclose(d.qacc[:3],c['gravity_m_s2']))
    c2=copy.deepcopy(c);c2['mass_kg']['value']*=2;m2,d2,p2=simulate(c2,.2)
    check('double_mass_half_delta_velocity',np.isclose(d2.qvel[0],d.qvel[0]/2))
    m,d,p=simulate(c,2)
    check('floor_support_after_drop',d.ncon>0 and abs(d.qpos[2]-.02)<.002 and np.linalg.norm(d.qvel)<.01)
    c['randomization_enabled']=True
    check('seed_reproduces_parameters',sample(c)==sample(c))
    for seed in range(100):
        c['seed']=seed;q=sample(c)
        assert .2<=q['mass_kg']<=.3 and .5<=q['force_N']<=1.5
        assert q['initial_speed_m_s']==0 and np.isclose(q['external_acceleration_m_s2'],q['force_N']/q['mass_kg'])
        assert abs(q['force_duration_s']-q['duration_requested_s'])<=c['timestep_s']/2+1e-12
    check('100_seed_ranges_and_dependencies',True)
    out=Path(unique_run_dir(RUNS_ROOT,'physics_acceptance'))
    # Exercise actual logging twice; fresh directories are mandatory.
    before=set(Path(RUNS_ROOT).glob('physics_initial_velocity_*'))
    for _ in range(2):run(['--mode','initial_velocity','--seconds','.05','--seed','7'])
    paths=set(Path(RUNS_ROOT).glob('physics_initial_velocity_*'))-before
    check('history_not_overwritten',len(paths)==2)
    records=[]
    for path in paths:
        rows=[json.loads(s) for s in (path/'samples.jsonl').read_text().splitlines()]
        with (path/'samples.csv').open() as f:csvrows=list(csv.DictReader(f))
        assert len(rows)==len(csvrows)==11
        assert all(row['frame_id']==i and abs(row['sim_time_s']-i*.005)<1e-9 for i,row in enumerate(rows))
        assert json.loads(csvrows[-1]['truth_position_world_m'])==rows[-1]['truth_position_world_m']
        meta=json.loads((path/'run.json').read_text());assert meta['status']=='complete' and 'source_sha256' in meta
        records.append(rows)
    check('csv_jsonl_units_timestamps_versions',True)
    check('seed_reproduces_full_sensor_records',records[0]==records[1])
    (out/'report.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2));print(out)


if __name__=='__main__':main()
