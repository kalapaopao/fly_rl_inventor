"""Analytic IMU acceptance tests; writes a fresh report, never touches hardware."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
import mujoco_desktop_scene as desktop
from imu_sensor import add_imu,load_config,ImuSampler
from imu_bench import build_model


def main():
    c=load_config();c.update(noise_enabled=False,quantize_16bit=False)
    results={}
    def check(name,condition):
        results[name]=bool(condition)
        if not condition:raise AssertionError(name)
    m=mujoco.MjModel.from_xml_string(build_model(c,'static'));d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    check('static_specific_force',np.allclose(d.sensor('icm42688_accel_truth').data,[0,0,9.81]))
    check('static_gyro_zero',np.allclose(d.sensor('icm42688_gyro_truth').data,0))
    sampler=ImuSampler(m,c);rows=[]
    for i in range(1001):
        d.time=i*.001;r=sampler.sample(d)
        if r:rows.append(r)
    check('200hz_201_inclusive_samples',len(rows)==201)
    check('timestamps_frame_ids',all(r['frame_id']==i and abs(r['sim_time_s']-i/200)<1e-10 for i,r in enumerate(rows)))
    check('noiseless_measurement_equals_truth',all(np.isclose(r['measured_accel_z'],r['truth_accel_z']) for r in rows))
    m=mujoco.MjModel.from_xml_string(build_model(c));d=mujoco.MjData(m)
    d.qvel[0]=1.2;d.ctrl[0]=1.2;mujoco.mj_forward(m,d)
    check('turntable_gyro_rad_s',np.allclose(d.sensor('icm42688_gyro_truth').data,[0,0,1.2]))
    check('offset_centripetal',np.isclose(d.sensor('icm42688_accel_truth').data[0],-1.2**2*c['mount_position_m'][0],atol=1e-9))
    # Rotate sensor 90 degrees about X: world up becomes sensor +Y.
    tilted={**c,'mount_rpy_deg':[90,0,0]}
    mt=mujoco.MjModel.from_xml_string(build_model(tilted,'static'));dt=mujoco.MjData(mt);mujoco.mj_forward(mt,dt)
    check('mount_axis_transform',np.allclose(dt.sensor('icm42688_accel_truth').data,[0,9.81,0],atol=1e-9))
    root=ET.fromstring('<mujoco><option gravity="0 0 -9.81"/><worldbody><body name="test"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body></worldbody></mujoco>')
    add_imu(root,root.find('worldbody/body'),c)
    mf=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'));df=mujoco.MjData(mf);mujoco.mj_forward(mf,df)
    check('freefall_zero_specific_force',np.allclose(df.sensor('icm42688_accel_truth').data,0,atol=1e-9))
    noisy={**c,'noise_enabled':True};s1,s2=ImuSampler(mt,noisy),ImuSampler(mt,noisy)
    check('seed_reproducibility',s1.sample(dt)==s2.sample(dt))
    saturated={**c,'accel_bias_m_s2':[1000,0,0]};r=ImuSampler(mt,saturated).sample(dt)
    check('range_saturation_invalid',r['saturated'] and not r['valid'])
    from dart_base_scene import patch_dart_xml,write_patched_dart,build_settling_scene_xml
    out=Path(desktop.unique_run_dir(desktop.RUNS_ROOT,'imu_acceptance'))
    f=write_patched_dart(str(out/'ship.xml'))
    ship=mujoco.MjModel.from_xml_string(build_settling_scene_xml(f))
    check('ship_sensor_site',ship.sensor('icm42688_gyro_truth').dim==3)
    check('ship_mass_and_dof',np.isclose(ship.body_mass[ship.body('base_link').id],.2092) and ship.nv==6)
    # CSV and JSONL consistency for the latest recorded experiments.
    for mode in ('static','turntable'):
        paths=sorted(Path(desktop.RUNS_ROOT).glob('imu_'+mode+'_*/samples.jsonl'))
        latest=paths[-1];records=[json.loads(line) for line in latest.read_text().splitlines()]
        with latest.with_suffix('.csv').open() as stream:csvrows=list(csv.DictReader(stream))
        check(mode+'_csv_jsonl_match',len(records)==len(csvrows) and all(float(a['sim_time_s'])==b['sim_time_s'] for a,b in zip(csvrows,records)))
    (out/'report.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2));print('Report:',out)


if __name__=='__main__':main()
