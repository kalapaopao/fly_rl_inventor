"""Generic free-body experiments; no target, guidance, spacecraft or RL imports."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import csv
import datetime
import hashlib
import json
import platform
import sys
import time
from collections import deque
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
import mujoco_desktop_scene as desktop
from imu_sensor import load_config as imu_config,add_imu,ImuSampler
from imu_bench import Plot
from physics_parameters import CONFIG,load_config,sample


def build_model(c,parameters,imu):
    root=ET.fromstring(desktop.build_scene_xml())
    root.find('worldbody').remove(root.find("worldbody/body[@name='turntable']"))
    root.remove(root.find('actuator'))
    root.find('option').set('timestep',str(c['timestep_s']))
    root.find('option').set('gravity',' '.join(map(str,c['gravity_m_s2'])))
    root.find('option/flag').set('contact','enable')
    body=ET.SubElement(root.find('worldbody'),'body',name='test_body',pos=' '.join(map(str,c['initial_position_m'])))
    ET.SubElement(body,'freejoint',name='test_free')
    ET.SubElement(body,'geom',name='test_box',type='box',size='.04 .03 .02',mass=str(parameters['mass_kg']),rgba='.15 .45 .85 1',friction='.8 .01 .001')
    add_imu(root,body,imu)
    return ET.tostring(root,encoding='unicode')


def initialize(model,data,c,p):
    mujoco.mj_resetData(model,data)
    data.qvel[:3]=np.array(p['direction_world'])*p['initial_speed_m_s']
    mujoco.mj_forward(model,data)


def force_at_step(p,step):
    return np.asarray(p['direction_world'])*p['force_N'] if step<p['force_steps'] else np.zeros(3)


class PhysicsPanel:
    def __init__(self,parameters):
        self.imu=Plot();self.plt=self.imu.plt
        self.fig,self.axes=self.plt.subplots(2,1,figsize=(9,6));self.rows=deque(maxlen=1000);self.last=-1
        self.lines=[]
        for ax,key,unit in zip(self.axes,['truth_velocity_world_m_s','truth_acceleration_world_m_s2'],['m/s','m/s²']):
            ax.set_ylabel(unit);ax.set_xlabel('simulation time (s)')
            self.lines.append((key,[ax.plot([],[],label=axis)[0] for axis in 'XYZ']))
            ax.legend()
        self.fig.suptitle(f"{parameters['mode']} | mass={parameters['mass_kg']:.4g}kg | v0={parameters['initial_speed_m_s']:.4g}m/s\n"
                          f"F={parameters['force_N']:.4g}N | duration={parameters['force_duration_s']:.4g}s | F/m={parameters['external_acceleration_m_s2']:.4g}m/s²")
        self.fig.tight_layout(rect=(0,0,1,.88));self.plt.show(block=False)

    def update(self,row):
        self.imu.update(row);self.rows.append(row)
        if row['sim_time_s']-self.last<.05:return
        self.last=row['sim_time_s'];t=[r['sim_time_s'] for r in self.rows]
        for ax,(key,lines) in zip(self.axes,self.lines):
            for i,line in enumerate(lines):line.set_data(t,[r[key][i] for r in self.rows])
            ax.relim();ax.autoscale_view()
        self.fig.canvas.draw_idle()

    def is_open(self):return self.imu.is_open() and self.plt.fignum_exists(self.fig.number)


def main(argv=None):
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--config',default=str(CONFIG))
    parser.add_argument('--mode',choices=['initial_velocity','force_pulse'])
    parser.add_argument('--seed',type=int);parser.add_argument('--randomize',action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument('--seconds',type=float);parser.add_argument('--viewer',action='store_true');parser.add_argument('--plot',action='store_true')
    parser.add_argument('--replay',help='existing experiment directory, read-only replay')
    args=parser.parse_args(argv)
    if args.replay:
        path=Path(args.replay);meta=json.loads((path/'run.json').read_text());panel=PhysicsPanel(meta['parameters'])
        with (path/'samples.jsonl').open() as stream:
            for line in stream:
                if not panel.is_open():break
                panel.update(json.loads(line))
        panel.plt.ioff();panel.plt.show();return 0
    c=load_config(args.config)
    for key,value in [('mode',args.mode),('seed',args.seed),('seconds',args.seconds),('randomization_enabled',args.randomize)]:
        if value is not None:c[key]=value
    if c['seed']<0 or not np.isfinite(c['seconds']) or c['seconds']<=0:parser.error('invalid seed or duration')
    p=sample(c);imu=imu_config()
    if not imu['enabled']:parser.error('IMU must be enabled for this experiment')
    # COM-mounted sensor; bench-local override is saved, original config untouched.
    imu.update(mount_position_m=[0,0,0],mount_rpy_deg=[0,0,0],seed=c['seed'])
    xml=build_model(c,p,imu);model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model);initialize(model,data,c,p)
    body=model.body('test_body').id;sampler=ImuSampler(model,imu)
    out=Path(desktop.unique_run_dir(desktop.RUNS_ROOT,'physics_'+p['mode']));(out/'scene.xml').write_text(xml)
    metadata=dict(status='running',config=c,parameters=p,imu_config=imu,arguments=vars(args),
                  created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),python=sys.version,
                  mujoco=mujoco.__version__,numpy=np.__version__,platform=platform.platform(),
                  units={'position':'m, world','velocity':'m/s, world','force':'N, world at COM','mass':'kg',
                         'acceleration':'m/s^2, world; actual includes contacts','imu_accel':'m/s^2, local specific force','imu_gyro':'rad/s, local','time':'s, simulation'},
                  notes='F/m is external-only. F/m + gravity assumes no contact. Contact acceleration is measured from solver, never randomized.')
    metadata['source_sha256']={name:hashlib.sha256(((_REPO_ROOT/'sim'/name) if (_REPO_ROOT/'sim'/name).exists() else (_REPO_ROOT/'scripts'/name)).read_bytes()).hexdigest() for name in ['physics_bench.py','physics_parameters.py','imu_sensor.py','mujoco_desktop_scene.py']}
    meta=out/'run.json';meta.write_text(json.dumps(metadata,indent=2));print('Experiment:',out,flush=True)
    viewer=None;panel=None;count=0;step=0;started=time.perf_counter();steps=int(np.floor(c['seconds']/model.opt.timestep+1e-9))
    try:
        if args.plot:panel=PhysicsPanel(p)
        if args.viewer:
            from mujoco import viewer as viewer_module
            viewer=viewer_module.launch_passive(model,data);viewer.cam.lookat[:]=[0,0,.6];viewer.cam.distance=2.5
        with (out/'samples.jsonl').open('w') as js,(out/'samples.csv').open('w',newline='') as cs:
            writer=None
            for step in range(steps+1):
                if viewer is not None and not viewer.is_running():break
                if panel and not panel.is_open():break
                force=force_at_step(p,step);data.xfrc_applied[:]=0;data.xfrc_applied[body,:3]=force
                mujoco.mj_forward(model,data)
                row=sampler.sample(data)
                if row:
                    row.update(truth_position_world_m=data.xpos[body].tolist(),truth_velocity_world_m_s=data.qvel[:3].tolist(),
                               truth_acceleration_world_m_s2=data.qacc[:3].tolist(),external_force_world_N=force.tolist(),
                               external_acceleration_world_m_s2=(force/p['mass_kg']).tolist(),
                               expected_free_acceleration_world_m_s2=(force/p['mass_kg']+model.opt.gravity).tolist(),
                               mass_kg=p['mass_kg'],force_active=bool(np.any(force)),contacts=int(data.ncon))
                    js.write(json.dumps(row,allow_nan=False)+'\n')
                    if writer is None:writer=csv.DictWriter(cs,fieldnames=list(row));writer.writeheader()
                    writer.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in row.items()});count+=1
                    if panel:panel.update(row)
                if viewer and step%20==0:
                    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                      f"{p['mode']} | t={data.time:.3f}s",f"m={p['mass_kg']:.3g}kg v0={p['initial_speed_m_s']:.3g}m/s\nF={np.linalg.norm(force):.3g}N duration={p['force_duration_s']:.3g}s\nF/m={np.linalg.norm(force)/p['mass_kg']:.3g}m/s2"));viewer.sync()
                if step==steps:break
                mujoco.mj_step(model,data)
                if viewer or panel:
                    delay=data.time-(time.perf_counter()-started)
                    if delay>0:time.sleep(min(delay,.01))
        metadata.update(status='complete' if step==steps else 'stopped',samples=count,final_time_s=float(data.time))
    except BaseException as error:
        metadata.update(status='failed',error=str(error),samples=count);raise
    finally:
        meta.write_text(json.dumps(metadata,indent=2))
        if viewer:viewer.close()
    print('Saved',count,'samples to',out,flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
