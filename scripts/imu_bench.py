"""Independent IMU bench, CSV/JSONL logging and live/offline six-axis plots."""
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
from imu_sensor import CONFIG, ImuSampler, add_imu, load_config


def build_model(config, mode='turntable'):
    root=ET.fromstring(desktop.build_scene_xml())
    root.find('option').set('timestep','.001')
    table=root.find("worldbody/body[@name='turntable']")
    if mode=='static':
        # Retain a dynamic body: MuJoCo's world-fixed accelerometer reports zero.
        # Lock the existing hinge for a supported stationary rigid-body test.
        equality=ET.SubElement(root,'equality')
        ET.SubElement(equality,'joint',joint1=desktop.TURNTABLE_JOINT,polycoef='0 0 0 0 0')
    add_imu(root,table,config)
    return ET.tostring(root,encoding='unicode')


class Plot:
    def __init__(self):
        import matplotlib.pyplot as plt
        self.plt=plt;plt.ion()
        self.fig,axes=plt.subplots(2,3,figsize=(11,6))
        self.lines=[];self.rows=deque(maxlen=1000);self.last_update=-1
        for ax,prefix,axis in zip(axes.flat,['accel']*3+['gyro']*3,list('xyz')*2):
            ax.set_title(f'{prefix} {axis} | IMU frame')
            ax.set_xlabel('simulation time (s)')
            ax.set_ylabel('m/s² specific force' if prefix=='accel' else 'rad/s')
            truth,=ax.plot([],[],color='gray',label='truth');measured,=ax.plot([],[],label='measurement')
            ax.legend();self.lines.append((ax,truth,measured,prefix,axis))
        self.fig.tight_layout(rect=(0,0,1,.93));plt.show(block=False)

    def update(self,row,force=False):
        self.rows.append(row)
        if not force and row['sim_time_s']-self.last_update<.05:return
        self.last_update=row['sim_time_s']
        t=[r['sim_time_s'] for r in self.rows]
        for ax,truth,measured,prefix,axis in self.lines:
            truth.set_data(t,[r[f'truth_{prefix}_{axis}'] for r in self.rows])
            measured.set_data(t,[r[f'measured_{prefix}_{axis}'] for r in self.rows])
            ax.relim();ax.autoscale_view()
        self.fig.suptitle(f"IMU frame {row['frame_id']} | t={row['sim_time_s']:.4f}s | valid={row['valid']} | saturated={row['saturated']}")
        self.plt.pause(.001)

    def is_open(self):return self.plt.fignum_exists(self.fig.number)


def main(argv=None):
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--config',default=str(CONFIG))
    p.add_argument('--mode',choices=['static','turntable'],default='turntable')
    p.add_argument('--seconds',type=float,default=10)
    p.add_argument('--rate',type=float,default=1.,help='turntable command rad/s, within ±2')
    p.add_argument('--plot',action='store_true');p.add_argument('--viewer',action='store_true')
    p.add_argument('--replay',help='read existing samples.jsonl; no simulation or writes')
    args=p.parse_args(argv)
    if args.replay:
        plot=Plot()
        with open(args.replay,encoding='utf-8') as stream:
            for line in stream:
                if not plot.is_open():break
                plot.update(json.loads(line),force=True)
        plot.plt.ioff();plot.plt.show();return 0
    if not np.isfinite(args.seconds) or args.seconds<=0 or not np.isfinite(args.rate) or abs(args.rate)>2:
        p.error('seconds must be positive and rate within ±2 rad/s')
    config=load_config(args.config)
    if not config['enabled']:p.error('IMU disabled in configuration')
    xml=build_model(config,args.mode);model=mujoco.MjModel.from_xml_string(xml);data=mujoco.MjData(model)
    if args.mode=='turntable':data.ctrl[0]=args.rate
    mujoco.mj_forward(model,data)
    sampler=ImuSampler(model,config)
    out=Path(desktop.unique_run_dir(desktop.RUNS_ROOT,'imu_'+args.mode))
    (out/'scene.xml').write_text(xml,encoding='utf-8')
    metadata=dict(config=config,arguments=vars(args),python=sys.version,mujoco=mujoco.__version__,
                  numpy=np.__version__,platform=platform.platform(),status='running',
                  coordinate_frame='icm42688_site, right-handed; world Z up',
                  rpy_convention='Rz(yaw) @ Ry(pitch) @ Rx(roll)',
                  truth='MuJoCo ideal site specific force and local angular velocity',
                  measurement='truth + constant bias + density*sqrt(bandwidth) Gaussian noise; clip then optional 16-bit quantization')
    metadata['created_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    metadata['source_sha256']={name:hashlib.sha256(((_REPO_ROOT/'sim'/name) if (_REPO_ROOT/'sim'/name).exists() else (_REPO_ROOT/'scripts'/name)).read_bytes()).hexdigest()
                               for name in ('imu_sensor.py','imu_bench.py','mujoco_desktop_scene.py')}
    metadata['field_schema']={
        'truth_accel_xyz':'ideal specific force, m/s^2, IMU frame',
        'measured_accel_xyz':'simulated accelerometer, m/s^2, IMU frame',
        'truth_gyro_xyz':'ideal angular velocity, rad/s, IMU frame',
        'measured_gyro_xyz':'simulated gyroscope, rad/s, IMU frame',
        'truth_linear_accel_world_xyz':'coordinate acceleration, m/s^2, world frame',
        'truth_rotation_world_from_imu':'row-major 3x3 rotation, maps IMU vectors into world',
        'truth_qpos':'native MuJoCo joint positions (rad for this hinge)',
        'truth_qvel':'native MuJoCo joint velocities (rad/s for this hinge)',
        'sim_time_s':'actual simulation sample time, seconds',
        'scheduled_time_s':'requested sampling time, seconds',
        'valid':'finite and not saturated; synthetic sensor validity, not MCU flags'}
    meta=out/'run.json';meta.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    plot=Plot() if args.plot else None;viewer=None;count=0;started=time.perf_counter()
    print('Experiment:',out,flush=True)
    try:
        if args.viewer:
            from mujoco import viewer as viewer_module
            viewer=viewer_module.launch_passive(model,data)
            viewer.cam.lookat[:]=desktop.TURNTABLE_CENTER+(0,0,.15);viewer.cam.distance=.7
        with (out/'samples.jsonl').open('w',encoding='utf-8') as js,(out/'samples.csv').open('w',newline='',encoding='utf-8') as cs:
            writer=None
            while data.time <= args.seconds+1e-9:
                if viewer is not None and not viewer.is_running():break
                if plot and not plot.is_open():break
                # mj_forward aligns exact sensor truth with the recorded state/time.
                mujoco.mj_forward(model,data)
                row=sampler.sample(data)
                if row:
                    js.write(json.dumps(row,allow_nan=False)+'\n')
                    if writer is None:writer=csv.DictWriter(cs,fieldnames=list(row));writer.writeheader()
                    writer.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in row.items()})
                    count+=1
                    if plot:plot.update(row)
                if viewer and int(round(data.time/.001))%20==0:viewer.sync()
                mujoco.mj_step(model,data)
                if viewer or plot:
                    delay=data.time-(time.perf_counter()-started)
                    if delay>0:time.sleep(min(delay,.01))
        metadata.update(status='complete',samples=count,final_time_s=float(data.time))
    except BaseException as error:
        metadata.update(status='failed',error=str(error),samples=count);raise
    finally:
        meta.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        if viewer:viewer.close()
    print(f'Saved {count} samples to {out}',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
