"""One recorded launch episode; reset creates a new episode, never overwrites."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import csv
import datetime
import json
import time
from pathlib import Path
import mujoco
import numpy as np
from imu_sensor import ImuSampler
from rigid_state import snapshot,save_plots
from mujoco_desktop_scene import unique_run_dir,RUNS_ROOT
SIM_TRIALS_ROOT=Path(RUNS_ROOT)/'sim_trials'
import png_io


class LaunchSession:
    def __init__(self,model,data,direction,speed,seconds,imu,template,xml,camera=None,flight_config=None,environment=None,controller=None,rail_meta=None,target_mode='base'):
        self.m,self.d=model,data
        self.direction,self.speed,self.seconds=np.asarray(direction),speed,seconds
        self.imu,self.template,self.xml,self.camera=imu,template,xml,camera
        self.flight_config=flight_config
        self.environment=environment
        self.controller=controller
        self.target_mode=str(target_mode or 'base').lower()
        self._explicit_aero=False
        self.body=model.body('base_link').id
        joint=model.joint('trial_free').id;self.va=model.jnt_dofadr[joint]
        self.ship_bodies={i for i in range(model.nbody) if model.body_rootid[i]==self.body}
        self.ship_mass_kg=float(sum(model.body_mass[i] for i in self.ship_bodies))
        if rail_meta and rail_meta.get('enabled'):
            from launch_rail import LaunchRailCatapult
            self.rail=LaunchRailCatapult(model,rail_meta,speed,self.ship_mass_kg)
        else:
            self.rail=None
        self.active=False;self.phase='READY';self.reason='not launched';self.out=None
        self.last_time=0.;self.last_position=None;self.last_speed=0.
        plate_name='outpost_landing_plate' if self.target_mode=='outpost' else 'base_landing_plate'
        tid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,plate_name)
        if tid>=0:
            self.target_pos=data.geom_xpos[tid].copy()
        else:
            self.target_pos=np.array([-4.183,14.86,1.41] if self.target_mode=='outpost' else [0.,25.,1.124],dtype=float)
        self.reset()

    def _fin_neutral_rad(self):
        """Return 4-fin neutral command (rad), matching RL training frame when an RL controller is active."""
        if self.controller is not None and getattr(self.controller, 'trained_fin_neutral_mode', None) == 'cad_zero':
            tr = [0.0, 0.0, 0.0, 0.0]
            dr = (self.template or {}).get('domain_randomization')
            if dr and dr.get('aero_uncertainty', {}).get('randomization_enabled'):
                tr = list(dr['aero_uncertainty'].get('fin_trim_offsets_deg', [0.0, 0.0, 0.0, 0.0]))
            return np.radians(tr)
        if self.flight_config:
            return np.radians(self.flight_config.get('resolved_fin_neutral_deg', [0., 0., 0., 0.]))
        return np.zeros(4, dtype=float)

    def reset(self):
        if self.active:self.finish('reset','reset requested')
        mujoco.mj_resetData(self.m,self.d)
        if self.flight_config:
            from flight_aerodynamics import initialize_fins, FINS
            initialize_fins(self.m,self.d,self.flight_config)
            if self.controller is not None and getattr(self.controller, 'trained_fin_neutral_mode', None) == 'cad_zero':
                n_rad = self._fin_neutral_rad()
                fin_q = [int(self.m.jnt_qposadr[self.m.joint(name + '_joint').id]) for name in FINS]
                fin_a = [self.m.actuator(name + '_joint_position').id for name in FINS]
                self.d.qpos[fin_q] = n_rad
                self.d.ctrl[fin_a] = n_rad
        if self.rail is not None:
            self.rail.dock(self.d)
        if self.environment:self.environment.apply(self.m,0.)
        mujoco.mj_forward(self.m,self.d)
        self.active=False;self.phase='READY';self.reason='press SPACE to launch'
        self.last_time=0.;self.last_position=self.d.xpos[self.body].copy();self.last_speed=0.
        self.start_position=self.last_position.copy()
        plate_name='outpost_landing_plate' if self.target_mode=='outpost' else 'base_landing_plate'
        tid=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_GEOM,plate_name)
        if tid>=0:self.target_pos=self.d.geom_xpos[tid].copy()
        self.horiz_dist_m=0.;self.path_length_m=0.
        self.altitude_m=float(self.last_position[2]);self.max_altitude_m=self.altitude_m
        self.dist_to_target_m=float(np.linalg.norm(self.last_position-self.target_pos))
        self.min_dist_to_target_m=self.dist_to_target_m
        self.first=None
        self.first_contact_dist_m=None
        self.last_wall_s=0.
        self.expected_time=0.
        self._override_mtime=0.
        if self.camera:self.camera.reset()
        if self.controller:
            self.controller.reset()
            self._sync_live_link_bridge(force=True)

    def start(self):
        if self.phase!='READY':return False
        if self.rail is not None:
            self.rail.dock(self.d)
            if self.flight_config:
                from flight_aerodynamics import FINS,fin_commands
                self.fin_actuators=[self.m.actuator(name+'_joint_position').id for name in FINS]
                if self.controller is not None and getattr(self.controller, 'trained_fin_neutral_mode', None) == 'cad_zero':
                    n_rad = self._fin_neutral_rad()
                    fin_q = [int(self.m.jnt_qposadr[self.m.joint(name + '_joint').id]) for name in FINS]
                    self.d.qpos[fin_q] = n_rad
                    self.d.ctrl[self.fin_actuators] = n_rad
                else:
                    self.d.ctrl[self.fin_actuators]=fin_commands(self.flight_config,0.)
        else:
            self.d.qvel[self.va:self.va+3]=self.speed*self.direction
            if self.flight_config:
                from flight_aerodynamics import FINS,fin_commands
                self.d.qvel[self.va+3:self.va+6]=np.radians(self.flight_config['initial_angular_velocity_body_deg_s'])
                self.fin_actuators=[self.m.actuator(name+'_joint_position').id for name in FINS]
                if self.controller is not None and getattr(self.controller, 'trained_fin_neutral_mode', None) == 'cad_zero':
                    n_rad = self._fin_neutral_rad()
                    fin_q = [int(self.m.jnt_qposadr[self.m.joint(name + '_joint').id]) for name in FINS]
                    self.d.qpos[fin_q] = n_rad
                    self.d.ctrl[self.fin_actuators] = n_rad
                else:
                    self.d.ctrl[self.fin_actuators]=fin_commands(self.flight_config,0.)
        mujoco.mj_forward(self.m,self.d)
        self.sampler=ImuSampler(self.m,self.imu)
        if self.camera:self.camera.reset()
        if self.controller:
            self.controller.reset()
            if hasattr(self.controller,'prepare_launch'):
                self.controller.prepare_launch(self.m,self.d,on_rail=(self.rail is not None))
        SIM_TRIALS_ROOT.mkdir(parents=True,exist_ok=True)
        self.out=Path(unique_run_dir(SIM_TRIALS_ROOT,'ship_launch_trial'))
        (self.out/'scene.xml').write_text(self.xml)
        self.info=json.loads(json.dumps(self.template))
        self.info.update(status='running',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        if 'randomization' in self.info:
            self.info['randomization']['camera_sampled_fps']=self.camera.clock.fps if self.camera else None
            (self.out/'random_parameters.json').write_text(json.dumps(self.info['randomization'],indent=2,ensure_ascii=False),encoding='utf-8')
        self.rows=[];self.first=None;self.camera_count=0
        self.js=(self.out/'samples.jsonl').open('w');self.cs=(self.out/'samples.csv').open('w',newline='')
        self.writer=None;self.camera_log=None
        if self.camera:
            (self.out/'camera').mkdir();self.camera_log=(self.out/'camera_frames.jsonl').open('w')
            self.info['camera_config']=self.camera.config
        self.active=True;self.phase='LAUNCHING' if self.rail is not None else 'FLYING';self.reason=''
        self.start_wall=time.perf_counter()
        self.last_parameter_time=-1.
        self.observe();self.write_report();print('Trial:',self.out,flush=True)
        return True

    def observe(self):
        pos=self.d.xpos[self.body].copy()
        if self.last_position is not None and self.active:
            self.path_length_m+=float(np.linalg.norm(pos-self.last_position))
        self.last_time=float(self.d.time);self.last_position=pos
        self.expected_time=float(self.d.time)
        self.last_speed=float(np.linalg.norm(self.d.qvel[self.va:self.va+3]))
        self.horiz_dist_m=float(np.hypot(pos[0]-self.start_position[0],pos[1]-self.start_position[1]))
        self.altitude_m=float(pos[2])
        if self.altitude_m>self.max_altitude_m:self.max_altitude_m=self.altitude_m
        self.dist_to_target_m=float(np.linalg.norm(pos-self.target_pos))
        if self.dist_to_target_m<self.min_dist_to_target_m:self.min_dist_to_target_m=self.dist_to_target_m
        self.warnings={str(i):int(w.number) for i,w in enumerate(self.d.warning) if w.number}

    def _sync_live_link_bridge(self,force=False):
        if self.controller is None:return
        from vision_mcu_link import LIVE_OVERRIDE_PATH,LIVE_STATE_PATH,write_json_atomic
        if LIVE_OVERRIDE_PATH.exists():
            try:
                mt=LIVE_OVERRIDE_PATH.stat().st_mtime
                if force or mt>self._override_mtime:
                    self._override_mtime=mt
                    cfg=json.loads(LIVE_OVERRIDE_PATH.read_text(encoding='utf-8'))
                    if isinstance(cfg,dict):self.controller.apply_live_config(cfg)
            except Exception:
                pass
        try:
            write_json_atomic(LIVE_STATE_PATH,self.controller.live_snapshot(self.d.time,phase=self.phase))
        except Exception:
            pass

    def write_report(self):
        (self.out/'run.json').write_text(json.dumps(self.info,indent=2))

    def tick(self):
        if not self.active:return
        if self.environment:self.environment.apply(self.m,self.d.time)
        if self.rail is not None and self.rail.on_rail:
            if self.flight_config:
                if self.controller is not None and getattr(self.controller, 'trained_fin_neutral_mode', None) == 'cad_zero':
                    self.d.ctrl[self.fin_actuators]=self._fin_neutral_rad()
                else:
                    from flight_aerodynamics import fin_commands
                    self.d.ctrl[self.fin_actuators]=fin_commands(self.flight_config,0.)
            released=self.rail.step_on_rail(self.d,self.m.opt.timestep)
            self.d.time=float(self.d.time)+float(self.m.opt.timestep)
            if released:
                self.phase='FLYING'
                if self.flight_config:
                    tip=np.array(self.flight_config['initial_angular_velocity_body_deg_s'],dtype=float)
                    tip[0]+=self.rail.hook_release_pitch_rate_deg_s()
                    self.d.qvel[self.va+3:self.va+6]=np.radians(tip)
                self.start_position=self.d.xpos[self.body].copy()
                self.path_length_m=0.
                self.horiz_dist_m=0.
                self.max_altitude_m=float(self.d.xpos[self.body][2])
            mujoco.mj_forward(self.m,self.d)
            self.observe()
            # Step onboard IMU + RL policy during on-rail launch so obs_history & launch memory match Warp GPU training
            if self.controller is not None and getattr(self.controller, 'step_on_rail', False) and self.flight_config:
                row_rail=self.sampler.sample(self.d)
                self.controller.step(self.m,self.d,self.d.time,self.m.opt.timestep,imu_row=row_rail,on_rail_override=not released)
            if released:
                self.start_position=self.last_position.copy()
                self.horiz_dist_m=0.
                self.path_length_m=0.
            return
        if self.rail is not None:
            self.rail.keep_slider_parked(self.d)
        if self.flight_config and self.flight_config.get('enabled') and self.flight_config.get('model_type')=='panel_strip':
            from flight_aerodynamics import apply_aerodynamics
            if self._explicit_aero:
                apply_aerodynamics(self.m,self.d)
        if self.flight_config and self.controller is None:
            from flight_aerodynamics import fin_commands
            self.d.ctrl[self.fin_actuators]=fin_commands(self.flight_config,self.d.time)
        # mj_step already computes dynamics. Re-evaluate the integrated state
        # only when a timestamped observation is due (or contact first appears).
        # This keeps IMU/truth aligned without a second full solve at every ms.
        due=self.d.time+1e-10>=self.sampler.next_index/self.imu['sample_rate_hz']
        if due or self.camera or self.d.time+self.m.opt.timestep>self.seconds+1e-9 or (self.d.ncon and self.first is None):
            mujoco.mj_forward(self.m,self.d)
        self.observe()
        for contact in self.d.contact:
            b1=self.m.geom_bodyid[contact.geom1];b2=self.m.geom_bodyid[contact.geom2]
            if (b1 in self.ship_bodies)!=(b2 in self.ship_bodies) and self.first is None:
                other=contact.geom2 if b1 in self.ship_bodies else contact.geom1
                self.first_contact_dist_m=self.horiz_dist_m
                self.first=dict(time_s=self.last_time,surface=self.m.geom(other).name,horiz_dist_m=round(self.horiz_dist_m,3),
                                point_world_m=contact.pos.tolist(),
                                body_position_m=self.last_position.tolist(),velocity_world_m_s=self.d.qvel[self.va:self.va+3].tolist())
        row=self.sampler.sample(self.d)
        if self.controller is not None and self.flight_config:
            if getattr(self.controller, 'step_on_rail', False):
                defl_rad=self.controller.step(self.m,self.d,self.d.time,self.m.opt.timestep,imu_row=row,on_rail_override=False)
            else:
                defl_rad=self.controller.step(self.m,self.d,self.d.time,self.m.opt.timestep,imu_row=row)
            neutral_rad=self._fin_neutral_rad()
            self.d.ctrl[self.fin_actuators]=neutral_rad+defl_rad
        if row:
            row.update(snapshot(self.m,self.d));row['contacts']=int(self.d.ncon)
            if self.controller is not None:
                row.update(self.controller.telemetry())
            if self.flight_config:
                from flight_aerodynamics import flight_angles,evaluate_aerodynamics
                row.update(flight_angles(self.m,self.d))
                row['fin_command_rad']=self.d.ctrl[self.fin_actuators].tolist()
                row['air_enabled']=self.flight_config['enabled']
                row['aero_model_type']=self.flight_config.get('model_type','ellipsoid') if self.flight_config['enabled'] else 'off'
                aero_diag=evaluate_aerodynamics(self.m,self.d) if self.flight_config['enabled'] else None
                if aero_diag:
                    row['aero_lift_N']=aero_diag['lift_N']
                    row['aero_drag_N']=aero_diag['drag_N']
                    row['aero_L_over_D']=aero_diag['lift_to_drag']
                    row['fin_wake_factors']=aero_diag['fin_wake_factors']
                    row['fin_stall_fractions']=aero_diag['fin_stall_fractions']
                    row['fin_cp_fractions']=aero_diag['fin_cp_fractions']
                    row['fin_aero_hinge_torque_Nm']=aero_diag['fin_hinge_torque_Nm']
            if self.environment:row.update(self.environment.observation(self.m,self.d.time))
            self.rows.append(row);self.js.write(json.dumps(row,allow_nan=False)+'\n')
            if self.writer is None:self.writer=csv.DictWriter(self.cs,fieldnames=list(row));self.writer.writeheader()
            self.writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})
            if self.last_time-self.last_parameter_time>=.5-1e-9:
                from randomization_panel import write_snapshot
                write_snapshot(self.out,self.m,self.d,self.info,self.camera,row);self.last_parameter_time=self.last_time
                self._sync_live_link_bridge()
        if self.camera:
            packet=self.camera.sample(self.d)
            if packet:
                relative=f"camera/{packet['frame_index']:06d}.png";digest=png_io.write_png(self.out/relative,packet['rgb'])
                frame={k:v for k,v in packet.items() if k!='rgb'}
                frame.update(file=relative,sha256=digest,shape=list(packet['rgb'].shape))
                self.camera_log.write(json.dumps(frame)+'\n');self.camera_count+=1
        if self.warnings:self.finish('physics_warning','physics warning')
        elif self.d.time+self.m.opt.timestep>self.seconds+1e-9:self.finish('complete','time limit')
        else:
            mujoco.mj_step(self.m,self.d)
            if self.rail is not None:
                self.rail.keep_slider_parked(self.d)
            self.expected_time=float(self.d.time)
            if not np.isfinite(self.d.qpos).all() or not np.isfinite(self.d.qvel).all():
                self.finish('failed','non-finite physics state');raise RuntimeError('non-finite physics state')

    def finish(self,status,reason):
        if not self.active:return
        self.active=False;self.phase='ENDED';self.reason=reason
        self.last_wall_s=time.perf_counter()-self.start_wall
        if self.controller is not None:
            self.info['vision_mcu_link']=self.controller.summary()
        if self.rail is not None:
            self.info['launch_rail']=self.rail.summary()
        self.info['flight_metrics']=dict(
            horiz_dist_m=round(self.horiz_dist_m,3),
            path_length_m=round(self.path_length_m,3),
            final_altitude_m=round(self.altitude_m,3),
            max_altitude_m=round(self.max_altitude_m,3),
            final_dist_to_target_m=round(self.dist_to_target_m,3),
            min_dist_to_target_m=round(self.min_dist_to_target_m,3),
            first_contact_dist_m=round(self.first_contact_dist_m,3) if self.first_contact_dist_m is not None else None,
        )
        self.info.update(status=status,end_reason=reason,first_contact=self.first,final_time_s=self.last_time,
                         final_body_position_m=self.last_position.tolist(),final_speed_m_s=self.last_speed,
                         warnings=self.warnings,samples=len(self.rows),camera_frames=self.camera_count,
                         wall_elapsed_s=self.last_wall_s,real_time_factor=self.last_time/max(self.last_wall_s,1e-9))
        # Flush the final instant, including runs shorter than the 10Hz period.
        # A native Reset may already have rewound MjData: retain its last valid
        # snapshot rather than labelling the reset pose as the old flight end.
        if abs(float(self.d.time)-self.last_time)<1e-8:
            from randomization_panel import write_snapshot
            write_snapshot(self.out,self.m,self.d,self.info,self.camera,self.rows[-1] if self.rows else None)
            self._sync_live_link_bridge(force=True)
        self.js.close();self.cs.close()
        if self.camera_log:self.camera_log.close()
        self.write_report()
        print(f"Trial ended: {reason}; t={self.last_time:.3f}s; saved to {self.out}",flush=True)
        if self.rows:
            import matplotlib
            matplotlib.use('Agg')
            save_plots(self.rows,self.out)
            import matplotlib.pyplot as plt
            xyz=np.array([r['position_world_m'] for r in self.rows]);fig,axes=plt.subplots(1,2,figsize=(11,4))
            for ax,j,label in [(axes[0],1,'world Y (m)'),(axes[1],2,'world Z (m)')]:
                ax.plot(xyz[:,0],xyz[:,j]);ax.scatter(xyz[0,0],xyz[0,j],label='release');ax.scatter(xyz[-1,0],xyz[-1,j],label='end')
                ax.set_xlabel('world X (m)');ax.set_ylabel(label);ax.legend();ax.grid()
            fig.tight_layout();fig.savefig(self.out/'trajectory.png');plt.close(fig)
        _prune_sim_trials(max_hits=100,max_non_hits=5)


def _prune_sim_trials(max_hits=100,max_non_hits=5):
    """Keep up to latest 100 hit trials (base_landing_plate) and at most 5 recent non-hit trials."""
    import shutil
    if not SIM_TRIALS_ROOT.exists():return
    try:
        trials=sorted([p for p in SIM_TRIALS_ROOT.iterdir() if p.is_dir()],key=lambda p:p.stat().st_mtime,reverse=True)
        hits=[];non_hits=[]
        for t in trials:
            is_hit=False
            rp=t/'report.json'
            if rp.exists():
                try:
                    d=json.loads(rp.read_text(encoding='utf-8'))
                    fc=d.get('first_contact') or d.get('first_impact') or {}
                    if 'base_landing_plate' in str(fc.get('surface','')) or 'outpost_landing_plate' in str(fc.get('surface','')):is_hit=True
                except Exception:
                    pass
            (hits if is_hit else non_hits).append(t)
        for d in hits[max_hits:]+non_hits[max_non_hits:]:
            shutil.rmtree(d,ignore_errors=True)
    except Exception:
        pass
