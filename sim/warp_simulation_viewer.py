"""Interactive view of the actual Warp training environment; never CPU time integration.

SPACE launch/pause; R reset; N next seed; 1 overview, 2 follow, 3/4 nose, 5 base.
Full original CAD scene by default, kinematically driven by the SAME Warp physics.
Use --collision-view only for the explicit simplified-contact diagnostic view.
Unsupported old ship_launch_trial options are rejected rather than silently using CPU.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import copy
import json
import math
from pathlib import Path
import queue
import time
import numpy as np
import torch
import mujoco
from gpu_dart_env import GpuDartVecEnv
from warp_visual_scene import WarpVisualScene,set_camera,native_simulator,passive_display

class WarpPreview:
    def __init__(self,args):
        from simulation_randomization import settings,resolve_seed
        cfg=settings(args.randomization_config)
        self.args=args;self.seed=resolve_seed(args.seed,cfg);self.finished=False
        if args.randomization_config:
            from dart_rl_env import build_fast_scene_bundle
            bundle=build_fast_scene_bundle(use_rail=not args.no_rail,randomization_config_path=args.randomization_config)
        else:bundle=None
        self.env=GpuDartVecEnv(num_envs=1,device='cuda',backend='warp',use_rail=not args.no_rail,
                domain_randomization=not args.no_domain_randomization,curriculum_level=args.curriculum,
                max_flight_s=args.seconds,seed=self.seed,scene_bundle=bundle)
        self.visual=WarpVisualScene(self.env,collision_view=args.collision_view,lite_view=args.lite_view)
        self.model,self.data=self.visual.model,self.visual.data
        if args.no_aero:
            def vacuum(*unused):
                return torch.zeros((1,3),device='cuda'),torch.zeros((1,3),device='cuda'),torch.zeros((1,4),device='cuda')
            self.env._compute_aero_wrench=vacuum
        self.policy=None;self.norm=None
        if args.rl_model:
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
            from train_rl_gpu import _DummyExportEnv
            tag=args.rl_tag;folder=Path(args.rl_model)
            if tag=='best' and not (folder/'best_model.zip').exists():tag='latest'
            self.policy=PPO.load(str(folder/f'{tag}_model.zip'),device='cpu')
            self.norm=VecNormalize.load(str(folder/f'{tag}_vecnorm.pkl'),DummyVecEnv([_DummyExportEnv]))
            self.norm.training=False;self.norm.norm_reward=False
        self.reset(self.seed)
        from warp_link_bridge import WarpLinkBridge
        self.link_bridge=WarpLinkBridge(self.env)
        self.link_bridge.service(force=True)
    def reset(self,seed):
        self.seed=seed;self.env.gen.manual_seed(seed)
        if self.args.speed is not None:
            cfg=self.env.rand_cfg['launch_speed'];cfg['randomization_enabled']=False
            cfg['distance_matched']=False;cfg['value_m_s']=self.args.speed
        self.obs=self.env.reset_all();self.finished=False;self.steps=0
        self.total_reward=0.;self.last_reward=0.
        self.display_parameters={
            "temperature_C": float(self.env.temperature_C[0]),
            "relative_humidity_pct": float(self.env.relative_humidity_pct[0]),
            "pressure_Pa": float(self.env.pressure_Pa[0]) if hasattr(self.env, "pressure_Pa") else 101325.0,
            "rho": float(self.env.rho[0]),
            "m_tot": float(self.env.m_tot[0]),
            "wind_xyz": self.env.wind_mean[0].detach().cpu().numpy().tolist() if hasattr(self.env, "wind_mean") else [0.0, 0.0, 0.0],
            "com_xyz_mm": (self.env.c_base_cur[0].detach().cpu().numpy() * 1000.0).tolist() if hasattr(self.env, "c_base_cur") else [0.0, 0.0, 0.0],
            "cl_cd": [float(self.env.cl_scale[0]), float(self.env.cd_scale[0])] if hasattr(self.env, "cl_scale") else [1.0, 1.0],
            "fin_trim_deg": np.degrees(self.env.fin_neutral_rad[0].detach().cpu().numpy()).tolist() if hasattr(self.env, "fin_neutral_rad") else [0.0]*4,
            "tip_deg_s": np.degrees(self.env.tip_off_rad_s[0].detach().cpu().numpy()).tolist() if hasattr(self.env, "tip_off_rad_s") else [0.0]*3,
            "servo_rate": float(self.env.servo_rate_deg_s[0]) if hasattr(self.env, "servo_rate_deg_s") else 120.0,
            "init_pos": self.env.x_com[0].detach().cpu().numpy().tolist(),
        }
        self.q=self.env._wq[0].detach().cpu().numpy().copy()
        self.fields={name:value[0].detach().cpu().numpy().copy() for name,value in self.env._warp_body_fields.items()}
        self.visual.on_reset()
        self.sync_render()
        if hasattr(self,"link_bridge"): self.link_bridge.on_reset()
    def sync_render(self):
        # Kinematic transforms for drawing only. NO mj_step or mj_forward here.
        time_s=self.result["sim_time_s"] if self.finished else float(self.env.sim_time[0])
        self.visual.sync(self.q,time_s,terminal=self.finished)
    def step(self):
        self.link_bridge.poll()
        if self.finished:return
        if self.policy is None:action=torch.zeros((1,4),device='cuda')
        else:
            obs={k:v.detach().cpu().numpy() for k,v in self.obs.items()}
            action,_=self.policy.predict(self.norm.normalize_obs(obs),deterministic=True)
            action=torch.as_tensor(action,device='cuda')
        self.obs,reward,done,info=self.env.step(action);self.steps+=1
        self.last_reward=float(reward[0]);self.total_reward+=self.last_reward
        if int(self.env._wp.to_torch(self.env._warp_data.overflow).max()):raise RuntimeError('Warp overflow')
        if not all(bool(torch.isfinite(v).all()) for v in self.obs.values()):raise RuntimeError('Non-finite state')
        if bool(done[0]):
            self.finished=True;self.q=info['ep_terminal_qpos'][0].copy()
            self.link_bridge.terminal_snapshot=info["ep_terminal_link"]
            self.result={'backend':'warp','seed':self.seed,'training':False,'steps':self.steps,
                         'termination_code':int(info['ep_term_codes'][0]),'sim_time_s':float(info['ep_term_time'][0]),
                         'min_distance_m':float(info['ep_min_dists'][0]),'overflow':0,
                         'first_contact_code':int(info['ep_first_contact_code'][0]),
                         'render_model':'collision_diagnostic' if self.visual.collision_view else 'full_CAD',
                         'total_reward':self.total_reward,'last_reward':self.last_reward,
                         'first_contact_geom':self.env._warp_geom_names[int(info['ep_first_contact_other_geom'][0])] if int(info['ep_first_contact_other_geom'][0])>=0 else None}
            print(json.dumps(self.result),flush=True)
        else:self.q=self.env._wq[0].detach().cpu().numpy().copy()
        self.sync_render()
    def close(self):
        self.link_bridge.close()
        if self.norm is not None:self.norm.close()


def parser():
    p=argparse.ArgumentParser(description=__doc__, epilog='Legacy RGB camera recording, servo-static and standalone STM32 guided/stabilize/sweep modes are not ported; unsupported options fail without CPU fallback.')
    p.add_argument('--seed',type=int,default=None);p.add_argument('--seconds',type=float,default=3.5)
    p.add_argument('--curriculum',type=float,default=1.)
    p.add_argument('--speed',type=float);p.add_argument('--no-rail',action='store_true')
    p.add_argument('--no-domain-randomization',action='store_true');p.add_argument('--no-aero',action='store_true',help='disable free-flight aero; the shared rail resistance model is unchanged')
    p.add_argument('--ctrl-mode',choices=['open_loop'],default='open_loop')
    p.add_argument('--aero-model',choices=['panel_strip'],default='panel_strip')
    p.add_argument('--randomization-config');p.add_argument('--rl-model');p.add_argument('--rl-tag',choices=['best','latest'],default='best')
    p.add_argument('--viewer',action='store_true');p.add_argument('--headless',action='store_true')
    p.add_argument('--auto-launch',action='store_true');p.add_argument('--output',type=Path);p.add_argument('--snapshot',type=Path)
    p.add_argument('--collision-view',action='store_true',help='explicit 14-geom collision diagnostic; default shows the original full CAD scene')
    p.add_argument('--lite-view',action='store_true',help='omit distant decorative outpost only; retain original ship/base CAD')
    p.add_argument('--no-front-preview',action='store_true',help='compatibility: this Warp view has no separate legacy CPU RGB window')
    return p

def main(argv=None):
    p=parser();a=p.parse_args(argv)
    if not np.isfinite([a.seconds,a.curriculum,a.speed if a.speed is not None else 1.]).all() or a.seconds<=0 or not 0<=a.curriculum<=1.25 or (a.speed is not None and a.speed<=0):p.error('invalid seconds/curriculum/speed')
    for path in [a.output,a.snapshot]:
        if path and path.exists():raise FileExistsError(f'Refusing to overwrite {path}')
    preview=WarpPreview(a)
    print('PHYSICS=MuJoCo Warp CUDA; rendering=kinematic mirror; CPU integration=disabled; no training.',flush=True)
    print('VISUAL=original full CAD' if not a.collision_view else 'VISUAL=explicit collision diagnostic',flush=True)
    print('SPACE launch/pause; R replay; N next seed; 1 overview / 2 follow / 3 front (0 deg) / 4 vision (0 deg) / 5 base / 6 outpost. H guides; P parameters; Z zones; B base move (0.93m/s, +-28cm); TAB native sidebars.',flush=True)
    try:
        if a.headless:
            for _ in range(math.ceil(a.seconds/.02)+3):
                preview.step()
                if preview.finished:break
            if not preview.finished:raise RuntimeError('preview did not terminate')
        else:
            from mujoco import viewer
            keys=queue.SimpleQueue();running=a.auto_launch;view=1
            show_guides=False;show_parameters=False;show_zones=False;region_count=None;last_hud=0.
            slider_bid=mujoco.mj_name2id(preview.model,mujoco.mjtObj.mjOBJ_BODY,'field_base_slider')
            slider_mid=int(preview.model.body_mocapid[slider_bid]) if slider_bid>=0 else -1
            slider_x0=float(preview.model.body_pos[slider_bid,0]) if slider_bid>=0 else 0.0
            bs_cfg=preview.env.rand_cfg.get('base_slider',{})
            base_slider_moving=False;slider_x=float(preview.env.base_slider_x[0].item()) if hasattr(preview.env,'base_slider_x') else 0.0
            slider_dir=1.0;slider_speed=0.465;slider_limit=float(bs_cfg.get('limit_m',0.28))
            team_is_blue=True
            team_led_gids=[]
            for _g in range(preview.model.ngeom):
                _gn=mujoco.mj_id2name(preview.model,mujoco.mjtObj.mjOBJ_GEOM,_g) or ''
                if _gn.startswith(('field_base_slider_color_','field_base_static_color_','field_outpost_color_')):
                    _mid=int(preview.model.geom_matid[_g])
                    _rgba=preview.model.mat_rgba[_mid] if _mid>=0 else preview.model.geom_rgba[_g]
                    if (_rgba[2]>0.7 and _rgba[0]<0.35 and _rgba[1]<0.65) or (_rgba[0]>0.7 and _rgba[1]<0.25 and _rgba[2]<0.25):
                        team_led_gids.append(_g)
            if slider_mid>=0:
                preview.data.mocap_pos[slider_mid,0]=slider_x0+slider_x
                mujoco.mj_forward(preview.model,preview.data)
            last_slider_t=time.perf_counter()
            base_green_x0=float(preview.env.green_world[0].item()) if hasattr(preview.env,'green_world') else 0.0
            base_plate_x0=float(preview.env.landing_target_world[0].item()) if hasattr(preview.env,'landing_target_world') else 0.0
            base_target_x0=float(preview.env.target_world[0].item()) if hasattr(preview.env,'target_world') else 0.0
            is_base_target=(getattr(preview.env,'target_mode','base')=='base')
            next_physics=time.perf_counter()
            display_hz=float(preview.env.rand_cfg["display"]["state_sync_hz"])
            with passive_display(preview.model,preview.data,key_callback=keys.put) as handle:
                with handle.lock():
                    handle.opt.geomgroup[:]=preview.visual.options().geomgroup
                    handle.opt.sitegroup[:]=0
                    native=native_simulator(handle)
                    if native is not None:
                        native.ui0_enable=False;native.ui1_enable=False
                    set_camera(handle.cam,preview,view)
                while handle.is_running():
                    start=time.perf_counter()
                    while not keys.empty():
                        key=keys.get()
                        if key==32:
                            if preview.finished:preview.reset(preview.seed)
                            running=not running
                            next_physics=time.perf_counter()
                        elif key in [ord('R'),ord('r'),ord('N'),ord('n')]:
                            preview.reset(preview.seed+(1 if key in [ord('N'),ord('n')] else 0));running=False;region_count=None
                            slider_x=float(preview.env.base_slider_x[0].item()) if hasattr(preview.env,'base_slider_x') else 0.0
                            if slider_mid>=0:
                                preview.data.mocap_pos[slider_mid,0]=slider_x0+slider_x
                                mujoco.mj_forward(preview.model,preview.data)
                            with handle.lock():set_camera(handle.cam,preview,view)
                        elif key in [49,50,51,52,53,54]:
                            view=key-48
                            with handle.lock():set_camera(handle.cam,preview,view)
                        elif key in [ord('H'),ord('h')]:show_guides=not show_guides;region_count=None
                        elif key in [ord('P'),ord('p')]:show_parameters=not show_parameters
                        elif key in [ord('Z'),ord('z')]:show_zones=not show_zones
                        elif key in [ord('B'),ord('b')]:
                            base_slider_moving=not base_slider_moving
                            last_slider_t=time.perf_counter()
                            print(f'[BASE SLIDER] {"ON" if base_slider_moving else "PAUSED"} (x={slider_x*100:+.1f}cm, v={slider_speed:.2f}m/s, range=±{slider_limit*100:.0f}cm)',flush=True)
                        elif key in [ord('C'),ord('c')]:
                            team_is_blue=not team_is_blue
                            _col=np.array([0.06,0.45,1.0,1.0],dtype=np.float32) if team_is_blue else np.array([1.0,0.06,0.06,1.0],dtype=np.float32)
                            with handle.lock():
                                for _g in team_led_gids:
                                    preview.model.geom_rgba[_g]=_col
                                    _mid=int(preview.model.geom_matid[_g])
                                    if _mid>=0:preview.model.mat_rgba[_mid]=_col
                            print(f'[TEAM LED] Switched to {"BLUE (蓝方)" if team_is_blue else "RED (红方)"} ({len(team_led_gids)} strips)',flush=True)
                        elif key==258:
                            with handle.lock():
                                native=native_simulator(handle)
                                if native is not None:
                                    native.ui0_enable=not native.ui0_enable;native.ui1_enable=native.ui0_enable
                    if base_slider_moving and slider_bid>=0:
                        dt_s=min(0.05,max(0.0,start-last_slider_t))
                        last_slider_t=start
                        slider_x+=slider_dir*slider_speed*dt_s
                        if slider_x>=slider_limit:slider_x=slider_limit;slider_dir=-1.0
                        elif slider_x<=-slider_limit:slider_x=-slider_limit;slider_dir=1.0
                        if slider_mid>=0:
                            preview.data.mocap_pos[slider_mid,0]=slider_x0+slider_x
                        else:
                            preview.model.body_pos[slider_bid,0]=slider_x0+slider_x
                        mujoco.mj_forward(preview.model,preview.data)
                        if is_base_target:
                            preview.env.green_world[0]=base_green_x0+slider_x
                            preview.env.landing_target_world[0]=base_plate_x0+slider_x
                            preview.env.target_world[0]=base_target_x0+slider_x
                            if hasattr(preview.env,'green_world_b'):
                                preview.env.green_world_b[0,0]=base_green_x0+slider_x
                                preview.env.landing_target_world_b[0,0]=base_plate_x0+slider_x
                                preview.env.target_world_b[0,0]=base_target_x0+slider_x
                            if getattr(preview.env,'_wmocap_pos',None) is not None and getattr(preview.env,'_warp_base_slider_mid',-1)>=0:
                                preview.env._wmocap_pos[0,preview.env._warp_base_slider_mid,0]=preview.env._base_slider_x0+slider_x
                    else:
                        last_slider_t=start
                    # At most 1 Warp physics step per render frame so B=1 never stalls the UI (eliminates 6x catch-up freeze)
                    if running and start>=next_physics:
                        preview.step()
                        next_physics=max(start,next_physics+.02)
                        if preview.finished:running=False
                    with handle.lock():
                        # Do not overwrite mouse orbit/zoom every frame.
                        if view==2:handle.cam.lookat[:]=preview.q[:3]
                        handle.opt.geomgroup[:]=preview.visual.options().geomgroup
                        handle.user_scn.ngeom=0
                        if show_guides and not preview.visual.collision_view:
                            from trial_overlays import draw
                            region_count=draw(handle.user_scn,preview.model,preview.data,preview.env.rand_cfg["position"],preview.env.rail_dir[0].cpu().numpy(),region_count)
                        if view==4 and handle.user_scn.ngeom+2<=handle.user_scn.maxgeom:
                            # Key 4: 0-deg horizontal front camera + green beacon detection reticle & top plate marker
                            gpos_v=preview.env.green_light_world.cpu().numpy()
                            ppos_v=preview.env.landing_target_world.cpu().numpy()
                            det_ok_v=bool(preview.env.vis_det[0].item()>0.5)
                            rgba=np.array([1.0,0.92,0.0,0.85],dtype=np.float32) if det_ok_v else np.array([0.6,0.6,0.6,0.35],dtype=np.float32)
                            mujoco.mjv_initGeom(handle.user_scn.geoms[handle.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                                                np.array([0.11,0.015,0.11]),gpos_v,np.eye(3).flatten(),rgba)
                            handle.user_scn.ngeom+=1
                            mujoco.mjv_initGeom(handle.user_scn.geoms[handle.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                                                np.array([0.045,0.0,0.0]),ppos_v,np.eye(3).flatten(),np.array([1.0,0.2,0.2,0.85],dtype=np.float32))
                            handle.user_scn.ngeom+=1
                        if show_zones:
                            b_id=mujoco.mj_name2id(preview.model,mujoco.mjtObj.mjOBJ_BODY,'field_base')
                            b_pos=preview.data.xpos[b_id] if b_id>=0 else np.zeros(3)
                            if handle.user_scn.ngeom+3<=handle.user_scn.maxgeom:
                                p_gid=mujoco.mj_name2id(preview.model,mujoco.mjtObj.mjOBJ_GEOM,'base_landing_plate')
                                if p_gid>=0:
                                    p_sz=np.maximum(preview.model.geom_size[p_gid].copy(),np.array([0.065,0.060,0.018]))
                                    mujoco.mjv_initGeom(handle.user_scn.geoms[handle.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                                                        p_sz,preview.data.geom_xpos[p_gid],preview.data.geom_xmat[p_gid].flatten(),np.array([0.10,0.48,1.0,0.52],dtype=np.float32))
                                    handle.user_scn.ngeom+=1
                                mujoco.mjv_initGeom(handle.user_scn.geoms[handle.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                                                    np.array([0.48,0.16,0.19]),b_pos+np.array([0.0,-0.06,1.06]),np.eye(3).flatten(),np.array([1.0,0.18,0.18,0.22],dtype=np.float32))
                                handle.user_scn.ngeom+=1
                                mujoco.mjv_initGeom(handle.user_scn.geoms[handle.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                                                    np.array([0.42,0.42,0.435]),b_pos+np.array([0.0,0.0,0.435]),np.eye(3).flatten(),np.array([0.15,0.92,0.25,0.18],dtype=np.float32))
                                handle.user_scn.ngeom+=1
                    if start-last_hud>=.1:
                        preview.link_bridge.service("ENDED" if preview.finished else ("RUNNING" if running else "PAUSED"))
                        snap=preview.link_bridge.snapshot('ENDED' if preview.finished else ('FLYING' if running else 'READY'))
                        spd_now=float(preview.env.v_com[0].norm().item())
                        alt_now=float(preview.env.x_com[0,2].item())
                        d_min=float(preview.result['min_distance_m']) if preview.finished else float(preview.env.min_dist[0].item())
                        vis_ok=bool(preview.env.vis_det[0].item()>0.5)
                        labels='Physics / View\nPhase / Seed\nTime / Rail\nSpeed / Alt\nSPACE / R / N\n1..5 / H / P / Z'
                        values=f"Warp GPU / {'Collision' if a.collision_view else 'Full CAD'}\n{snap['phase']} / {preview.seed}\n{snap['sim_time_s']:.3f}s / {preview.env.use_rail}\n{spd_now:.2f} m/s / {alt_now:.2f} m\nLaunch-pause / Reset / Next\nViews / Guides / Params / Zones"
                        texts=[(mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPLEFT,labels,values)]
                        # Bottom-right RL Score & telemetry HUD (always visible)
                        term_str=str(preview.result.get('first_contact_geom') or preview.result.get('termination_code')) if preview.finished else ('LOCKED' if vis_ok else 'BLIND')
                        br_l='Seed\nRL Score Total\nStep Reward\nMinDist\nVision / End'
                        br_v=f"{preview.seed}\n{preview.total_reward:+.2f}\n{preview.last_reward:+.2f}\n{d_min:.2f} m\n{term_str}"
                        texts.append((mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT,br_l,br_v))
                        if show_parameters:
                            cfg=snap['config']
                            dp=preview.display_parameters
                            w=dp['wind_xyz'];cm=dp['com_xyz_mm'];cl=dp['cl_cd'];ft=dp['fin_trim_deg'];tp=dp['tip_deg_s'];ip=dp['init_pos']
                            pl='SCENE RANDOMIZED VALUES\nSeed / Pos XY / H\nT / RH / P\nAir rho / Wind XYZ\nMass / COM (mm)\nAero CL / CD\n4-Fin trim (deg)\nTip P/Y/R (deg/s)\nServo / Link delay\nJoint actual (deg)'
                            pv=(f"P: hide\n{preview.seed} | ({ip[0]:+.2f},{ip[1]:+.2f}) | {ip[2]:.2f}m\n"
                                f"{dp['temperature_C']:.1f}C / {dp['relative_humidity_pct']:.0f}% / {dp['pressure_Pa']/100:.1f}hPa\n"
                                f"{dp['rho']:.3f} | {w[0]:+.2f}/{w[1]:+.2f}/{w[2]:+.2f} m/s\n"
                                f"{dp['m_tot']:.4f}kg | ({cm[0]:+.1f},{cm[1]:+.1f},{cm[2]:+.1f})\n"
                                f"{cl[0]:.2f}x / {cl[1]:.2f}x\n"
                                f"{ft[0]:+.2f}/{ft[1]:+.2f}/{ft[2]:+.2f}/{ft[3]:+.2f}\n"
                                f"{tp[0]:+.1f} / {tp[1]:+.1f} / {tp[2]:+.1f}\n"
                                f"{dp['servo_rate']:.0f}deg/s / {cfg['link_delay_ms']:.1f}ms\n"
                                +' / '.join(f'{v:+.1f}' for v in snap['joint_actual_deg']))
                            texts.append((mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPRIGHT,pl,pv))
                        handle.set_texts(texts);last_hud=start
                    handle.sync();time.sleep(max(0,1/display_hz-(time.perf_counter()-start)))
        if a.snapshot:
            renderer=mujoco.Renderer(preview.model,height=480,width=640)
            try:
                camera=mujoco.MjvCamera();set_camera(camera,preview,2)
                renderer.update_scene(preview.data,camera=camera,scene_option=preview.visual.options())
                from PIL import Image
                a.snapshot.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(renderer.render()).save(a.snapshot)
            finally:renderer.close()
        if a.output:
            a.output.parent.mkdir(parents=True,exist_ok=True)
            a.output.write_text(json.dumps(preview.result if preview.finished else {'backend':'warp','training':False,'status':'viewer_closed'},indent=2),encoding='utf-8')
    finally:preview.close()

if __name__=='__main__':main()
