"""Repeatable free-flight observation using existing random pose; no aim correction."""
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
import os
import platform
import sys
from pathlib import Path
import tempfile
import time
from collections import deque
import xml.etree.ElementTree as ET
# Keep PyTorch inference in RL 3D playback on CPU (zero CUDA context contention with training)
# while letting MuJoCo OpenGL use full hardware GPU rendering.
if __name__ == '__main__' and '--viewer' in sys.argv and '--rl-model' in sys.argv:
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import mujoco
import numpy as np
import dart_base_scene as scene
from launcher_position import LauncherPositionRandomizer
from rail_pitch import sample_pose,heading_at_green,set_target
from imu_sensor import load_config,ImuSampler
from mujoco_desktop_scene import RUNS_ROOT,unique_run_dir
from rigid_state import snapshot,save_plots

DEFAULT_TRIAL_SPEED=16.0


def release_scene(seed,randomization=None,target_mode='base'):
    with tempfile.TemporaryDirectory(prefix='ship_trial_') as tmp:
        dart=scene.write_patched_dart(str(Path(tmp)/'dart.xml'))
        xml=scene.build_settling_scene_xml(dart)
    m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
    position_config=randomization['position'] if randomization else None
    attitude_config=randomization['attitude'] if randomization else None
    position=LauncherPositionRandomizer(m,d,seed=seed,config=position_config).reset(m,d)
    attitude_seed=attitude_config['seed'] if attitude_config and attitude_config['seed'] is not None else seed
    pitch,offset=sample_pose(attitude_config or (_REPO_ROOT/'configs'/'rail_randomization.json'),attitude_seed)
    osid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,'outpost_green_light')
    ogid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'outpost_landing_plate')
    outpost_xy=(d.site_xpos[osid][:2] if osid>=0 else (d.geom_xpos[ogid][:2] if ogid>=0 else np.array([-4.183,14.756]))).tolist()
    base_xy=d.xpos[m.body('field_base').id][:2].tolist()
    if str(target_mode).lower()=='outpost':
        tgt_xy=np.asarray(outpost_xy,dtype=float)
        rack_xy=d.xpos[m.body('field_rack').id][:2]
        yaw=float(np.degrees(np.arctan2(-(tgt_xy[0]-rack_xy[0]),tgt_xy[1]-rack_xy[1])))+offset
    else:
        yaw,_=heading_at_green(m,d,pitch);yaw+=offset
    set_target(m,d,pitch,initialize=True,yaw_degrees=yaw);mujoco.mj_forward(m,d)
    body=m.body('base_link').id;pos=d.xpos[body].copy();quat=np.zeros(4)
    mujoco.mju_mat2Quat(quat,d.xmat[body])
    direction=d.xmat[body].reshape(3,3)@np.array([0.,0.,-1.])
    root=ET.fromstring(xml);rack=root.find("worldbody/body[@name='field_rack']")
    size=root.find('size')
    if size is None:size=ET.SubElement(root,'size')
    size.set('memory','128M')
    stage=rack.find('body');ship=stage.find("body/body[@name='base_link']")
    stage.find('body').remove(ship);rack.remove(stage)
    ship.set('pos',' '.join(map(str,pos)));ship.set('quat',' '.join(map(str,quat)))
    ET.SubElement(ship,'freejoint',name='trial_free');root.find('worldbody').append(ship)
    for node in list(root.find('actuator')):
        if node.get('name','').startswith('rail_'):root.find('actuator').remove(node)
    for node in list(root.find('contact')):
        if any(node.get(key,'') in ('rail_yaw_stage','rail_pitch_stage') for key in ('body1','body2')):
            root.find('contact').remove(node)
    from trial_collision import simplify_contacts
    contacts=simplify_contacts(root,m)
    return ET.tostring(root,encoding='unicode'),direction,dict(position=position,pitch_deg=pitch,yaw_deg=yaw,yaw_offset_deg=offset,reference_yaw_deg=yaw-offset,initial_body_position_m=pos.tolist(),contact_model=contacts,outpost_xy_m=outpost_xy,base_xy_m=base_xy)


def strip_visual_meshes_for_fast_physics(xml):
    """Remove non-contact visual-only meshes (including 1.42M-face base STL) for fast headless RL training.

    Must be called AFTER flight_aerodynamics.configure() has embedded the 32 CAD aerodynamic elements.
    Preserves all body masses, inertias, joints, actuators, sensors, 63 ship collisions, and base_landing_plate.
    """
    root=ET.fromstring(xml)
    kept_meshes=set()
    for body in root.iter('body'):
        for geom in list(body.findall('geom')):
            is_contact=(geom.get('contype','1')!='0') or (geom.get('conaffinity','1')!='0')
            gname=geom.get('name','')
            # Keep all contact geoms + non-fluid fin reference markers air_link_00x
            if not is_contact and not gname.startswith('air_'):
                body.remove(geom)
            elif geom.get('mesh'):
                kept_meshes.add(geom.get('mesh'))
    asset=root.find('asset')
    if asset is not None:
        for mesh in list(asset.findall('mesh')):
            if mesh.get('name') not in kept_meshes:
                asset.remove(mesh)
    return ET.tostring(root,encoding='unicode')


def apply_initial_roll_xml(xml,roll_deg):
    """Rotate base_link around its local nose (-Z) axis by roll_deg before free-flight release."""
    if abs(float(roll_deg))<1e-9:return xml
    root=ET.fromstring(xml)
    ship=root.find("worldbody/body[@name='base_link']")
    if ship is None:return xml
    q_old=np.fromstring(ship.get('quat','1 0 0 0'),sep=' ')
    # Positive roll clockwise looking forward along -Z -> rotation around -Z (i.e. -roll around +Z)
    half=0.5*np.radians(-float(roll_deg))
    q_roll=np.array([np.cos(half),0.0,0.0,np.sin(half)])
    q_new=np.empty(4);mujoco.mju_mulQuat(q_new,q_old,q_roll)
    ship.set('quat',' '.join(map(str,q_new)))
    return ET.tostring(root,encoding='unicode')


def run_once(argv=None):
    from launch_session import LaunchSession
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--seed',type=int,default=None,help='override root seed; otherwise unified config seed/null')
    parser.add_argument('--randomization-config',default=None,help='single scene/weather/sensor randomization JSON')
    parser.add_argument('--legacy-randomization',action='store_true',help='use original separate JSON configs')
    parser.add_argument('--speed',type=float,default=None,help='override configured launch speed (m/s)')
    parser.add_argument('--seconds',type=float,default=10.0)
    parser.add_argument('--viewer',action='store_true')
    parser.add_argument('--no-front-preview', action='store_true',
                        help='hide the separate GC4653 Front Camera window (nose image + detector result)')
    parser.add_argument('--auto-launch',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--camera',action='store_true',help='record sampled sensor RGB, independently for each launch')
    parser.add_argument('--no-aero',action='store_true',help='vacuum comparison; no air forces')
    parser.add_argument('--aero-config',default=None,help='air/initial-rate/tail-command JSON configuration')
    parser.add_argument('--aero-model',choices=('panel_strip','ellipsoid'),default=None,
                        help='override aerodynamic solver model (default from flight_aerodynamics.json: panel_strip)')
    parser.add_argument('--ctrl-mode',choices=('open_loop','sweep','stabilize','guided'),default='open_loop',
                        help='tail control mode: open_loop, sweep (330Hz 4-fin test), stabilize (STM32 IMU loop), guided (Nano Vision -> UART v2 -> STM32 -> 330Hz servos)')
    parser.add_argument('--fin-demo',action='store_true',help='open-loop single-tail deflection demo, not guidance')
    parser.add_argument('--environment-config',default=None,help='ambient temperature/humidity/pressure/wind JSON')
    parser.add_argument('--no-environment',action='store_true',help='use legacy constant air properties from aero config')
    parser.add_argument('--no-domain-randomization',action='store_true',help='disable body/aero/tip-off/contact domain randomization for clean baseline comparison')
    parser.add_argument('--no-rail',action='store_true',help='disable 0.5m physical hook-slider launch rail (instant velocity release)')
    parser.add_argument('--fast-physics',action='store_true',help='strip 1.42M-face visual-only meshes for fast headless RL physics (no viewer/camera)')
    parser.add_argument('--lite-view',action='store_true',help='hide distant decorative 560k-face field_outpost meshes for smoother 3D viewer FPS')
    parser.add_argument('--rl-model',default=None,help='path to trained PPO run directory (uses best_model.zip / latest_model.zip)')
    parser.add_argument('--rl-tag',choices=('best','latest'),default='best',help='checkpoint tag inside --rl-model directory (default: best)')
    parser.add_argument('--target-mode',choices=('base','outpost'),default=None,help='RM2027 target: base (24.44m) or outpost (15.20m); auto-inferred from --rl-model if omitted')
    args=parser.parse_args(argv)
    if args.target_mode is None:
        inferred_mode='base'
        if args.rl_model:
            rp=Path(args.rl_model)
            if 'outpost' in rp.name.lower():
                inferred_mode='outpost'
            st_p=rp/'train_state.json'
            if st_p.exists():
                try:
                    tm=str(json.loads(st_p.read_text(encoding='utf-8')).get('target_mode','')).lower()
                    if tm in ('base','outpost'):
                        inferred_mode=tm
                except Exception:
                    pass
        args.target_mode=inferred_mode
    from simulation_randomization import settings as random_settings,resolve_seed,sensor_seed,catalog,CONFIG as RANDOM_CONFIG
    random_options=None if args.legacy_randomization else random_settings(args.randomization_config)
    if args.target_mode=='outpost' and random_options and 'launch_speed' in random_options:
        ls=random_options['launch_speed']
        ls['ref_speed_m_s']=14.35;ls['value_m_s']=14.35
        sc=round(float(ls.get('scatter_m_s',0.22))*0.85,3)
        ls['scatter_m_s']=sc;ls['range_m_s']=[round(14.35-2.8*sc,2),round(14.35+2.8*sc,2)]
    args.seed=resolve_seed(args.seed,random_options or {'seed':42})
    from simulation_randomization import sample_launch_speed
    speed_override=args.speed is not None
    if args.seed<0 or not np.isfinite([args.seconds]).all() or args.seconds<=0:
        parser.error('invalid seed or duration')
    xml,direction,info=release_scene(args.seed,randomization=random_options,target_mode=args.target_mode)
    launch_radius=info.get('position',{}).get('radius_m')
    if args.target_mode=='outpost' and random_options and random_options.get('launch_speed',{}).get('distance_matched',False):
        # Match gpu_dart_env.py (commit c292a2c): use true horizontal distance from muzzle to Outpost + 0.55 m/s/m slope
        _pos_cfg=random_options['position']
        _r_ref=float(_pos_cfg['reference_radius_m'])
        _sec_c=np.radians(float(_pos_cfg.get('sector_center_deg',0.0)))
        _out_xy=np.asarray(info.get('outpost_xy_m',[-4.183,14.756]),dtype=float)
        _base_xy=np.asarray(info.get('base_xy_m',[0.0,23.328]),dtype=float)
        _ref_mx=float(_base_xy[0])+_r_ref*float(np.sin(_sec_c))
        _ref_my=float(_base_xy[1])-_r_ref*float(np.cos(_sec_c))
        _ref_dist_out=float(np.hypot(_out_xy[0]-_ref_mx,_out_xy[1]-_ref_my))
        _mxy=info.get('position',{}).get('xy_m',[_ref_mx,_ref_my])
        _dist_out=float(np.hypot(_out_xy[0]-float(_mxy[0]),_out_xy[1]-float(_mxy[1])))
        random_options['launch_speed']['ref_radius_m']=_ref_dist_out
        random_options['launch_speed']['slope_m_s_per_m']=0.55
        launch_radius=_dist_out
    args.speed=sample_launch_speed(random_options,args.seed,args.speed,radius_m=launch_radius)
    if not np.isfinite([args.speed]).all() or args.speed<0:
        parser.error('invalid launch speed')
    info.update(launch_speed_m_s=args.speed,launch_speed_cli_override=speed_override)
    from flight_aerodynamics import settings,configure,flight_angles
    flight=settings(args.aero_config)
    if args.aero_model:flight['model_type']=args.aero_model
    if args.no_aero:flight['enabled']=False
    if args.fin_demo:flight['demo']['enabled']=True
    from flight_environment import FlightEnvironment,settings as environment_settings
    environment_config=environment_settings(args.environment_config,config=(random_options['weather'] if random_options and args.environment_config is None else None))
    if args.no_environment:environment_config['enabled']=False
    weather=FlightEnvironment(environment_config,seed=args.seed,air_enabled=flight['enabled'])
    weather.override_aero(flight);info['environment']=weather.metadata()
    domain_sampled=None
    if random_options and not args.no_domain_randomization:
        from simulation_randomization import sample_domain_randomization,apply_aero_and_tipoff_randomization,apply_model_domain_randomization
        domain_sampled=sample_domain_randomization(random_options,args.seed)
        apply_aero_and_tipoff_randomization(flight,domain_sampled)
        tip_cfg=domain_sampled.get('launch_tip_off',{})
        if tip_cfg.get('randomization_enabled') and abs(tip_cfg.get('initial_roll_deg',0.0))>1e-9:
            xml=apply_initial_roll_xml(xml,tip_cfg['initial_roll_deg'])
    xml,aero=configure(xml,flight);flight=aero['config'];info['aerodynamics']=aero
    rail_meta=None
    rail_cfg=dict((random_options or {}).get('launch_rail',{}))
    if not args.no_rail and rail_cfg.get('enabled',True):
        from launch_rail import add_launch_rail_to_xml
        # Sample rail friction within configured range if provided
        mu_spec=rail_cfg.get('rail_friction_mu',0.06)
        if isinstance(mu_spec,dict):
            lo_mu,hi_mu=mu_spec.get('range',[0.03,0.10])
            rail_rng=np.random.default_rng(int(args.seed)^0x5241494C)
            rail_cfg['rail_friction_mu']=float(rail_rng.uniform(lo_mu,hi_mu)) if not args.no_domain_randomization else float(mu_spec.get('value',0.06))
        # Read current muzzle ship pos/quat from XML (including any initial roll)
        _root=ET.fromstring(xml);_ship=_root.find("worldbody/body[@name='base_link']")
        muzzle_pos=np.fromstring(_ship.get('pos'),sep=' ')
        muzzle_quat=np.fromstring(_ship.get('quat'),sep=' ')
        support_height = info['position']['height_m'] if random_options and info['position']['height_randomized'] else None
        xml,rail_meta=add_launch_rail_to_xml(xml,muzzle_pos,muzzle_quat,rail_cfg,front_support_height_m=support_height)
        info['launch_rail']=rail_meta
        info['initial_body_position_m']=rail_meta['muzzle_ship_pos']
    if args.fast_physics and not args.viewer and not args.camera and args.ctrl_mode!='guided':
        xml=strip_visual_meshes_for_fast_physics(xml)
        info['fast_physics']=True
    elif args.viewer:
        # Disable real-time shadow pass (~2x GPU triangle reduction in WSLg Mesa D3D12)
        # and optionally strip distant decorative field_outpost (560k faces) in --lite-view.
        _vroot=ET.fromstring(xml)
        _vis=_vroot.find('visual')
        if _vis is None:_vis=ET.SubElement(_vroot,'visual')
        _qual=_vis.find('quality')
        if _qual is None:_qual=ET.SubElement(_vis,'quality')
        _qual.set('shadowsize','0')
        if args.lite_view:
            _wb=_vroot.find('worldbody')
            if _wb is not None:
                for _b in list(_wb):
                    if _b.tag=='body' and _b.get('name','')=='field_outpost':
                        _wb.remove(_b)
            _as=_vroot.find('asset')
            if _as is not None:
                for _m in list(_as):
                    if _m.tag=='mesh' and _m.get('name','').startswith('field_outpost'):
                        _as.remove(_m)
        xml=ET.tostring(_vroot,encoding='unicode')
    m=mujoco.MjModel.from_xml_string(xml)
    if domain_sampled:
        apply_model_domain_randomization(m,domain_sampled)
        info['domain_randomization']=domain_sampled
    d=mujoco.MjData(m)
    body=m.body('base_link').id;initial=np.array(info['initial_body_position_m'])
    total_mass_kg=float(np.sum(m.body_mass[m.body_rootid==body]))
    stroke_m=max(float((random_options or {}).get('launch_speed',{}).get('stroke_m',0.5)),0.05)
    ek_j=0.5*total_mass_kg*(args.speed**2)
    impulse_ns=total_mass_kg*args.speed
    f_avg_n=ek_j/stroke_m+total_mass_kg*9.81*np.sin(np.radians(info['pitch_deg']))
    f_peak_n=2.0*f_avg_n
    info['launch_force_estimate']=dict(
        total_mass_kg=round(total_mass_kg,5),
        launch_speed_m_s=round(float(args.speed),4),
        stroke_m=round(stroke_m,4),
        kinetic_energy_J=round(ek_j,3),
        impulse_N_s=round(impulse_ns,4),
        avg_launch_force_N=round(f_avg_n,2),
        avg_launch_force_kgf=round(f_avg_n/9.81,2),
        peak_band_force_N=round(f_peak_n,2),
        peak_band_force_kgf=round(f_peak_n/9.81,2),
        note='Ideal frictionless work-energy estimate over stroke_m; peak assumes linear elastic band (2*avg).',
    )
    imu=load_config(noise_overrides=random_options['imu_noise'] if random_options else None)
    imu['seed']=sensor_seed(args.seed,0x494D55) if random_options else args.seed
    camera_overrides=dict(random_options['camera_randomization'],seed=sensor_seed(args.seed,0x43414D)) if random_options else None
    from front_camera import settings as camera_settings
    camera_settings(sensor_overrides=camera_overrides)
    if random_options:
        random_options['weather']=environment_config
        info['randomization']=catalog(random_options,info,weather,imu,camera_active=args.camera)
        info['randomization'].update(effective_root_seed=args.seed,imu_seed=imu['seed'],
                                     camera_seed=camera_overrides['seed'],source=str(Path(args.randomization_config or RANDOM_CONFIG).resolve()))
        from simulation_randomization import sample_servo_link
        info['randomization']['servo_link_sampled']=sample_servo_link(random_options,args.seed)
    info.update(arguments=vars(args),speed_m_s=args.speed,direction_world=direction.tolist(),
                python=platform.python_version(),mujoco=mujoco.__version__,numpy=np.__version__,imu_config=imu,
                note='Initial velocity, optional approximate native air forces; no thrust or guidance. Continue after contact; no validated docking.')
    display=random_options.get('display',{}) if random_options else {}
    viewer_hz=float(display.get('state_sync_hz',60.));panel_hz=float(display.get('panel_hz',10.))
    info['display_settings']=dict(state_sync_hz=viewer_hz,panel_hz=panel_hz)
    info['source_sha256']={name:hashlib.sha256(((_REPO_ROOT/'sim'/name) if (_REPO_ROOT/'sim'/name).exists() else (_REPO_ROOT/'ui'/name)).read_bytes()).hexdigest()
                           for name in ('ship_launch_trial.py','launch_session.py','trial_collision.py','trial_overlays.py','flight_aerodynamics.py','flight_environment.py','simulation_randomization.py','randomization_panel.py','rigid_state.py','imu_sensor.py','front_camera.py')}
    info['configuration_snapshots']={name:json.loads((_REPO_ROOT/'configs'/name).read_text())
                                    for name in ('rail_randomization.json','position_randomization.json')}
    if random_options:
        info['configuration_snapshots']['rail_randomization.json']=random_options['attitude']
        info['configuration_snapshots']['position_randomization.json']=random_options['position']
    info['state_schema']={'position_world_m':'body origin, m, world','com_world_m':'base_link COM, m, world',
                          'velocity_world_m_s':'body-origin linear velocity, m/s, world',
                          'acceleration_world_m_s2':'actual body-origin acceleration, m/s², world',
                          'rpy_body_xyz_deg':'native body RzRyRx, degrees; quaternion authoritative near singularity',
                          'angular_velocity_world_rad_s':'world angular velocity, rad/s',
                          'roll_rate_nose_deg_s':'body angular velocity projected on local nose -Z, degrees/s',
                          'fin_command_rad':'absolute exported hinge position command, rad; includes configured neutral offset',
                          'joint_angles_rad':'joint_names order, rad','imu':'truth versus measured, local sensor frame',
                          'camera':'processed RGB with separate capture timestamps'}
    camera=None;vision_camera=None;controller=None;viewer=None;session=None;front_window=None;events=[];wall=time.perf_counter();show_lines=False;show_parameters=False
    try:
        if args.camera:
            from front_camera import FrontCamera
            camera=FrontCamera(m,sensor_overrides=camera_overrides)
        if args.rl_model:
            from simulation_randomization import sample_servo_link
            from rl_policy_controller import RlPolicyFlightLoop
            link_cfg=sample_servo_link(random_options,args.seed)
            if domain_sampled and domain_sampled.get('perception_and_contact',{}).get('randomization_enabled'):
                pc=domain_sampled['perception_and_contact']
                link_cfg['vision_pixel_jitter_px']=pc['vision_pixel_jitter_px']
                link_cfg['vision_dropout_prob']=pc['vision_dropout_prob']
                link_cfg['camera_pitch_offset_deg']=pc['camera_pitch_offset_deg']
                link_cfg['camera_yaw_offset_deg']=pc['camera_yaw_offset_deg']
            inv_180=bool(rail_meta and rail_meta.get('invert_ship_180',True))
            controller=RlPolicyFlightLoop(args.rl_model,link_cfg,tag=args.rl_tag,seed=args.seed,invert_180=inv_180)
        elif args.ctrl_mode!='open_loop':
            from simulation_randomization import sample_servo_link
            from vision_mcu_link import VisionMcuFlightLoop
            link_cfg=sample_servo_link(random_options,args.seed)
            det=None;ext_vision=None
            if args.ctrl_mode=='guided':
                if args.viewer and not args.no_front_preview:
                    # Share the non-blocking background FrontCameraWindow detector so the 1000Hz physics loop stays ~1.0x real-time!
                    ext_vision=lambda: (front_window.detection if front_window is not None else None)
                else:
                    from green_light_detector import GreenLightDetector
                    det=GreenLightDetector()
                    if camera is not None:
                        vision_camera=camera
                    else:
                        from front_camera import FrontCamera
                        vision_camera=FrontCamera(m,sensor_overrides=camera_overrides)
            if domain_sampled and domain_sampled.get('perception_and_contact',{}).get('randomization_enabled'):
                pc=domain_sampled['perception_and_contact']
                link_cfg['vision_pixel_jitter_px']=pc['vision_pixel_jitter_px']
                link_cfg['vision_dropout_prob']=pc['vision_dropout_prob']
                link_cfg['camera_pitch_offset_deg']=pc['camera_pitch_offset_deg']
                link_cfg['camera_yaw_offset_deg']=pc['camera_yaw_offset_deg']
            if rail_meta and rail_meta.get('invert_ship_180'):
                link_cfg['camera_inverted_180']=True
            controller=VisionMcuFlightLoop(link_cfg,mode=args.ctrl_mode,seed=args.seed,camera=vision_camera,detector=det,external_vision_source=ext_vision)
        session=LaunchSession(m,d,direction,args.speed,args.seconds,imu,info,xml,camera,flight_config=flight,environment=weather,controller=controller,rail_meta=rail_meta,target_mode=args.target_mode)
        if session.rail is not None:
            rs=session.rail.summary()
            info['launch_rail']=rs
            info['launch_force_estimate']=dict(
                total_mass_kg=round(total_mass_kg,5),
                slider_mass_kg=round(rs['slider_mass_kg'],4),
                launch_speed_m_s=round(float(args.speed),4),
                stroke_m=round(rs['rail_length_m'],4),
                kinetic_energy_J=round(rs['band_energy_j'],3),
                impulse_N_s=round(total_mass_kg*args.speed,4),
                avg_launch_force_N=round(rs['band_avg_force_n'],2),
                avg_launch_force_kgf=round(rs['band_avg_force_kgf'],2),
                peak_band_force_N=round(rs['band_peak_force_n'],2),
                peak_band_force_kgf=round(rs['band_peak_force_kgf'],2),
                rail_friction_mu=round(rs['rail_friction_mu'],4),
                note='0.5m hook-slider catapult estimate including slider mass, 33deg slope gravity, and rail friction.',
            )
        if not args.viewer:
            session.start()
            while session.active:session.tick()
            return 0
        # Viewer's C++ render thread runs mj_forward on an unwrapped C mjModel*;
        # disable global mjcb_control and apply panel_strip explicitly in LaunchSession.tick().
        from flight_aerodynamics import disable_passive_callback
        disable_passive_callback()
        session._explicit_aero=True
        from mujoco import viewer as viewer_module
        from front_camera_window import FrontCameraWindow
        viewer=viewer_module.launch_passive(m,d,key_callback=lambda key:events.append(key),show_left_ui=False,show_right_ui=False)
        if not args.no_front_preview:
            front_window=FrontCameraWindow(m,detector=True,sensor_overrides=camera_overrides)
        chase_follow=True
        last_chase_az=None
        vision_overlay=False
        show_zones=False
        if args.target_mode=='outpost':
            green_sid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,'outpost_green_light')
            plate_gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'outpost_landing_plate')
        else:
            green_sid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,'base_green_light_center')
            plate_gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'base_landing_plate')
        # Live 50 Hz RL reward breakdown tracker (exact same formula as DartGlideEnv.compute_reward)
        def _live_target_pts():
            if plate_gid>=0:
                pp=d.geom_xpos[plate_gid].copy()
                return pp+np.array([0.,0.,0.08]),pp
            tp=(d.site_xpos[green_sid]+np.array([0.,0.10,0.16])) if green_sid>=0 else np.array([0.,25.,1.2])
            return tp,tp-np.array([0.,0.,0.08])
        tgt_pos_w,plate_pos_w=_live_target_pts()
        rew_state=dict(next_t=0.02,prev_d=None,min_d=99.0,min_d_plate=99.0,min_plate_z=99.0,entered_red=False,prev_act=np.zeros(4),term_done=False,
                       prog=0.0,align=0.0,vis=0.0,stab=0.0,smooth=0.0,term=0.0,total=0.0)
        def reset_rew():
            nonlocal tgt_pos_w,plate_pos_w
            tgt_pos_w,plate_pos_w=_live_target_pts()
            R0=d.xmat[body].reshape(3,3)
            p0=d.xpos[body]+R0@np.array([0.,0.,-0.095])
            d0=float(np.linalg.norm(p0-tgt_pos_w))
            rew_state.update(next_t=0.02,prev_d=d0,min_d=d0,min_d_plate=float(np.linalg.norm(p0-plate_pos_w)),
                             min_plate_z=float(p0[2]),entered_red=False,prev_act=np.zeros(4),term_done=False,
                             prog=0.0,align=0.0,vis=0.0,stab=0.0,smooth=0.0,term=0.0,total=0.0)
        def update_rew():
            nonlocal tgt_pos_w,plate_pos_w
            t_s=float(d.time)
            if session.phase=='READY' or rew_state['term_done']:
                return
            tgt_pos_w,plate_pos_w=_live_target_pts()
            R_b=d.xmat[body].reshape(3,3)
            pos=d.xpos[body]+R_b@np.array([0.,0.,-0.095])
            dist=float(np.linalg.norm(pos-tgt_pos_w))
            if dist<rew_state['min_d']:rew_state['min_d']=dist
            dist_plate=float(np.linalg.norm(pos-plate_pos_w))
            if dist_plate<rew_state['min_d_plate']:
                rew_state['min_d_plate']=dist_plate
                rew_state['min_plate_z']=float(pos[2])
            if (abs(float(pos[0])-float(plate_pos_w[0]))<=0.48
                    and abs(float(pos[1])-(float(plate_pos_w[1])+0.03))<=0.16
                    and 0.87<=float(pos[2])<=1.25):
                rew_state['entered_red']=True
            # Immediately freeze RL fins & finalize score on first impact: the impact
            # step gets only the terminal reward (no progress/align/vision/stab/smooth),
            # matching DartGlideEnv and GpuDartVecEnv.
            if session.first is not None or session.phase=='ENDED':
                if args.rl_model and controller is not None and hasattr(controller,'freeze_on_impact'):
                    controller.freeze_on_impact()
                rew_state['term_done']=True
                dm=rew_state['min_d_plate']  # plate centre, same as DartGlideEnv.min_dist_to_target
                r_prox=80.0*np.exp(-0.5*(dm/0.80)**2)+160.0*np.exp(-0.5*(dm/0.30)**2)+200.0*np.exp(-0.5*(dm/0.12)**2)
                r_close=180.0*np.exp(-0.5*(dm/0.20)**2)+60.0*np.exp(-0.5*(dm/0.50)**2)
                surf=str(session.first.get('surface','')) if session.first else ''
                target_plate_name = 'outpost_landing_plate' if args.target_mode=='outpost' else 'base_landing_plate'
                geom_upper = surf.startswith(('base_upper_housing','base_upper_wing','outpost_upper_housing'))
                pz = float(plate_pos_w[2])
                red_impact = (geom_upper or bool(rew_state.get('entered_red', False))
                              or float(rew_state.get('min_plate_z', 0.0)) >= (pz - 0.25))
                over_plate_skim = (dm < 0.22 and float(rew_state.get('min_plate_z', 0.0)) >= (pz - 0.02))
                if target_plate_name in surf:
                    r_term=800.0+r_prox
                elif (surf and surf!='floor' and red_impact) or over_plate_skim:
                    r_term=20.0+r_close
                elif surf and surf!='floor':
                    r_term=-5.0+r_close
                else:
                    r_term=-40.0-30.0*min(dm,5.0)
                rew_state['term']=float(r_term)
                rew_state['total']=rew_state['prog']+rew_state['align']+rew_state['vis']+rew_state['stab']+rew_state['smooth']+rew_state['term']
                return
            on_rail=bool(session.rail is not None and session.rail.on_rail)
            if not on_rail and t_s+1e-9>=rew_state['next_t']:
                while rew_state['next_t']<=t_s+1e-9:rew_state['next_t']+=0.02
                prev_d=rew_state['prev_d'] if rew_state['prev_d'] is not None else dist
                r_prog=0.8*(prev_d-dist)
                vel=d.qvel[session.va:session.va+3];spd=float(np.linalg.norm(vel))
                rel=tgt_pos_w-pos
                v_hat=vel/max(spd,1e-6)
                t_go=min(0.35,max(0.0,dist/max(spd,4.0)))
                z_lead=min(0.28,0.5*4.5*t_go*t_go) if float(vel[2])<=0.0 else 0.0
                rel_aim=rel.copy();rel_aim[2]+=z_lead
                proj=max(0.0,float(np.dot(rel_aim,v_hat)))
                d_perp=float(np.linalg.norm(rel_aim-proj*v_hat)) if spd>0.5 else dist
                v_xy=float(np.hypot(vel[0],vel[1]))
                d_lat=abs(float(rel[0]*vel[1]-rel[1]*vel[0]))/max(v_xy,1e-6) if v_xy>0.5 else dist
                tel=controller.telemetry() if controller is not None else {}
                lv=getattr(controller,'last_vis',None) if controller is not None else None
                vis_ok=bool(tel.get('vision_detected',False))
                is_asc=float(vel[2])>0.0
                near_w=1.0+1.5*np.exp(-dist/5.0)
                r_align=(0.65*np.exp(-d_lat/0.35)+0.35*np.exp(-d_lat/0.15)) if is_asc else (near_w*(0.55*np.exp(-d_perp/0.30)+0.75*np.exp(-d_lat/0.55)+1.35*np.exp(-d_lat/0.14)))
                if vis_ok and (not is_asc) and isinstance(lv,dict):
                    _dx=float(lv.get('dx',0.0));_dy=float(lv.get('dy',0.0))
                    _vdx=float(lv.get('vdx',0.0));_vdy=float(lv.get('vdy',0.0))
                    _dy_err=max(0.0,abs(_dy)-0.38)
                    r_vis=0.35*np.exp(-10.0*(_dx*_dx)-8.0*(_dy_err*_dy_err))*np.exp(-1.5*(_vdx*_vdx)-0.5*(_vdy*_vdy))
                else:
                    r_vis=0.0
                ang=flight_angles(m,d)
                aoa_d=abs(float(ang['angle_of_attack_deg'])) if ang.get('angle_of_attack_deg') is not None else 0.0
                stall_p=-0.04*max(0.0,aoa_d-14.0)/10.0
                g_vec=d.sensor('icm42688_gyro_truth').data
                w_roll=abs(float(g_vec[2]));w_norm=float(np.linalg.norm(g_vec))
                gb_x=float((R_b.T@np.array([0.,0.,-1.]))[0])
                bank_p=-0.10*(gb_x*gb_x)
                act_now=np.asarray(getattr(controller,'prev_action',np.zeros(4)),dtype=float) if controller is not None else np.zeros(4)
                da2=float(np.sum((act_now-rew_state['prev_act'])**2));a2=float(np.sum(act_now**2))
                if is_asc:
                    r_stab=-0.095*w_roll-0.025*min(w_roll*w_roll,25.0)-0.018*w_norm+bank_p+stall_p
                    r_smooth=-0.045*da2-0.045*a2
                else:
                    r_stab=-0.095*w_roll-0.025*min(w_roll*w_roll,25.0)-0.006*w_norm+bank_p+stall_p
                    r_smooth=-0.022*da2-0.008*a2
                rew_state['prog']+=float(r_prog);rew_state['align']+=float(r_align);rew_state['vis']+=float(r_vis)
                rew_state['stab']+=float(r_stab);rew_state['smooth']+=float(r_smooth)
                rew_state['prev_d']=dist;rew_state['prev_act']=act_now.copy()
            rew_state['total']=rew_state['prog']+rew_state['align']+rew_state['vis']+rew_state['stab']+rew_state['smooth']+rew_state['term']
        reset_rew()
        def set_ship_follow_view():
            nonlocal chase_follow,last_chase_az
            chase_follow=True
            nose_now=-d.xmat[body].reshape(3,3)[:,2]
            az=float(np.degrees(np.arctan2(nose_now[1],nose_now[0]))) if np.hypot(nose_now[0],nose_now[1])>1e-6 else 90.0
            viewer.cam.type=mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid=body
            viewer.cam.lookat[:]=d.subtree_com[body]
            viewer.cam.distance=1.6;viewer.cam.azimuth=az;viewer.cam.elevation=-15
            last_chase_az=az
        field_view=d.xpos[m.body('field_base').id]+np.array([0.,-12.,1.])
        viewer.cam.lookat[:]=field_view
        set_ship_follow_view()
        viewer.opt.geomgroup[:2]=1;viewer.opt.geomgroup[2:]=0;viewer.opt.sitegroup[:]=0
        print(f'Actual root seed: {args.seed}; unified randomization: {not args.legacy_randomization}',flush=True)
        print(f'Launch reference XY: {info["position"]["xy_m"]} m; height: {info["position"]["height_m"]:.3f} m; '
              f'pitch/yaw: {info["pitch_deg"]:.2f}/{info["yaw_deg"]:.2f} deg. Reset repeats these conditions.',flush=True)
        print('SPACE: launch | N: new randomized launch | R: ready | 1 wide, 2 follow, 3 front | H: lines | P: parameters | K: hide all HUD',flush=True)
        if front_window:
            print('GC4653 Front Camera window: nose camera image of this flight + detector result of the same '
                  'frame (yellow box, or an on-image status).',flush=True)
        if args.auto_launch:
            session.start();wall=time.perf_counter()
        last_sync=0.;last_full_sync=0.;last_text=0.;force_text=True;force_full_sync=True;prev_texts=None;hide_all_hud=False
        slider_bid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'field_base_slider')
        slider_mid=int(m.body_mocapid[slider_bid]) if slider_bid>=0 else -1
        slider_x0=float(m.body_pos[slider_bid,0]) if slider_bid>=0 else 0.0
        bs_cfg=random_options.get('base_slider',{}) if random_options else {}
        base_slider_moving=False;slider_x=0.0;slider_dir=1.0
        slider_speed=0.465;slider_limit=float(bs_cfg.get('limit_m',0.28));last_slider_t=time.perf_counter()
        team_is_blue=True
        team_led_gids=[]
        for _g in range(m.ngeom):
            _gn=mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,_g) or ''
            if _gn.startswith(('field_base_slider_color_','field_base_static_color_','field_outpost_color_')):
                _mid=int(m.geom_matid[_g])
                _rgba=m.mat_rgba[_mid] if _mid>=0 else m.geom_rgba[_g]
                if (_rgba[2]>0.7 and _rgba[0]<0.35 and _rgba[1]<0.65) or (_rgba[0]>0.7 and _rgba[1]<0.25 and _rgba[2]<0.25):
                    team_led_gids.append(_g)
        def _apply_team_color(is_blue:bool):
            col=np.array([0.06,0.45,1.0,1.0],dtype=np.float32) if is_blue else np.array([1.0,0.06,0.06,1.0],dtype=np.float32)
            for _g in team_led_gids:
                m.geom_rgba[_g]=col
                _mid=int(m.geom_matid[_g])
                if _mid>=0:
                    m.mat_rgba[_mid]=col
        if slider_mid>=0 and args.target_mode=='base' and bool(bs_cfg.get('randomize_on_reset',True)):
            slider_x=float(np.random.default_rng(int(args.seed)+7711).uniform(-slider_limit,slider_limit))
            d.mocap_pos[slider_mid,0]=slider_x0+slider_x
            mujoco.mj_forward(m,d)
            reset_rew()
            print(f'[BASE SLIDER] Random fixed pos x={slider_x*100:+.1f}cm (range=±{slider_limit*100:.0f}cm; press B to toggle slide)',flush=True)
        sync_times=deque(maxlen=120);region_count=None
        while viewer.is_running():
            while events:
                key=events.pop(0)
                force_text=True;force_full_sync=True
                if key==78:
                    if session.active:session.finish('restarted','N: next randomized trial')
                    nxt=next_trial_arguments(argv,args.seed)
                    # Cleanly exec fresh process so WSLg Mesa D3D12 never deadlocks on 2nd GLFW context
                    import os,sys
                    os.execv(sys.executable,[sys.executable,'-B','-u',__file__,*nxt])
                if key==82:
                    session.reset()
                    if slider_mid>=0 and args.target_mode=='base':
                        d.mocap_pos[slider_mid,0]=slider_x0+slider_x
                        mujoco.mj_forward(m,d)
                    reset_rew();wall=time.perf_counter()
                elif key==32:
                    if session.start():reset_rew();wall=time.perf_counter()
                elif key==72:show_lines=not show_lines
                elif key==80:show_parameters=not show_parameters
                elif key==90:show_zones=not show_zones
                elif key==75:hide_all_hud=not hide_all_hud
                elif key==66:
                    base_slider_moving=not base_slider_moving;last_slider_t=time.perf_counter()
                    print(f'[BASE SLIDER] {"ON" if base_slider_moving else "PAUSED"} (x={slider_x*100:+.1f}cm, v={slider_speed:.2f}m/s, range=±{slider_limit*100:.0f}cm)',flush=True)
                elif key==67:
                    team_is_blue=not team_is_blue
                    with viewer.lock():
                        _apply_team_color(team_is_blue)
                    print(f'[TEAM LED] Switched to {"BLUE (蓝方)" if team_is_blue else "RED (红方)"} ({len(team_led_gids)} strips)',flush=True)
                elif key in (49,50,51,52,53,54,321,322,323,324,325,326):
                    with viewer.lock():
                        viewer.opt.geomgroup[:2]=1;viewer.opt.geomgroup[2:]=0
                        if key in (49,321):
                            chase_follow=False;vision_overlay=False
                            viewer.cam.type=mujoco.mjtCamera.mjCAMERA_FREE
                            viewer.cam.lookat[:]=field_view;viewer.cam.distance=45;viewer.cam.azimuth=0;viewer.cam.elevation=-45
                        elif key in (50,322):
                            vision_overlay=False
                            set_ship_follow_view()
                        elif key in (51,323):
                            chase_follow=False;vision_overlay=False
                            cid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,'gc4653_front')
                            if cid>=0:viewer.cam.type=mujoco.mjtCamera.mjCAMERA_FIXED;viewer.cam.fixedcamid=cid
                        elif key in (52,324):
                            # Key 4: 0-deg horizontal nose camera + 3D vision reticle + Vision HUD
                            chase_follow=False;vision_overlay=True
                            cid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,'gc4653_front')
                            if cid>=0:viewer.cam.type=mujoco.mjtCamera.mjCAMERA_FIXED;viewer.cam.fixedcamid=cid
                        elif key in (53,325):
                            # Key 5: Base orbit close-up view (drag mouse to orbit around base & reward zones)
                            chase_follow=False;vision_overlay=False
                            viewer.cam.type=mujoco.mjtCamera.mjCAMERA_FREE
                            viewer.cam.lookat[:]=d.xpos[m.body('field_base').id]+np.array([0.0,0.0,0.75])
                            viewer.cam.distance=2.8;viewer.cam.azimuth=125.0;viewer.cam.elevation=-18.0
                        else:
                            # Key 6: Outpost orbit close-up view
                            chase_follow=False;vision_overlay=False
                            viewer.cam.type=mujoco.mjtCamera.mjCAMERA_FREE
                            oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'field_outpost')
                            if oid>=0:
                                opos=d.xpos[oid].copy();opos[2]=0.75
                                viewer.cam.lookat[:]=opos
                            else:
                                viewer.cam.lookat[:]=[-1.415,15.138,0.75]
                            viewer.cam.distance=3.0;viewer.cam.azimuth=125.0;viewer.cam.elevation=-18.0
            now=time.perf_counter()
            if now-last_sync>=1/viewer_hz:
                # Compute all Python-side telemetry/positions BEFORE acquiring viewer.lock()
                # to minimize lock hold time and prevent GIL <-> Simulate::mtx deadlocks on keypresses.
                det_ok_v=bool(controller.telemetry().get('vision_detected',False)) if (vision_overlay and controller is not None) else False
                gpos_v=d.site_xpos[green_sid].copy() if (vision_overlay and green_sid>=0) else None
                now_sl=time.perf_counter()
                if base_slider_moving and slider_bid>=0:
                    dt_sl=min(0.05,max(0.0,now_sl-last_slider_t))
                    last_slider_t=now_sl
                    slider_x+=slider_dir*slider_speed*dt_sl
                    if slider_x>=slider_limit:slider_x=slider_limit;slider_dir=-1.0
                    elif slider_x<=-slider_limit:slider_x=-slider_limit;slider_dir=1.0
                    if slider_mid>=0:
                        d.mocap_pos[slider_mid,0]=slider_x0+slider_x
                    else:
                        m.body_pos[slider_bid,0]=slider_x0+slider_x
                    mujoco.mj_forward(m,d)
                else:
                    last_slider_t=now_sl
                ppos_v=d.geom_xpos[plate_gid].copy() if (vision_overlay and plate_gid>=0) else None
                vel_snap=d.qvel[session.va:session.va+3].copy()
                nose_snap=-d.xmat[body].reshape(3,3)[:,2].copy()
                if show_lines:
                    from trial_overlays import draw as _draw_overlays
                else:
                    _draw_overlays=None
                with viewer.lock():
                    if chase_follow and viewer.cam.type==mujoco.mjtCamera.mjCAMERA_TRACKING:
                        # If user manually dragged the mouse, release auto-yaw so free 360° orbiting works!
                        if last_chase_az is not None and abs(((viewer.cam.azimuth-last_chase_az+180.0)%360.0)-180.0)>0.5:
                            chase_follow=False
                        elif session.first is not None:
                            # Freeze chase azimuth after first impact so ground bounce/tumble never whips the camera
                            last_chase_az=float(viewer.cam.azimuth)
                        else:
                            spd_h=float(np.hypot(vel_snap[0],vel_snap[1]))
                            if session.phase=='FLYING' and spd_h>2.0:
                                az_now=float(np.degrees(np.arctan2(vel_snap[1],vel_snap[0])))
                            else:
                                az_now=float(np.degrees(np.arctan2(nose_snap[1],nose_snap[0]))) if np.hypot(nose_snap[0],nose_snap[1])>1e-4 else viewer.cam.azimuth
                            diff=(az_now-viewer.cam.azimuth+180.0)%360.0-180.0
                            viewer.cam.azimuth+=0.25*diff
                            last_chase_az=float(viewer.cam.azimuth)
                    visible=show_lines and viewer.cam.type!=mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.opt.sitegroup[4]=int(visible)
                    viewer.user_scn.ngeom=0
                    if visible and _draw_overlays is not None:
                        region_count=_draw_overlays(viewer.user_scn,m,d,info['configuration_snapshots']['position_randomization.json'],direction,region_count)
                    if show_zones and viewer.cam.type!=mujoco.mjtCamera.mjCAMERA_FIXED:
                        # Toggle with Z key: Blue Box (exact top plate scoring zone) + Red Box (Z=0.87..1.25m) + Green Box (Z=0..0.87m)
                        b_pos=d.xpos[m.body('field_base').id]
                        if viewer.user_scn.ngeom+3<=viewer.user_scn.maxgeom:
                            p_gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'base_landing_plate')
                            if p_gid>=0:
                                p_sz=m.geom_size[p_gid].copy()
                                p_sz=np.maximum(p_sz,np.array([0.065,0.060,0.018]))
                                mujoco.mjv_initGeom(viewer.user_scn.geoms[viewer.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                                                    p_sz,d.geom_xpos[p_gid],d.geom_xmat[p_gid].flatten(),np.array([0.10,0.48,1.0,0.52],dtype=np.float32))
                                viewer.user_scn.ngeom+=1
                            red_c=b_pos+np.array([0.0,-0.06,1.06])
                            mujoco.mjv_initGeom(viewer.user_scn.geoms[viewer.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                                                np.array([0.48,0.16,0.19]),red_c,np.eye(3).flatten(),np.array([1.0,0.18,0.18,0.22],dtype=np.float32))
                            viewer.user_scn.ngeom+=1
                            grn_c=b_pos+np.array([0.0,0.0,0.435])
                            mujoco.mjv_initGeom(viewer.user_scn.geoms[viewer.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                                                np.array([0.42,0.42,0.435]),grn_c,np.eye(3).flatten(),np.array([0.15,0.92,0.25,0.18],dtype=np.float32))
                            viewer.user_scn.ngeom+=1
                        # Matching Z-key reward zones on field_outpost (Blue plate + Red upper fixture + Green lower tower)
                        oid_z=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'field_outpost')
                        if oid_z>=0 and viewer.user_scn.ngeom+3<=viewer.user_scn.maxgeom:
                            op_gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'outpost_landing_plate')
                            if op_gid>=0:
                                op_sz=np.maximum(m.geom_size[op_gid].copy(),np.array([0.065,0.060,0.018]))
                                mujoco.mjv_initGeom(viewer.user_scn.geoms[viewer.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                                                    op_sz,d.geom_xpos[op_gid],d.geom_xmat[op_gid].flatten(),np.array([0.10,0.48,1.0,0.52],dtype=np.float32))
                                viewer.user_scn.ngeom+=1
                            o_pos=d.xpos[oid_z]
                            o_red=o_pos+np.array([-0.2829,-0.09,0.63])
                            mujoco.mjv_initGeom(viewer.user_scn.geoms[viewer.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                                                np.array([0.20,0.16,0.16]),o_red,np.eye(3).flatten(),np.array([1.0,0.18,0.18,0.22],dtype=np.float32))
                            viewer.user_scn.ngeom+=1
                            o_grn=o_pos+np.array([-0.2829,0.0,-0.107])
                            mujoco.mjv_initGeom(viewer.user_scn.geoms[viewer.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                                                np.array([0.26,0.26,0.627]),o_grn,np.eye(3).flatten(),np.array([0.15,0.92,0.25,0.18],dtype=np.float32))
                            viewer.user_scn.ngeom+=1
                    if vision_overlay:
                        # Draw bright yellow 3D lock reticle on green beacon when detected + red marker on top plate
                        if gpos_v is not None and viewer.user_scn.ngeom+2<=viewer.user_scn.maxgeom:
                            rgba=np.array([1.0,0.92,0.0,0.85],dtype=np.float32) if det_ok_v else np.array([0.6,0.6,0.6,0.35],dtype=np.float32)
                            mujoco.mjv_initGeom(viewer.user_scn.geoms[viewer.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_BOX,
                                                np.array([0.11,0.015,0.11]),gpos_v,np.eye(3).flatten(),rgba)
                            viewer.user_scn.ngeom+=1
                        if ppos_v is not None and viewer.user_scn.ngeom+1<=viewer.user_scn.maxgeom:
                            mujoco.mjv_initGeom(viewer.user_scn.geoms[viewer.user_scn.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                                                np.array([0.045,0.0,0.0]),ppos_v,np.eye(3).flatten(),np.array([1.0,0.2,0.2,0.85],dtype=np.float32))
                            viewer.user_scn.ngeom+=1
                    # Draw live 3D Brain Desired Overload Arrow (Magenta) vs Cerebellum Actual Accel Arrow (Cyan)
                    if controller is not None and session.phase!='READY' and viewer.user_scn.ngeom+2<=viewer.user_scn.maxgeom:
                        tel_arr=controller.telemetry()
                        if tel_arr.get('is_hierarchical',False):
                            oc_a=tel_arr.get('outer_cmd',[0.0,0.0])
                            ac_a=tel_arr.get('actual_acc_g',[0.0,0.0])
                            cmax_a=max(float(tel_arr.get('outer_cmd_max_g',3.5)),1e-3)
                            R_bw_a=d.xmat[body].reshape(3,3)
                            p0_a=d.xpos[body].copy()
                            cmd_mag=float(np.hypot(oc_a[0],oc_a[1]))
                            if cmd_mag>0.03:
                                v_cmd_w=R_bw_a@np.array([oc_a[0],oc_a[1],0.0],dtype=np.float64)
                                p1_cmd=p0_a+v_cmd_w*0.55
                                g_cmd=viewer.user_scn.geoms[viewer.user_scn.ngeom]
                                mujoco.mjv_initGeom(g_cmd,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.eye(3).flatten(),np.array([1.0,0.12,0.88,0.95],dtype=np.float32))
                                mujoco.mjv_connector(g_cmd,mujoco.mjtGeom.mjGEOM_ARROW,0.012,p0_a,p1_cmd)
                                viewer.user_scn.ngeom+=1
                            acc_nx=float(np.clip(ac_a[0]/cmax_a,-1.2,1.2))
                            acc_ny=float(np.clip(ac_a[1]/cmax_a,-1.2,1.2))
                            if float(np.hypot(acc_nx,acc_ny))>0.04 and viewer.user_scn.ngeom+1<=viewer.user_scn.maxgeom:
                                v_acc_w=R_bw_a@np.array([acc_nx,acc_ny,0.0],dtype=np.float64)
                                p1_acc=p0_a+v_acc_w*0.55
                                g_acc=viewer.user_scn.geoms[viewer.user_scn.ngeom]
                                mujoco.mjv_initGeom(g_acc,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.eye(3).flatten(),np.array([0.08,0.95,1.0,0.82],dtype=np.float32))
                                mujoco.mjv_connector(g_acc,mujoco.mjtGeom.mjGEOM_ARROW,0.009,p0_a,p1_acc)
                                viewer.user_scn.ngeom+=1
                if force_text or now-last_text>=1/panel_hz:
                    current=float(np.linalg.norm(d.qvel[session.va:session.va+3])) if session.phase!='READY' else 0.
                    elapsed=now-session.start_wall if session.active else session.last_wall_s
                    realtime=float(d.time)/elapsed if elapsed>1e-9 else 0.
                    angles=flight_angles(m,d)
                    nose=-d.xmat[body].reshape(3,3)[:,2]
                    yaw_text=f'{np.degrees(np.arctan2(-nose[0],nose[1])):.2f}' if np.hypot(nose[0],nose[1])>1e-8 else 'undefined'
                    omega=np.linalg.norm(d.sensor('icm42688_gyro_truth').data)*180/np.pi
                    state_hz=(len(sync_times)-1)/(sync_times[-1]-sync_times[0]) if len(sync_times)>1 else 0.
                    font=mujoco.mjtFontScale.mjFONTSCALE_100
                    aoa_text='-- (on rail)' if session.phase=='READY' else ('n/a' if angles['angle_of_attack_deg'] is None else f'{angles["angle_of_attack_deg"]:+.1f} / {angles["sideslip_deg"]:+.1f} deg')
                    aero_mode=flight['model_type'] if flight['enabled'] else 'off'
                    ctrl_text=args.ctrl_mode if controller is None else f'{getattr(controller,"mode",args.ctrl_mode)} ({controller.telemetry()["mcu_state"]})'
                    _servos=(controller.servos if hasattr(controller,'servos') else controller.mcu.servos) if controller is not None else None
                    fin_text=' / '.join(f'{v:+.1f}' for v in (_servos.actual_deg if _servos is not None else np.zeros(4)))+' deg'
                    lfe=info['launch_force_estimate']
                    force_text=f'{lfe["avg_launch_force_N"]:.1f}N ({lfe["avg_launch_force_kgf"]:.1f}kg) / peak {lfe["peak_band_force_N"]:.0f}N ({lfe["peak_band_force_kgf"]:.1f}kg) @L={lfe["stroke_m"]:g}m'
                    if session.rail is not None:
                        rail_text=(f'L={session.rail.L:.2f}m | support H={rail_meta["front_support_height_m"]:.2f}m | '
                                   f'muzzle H={session.rail.muzzle_ship_pos[2]:.2f}m | s={session.rail.s:.2f}m')
                    else:
                        rail_text='off (instant velocity)'
                    hit_text='--' if session.first is None else f'{session.first["horiz_dist_m"]:.2f}m ({session.first["surface"]})'
                    yaw_err_init=float(info.get('yaw_offset_deg',0.0))
                    yaw_cur_val=float(np.degrees(np.arctan2(-nose[0],nose[1]))) if np.hypot(nose[0],nose[1])>1e-8 else None
                    yaw_ref=float(info.get('reference_yaw_deg',info['yaw_deg']-yaw_err_init))
                    yaw_err_cur='n/a' if yaw_cur_val is None else f'{(yaw_cur_val-yaw_ref+180)%360-180:+.2f}'
                    left_labels='State\nLaunch rail\nInitial / current speed (m/s)\nLaunch F avg / peak\nDist horiz / path (m)\nAlt cur / max (m)\nTarget dist cur / min (m)\nFirst impact\nYaw err init / cur (deg)\nPitch init / cur (deg)\nSim / limit (s)\nWall / real-time\nAir model / weather\nControl / STM32 state\n4-Fin servo actual\nAoA / sideslip (air)\nAngular / axial roll'
                    left_values=(f'{session.phase}\n{rail_text}\n{args.speed:g} / {current:.2f} m/s\n'
                                 f'{force_text}\n'
                                 f'{session.horiz_dist_m:.2f} / {session.path_length_m:.2f} m\n'
                                 f'{session.altitude_m:.2f} / {session.max_altitude_m:.2f} m\n'
                                 f'{session.dist_to_target_m:.2f} / {session.min_dist_to_target_m:.2f} m\n'
                                 f'{hit_text}\n'
                                 f'{yaw_err_init:+.2f} / {yaw_err_cur} (world {yaw_text})\n'
                                 f'{info["pitch_deg"]:.2f} / {angles["nose_elevation_deg"]:.2f}\n{d.time:.3f} / {args.seconds:g}\n'
                                 f'{elapsed:.2f}s / {realtime:.2f}x\n{aero_mode} / {weather.active}\n'
                                 f'{ctrl_text}\n{fin_text}\n'
                                 f'{aoa_text}\n'
                                 f'{omega:.1f} / {angles["roll_rate_nose_deg_s"]:.1f} deg/s')
                    if hide_all_hud:
                        texts=[]
                    else:
                        texts=[(font,mujoco.mjtGridPos.mjGRID_TOPLEFT,left_labels,left_values),
                               (font,mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,'SPACE launch | N new trial | R reset | 1 wide | 2 follow | 3 nose | 4 vision | 5 base | 6 outpost\nH lines | P random parameters | Z reward zones | B base move | K hide all HUD',
                                'PAUSED: experiment ended' if session.phase=='ENDED' else session.reason)]
                        if vision_overlay:
                            tel_v=controller.telemetry() if controller is not None else {}
                            lv=getattr(controller,'last_vis',None) if controller is not None else None
                            det_ok=bool(tel_v.get('vision_detected',False))
                            v_labels='VISION MODE (4)\nStatus\nOffset dx / dy\nVel vdx / vdy\nBeacon radius r\nFrame age\nEst yaw / pitch'
                            if isinstance(lv,dict):
                                v_vals=(f'Single-window HUD\n{"LOCKED (GREEN)" if det_ok else "LOST / SEARCHING"}\n'
                                        f'{float(lv.get("dx",0.0)):+.3f} / {float(lv.get("dy",0.0)):+.3f}\n'
                                        f'{float(lv.get("vdx",0.0)):+.3f} / {float(lv.get("vdy",0.0)):+.3f}\n'
                                        f'{float(lv.get("r_norm",0.0)):.3f}\n'
                                        f'{float(lv.get("age_norm",0.0))*200.0:.1f} ms\n'
                                        f'{float(tel_v.get("vision_yaw_deg") or 0.0):+.2f} / {float(tel_v.get("vision_pitch_deg") or 0.0):+.2f} deg')
                            else:
                                v_vals=(f'Single-window HUD\n{"LOCKED (GREEN)" if det_ok else "LOST / SEARCHING"}\n'
                                        f'-- / --\n-- / --\n--\n--\n'
                                        f'{tel_v.get("vision_yaw_deg","--")} / {tel_v.get("vision_pitch_deg","--")} deg')
                            v_pos=mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT if show_parameters else mujoco.mjtGridPos.mjGRID_TOPRIGHT
                            texts.append((font,v_pos,v_labels,v_vals))
                        if show_parameters:
                            from randomization_panel import text
                            latest=session.rows[-1] if session.phase!='READY' and getattr(session,'rows',None) else None
                            labels,values=text(m,d,info,camera,latest)
                            texts.append((font,mujoco.mjtGridPos.mjGRID_TOPRIGHT,labels,values))
                        if not (vision_overlay and show_parameters):
                            tel_br=controller.telemetry() if controller is not None else {}
                            oc_b=tel_br.get('outer_cmd',[0.0,0.0])
                            ac_b=tel_br.get('actual_acc_g',[0.0,0.0])
                            cmax_b=float(tel_br.get('outer_cmd_max_g',3.5))
                            # Project body-frame overload command into world Right / Up (handles invert_180=True cleanly!)
                            R_bw_hud=d.xmat[body].reshape(3,3)
                            nose_w= -R_bw_hud[:,2]
                            fwd_xy=np.array([nose_w[0],nose_w[1],0.0],dtype=np.float64)
                            fwd_n=float(np.linalg.norm(fwd_xy))
                            if fwd_n>1e-4:
                                fwd_xy/=fwd_n
                            else:
                                fwd_xy=np.array([0.0,1.0,0.0],dtype=np.float64)
                            right_w=np.array([fwd_xy[1],-fwd_xy[0],0.0],dtype=np.float64)
                            up_w=np.array([0.0,0.0,1.0],dtype=np.float64)
                            v_cmd_hud=R_bw_hud@np.array([oc_b[0],oc_b[1],0.0],dtype=np.float64)
                            cmd_r=float(np.dot(v_cmd_hud,right_w)); cmd_u=float(np.dot(v_cmd_hud,up_w))
                            dx_dir='R' if cmd_r>=0 else 'L'
                            dy_dir='UP' if cmd_u>=0 else 'DN'
                            cmd_g_tot=float(np.hypot(oc_b[0],oc_b[1]))*cmax_b
                            acc_g_tot=float(np.hypot(ac_b[0],ac_b[1]))
                            vis_tag='LOCKED' if tel_br.get('vision_detected',False) else ('DROPPED' if tel_br.get('vision_seen_ever',False) else 'BLIND')
                            br_labels='Seed\nBrain Cmd (Magenta)\nCereb Acc (Cyan)\nVision State\nRL Score Total\n  Prog / Align\n  Vis / Stab\n  Smooth / Term\n  MinDist'
                            br_vals=(f'{args.seed}\n'
                                     f'{dx_dir}{abs(cmd_r):.2f} / {dy_dir}{abs(cmd_u):.2f} ({cmd_g_tot:.2f}g)\n'
                                     f'{ac_b[0]:+.2f}g / {ac_b[1]:+.2f}g ({acc_g_tot:.2f}g)\n'
                                     f'{vis_tag} (dx={tel_br.get("vision_dx",0.0):+.2f} dy={tel_br.get("vision_dy",0.0):+.2f})\n'
                                     f'{rew_state["total"]:+.1f}\n'
                                     f'{rew_state["prog"]:+.1f} / {rew_state["align"]:+.1f}\n'
                                     f'{rew_state["vis"]:+.1f} / {rew_state["stab"]:+.1f}\n'
                                     f'{rew_state["smooth"]:+.1f} / {rew_state["term"]:+.1f}\n'
                                     f'{rew_state["min_d"]:.2f} m')
                            texts.append((font,mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT,br_labels,br_vals))
                    if texts!=prev_texts:
                        # Never wrap set_texts() inside viewer.lock() (avoids GIL <-> Simulate::mtx deadlock)
                        viewer.set_texts(texts)
                        prev_texts=texts
                    last_text=time.perf_counter();force_text=False
                # Timestamp AFTER sync: rendering can exceed the refresh interval.
                # Using the pre-sync timestamp made every 1ms physics step wait
                # for another full scene sync, producing ~30x slow motion.
                # Only run expensive full_sync (~18 ms) on explicit UI/camera events, not every 0.5 s.
                full_sync=force_full_sync
                viewer.sync(state_only=not full_sync)
                # Yield GIL briefly so MuJoCo render thread can dispatch GLFW key_callback cleanly
                time.sleep(0.001)
                if front_window:
                    front_window.show(m,d)
                last_sync=time.perf_counter()
                sync_times.append(last_sync);force_full_sync=False
                if full_sync:last_full_sync=last_sync
            # Native Reset is applied to shared MjData by viewer.sync(). Detect
            # its time rewind also while ENDED, not only during the flight loop.
            if d.time+1e-9<session.expected_time:
                session.reset()
                if slider_mid>=0 and args.target_mode=='base':
                    d.mocap_pos[slider_mid,0]=slider_x0+slider_x
                    mujoco.mj_forward(m,d)
                reset_rew();wall=time.perf_counter()
                print('Native Reset detected: READY; press SPACE for a new recorded launch',flush=True)
            if session.active:
                # Cap wall-clock catch-up after any WSLg render hiccup so the ship never visually jumps/teleports!
                now_step=time.perf_counter()
                target_sim_t=now_step-wall
                if target_sim_t-float(d.time)>0.05:
                    wall=now_step-float(d.time)-0.02
                    target_sim_t=float(d.time)+0.02
                steps_batch=0
                while session.active and steps_batch<12:
                    session.tick()
                    update_rew()
                    if args.rl_model and session.first is not None:
                        if controller is not None and hasattr(controller,'freeze_on_impact'):
                            controller.freeze_on_impact()
                        if float(d.time)>=float(session.first.get('time_s',0.0))+0.8:
                            session.finish('complete',f'impact settled ({session.first.get("surface","")})')
                            force_text=True
                            break
                    steps_batch+=1
                    if float(d.time)>=target_sim_t:
                        break
                delay=float(d.time)-(time.perf_counter()-wall)
                if delay>0:time.sleep(min(delay,.005))
            else:
                delay=1/viewer_hz-(time.perf_counter()-last_sync)
                if delay>0:time.sleep(min(delay,.005))
        if session.active:session.finish('stopped','window closed')
        return 0
    except BaseException as error:
        if session and session.active:session.finish('failed',str(error))
        raise
    finally:
        if front_window:front_window.close()
        if viewer:
            # Guard against WSLg Mesa D3D12 GLFW pthread_join hang on window close
            import os,threading
            _t=threading.Timer(2.0,lambda: os._exit(0))
            _t.daemon=True
            _t.start()
            try:
                viewer.close()
            finally:
                _t.cancel()
        if vision_camera is not None and vision_camera is not camera:vision_camera.close()
        if camera:camera.close()


def next_trial_arguments(argv,seed):
    """Keep explicit overrides; advance the root seed without recursive main calls."""
    import sys
    original=list(sys.argv[1:] if argv is None else argv)
    result=[];i=0
    while i<len(original):
        arg=original[i]
        if arg=='--seed':i+=2;continue
        if arg.startswith('--seed=') or arg=='--auto-launch':i+=1;continue
        result.append(arg);i+=1
    new_seed=int(np.random.SeedSequence([seed,0x4E455854]).generate_state(1)[0])
    if new_seed==seed:new_seed=(new_seed+1)%(2**32)
    return result+['--seed',str(new_seed),'--auto-launch']


def main(argv=None):
    while True:
        result=run_once(argv)
        if not isinstance(result,list):return result
        argv=result


if __name__=='__main__':raise SystemExit(main())
