"""Single trial randomization entry, retaining legacy file-based APIs."""
import copy
import json
from pathlib import Path
import numpy as np

CONFIG=Path(__file__).with_suffix('.json')
IMU_KEYS={'noise_enabled','noise_bandwidth_hz','accel_noise_density_ug_sqrt_hz','gyro_noise_density_mdps_sqrt_hz','accel_bias_m_s2','gyro_bias_rad_s','quantize_16bit'}
CAMERA_KEYS={'capture_fps','fps_range','interval_jitter_fraction','drop_probability','noise_std_rgb'}
# Fin-command link: parameter -> (unit, lowest allowed, highest allowed)
SERVO_LINK=dict(angle_limit_deg=('deg',1.,60.),servo_rate_deg_s=('deg/s',10.,720.),servo_lag_ms=('ms',0.,200.),
                link_delay_ms=('ms',0.,50.),link_jitter_ms=('ms',0.,20.),drop_probability=('prob',0.,0.5),
                corrupt_probability=('prob',0.,0.2),watchdog_ms=('ms',20.,1000.),imu_delay_ms=('ms',0.,25.))

DOMAIN_SPECS=dict(
    body_dynamics=dict(
        mass_scale=('x',0.5,2.0),
        com_offset_x_m=('m',-0.02,0.02),
        com_offset_y_m=('m',-0.02,0.02),
        com_offset_z_m=('m',-0.03,0.03),
        inertia_scale=('x',0.5,2.0),
    ),
    aero_uncertainty=dict(
        cl_alpha_scale=('x',0.4,1.8),
        drag_scale=('x',0.4,1.8),
        stall_angle_offset_deg=('deg',-8.0,8.0),
        cp_offset_chord=('chord',-0.15,0.15),
        fin_trim_half_range_deg=('deg',0.0,8.0),
        fixed_wing_twist_half_range_deg=('deg',0.0,5.0),
    ),
    launch_tip_off=dict(
        initial_roll_deg=('deg',-90.0,90.0),
        pitch_rate_deg_s=('deg/s',-180.0,180.0),
        yaw_rate_deg_s=('deg/s',-180.0,180.0),
        roll_rate_deg_s=('deg/s',-360.0,360.0),
    ),
    perception_and_contact=dict(
        camera_pitch_offset_deg=('deg',-10.0,10.0),
        camera_yaw_offset_deg=('deg',-10.0,10.0),
        vision_pixel_jitter_px=('px',0.0,30.0),
        vision_dropout_prob=('prob',0.0,0.8),
        landing_plate_friction=('mu',0.05,3.0),
    ),
)


def settings(path=None, *, config=None):
    c=copy.deepcopy(config) if config is not None else json.loads(Path(path or CONFIG).read_text(encoding='utf-8'))
    if c['schema_version']!=1:raise ValueError('unsupported randomization schema')
    if c['seed'] is not None and (type(c['seed']) is not int or c['seed']<0):raise ValueError('invalid root seed')
    for key in ('position','attitude','weather','imu_noise','camera_randomization'):
        if not isinstance(c[key],dict):raise ValueError('missing configuration section '+key)
    if c['attitude'].get('reference')!='green_heading':raise ValueError('trial supports upward pitch with green_heading yaw reference')
    if set(c['imu_noise'])-IMU_KEYS:raise ValueError('unknown imu_noise option')
    if set(c['camera_randomization'])-CAMERA_KEYS:raise ValueError('unknown camera randomization option')
    display=c.setdefault('display',{'state_sync_hz':60.,'panel_hz':10.})
    if not np.isfinite([display['state_sync_hz'],display['panel_hz']]).all() or not 1<=display['panel_hz']<=display['state_sync_hz']<=240:
        raise ValueError('display requires 1 <= panel_hz <= state_sync_hz <= 240')
    bs=c.setdefault('base_slider',{'speed_m_s':0.465,'limit_m':0.28})
    if not isinstance(bs,dict) or any(type(bs.get(k)) not in (int,float) for k in ('speed_m_s','limit_m')):
        raise ValueError('base_slider requires numeric speed_m_s and limit_m')
    if not (0.0<=float(bs['speed_m_s'])<=2.0) or not (0.0<=float(bs['limit_m'])<=0.35):
        raise ValueError('base_slider requires 0 <= speed_m_s <= 2.0 and 0 <= limit_m <= 0.35')
    validate_launch_speed(c.setdefault('launch_speed',dict(randomization_enabled=False,value_m_s=16.,range_m_s=[15.,17.])))
    base_json=json.loads(Path(CONFIG).read_text(encoding='utf-8'))
    validate_servo_link(c.setdefault('servo_link',base_json['servo_link']))
    for sec in DOMAIN_SPECS:
        validate_domain_section(sec,c.setdefault(sec,copy.deepcopy(base_json[sec])))
    if 'vision_stress_dr' in c:
        validate_vision_stress_dr(c['vision_stress_dr'])
    from warp_link_settings import runtime_config
    runtime_config(c)  # optional additive section; legacy JSON remains valid
    return c


def validate_vision_stress_dr(section):
    if not isinstance(section, dict) or type(section.get('enabled')) is not bool:
        raise ValueError('vision_stress_dr.enabled 必须为 true 或 false')
    ratios = ['normal_ratio', 'heavy_drop_ratio', 'mid_third_cutoff_ratio', 'late_open_ratio']
    total = 0.0
    for k in ratios:
        v = section.get(k)
        if type(v) not in (int, float) or not np.isfinite(v) or not (0.0 <= v <= 1.0):
            raise ValueError(f'vision_stress_dr.{k} 必须在 [0.0, 1.0] 范围内')
        total += float(v)
    if section['enabled'] and total <= 1e-6:
        raise ValueError('vision_stress_dr 启用时四种工况比例之和必须大于 0')
    for k, lo_lim, hi_lim in (
        ('heavy_drop_prob_range', 0.0, 0.98),
        ('mid_cutoff_t_air_s_range', 0.2, 3.5),
        ('late_open_t_air_s_range', 0.0, 3.0),
    ):
        r = section.get(k)
        if not isinstance(r, list) or len(r) != 2 or any(type(x) not in (int, float) for x in r) or not np.isfinite(r).all():
            raise ValueError(f'vision_stress_dr.{k} 必须是长度为2的数值范围 [low, high]')
        if not (lo_lim <= r[0] <= r[1] <= hi_lim):
            raise ValueError(f'vision_stress_dr.{k} 须满足 {lo_lim} <= low <= high <= {hi_lim}')
    return section


def validate_domain_section(name,section):
    if not isinstance(section,dict) or type(section.get('randomization_enabled')) is not bool:
        raise ValueError(f'{name}.randomization_enabled must be true/false')
    spec=DOMAIN_SPECS[name]
    extra=set(section)-set(spec)-{'guide','randomization_enabled'}
    if extra:raise ValueError(f'unknown {name} option: '+', '.join(sorted(extra)))
    for key,(unit,lowest,highest) in spec.items():
        e=section.get(key)
        values=[] if not isinstance(e,dict) else [e.get('value'),(e.get('range') or [None,None])[0],(e.get('range') or [None,None])[1]]
        if len(values)!=3 or any(type(v) not in (int,float) for v in values) or not np.isfinite(values).all():
            raise ValueError(f'{name}.{key} ({unit}) requires value and range [low, high]')
        if not lowest<=values[1]<=values[2]<=highest or not lowest<=values[0]<=highest:
            raise ValueError(f'{name}.{key} ({unit}) must lie within [{lowest:g}, {highest:g}] with low <= high')
    return section


def sample_domain_randomization(config,seed):
    """Sample all 4 full-flight domain randomization sections using independent seeded RNG streams."""
    base_json=json.loads(Path(CONFIG).read_text(encoding='utf-8'))
    out={}
    tags=dict(body_dynamics=0x424F4459,aero_uncertainty=0x4145524F,launch_tip_off=0x5449504F,perception_and_contact=0x50455243)
    for sec,spec in DOMAIN_SPECS.items():
        s=(config or {}).get(sec)
        if s is None:s=copy.deepcopy(base_json[sec])
        validate_domain_section(sec,s)
        enabled=bool(s['randomization_enabled'])
        rng=np.random.default_rng(sensor_seed(seed,tags[sec]))
        vals={k:(float(rng.uniform(*s[k]['range'])) if enabled else float(s[k]['value'])) for k in spec}
        if sec=='aero_uncertainty':
            half=abs(vals['fin_trim_half_range_deg'])
            vals['fin_trim_offsets_deg']=[float(rng.uniform(-half,half)) if (enabled and half>0.0) else 0.0 for _ in range(4)]
            whalf=abs(vals['fixed_wing_twist_half_range_deg'])
            vals['fixed_wing_twist_deg']=[float(rng.uniform(-whalf,whalf)) if (enabled and whalf>0.0) else 0.0 for _ in range(4)]
        vals['randomization_enabled']=enabled
        out[sec]=vals
    return out


def apply_aero_and_tipoff_randomization(flight_cfg,domain):
    """Apply aero_uncertainty and launch_tip_off into flight_aerodynamics config before configure()."""
    if not domain:return
    aero=domain.get('aero_uncertainty',{})
    if aero.get('randomization_enabled'):
        ps=flight_cfg.setdefault('panel_strip',{})
        cl_s=float(aero['cl_alpha_scale'])
        cd_s=float(aero['drag_scale'])
        st_off=float(aero['stall_angle_offset_deg'])
        cp_off=float(aero['cp_offset_chord'])
        if 'fuselage' in ps:
            ps['fuselage']['cd_axial_form']=float(ps['fuselage']['cd_axial_form'])*cd_s
            ps['fuselage']['cd_crossflow']=float(ps['fuselage']['cd_crossflow'])*cd_s
        for key in ('fixed_wing','moving_fin'):
            if key in ps:
                ps[key]['cl_alpha_per_rad']=float(ps[key]['cl_alpha_per_rad'])*cl_s
                ps[key]['cd0']=float(ps[key]['cd0'])*cd_s
                ps[key]['cd90']=float(ps[key]['cd90'])*cd_s
                ps[key]['stall_angle_deg']=float(np.clip(float(ps[key]['stall_angle_deg'])+st_off,8.0,35.0))
                ps[key]['cp_attached_fraction']=float(np.clip(float(ps[key]['cp_attached_fraction'])+cp_off,0.10,0.45))
        # Also scale legacy fluidcoef if running ellipsoid fallback
        fc=list(flight_cfg['fluidcoef'])
        fc[0]*=cd_s;fc[1]*=cd_s;fc[3]*=cl_s;fc[4]*=cl_s
        flight_cfg['fluidcoef']=fc
        base_off=np.asarray(flight_cfg.get('fin_neutral_offsets_deg',[0.,0.,0.,0.]),dtype=float)
        flight_cfg['fin_neutral_offsets_deg']=(base_off+np.asarray(aero['fin_trim_offsets_deg'],dtype=float)).tolist()
        if 'fixed_wing' in ps and 'fixed_wing_twist_deg' in aero:
            ps['fixed_wing']['arm_twist_deg']=[float(x) for x in aero['fixed_wing_twist_deg']]
    tip=domain.get('launch_tip_off',{})
    if tip.get('randomization_enabled'):
        base_w=np.asarray(flight_cfg.get('initial_angular_velocity_body_deg_s',[0.,0.,0.]),dtype=float)
        # base_link local: +X pitch, +Y yaw, +Z axial roll
        flight_cfg['initial_angular_velocity_body_deg_s']=(base_w+np.array([
            float(tip['pitch_rate_deg_s']),float(tip['yaw_rate_deg_s']),float(tip['roll_rate_deg_s'])
        ],dtype=float)).tolist()


def apply_model_domain_randomization(model,domain):
    """Apply body_dynamics and perception_and_contact directly onto compiled MuJoCo MjModel."""
    if not domain:return
    import mujoco
    bd=domain.get('body_dynamics',{})
    if bd.get('randomization_enabled'):
        bid=model.body('base_link').id
        model.body_mass[bid]*=float(bd['mass_scale'])
        model.body_inertia[bid]*=float(bd['inertia_scale'])
        model.body_ipos[bid]+=np.array([float(bd['com_offset_x_m']),float(bd['com_offset_y_m']),float(bd['com_offset_z_m'])],dtype=float)
    pc=domain.get('perception_and_contact',{})
    if pc.get('randomization_enabled'):
        gid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'base_landing_plate')
        if gid>=0:
            model.geom_friction[gid,0]=float(pc['landing_plate_friction'])
        cid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'gc4653_mount')
        if cid>=0:
            # camera_pitch_offset_deg < 0 means pitch DOWN in upright camera frame.
            # When the ship is inverted 180 deg around Z_body, +X_body=left and +Y_body=down,
            # so flipping the pitch/yaw sign keeps the MuJoCo 3D camera consistent with RL vision.
            inv_sign=-1.0 if bool(domain.get('invert_ship_180',True)) else 1.0
            pitch_r=np.radians(inv_sign*float(pc['camera_pitch_offset_deg']))
            yaw_r=np.radians(inv_sign*float(pc['camera_yaw_offset_deg']))
            # Apply small pitch (about +X) and yaw (about +Y) misalignment quaternion
            qp=np.array([np.cos(pitch_r/2),np.sin(pitch_r/2),0.,0.])
            qy=np.array([np.cos(yaw_r/2),0.,np.sin(yaw_r/2),0.])
            q_off=np.empty(4);mujoco.mju_mulQuat(q_off,qy,qp)
            q_new=np.empty(4);mujoco.mju_mulQuat(q_new,model.body_quat[cid].copy(),q_off)
            model.body_quat[cid]=q_new


def validate_servo_link(s):
    """Fin-command link ranges: every entry needs value and [low, high] inside physical limits."""
    if not isinstance(s,dict) or type(s.get('randomization_enabled')) is not bool:raise ValueError('servo_link.randomization_enabled must be true/false')
    extra=set(s)-set(SERVO_LINK)-{'guide','randomization_enabled'}
    if extra:raise ValueError('unknown servo_link option: '+', '.join(sorted(extra)))
    for key,(unit,lowest,highest) in SERVO_LINK.items():
        e=s.get(key)
        values=[] if not isinstance(e,dict) else [e.get('value'),(e.get('range') or [None,None])[0],(e.get('range') or [None,None])[1]]
        if len(values)!=3 or any(type(v) not in (int,float) for v in values) or not np.isfinite(values).all():
            raise ValueError(f'servo_link.{key} ({unit}) requires value and range [low, high]')
        if not lowest<=values[1]<=values[2]<=highest or not lowest<=values[0]<=highest:
            raise ValueError(f'servo_link.{key} ({unit}) must lie within [{lowest:g}, {highest:g}] with low <= high')
    return s


def sample_servo_link(config,seed):
    """Values used by one trial: uniform draws inside each range, or `value` when disabled."""
    s=(config or {}).get('servo_link')
    if s is None:s=json.loads(Path(CONFIG).read_text(encoding='utf-8'))['servo_link']
    validate_servo_link(s)
    values={key:float(s[key]['value']) for key in SERVO_LINK}
    if s['randomization_enabled']:
        rng=np.random.default_rng(sensor_seed(seed,0x5352564C))
        values={key:float(rng.uniform(*s[key]['range'])) for key in SERVO_LINK}
    return dict(values,randomization_enabled=s['randomization_enabled'],
                ranges={key:dict(value=s[key]['value'],range=list(s[key]['range']),unit=SERVO_LINK[key][0]) for key in SERVO_LINK},
                source='simulation_randomization.json servo_link; see guide for speed and lag provenance',
                protocol='uart_v2_frames.py: real CMD 0x01/0x02 frames; fin commands are the simulation-only CMD 0x03/0x04 extension')


def resolve_seed(cli_seed,config):
    seed=cli_seed if cli_seed is not None else config.get('seed')
    if seed is None:seed=int(np.random.SeedSequence().generate_state(1)[0])
    if type(seed) is not int or seed<0:raise ValueError('seed must be nonnegative integer')
    return seed


def sensor_seed(seed,tag):
    return int(np.random.SeedSequence([seed,tag]).generate_state(1)[0])


def catalog(config,initial,weather,imu,camera_active=False):
    """Independent environment scalar inputs; derived XYZ/rho/mu are excluded."""
    p=config['position'];a=config['attitude'];w=weather.config;position=initial['position'];rows=[]
    def add(key,label,unit,bounds,value,enabled,group):
        rows.append(dict(key=key,label=label,unit=unit,range=list(bounds),value=value,
                         active=bool(enabled and bounds[1]>bounds[0]),group=group))
    add('radius_m','Radius','m',[p['inner_radius_m'],p['outer_radius_m']],position['radius_m'],p['enabled'],'initial')
    add('sector_offset_deg','Sector angle','deg',[-p['sector_angle_deg']/2,p['sector_angle_deg']/2],position['sector_offset_deg'],p['enabled'],'initial')
    h=p['height'];add('height_m','Launch reference height','m',[h['min_m'],h['max_m']],position['height_m'],h['enabled'],'initial')
    for key in ('pitch','yaw'):
        half=a[key]['half_range_deg'];value=initial['pitch_deg']-a['pitch']['center_deg'] if key=='pitch' else initial['yaw_offset_deg']-a['yaw']['center_deg']
        add(key+'_offset_deg',key.title()+' offset','deg',[-half,half],value,a['randomize_on_start'],'initial')
    if 'launch_speed_m_s' in initial:
        launch=config.get('launch_speed',dict(randomization_enabled=False,value_m_s=16.,range_m_s=[15.,17.]))
        add('launch_speed_m_s','Launch speed','m/s',launch['range_m_s'],initial['launch_speed_m_s'],launch['randomization_enabled'] and not initial.get('launch_speed_cli_override',False),'initial')
    active=weather.active and w['randomization_enabled']
    for key,label,unit in [('temperature_C','Temperature','C'),('relative_humidity_pct','Relative humidity','%'),('pressure_Pa','Pressure','Pa')]:
        add(key,label,unit,w[key]['range'],getattr(weather,key),active,'weather')
    speed=float(np.linalg.norm(weather.mean_wind))
    angle=float(np.degrees(np.arctan2(weather.mean_wind[1],weather.mean_wind[0]))%360)
    add('mean_wind_speed','Mean wind speed','m/s',w['wind']['mean_speed_m_s']['range'],speed,active,'weather')
    add('mean_wind_direction','Mean wind azimuth','deg',w['wind']['direction_world_deg']['range'],angle,active,'weather')
    for j,axis in enumerate('xyz'):
        enabled=active and w['wind']['gust']['enabled'] and weather.amplitude[j]>0
        add('gust_frequency_'+axis,'Gust frequency '+axis,'Hz',w['wind']['gust']['frequency_hz_range'],float(weather.frequency[j]),enabled,'gust')
        add('gust_phase_'+axis,'Gust phase '+axis,'rad',[0,2*np.pi],float(weather.phase[j]),enabled,'gust')
    accel=3 if imu['noise_enabled'] and imu['noise_bandwidth_hz']>0 and imu['accel_noise_density_ug_sqrt_hz']>0 else 0
    gyro=3 if imu['noise_enabled'] and imu['noise_bandwidth_hz']>0 and imu['gyro_noise_density_mdps_sqrt_hz']>0 else 0
    cam=config['camera_randomization']
    options=dict(fps_range=cam['fps_range'] is not None and cam['fps_range'][1]>cam['fps_range'][0],
                 interval_jitter=cam['interval_jitter_fraction']>0,drop_probability=cam['drop_probability']>0,image_noise=cam['noise_std_rgb']>0)
    return dict(configuration=copy.deepcopy(config),environment_scalar_inputs=rows,
                environment_inputs_defined=len(rows),environment_inputs_active=sum(r['active'] for r in rows),
                counts_by_group={group:sum(r['active'] for r in rows if r['group']==group) for group in ('initial','weather','gust')},
                derived_startup_values=dict(launch_reference_xy_m=position['xy_m'],initial_body_position_m=initial['initial_body_position_m'],
                                           actual_pitch_deg=initial['pitch_deg'],actual_world_yaw_deg=initial['yaw_deg']),
                measurement_noise_channels_per_imu_sample=accel+gyro,
                camera_random_options={k:bool(v and camera_active) for k,v in options.items()},
                camera_note='Pixel noise draws and per-frame timing/drop events are separate from startup environment scalar counts.',
                derived_not_independent=['launch XY','air density','air viscosity','instantaneous wind XYZ'])


def validate_launch_speed(c):
    if type(c['randomization_enabled']) is not bool:
        raise ValueError('初速度随机化开关须为 true/false')
    values=[c['value_m_s'],*c['range_m_s']]
    if len(values)!=3 or any(type(v) not in (int,float) for v in values) or not np.isfinite(values).all():
        raise ValueError('初速度固定值和范围须为有限数字')
    if not 0<=values[1]<=values[2] or values[0]<0:
        raise ValueError('初速度须非负，且下限不得大于上限')


def sample_launch_speed(config,seed,override=None,radius_m=None):
    c=(config or {}).get('launch_speed',dict(randomization_enabled=False,value_m_s=16.,range_m_s=[15.,17.]))
    validate_launch_speed(c)
    if override is not None:
        if not np.isfinite(override) or override<0:raise ValueError('invalid launch speed override')
        return float(override)
    if c.get('distance_matched') and radius_m is not None:
        ref_r=float(c.get('ref_radius_m',25.0))
        ref_v=float(c.get('ref_speed_m_s',c['value_m_s']))
        slope=float(c.get('slope_m_s_per_m',0.474))
        v_nom=ref_v+slope*(float(radius_m)-ref_r)
        if not c['randomization_enabled']:return float(v_nom)
        scatter=abs(float(c.get('scatter_m_s',0.40)))
        rng=np.random.default_rng(sensor_seed(seed,0x53504545))
        return float(v_nom+rng.uniform(-scatter,scatter))
    if not c['randomization_enabled']:return float(c['value_m_s'])
    rng=np.random.default_rng(sensor_seed(seed,0x53504545))
    return float(rng.uniform(*c['range_m_s']))


if __name__=='__main__':
    import sys
    if '--servo-selftest' in sys.argv:
        c=settings();validate_servo_link(c['servo_link'])
        a,b=sample_servo_link(c,42),sample_servo_link(c,42);d=sample_servo_link(c,43)
        assert a==b,'same seed must repeat'
        sl=c['servo_link']
        for k in SERVO_LINK:
            lo,hi=sl[k]['range']
            if not sl['randomization_enabled'] or lo==hi:
                expected=lo if sl['randomization_enabled'] else sl[k]['value']
                assert a[k]==d[k]==expected, f'fixed parameter changed across seeds: {k}'
        if sl['randomization_enabled'] and any(sl[k]['range'][0]<sl[k]['range'][1] for k in SERVO_LINK):
            assert a!=d,'different seeds should vary a non-fixed parameter'
        for k,(unit,lo,hi) in SERVO_LINK.items():assert lo<=a[k]<=hi
        off=json.loads(json.dumps(c['servo_link']));off['randomization_enabled']=False
        assert sample_servo_link({'servo_link':off},1)['servo_lag_ms']==off['servo_lag_ms']['value']
        bad=json.loads(json.dumps(c['servo_link']));bad['angle_limit_deg']['range']=[10,90]
        try:validate_servo_link(bad);raise AssertionError('out-of-range limit accepted')
        except ValueError:pass
        bad=json.loads(json.dumps(c['servo_link']));bad['drop_probability']['range']=[0.1,0.02]
        try:validate_servo_link(bad);raise AssertionError('reversed range accepted')
        except ValueError:pass
        print('PASS servo_link: config valid, seeded sampling repeatable, values inside ranges, bad ranges rejected')
        print({k:round(v,3) for k,v in a.items() if k in SERVO_LINK})
        raise SystemExit(0)
    raise SystemExit('no options besides --servo-selftest')
