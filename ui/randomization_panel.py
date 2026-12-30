"""Read-only live trial values: native viewer overlay and JSON snapshot."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import json
from pathlib import Path
import numpy as np


def snapshot(model,data,info,camera=None,latest=None):
    definition=info.get('randomization')
    if not definition:return None
    return dict(sim_time_s=float(data.time),root_seed=info['arguments']['seed'],
                startup=definition,environment=info.get('environment'),
                live=dict(wind_world_m_s=model.opt.wind.tolist(),air_density_kg_m3=float(model.opt.density),
                          dynamic_viscosity_Pa_s=float(model.opt.viscosity),
                          camera_sampled_fps=camera.clock.fps if camera else None,
                          imu_sample_time_s=latest['sim_time_s'] if latest else None,
                          imu_measured_minus_truth={key:[latest[f'measured_{key}_{a}']-latest[f'truth_{key}_{a}'] for a in 'xyz'] for key in ('accel','gyro')} if latest else None))


def write_snapshot(folder,model,data,info,camera=None,latest=None):
    current=snapshot(model,data,info,camera,latest)
    if current:
        path=Path(folder)/'live_parameters.json';temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(current,indent=2,ensure_ascii=False),encoding='utf-8');temp.replace(path)


def text(model,data,info,camera=None,latest=None):
    definition=info.get('randomization')
    if not definition:return ('Random parameters','Legacy configuration mode')
    rows={r['key']:r for r in definition['environment_scalar_inputs']}
    labels=[];values=[]
    def add(label,value):labels.append(label);values.append(str(value))
    add('SCENE RANDOMIZED VALUES','P: hide')
    add('Seed',info['arguments']['seed'])
    derived=definition['derived_startup_values']
    add('Pos XY (m) | H (m)',f"({derived['launch_reference_xy_m'][0]:+.2f}, {derived['launch_reference_xy_m'][1]:+.2f}) | {rows['height_m']['value']:.2f}")
    add('Dist (m) | Sector (deg)',f"{rows['radius_m']['value']:.2f} | {rows['sector_offset_deg']['value']:+.1f}")
    spd=rows['launch_speed_m_s']['value'] if 'launch_speed_m_s' in rows else info.get('speed_m_s',0.)
    yaw_err=float(info.get('yaw_offset_deg',0.0))
    add('Speed | Pitch | Yaw err',f"{spd:.2f} m/s | {derived['actual_pitch_deg']:.1f}deg | {yaw_err:+.2f}deg")
    lfe=info.get('launch_force_estimate')
    if lfe:
        add(f"Launch F (@{lfe['stroke_m']:g}m, {lfe['total_mass_kg']*1e3:.0f}g)",
            f"avg {lfe['avg_launch_force_N']:.1f}N ({lfe['avg_launch_force_kgf']:.1f}kg) | peak {lfe['peak_band_force_N']:.0f}N ({lfe['peak_band_force_kgf']:.1f}kg) | {lfe['kinetic_energy_J']:.1f}J")
    rail=info.get('launch_rail')
    if rail and rail.get('enabled'):
        add('Launch rail',f"L={rail['rail_length_m']:.2f}m | muzzle H={rail['muzzle_height_m']:.2f}m | slider {rail['slider_mass_kg']*1e3:.0f}g | mu={rail['rail_friction_mu']:.2f}")
    add('T / RH / P',f"{rows['temperature_C']['value']:.1f}C / {rows['relative_humidity_pct']['value']:.0f}% / {rows['pressure_Pa']['value']/100:.1f}hPa")
    add('Air rho | Wind XYZ',f"{model.opt.density:.3f} | {' / '.join(f'{v:+.2f}' for v in model.opt.wind)} m/s")
    dom=info.get('domain_randomization')
    if dom:
        bd=dom.get('body_dynamics',{})
        if bd.get('randomization_enabled'):
            add('Mass | Inertia',f"{bd['mass_scale']:.3f}x | {bd['inertia_scale']:.3f}x")
            add('COM off XYZ (mm)',f"{bd['com_offset_x_m']*1e3:+.1f} / {bd['com_offset_y_m']*1e3:+.1f} / {bd['com_offset_z_m']*1e3:+.1f}")
        ae=dom.get('aero_uncertainty',{})
        if ae.get('randomization_enabled'):
            add('Aero CL / CD',f"{ae['cl_alpha_scale']:.2f}x / {ae['drag_scale']:.2f}x")
            add('X-Wing twist (deg)',' / '.join(f'{v:+.2f}' for v in ae.get('fixed_wing_twist_deg',[0]*4)))
            add('4-Fin trim (deg)',' / '.join(f'{v:+.1f}' for v in ae['fin_trim_offsets_deg']))
        tp=dom.get('launch_tip_off',{})
        if tp.get('randomization_enabled'):
            add('Init roll | Tip P/Y/R',f"{tp.get('initial_roll_deg',0.):+.1f}deg | {tp['pitch_rate_deg_s']:+.0f}/{tp['yaw_rate_deg_s']:+.0f}/{tp['roll_rate_deg_s']:+.0f}")
        pc=dom.get('perception_and_contact',{})
        if pc.get('randomization_enabled'):
            add('Cam off | Plate mu',f"{pc['camera_pitch_offset_deg']:+.1f}/{pc['camera_yaw_offset_deg']:+.1f} deg | {pc['landing_plate_friction']:.2f}")
    link=definition.get('servo_link_sampled')
    if link:
        add('Servo rate / lag / delay',f"{link['servo_rate_deg_s']:.0f}deg/s / {link['servo_lag_ms']:.0f}ms / {link['link_delay_ms']:.1f}ms")
    return '\n'.join(labels),'\n'.join(values)
