"""Read-only model/flight-log evidence audit. Does not fit parameters or alter physics."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def record_summary(folder):
    with (folder/'frames.csv').open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream);columns=reader.fieldnames;rows=list(reader)
    required={'capture_us','mcu_rx_us','mcu_flags','mcu_state','mcu_gx','mcu_gy','mcu_gz'}
    if not required.issubset(columns):raise ValueError('record missing columns: '+str(sorted(required-set(columns))))
    unique={}
    for row in rows:
        rx=int(row['mcu_rx_us'])
        if rx>0:unique.setdefault(rx,row)
    samples=[unique[k] for k in sorted(unique)]
    valid=[r for r in samples if int(r['mcu_flags'])&1]
    flight=[r for r in valid if int(r['mcu_state'])==1]
    intervals=[(int(b['mcu_rx_us'])-int(a['mcu_rx_us']))/1e6 for a,b in zip(valid,valid[1:])]
    meta={}
    for line in (folder/'meta.txt').read_text(encoding='utf-8').splitlines():
        if '=' in line and not line.startswith('#'):
            k,v=line.split('=',1);meta[k]=v
    def frame(r):
        gyro=[float(r['mcu_g'+a]) for a in 'xyz']
        return dict(receive_time_us=int(r['mcu_rx_us']),gyro_body_deg_s=gyro,
                    angular_speed_deg_s=math.sqrt(sum(x*x for x in gyro)),flags=int(r['mcu_flags']),
                    roll_pitch_yaw_deg=[float(r['mcu_'+a]) for a in ('roll','pitch','yaw')])
    acc_columns=sorted(set(columns)&{'ax','ay','az','mcu_ax','mcu_ay','mcu_az','acc_x','acc_y','acc_z','accel_x_m_s2','accel_y_m_s2','accel_z_m_s2'})
    velocity_columns=sorted(set(columns)&{'vx','vy','vz','mcu_vx','mcu_vy','mcu_vz','velocity_x_m_s','velocity_y_m_s','velocity_z_m_s'})
    tail_columns=[k for k in columns if k.startswith(('fin_','mcu_fin_','servo_'))]
    return dict(path=str(folder.resolve()),camera_rows=len(rows),unique_received_mcu_snapshots=len(samples),
                valid_imu_snapshots=len(valid),valid_flight_snapshots=len(flight),
                median_receive_interval_s=statistics.median(intervals) if intervals else None,
                first_valid_flight_snapshot=frame(flight[0]) if flight else None,
                acc_valid_flag_snapshots=sum(bool(int(r['mcu_flags'])&4) for r in samples),
                acceleration_value_columns=acc_columns,linear_velocity_columns=velocity_columns,fin_command_or_feedback_columns=tail_columns,
                columns=columns,record_metadata=meta,
                limitations=['Camera rows repeat MCU state: not independent IMU samples.',
                             'mcu_rx_us is receive time, not a timestamp of sensor acquisition.',
                             'STATE=flight edge is not an exact measured physical release time.',
                             'Only listed observed columns are available; validity flags do not supply missing vector values.',
                             'Firmware labels gx as roll; simulation nose is local -Z. Frame mapping is unverified.'])


def main(argv=None):
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--record-dir',required=True,type=Path)
    parser.add_argument('--sim-run',required=True,type=Path)
    args=parser.parse_args(argv)
    record=record_summary(args.record_dir)
    run=read_json(args.sim_run/'run.json')
    robot=ET.parse(args.sim_run/'scene.xml').getroot()
    ship=robot.find(".//body[@name='base_link']")
    if ship is None:raise ValueError('selected run has no base_link')
    bodies=[]
    for b in ship.iter('body'):
        inertial=b.find('inertial')
        if inertial is not None:bodies.append(dict(body=b.get('name'),**inertial.attrib))
    actuators=[dict(type=node.tag,**node.attrib) for node in robot.find('actuator')]
    aero=run.get('aerodynamics',{}).get('config',{})
    items=[
        dict(parameter='mass_com_inertia',units='kg, m, kg*m^2',source='exported explicit inertials / CAD geometry plus entered mass',
             values=bodies,hardware_validated=False,next_evidence='Measured assembly mass, COM and inertia or component/material mass distribution'),
        dict(parameter='tail_neutral',units='deg',source='geometric proxy alignment, not measured servo trim',
             values={k:aero.get(k) for k in ('fin_neutral_mode','resolved_fin_neutral_deg','fin_neutral_offsets_deg')},
             hardware_validated=False,next_evidence='Measured physical neutral and command-to-angle mapping for each tail'),
        dict(parameter='actuator_dynamics',units='rad, s, N*m',source='exported position servos with provisional gains',values=actuators,
             hardware_validated=False,missing_models=['measured command delay','speed limit','deadband/backlash','torque-speed relation'],
             next_evidence='Timestamped command and measured tail angle step responses; actual torque/speed limits'),
        dict(parameter='aerodynamics',units='kg/m^3, Pa*s, m; dimensionless coefficients',source=aero.get('provenance'),
             values={k:aero.get(k) for k in ('air_density_kg_m3','dynamic_viscosity_Pa_s','wind_world_m_s','fluidcoef','fuselage_half_axes_m','fixed_tail_half_axes_m')},
             hardware_validated=False,next_evidence='Same-launch trajectory and body angular rates with known initial state and tail motion'),
        dict(parameter='launch_initial_state',units='m/s, deg/s, deg',source='user-selected speed and configured initial rates; randomized simulation pose',
             values=dict(speed_m_s=run.get('speed_m_s'),omega_body_deg_s=aero.get('initial_angular_velocity_body_deg_s'),pitch_deg=run.get('pitch_deg')),
             hardware_validated=False,next_evidence='Release timing, measured release speed, attitude and gyro on a common clock'),
        dict(parameter='imu',units='m/s^2 specific force, rad/s',source='nominal sensor noise plus configurable bias; mounting frame uncalibrated',
             values=run.get('imu_config'),hardware_validated=False,next_evidence='Axis mapping, mounting rotation, static bias/noise and timing calibration'),
        dict(parameter='camera',units='pixels, Hz, s, m, deg',source='configured virtual camera and approximate imaging pipeline',
             values=run.get('camera_config',read_json(ROOT/'front_camera.json')),hardware_validated=False,
             config_source='selected run snapshot' if 'camera_config' in run else 'current project config; selected run did not record camera config',
             next_evidence='Measured intrinsics/distortion, camera-to-body extrinsics, frame timing/exposure/latency'),
        dict(parameter='contact_and_nose_buffer',units='N, m, m/s; friction dimensionless',source='rigid approximate contacts, no dynamic nose-buffer model',
             hardware_validated=False,next_evidence='Geometry fit and measured buffer force-displacement/damping or impact experiment')]
    report=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                simulation_run=str(args.sim_run.resolve()),record=record,parameters=items,
                simulation_software_checks=dict(status=run.get('status'),warnings=run.get('warnings'),final_time_s=run.get('final_time_s'),
                                                realtime_factor=run.get('real_time_factor'),note='Software stability/performance does not establish hardware fidelity.'),
                hardware_equivalence='NOT_VALIDATED',automatic_calibration_performed=False,acceptance_thresholds=None,
                comparison_blockers=['Unverified real/sim body-axis mapping','Unknown exact physical release time and speed',
                                     'No synchronized tail commands/angles','One flight cannot independently identify all aerodynamic/launch parameters'],
                next_order=['Verify axis/sign and timestamps','Verify mass/COM and actuator neutral/step response',
                            'Measure initial launch state','Fit identifiable aero parameters on measured trials',
                            'Validate on separate flights not used for fitting','Randomize measured uncertainty and environmental variation'])
    report['inputs_sha256']={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                            [args.record_dir/'frames.csv',args.record_dir/'meta.txt',args.sim_run/'run.json',args.sim_run/'scene.xml',ROOT/'front_camera.json']}
    folder=ROOT/'runs';folder.mkdir(exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='realism_audit_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_',dir=folder))
    (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(output=str(out),hardware_equivalence=report['hardware_equivalence'],record_first_flight=record['first_valid_flight_snapshot'],
                         valid_flight_snapshots=record['valid_flight_snapshots'],parameters_pending_hardware_validation=len(items)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
