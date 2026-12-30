"""Audit exported spacecraft properties and run independent primitive-body tests."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from imu_sensor import add_imu,load_config
from rigid_state import snapshot
from mujoco_desktop_scene import unique_run_dir,RUNS_ROOT


def ship_audit():
    import dart_base_scene as scene
    from ship_launch_trial import release_scene
    xml,axis,initial=release_scene(42);m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    base=m.body('base_link').id;ids=[i for i in range(m.nbody) if m.body_rootid[i]==base]
    masses=[i for i in ids if m.body_mass[i]>0];geoms=[i for i in range(m.ngeom) if m.geom_bodyid[i] in ids]
    joints=[i for i in range(m.njnt) if m.jnt_bodyid[i] in ids]
    bodies=[dict(name=m.body(i).name,mass_kg=float(m.body_mass[i]),com_in_body_m=m.body_ipos[i].tolist(),
                 principal_inertia_kg_m2=m.body_inertia[i].tolist(),inertia_orientation_wxyz=m.body_iquat[i].tolist(),
                 positive_inertia=bool(np.all(m.body_inertia[i]>0)),
                 triangle_inequality=bool(2*np.max(m.body_inertia[i])<=np.sum(m.body_inertia[i])+1e-12)) for i in masses]
    with tempfile.TemporaryDirectory() as tmp:
        f=scene.write_patched_dart(str(Path(tmp)/'ship.xml'));pm=mujoco.MjModel.from_xml_string(scene.build_settling_scene_xml(f))
    return dict(total_ship_mass_kg=float(sum(m.body_mass[ids])),bodies=bodies,
                free_flight=dict(nv=m.nv,nq=m.nq,equalities=m.neq,gravity=m.opt.gravity.tolist(),density=m.opt.density,viscosity=m.opt.viscosity,
                                 timestep_s=m.opt.timestep,root_gravcomp=float(m.body_gravcomp[base])),
                preview=dict(nv=pm.nv,root_attached_to_yaw_pitch=True),
                joints=[dict(name=m.joint(i).name,type=int(m.jnt_type[i]),limited=bool(m.jnt_limited[i]),range_rad=m.jnt_range[i].tolist(),
                             world_axis=d.xaxis[i].tolist(),damping=float(m.dof_damping[m.jnt_dofadr[i]]),armature=float(m.dof_armature[m.jnt_dofadr[i]])) for i in joints],
                actuators=[dict(name=m.actuator(i).name,joint=m.joint(m.actuator_trnid[i,0]).name,ctrl_range=m.actuator_ctrlrange[i].tolist(),
                                gain=m.actuator_gainprm[i].tolist(),force_range=m.actuator_forcerange[i].tolist()) for i in range(m.nu)],
                collision=dict(visual_geoms=sum(m.geom_contype[g]==0 and m.geom_conaffinity[g]==0 for g in geoms),
                               collision_geoms=sum(m.geom_contype[g]!=0 or m.geom_conaffinity[g]!=0 for g in geoms),
                               friction_values=np.unique(m.geom_friction[geoms],axis=0).tolist(),
                               contact_solref=np.unique(m.geom_solref[geoms],axis=0).tolist()),
                axes=dict(export_metadata='z_up_x_forward',observed_nose_local=[0,0,-1],trial_direction=axis.tolist(),
                          current_trial_uses_observed_axis=True,legacy_apply_launch_state_uses_plus_x=True),
                provenance=dict(mass='exporter mass input, not independently weighed',inertia='user_model.json source=geometry, quality=exact_mesh; density inferred from assigned mass',
                                servo='export report explicitly calls these initial simulation gains, not hardware calibration',
                                no_buffer_joint=True,no_aerodynamic_calibration=True))


def primitive(fluid=False,fin=False,gravity=False,dt=.001):
    root=ET.Element('mujoco');ET.SubElement(root,'compiler',angle='radian')
    ET.SubElement(root,'option',timestep=str(dt),integrator='implicitfast',
        gravity='0 0 -9.81' if gravity else '0 0 0',density='1.2' if fluid else '0',viscosity='0.000018' if fluid else '0')
    world=ET.SubElement(root,'worldbody');b=ET.SubElement(world,'body',name='base_link',pos='0 0 10')
    ET.SubElement(b,'freejoint',name='trial_free')
    ET.SubElement(b,'geom',type='ellipsoid',size='.2 .08 .04',mass='1',contype='0',conaffinity='0',fluidshape='ellipsoid')
    if fin:
        tail=ET.SubElement(b,'body',name='generic_plate',pos='-.25 0 0')
        ET.SubElement(tail,'joint',name='plate_joint',type='hinge',axis='0 1 0',range='-.4 .4')
        ET.SubElement(tail,'geom',type='ellipsoid',pos='-.05 0 0',size='.08 .08 .004',mass='.05',contype='0',conaffinity='0',fluidshape='ellipsoid')
        ET.SubElement(ET.SubElement(root,'actuator'),'position',joint='plate_joint',kp='.1',kv='.01',ctrlrange='-.3 .3')
    c=load_config();c.update(mount_position_m=[0,0,0],mount_rpy_deg=[0,0,0],noise_enabled=False,quantize_16bit=False)
    add_imu(root,b,c)
    return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))


def experiment(kind,out,dt=.001):
    fluid=kind in ('fluid_spin','fin_fluid');fin=kind in ('fin_vacuum','fin_fluid')
    m=primitive(fluid,fin,kind=='gravity',dt);d=mujoco.MjData(m)
    if kind in ('free_spin','fluid_spin'):d.qvel[5]=1.
    if fin:d.qvel[0]=2;d.ctrl[0]=.2
    rows=[];body=m.body('base_link').id
    for step in range(round(.5/dt)+1):
        d.qfrc_applied[:]=0;d.xfrc_applied[:]=0
        if kind=='torque':d.xfrc_applied[body,5]=.001
        if kind=='offset_force':
            point=d.xipos[body]+np.array([0,.1,0]);mujoco.mj_applyFT(m,d,np.array([1.,0,0]),np.zeros(3),point,body,d.qfrc_applied)
        mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
        if step%max(1,round(.005/dt))==0:
            row=snapshot(m,d);row.update(sim_time_s=float(d.time),linear_momentum_world=(m.body_subtreemass[body]*d.subtree_linvel[body]).tolist(),
                imu_truth_accel_m_s2=d.sensor('icm42688_accel_truth').data.tolist(),imu_truth_gyro_rad_s=d.sensor('icm42688_gyro_truth').data.tolist())
            rows.append(row)
        if step<round(.5/dt):mujoco.mj_step(m,d)
    (out/f'{kind}_{dt}.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    return m,d,rows


def main():
    out=Path(unique_run_dir(RUNS_ROOT,'dynamics_diagnostics'));audit=ship_audit()
    # Convert NumPy scalars for strict machine-readable audit.
    (out/'ship_audit.json').write_text(json.dumps(audit,indent=2,default=lambda x:x.item()))
    tests={};cases={}
    for name in ('stationary','gravity','free_spin','torque','offset_force','fluid_spin','fin_vacuum','fin_fluid'):
        cases[name]=experiment(name,out)
    for name in ('stationary','gravity'):
        tests[name+'_no_automatic_rotation']=np.allclose(cases[name][1].qpos[3:7],[1,0,0,0],atol=1e-10)
    tests['free_spin_changes_orientation']=np.isclose(cases['free_spin'][2][-1]['rpy_body_xyz_deg'][2],np.degrees(.5),atol=.01)
    m,d,_=cases['torque'];tests['torque_matches_inertia']=np.isclose(d.qvel[5],.001/m.body_inertia[1,2]*.5,rtol=1e-3)
    tests['offset_force_causes_rotation']=cases['offset_force'][1].qvel[5]<0
    tests['fluid_reduces_spin']=abs(cases['fluid_spin'][1].qvel[5])<abs(cases['free_spin'][1].qvel[5])
    vacuum=cases['fin_vacuum'][2];air=cases['fin_fluid'][2]
    tests['hinge_moves_without_fluid']=abs(vacuum[-1]['joint_angles_rad'][0])>.01
    tests['internal_actuation_preserves_linear_momentum']=np.allclose(vacuum[0]['linear_momentum_world'],vacuum[-1]['linear_momentum_world'],atol=1e-6,rtol=0)
    _,_,fin_half=experiment('fin_vacuum',out,.0005)
    momentum_error=lambda rows:np.linalg.norm(np.array(rows[-1]['linear_momentum_world'])-rows[0]['linear_momentum_world'])
    tests['internal_momentum_error_decreases_with_timestep']=momentum_error(fin_half)<momentum_error(vacuum)
    tests['fluid_allows_external_momentum_change']=np.linalg.norm(np.array(air[-1]['linear_momentum_world'])-air[0]['linear_momentum_world'])>1e-5
    _,half,_=experiment('gravity',out,.0005)
    tests['timestep_halving_converges']=abs(half.qpos[2]-(10-.5*9.81*.5**2))<abs(cases['gravity'][1].qpos[2]-(10-.5*9.81*.5**2))
    tests['inertias_positive_and_triangle_valid']=all(b['positive_inertia'] and b['triangle_inequality'] for b in audit['bodies'])
    tests['free_root_and_four_hinges']=audit['free_flight']['nv']==10 and audit['free_flight']['equalities']==0 and sum(j['type']==3 for j in audit['joints'])==4
    # Check logging convention against a compound orientation, not just a zero pose.
    test_model=primitive();test_data=mujoco.MjData(test_model)
    r,p,y=.3,-.4,.6
    rx=np.array([[1,0,0],[0,np.cos(r),-np.sin(r)],[0,np.sin(r),np.cos(r)]])
    ry=np.array([[np.cos(p),0,np.sin(p)],[0,1,0],[-np.sin(p),0,np.cos(p)]])
    rz=np.array([[np.cos(y),-np.sin(y),0],[np.sin(y),np.cos(y),0],[0,0,1]])
    quat=np.zeros(4);mujoco.mju_mat2Quat(quat,(rz@ry@rx).ravel());test_data.qpos[3:7]=quat
    mujoco.mj_forward(test_model,test_data)
    tests['rpy_logging_convention']=np.allclose(snapshot(test_model,test_data)['rpy_body_xyz_deg'],np.degrees([r,p,y]))
    tests['no_engine_warnings']=all(not any(w.number for w in case[1].warning) for case in cases.values())
    tests={k:bool(v) for k,v in tests.items()};(out/'tests.json').write_text(json.dumps(tests,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for name in ('stationary','gravity','free_spin','fluid_spin','torque'):
        rows=cases[name][2];t=[r['sim_time_s'] for r in rows]
        axes[0,0].plot(t,[r['angular_velocity_world_rad_s'][2] for r in rows],label=name)
        axes[0,1].plot(t,[r['rpy_body_xyz_deg'][2] for r in rows],label=name)
    for name in ('fin_vacuum','fin_fluid'):
        rows=cases[name][2];t=[r['sim_time_s'] for r in rows]
        axes[1,0].plot(t,[r['joint_angles_rad'][0] for r in rows],label=name)
        initial=np.array(rows[0]['linear_momentum_world'])
        axes[1,1].plot(t,[np.linalg.norm(np.array(r['linear_momentum_world'])-initial) for r in rows],label=name)
    for ax,title in zip(axes.flat,['World angular velocity Z (rad/s)','Native body yaw (deg)','Generic hinge angle (rad)','System linear momentum change (kg m/s)']):
        ax.set_title(title);ax.set_xlabel('simulation time (s)');ax.grid();ax.legend()
    fig.tight_layout();fig.savefig(out/'independent_experiments.png');plt.close(fig)
    print(json.dumps(tests,indent=2));print('Diagnostics:',out)
    if not all(tests.values()):raise SystemExit(1)


if __name__=='__main__':main()
