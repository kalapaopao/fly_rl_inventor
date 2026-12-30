"""Explicit engine-truth observations for a free root; no control outputs."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import mujoco
import numpy as np


def snapshot(model,data,body_name='base_link',free_joint='trial_free'):
    body=model.body(body_name).id;joint=model.joint(free_joint).id
    dof=model.jnt_dofadr[joint];rotation=data.xmat[body].reshape(3,3)
    cp=float(np.hypot(rotation[0,0],rotation[1,0]));singular=cp<1e-8
    pitch=np.arctan2(-rotation[2,0],cp)
    roll=0. if singular else np.arctan2(rotation[2,1],rotation[2,2])
    yaw=np.arctan2(-rotation[0,1],rotation[1,1]) if singular else np.arctan2(rotation[1,0],rotation[0,0])
    velocity=np.empty(6);mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_BODY,body,velocity,0)
    joints=[i for i in range(model.njnt) if model.jnt_type[i]==mujoco.mjtJoint.mjJNT_HINGE and model.body_rootid[model.jnt_bodyid[i]]==body]
    return dict(position_world_m=data.xpos[body].tolist(),com_world_m=data.xipos[body].tolist(),
                velocity_world_m_s=data.qvel[dof:dof+3].tolist(),acceleration_world_m_s2=data.qacc[dof:dof+3].tolist(),
                quaternion_world_wxyz=data.xquat[body].tolist(),rpy_body_xyz_deg=np.degrees([roll,pitch,yaw]).tolist(),
                rpy_near_singularity=singular,angular_velocity_world_rad_s=velocity[:3].tolist(),
                joint_names=[model.joint(i).name for i in joints],
                joint_angles_rad=[float(data.qpos[model.jnt_qposadr[i]]) for i in joints],
                joint_velocities_rad_s=[float(data.qvel[model.jnt_dofadr[i]]) for i in joints],
                nose_direction_world=(-rotation[:,2]).tolist())


def save_plots(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=np.array([r['sim_time_s'] for r in rows]);fig,axes=plt.subplots(3,2,figsize=(12,10))
    for ax,key,title in zip(axes.flat,
        ['position_world_m','velocity_world_m_s','acceleration_world_m_s2','rpy_body_xyz_deg','angular_velocity_world_rad_s','joint_angles_rad'],
        ['Body origin XYZ (m, world)','Linear velocity XYZ (m/s, world)','Linear acceleration XYZ (m/s², world)','Native body RPY (deg, RzRyRx)','Angular velocity XYZ (rad/s, world)','Tail joint angles (rad)']):
        a=np.array([r[key] for r in rows]);ax.plot(t,a);ax.set_title(title);ax.set_xlabel('simulation time (s)');ax.grid()
    fig.tight_layout();fig.savefig(out/'state_curves.png');plt.close(fig)
