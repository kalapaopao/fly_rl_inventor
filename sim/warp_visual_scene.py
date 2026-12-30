"""Full original CAD visual scene, driven ONLY by authoritative Warp state.

Compiling MJCF and kinematic drawing are CPU operations, not CPU simulation.
No mj_step / mj_forward is used here to advance or synchronize a flight.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import copy
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from contextlib import contextmanager

def native_simulator(handle):
    import weakref
    ref=getattr(handle,'_sim',None)
    return ref() if isinstance(ref,weakref.ReferenceType) else ref

@contextmanager
def passive_display(model,data,key_callback=None):
    """Keep model/data alive until the installed viewer's render thread exits.

    MuJoCo Handle.close() only requests exit. Its launcher thread is a daemon;
    exiting Python immediately can race GLFW termination/model cleanup.
    """
    import threading
    from mujoco import viewer
    before=set(threading.enumerate())
    handle=viewer.launch_passive(model,data,key_callback=key_callback,show_left_ui=False,show_right_ui=False)
    owned=[t for t in threading.enumerate() if t not in before and
           (getattr(t,'_target',None) is getattr(viewer,'_launch_internal',None) or '_launch_internal' in t.name)]
    try:yield handle
    finally:
        handle.close()
        for thread in owned:thread.join(timeout=10.)
        if any(t.is_alive() for t in owned):raise RuntimeError('Native viewer render thread did not finish cleanup')
        handle._warp_render_thread_joined=bool(owned)

def _rail_xml(env):
    from launch_rail import add_launch_rail_to_xml
    cfg=dict(env.rand_cfg.get('launch_rail',{}))
    cfg['invert_ship_180']=False  # Warp rail_quat already includes the physical roll
    mu=cfg.get('rail_friction_mu',.06)
    if isinstance(mu,dict):cfg['rail_friction_mu']=mu['value']
    pos=(env.rail_start_pos[0]+env.rail_L[0]*env.rail_dir[0]).cpu().numpy()
    q=env.rail_quat[0].cpu().numpy()
    return add_launch_rail_to_xml('<mujoco><worldbody/></mujoco>',pos,q,cfg)[0]

class WarpVisualScene:
    def __init__(self,env,collision_view=False,lite_view=False):
        self.env=env;self.collision_view=collision_view;self.slider_s=0.
        source=env._warp_mjm
        if collision_view:
            self.model=copy.copy(source)
        else:
            from ship_launch_trial import release_scene
            xml,_,_=release_scene(42,randomization=env.rand_cfg)
            root=ET.fromstring(xml);root.set('model','Warp_GPU_full_CAD_scene')
            visual=root.find('visual')
            if visual is None:visual=ET.SubElement(root,'visual')
            quality=visual.find('quality')
            if quality is None:quality=ET.SubElement(visual,'quality')
            quality.set('shadowsize','0')
            # Retain original CAD assets/materials/lights. Only explicit --lite-view
            # removes the distant outpost decoration, never the ship or base.
            if lite_view:
                wb=root.find('worldbody')
                for body in list(wb):
                    if body.get('name')=='field_outpost':wb.remove(body)
            if env.use_rail:
                rail=ET.fromstring(_rail_xml(env))
                root.find('worldbody').extend(list(rail.find('worldbody')))
                tendon=rail.find('tendon')
                if tendon is not None:root.append(tendon)
            for geom in root.iter('geom'):
                geom.set('contype','0');geom.set('conaffinity','0')
            self.model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
        self.data=mujoco.MjData(self.model)
        self.body_map=[(b,self.model.body(source.body(b).name).id) for b in range(1,source.nbody)
                       if source.body(b).name in {self.model.body(i).name for i in range(1,self.model.nbody)}]
        self.joint_map=[]
        for j in range(source.njnt):
            name=source.joint(j).name
            dst=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,name)
            if dst<0:raise RuntimeError('Visual joint missing: '+str(name))
            kind=int(source.jnt_type[j]);size=7 if kind==0 else (4 if kind==1 else 1)
            self.joint_map.append((int(source.jnt_qposadr[j]),int(self.model.jnt_qposadr[dst]),size))
        self.on_reset()

    def on_reset(self):
        e=self.env;m=self.model;self.slider_s=0.
        fields={n:v[0].cpu().numpy() for n,v in e._warp_body_fields.items()}
        subtree=e._wp.to_torch(e._warp_model.body_subtreemass)[0].cpu().numpy()
        for src,dst in self.body_map:
            for name,value in fields.items():getattr(m,name)[dst]=value[src]
            m.body_subtreemass[dst]=subtree[src]
        if not self.collision_view and e.use_rail:
            # Rebuild only the tiny decorative rail after a new sampled reset;
            # never recompile/re-upload the million-triangle CAD scene per seed.
            rail=mujoco.MjModel.from_xml_string(_rail_xml(e))
            for b in range(1,rail.nbody):
                dst=m.body(rail.body(b).name).id
                m.body_pos[dst]=rail.body_pos[b];m.body_quat[dst]=rail.body_quat[b]
            for g in range(rail.ngeom):
                dst=m.geom(rail.geom(g).name).id
                for name in ('geom_pos','geom_quat','geom_size'):getattr(m,name)[dst]=getattr(rail,name)[g]
            for s in range(rail.nsite):
                dst=m.site(rail.site(s).name).id;m.site_pos[dst]=rail.site_pos[s]
        if not self.collision_view:
            # Match actual per-world analytic camera installation, including roll.
            cam=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,'gc4653_front')
            if cam>=0:
                mount=int(m.cam_bodyid[cam])
                quat=np.empty(4);mujoco.mju_mat2Quat(quat,e.R_cam_in_body[0].cpu().numpy().ravel())
                m.body_quat[mount]=quat;m.body_pos[mount]=e.cam_pos_b.cpu().numpy()
                m.cam_quat[cam]=[1,0,0,0];m.cam_pos[cam]=0
        self.data.qpos[:]=m.qpos0

    def sync(self,q,time_s,terminal=False):
        e=self.env;m=self.model;d=self.data
        for src,dst,size in self.joint_map:d.qpos[dst:dst+size]=q[src:src+size]
        if not self.collision_view and e.use_rail:
            if not terminal:self.slider_s=max(self.slider_s,float(e.rail_s[0]))
            d.qpos[m.jnt_qposadr[m.joint('rail_slider_slide').id]]=self.slider_s
        d.time=float(time_s)
        mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d);mujoco.mj_camlight(m,d)
        if m.ntendon:mujoco.mj_tendon(m,d)

    def options(self):
        opt=mujoco.MjvOption()
        if not self.collision_view:opt.geomgroup[:]=[1,1,0,0,0,0]
        opt.sitegroup[:]=0
        return opt

def set_camera(camera,preview,view):
    m=preview.model
    camera.type=mujoco.mjtCamera.mjCAMERA_FREE
    if view in (3,4) and not preview.visual.collision_view:
        # Both 3 (raw nose) and 4 (vision overlay) use the real 0-deg horizontal front camera (never 90-deg rotated)
        cid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,'gc4653_front')
        if cid>=0:camera.type=mujoco.mjtCamera.mjCAMERA_FIXED;camera.fixedcamid=cid;return
    start=preview.env.rail_start_pos[0].cpu().numpy() if preview.env.use_rail else preview.q[:3]
    target=preview.env.landing_target_world.cpu().numpy()
    if view==2:
        camera.lookat[:]=preview.q[:3];camera.distance=.85;camera.azimuth=135.;camera.elevation=-18.
    elif view==5:
        camera.lookat[:]=target;camera.distance=2.8;camera.azimuth=125.;camera.elevation=-18.
    elif view==6:
        oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'field_outpost')
        if oid>=0:
            opos=preview.data.xpos[oid].copy();opos[2]=0.75
            camera.lookat[:]=opos
        else:
            camera.lookat[:]=[-1.415,15.138,0.75]
        camera.distance=3.0;camera.azimuth=125.;camera.elevation=-18.
    else:
        camera.lookat[:]=(start+target)*.5;camera.lookat[2]=.65
        camera.distance=max(18.,float(np.linalg.norm(start-target))*1.22)
        camera.azimuth=140.;camera.elevation=-28.
