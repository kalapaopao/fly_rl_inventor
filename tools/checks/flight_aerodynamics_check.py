"""Air-model invariants, tail response and time-step checks; no target control."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

# Standalone tool: preserve project imports after directory organization.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_sys.path.insert(0, str(_PROJECT_ROOT / "tools" / "model"))
_sys.path.insert(0, str(_PROJECT_ROOT))
import copy
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from flight_aerodynamics import settings,configure,FINS,initialize_fins
from ship_launch_trial import release_scene


def simulate(model,direction,seconds,config=None):
    d=mujoco.MjData(model)
    if config:initialize_fins(model,d,config)
    d.qvel[:3]=16*direction
    for _ in range(round(seconds/model.opt.timestep)):
        mujoco.mj_step(model,d)
        assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
        assert not any(w.number for w in d.warning)
    mujoco.mj_forward(model,d)
    return d


def main():
    out=Path('runs')/time.strftime('aerodynamics_check_%Y%m%d_%H%M%S');out.mkdir()
    xml,direction,_=release_scene(42);c=settings();air,meta=configure(xml,c)
    m=mujoco.MjModel.from_xml_string(air);baseline=mujoco.MjModel.from_xml_string(xml)
    for name in ('body_mass','body_ipos','body_inertia','body_iquat','jnt_range'):
        np.testing.assert_array_equal(getattr(m,name),getattr(baseline,name))
    assert m.nv==baseline.nv==10 and m.neq==baseline.neq==0
    for g in range(baseline.ngeom):
        other=m.geom(baseline.geom(g).name).id
        for name in ('geom_pos','geom_quat','geom_rgba','geom_contype','geom_conaffinity'):
            np.testing.assert_array_equal(getattr(m,name)[other],getattr(baseline,name)[g])
    if c.get('model_type')=='panel_strip':
        assert len(meta['elements'])==32,len(meta['elements'])
        assert len(meta['proxies'])==4,len(meta['proxies'])
        assert sum(m.geom_fluid[:,0]>0)==0,'panel_strip must not double-count native geom_fluid'
    else:
        assert len(meta['proxies'])==7
        assert sum(m.geom_fluid[:,0]>0)==7
    assert not np.any(mujoco.MjvOption().geomgroup[5:])
    c=meta['config']
    at_rest=mujoco.MjData(m);initialize_fins(m,at_rest,c);mujoco.mj_forward(m,at_rest)
    np.testing.assert_allclose(at_rest.qfrc_passive,0,atol=1e-12)
    torques=[]
    for angle in (-10,0,10):
        d=mujoco.MjData(m);initialize_fins(m,d,c);j=m.joint(FINS[0]+'_joint').id
        d.qpos[m.jnt_qposadr[j]]+=np.radians(angle);d.ctrl[0]=d.qpos[m.jnt_qposadr[j]];d.qvel[:3]=16*direction
        mujoco.mj_forward(m,d);torques.append(d.qfrc_passive[:6].copy())
    assert np.linalg.norm(torques[0]-torques[2])>1e-5
    zero=copy.deepcopy(c);zero['air_density_kg_m3']=0.;zero['dynamic_viscosity_Pa_s']=0.
    zx,zmeta=configure(xml,zero);zm=mujoco.MjModel.from_xml_string(zx)
    zd=simulate(zm,direction,1.5,zmeta['config'])
    assert np.linalg.norm(zd.qvel[3:6])<1e-10
    np.testing.assert_allclose(zd.qacc[:3],[0,0,-9.81],atol=1e-10)
    a=simulate(m,direction,1.5,c);m.opt.timestep=.0005;b=simulate(m,direction,1.5,c)
    delta=float(np.linalg.norm(a.qpos[:3]-b.qpos[:3]));dot=abs(float(a.qpos[3:7]@b.qpos[3:7]))
    angular=float(np.degrees(2*np.arccos(np.clip(dot,-1,1))))
    assert delta<.05 and angular<5,(delta,angular)
    results=dict(model_type=c.get('model_type','ellipsoid'),inertia_visual_collision_unchanged=True,
                 air_proxies=len(meta['proxies']),aero_elements=len(meta.get('elements',[])),
                 zero_flow_zero_passive_force=True,
                 tail_0_minus10_zero_plus10_generalized_air_force=[v.tolist() for v in torques],
                 zero_density_and_viscosity_recovers_vacuum=True,half_timestep_position_difference_m=delta,
                 half_timestep_attitude_difference_deg=angular,tests_passed=7)
    for seed in (0,7):
        x,direction,_=release_scene(seed);x,sm_meta=configure(x,c);sm=mujoco.MjModel.from_xml_string(x)
        sd=simulate(sm,direction,10,sm_meta['config'])
        speed=float(np.linalg.norm(sd.qvel[:3]));assert speed<.02
        results['seed_'+str(seed)]=dict(final_speed_m_s=speed,warnings={})
    (out/'results.json').write_text(json.dumps(results,indent=2));print(out,json.dumps(results),flush=True)


if __name__=='__main__':main()
