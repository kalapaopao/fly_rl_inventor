"""Regression: gravity, unchanged model properties, post-impact motion and rest."""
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
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from ship_launch_trial import release_scene
import trial_collision


def main():
    out=Path('runs')/time.strftime('flight_contact_check_%Y%m%d_%H%M%S');out.mkdir()
    results=[]
    for seed in (42,0,7):
        xml,direction,info=release_scene(seed)
        m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
        d.qvel[:3]=16*direction
        first=None;states=[];max_contacts=0;start=time.perf_counter()
        for step in range(10001):
            mujoco.mj_forward(m,d)
            if d.ncon and first is None:first=float(d.time)
            max_contacts=max(max_contacts,d.ncon)
            if step%20==0:states.append(dict(time=float(d.time),qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),z=float(d.xpos[m.body('base_link').id,2])))
            assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
            assert not any(w.number for w in d.warning)
            if step<500:assert abs(d.qacc[2]+9.81)<1e-6
            if step<10000:mujoco.mj_step(m,d)
        speed=float(np.linalg.norm(d.qvel[:3]));assert first is not None and first<9
        assert speed<.02,(seed,speed)
        assert states[-1]['z']<.2,(seed,states[-1]['z'])
        assert any(s['time']>first+.5 for s in states)
        results.append(dict(seed=seed,first_contact_s=first,final_time_s=float(d.time),final_z_m=states[-1]['z'],final_speed_m_s=speed,
                            max_contacts=max_contacts,compute_wall_s=time.perf_counter()-start,warnings={}))
        if seed==42:
            (out/'states.json').write_text(json.dumps(states))
            (out/'scene.xml').write_text(xml)
            root=ET.fromstring(xml);ship=root.find("worldbody/body[@name='base_link']")
            for g in list(ship.findall('geom')):
                if g.get('name','').startswith('trial_contact_'):ship.remove(g)
            # Restore original collision masks in a comparison-only model.
            for g in ship.findall('geom'):
                if g.get('group')=='3':g.set('contype','1');g.set('conaffinity','1')
            baseline=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
            for name in ('body_mass','body_inertia','body_ipos','body_iquat','jnt_range'):
                np.testing.assert_array_equal(getattr(m,name),getattr(baseline,name))
            assert m.nv==baseline.nv==10 and m.neq==baseline.neq==0
            np.testing.assert_array_equal(m.opt.gravity,[0,0,-9.81])
    (out/'results.json').write_text(json.dumps(results,indent=2))
    print(out, json.dumps(results),flush=True)


if __name__=='__main__':main()
