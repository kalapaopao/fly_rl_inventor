"""Independent contact/support regression for the base landing plate."""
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
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from landing_collision import collision_xml,settings
from mujoco_desktop_scene import unique_run_dir,RUNS_ROOT


def experiment(outside=False):
    c=settings();angle=np.radians(c['pitch_deg']);n=np.array([0,-np.sin(angle),np.cos(angle)])
    top=np.array(c['plate_top_center_m']);start=top+np.array([0,0,.15])
    if outside:start[0]+=.2
    root=ET.fromstring('<mujoco><compiler angle="radian"/><option timestep=".001" gravity="0 0 -9.81" integrator="implicitfast"/><worldbody><body name="base"/></worldbody></mujoco>')
    base=root.find('worldbody/body')
    for g in ET.fromstring('<wrapper>'+collision_xml()+'</wrapper>'):base.append(g)
    body=ET.SubElement(root.find('worldbody'),'body',name='probe',pos=' '.join(map(str,start)),euler=f'{angle} 0 0')
    ET.SubElement(body,'freejoint')
    ET.SubElement(body,'geom',name='probe_geom',type='box',size='.015 .015 .015',mass='.2184',friction='1 .01 .001',condim='4')
    xml=ET.tostring(root,encoding='unicode');m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
    plate=m.geom('base_landing_plate').id;probe=m.geom('probe_geom').id
    hits=0;first=None
    for _ in range(3000):
        mujoco.mj_step(m,d)
        for contact in d.contact:
            if plate in (contact.geom1,contact.geom2) and probe in (contact.geom1,contact.geom2):
                hits+=1
                if first is None:first=float(d.time)
    mujoco.mj_forward(m,d)
    center=d.xpos[m.body('probe').id];distance=float(np.dot(center-top,n))
    if not outside:
        assert hits>0 and abs(distance-.015)<.001
        assert np.linalg.norm(d.qvel)<.01
    else:
        assert hits==0 and center[2]<1.0
    return dict(outside=outside,plate_contact_count=hits,first_contact_s=first,final_position=center.tolist(),
                final_normal_distance_m=distance,final_velocity_norm=float(np.linalg.norm(d.qvel))),xml


def main():
    out=Path(unique_run_dir(RUNS_ROOT,'landing_collision'))
    inside,xml=experiment();outside,_=experiment(True)
    (out/'test_scene.xml').write_text(xml)
    from dart_base_scene import write_patched_dart,build_settling_scene_xml
    dart=write_patched_dart(str(out/'dart.xml'));m=mujoco.MjModel.from_xml_string(build_settling_scene_xml(dart))
    assert mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'field_base_proxy')==-1
    assert m.geom('base_landing_plate').contype==1
    report=dict(inside=inside,outside=outside,scene_compiles=True,whole_base_proxy_removed=True)
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print(out)


if __name__=='__main__':main()
