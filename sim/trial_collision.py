"""Local convex contact simplification for trials; original visuals/inertia stay intact."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import xml.etree.ElementTree as ET
import mujoco
import numpy as np


def simplify_contacts(root, model):
    body=model.body('base_link').id
    groups={}
    for g in range(model.ngeom):
        if model.geom_bodyid[g]!=body or not model.geom_contype[g]:continue
        # Keep large structural pieces individually: never bridge their gaps.
        if model.geom_rbound[g]>.008:continue
        key=tuple(np.floor(model.geom_pos[g]/.01).astype(int))
        groups.setdefault(key,[]).append(g)
    ship=root.find("worldbody/body[@name='base_link']")
    by_name={g.get('name'):g for g in ship.findall('geom')}
    merged=0;created=0
    for ids in groups.values():
        if len(ids)<2:continue
        points=[]
        for g in ids:
            node=by_name[model.geom(g).name]
            mid=model.geom_dataid[g]
            vertices=model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid]+model.mesh_vertnum[mid]]
            rotation=np.empty(9);mujoco.mju_quat2Mat(rotation,model.geom_quat[g])
            points.append(vertices@rotation.reshape(3,3).T+model.geom_pos[g])
            node.set('contype','0');node.set('conaffinity','0')
        points=np.unique(np.round(np.concatenate(points),8),axis=0)
        name=f'trial_contact_{created}'
        ET.SubElement(root.find('asset'),'mesh',name=name,vertex=' '.join(f'{x:.8g}' for x in points.ravel()),maxhullvert='64')
        ET.SubElement(ship,'geom',name=name,type='mesh',mesh=name,group='3',mass='0',
                      contype='1',conaffinity='1',friction='1 0.005 0.0001')
        merged+=len(ids);created+=1
    return dict(source_small_geoms=merged,local_hulls=created,cell_size_m=.01,
                preserved_large_radius_threshold_m=.008,
                note='Local convex approximation, not a measured contact model; visual meshes and explicit inertias unchanged.')
