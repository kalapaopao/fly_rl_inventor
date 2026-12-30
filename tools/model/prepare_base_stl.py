"""Prepare the replacement Z-up STL, retain existing CAD lamp-region colour."""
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
import numpy as np
import fast_simplification
from decimate_stl import read_stl,weld,write_stl,cluster_vertices


def reduce_mesh(p,f):
    if len(f)>160000:p,f=fast_simplification.simplify(p.astype(np.float32),f,target_count=160000)
    cell=.5
    while len(f)>190000:
        p,f,_=cluster_vertices(p,f,cell);cell*=1.5
    return p,f


def main():
    source=Path('mod/Base_installation_153409.stl')
    out=Path('mod/field_meshes/base_153409');out.mkdir(exist_ok=False)
    vertices,faces=read_stl(source)
    lo,hi=vertices.min(0),vertices.max(0)
    shift=np.array([-(lo[0]+hi[0])/2,-(lo[1]+hi[1])/2,-lo[2]])
    # The previous CAD export has matching lamp surfaces in its original frame.
    green,_=read_stl('mod/field_meshes/base_colors/color_00.stl')
    raw=green-np.array([-.25,-575.5259,638.9916])
    green_zup=raw@np.array([[1,0,0],[0,0,-1],[0,1,0]]).T
    centers=vertices[faces].mean(axis=1)
    # New export recess is deeper than the STEP lamp surface. Include the
    # existing circular face behind the opening, not just its front rim.
    lamp_center=(green_zup.min(0)+green_zup.max(0))/2
    mask=((centers[:,0]-lamp_center[0])**2+(centers[:,2]-lamp_center[2])**2<28**2)
    mask &= (centers[:,1]>=green_zup.min(0)[1]-.25)&(centers[:,1]<=-20)
    if not np.any(mask):raise ValueError('no lamp-region faces found')
    groups=[]
    for index,(selected,color) in enumerate([(~mask,[.72,.73,.75,1]),(mask,[.0667,.9804,.0627,1])]):
        p,f,_=weld(vertices+shift,faces[selected],.01)
        # Keep exact visible triangles. Split instead of collapsing tiny parts
        # across the recessed target opening.
        for start in range(0,len(f),160000):
            chunk=f[start:start+160000]
            name=f'part_{index}_{start//160000:02d}.stl';write_stl(out/name,p,chunk)
            groups.append(dict(file=name,rgba=color,faces=len(chunk)))
    (out/'colors.json').write_text(json.dumps({'source':str(source),'colour_note':'STL has no colours; neutral shell and CAD-region lamp approximation','groups':groups},indent=2))
    p,f,_=weld(vertices+shift,faces,.02)
    p,f=reduce_mesh(p,f)
    write_stl('mod/field_meshes/field_base_153409.stl',p,f)
    report=dict(source=str(source),units='mm',shift_mm=shift.tolist(),faces=len(f),bbox_mm={'min':(lo+shift).tolist(),'max':(hi+shift).tolist()},lamp_faces=int(mask.sum()),front_axis=[0,-1,0])
    Path('mod/field_meshes/field_base_153409.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
