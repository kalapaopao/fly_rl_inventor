"""Assign red emission to the two existing top-plate light-strip surfaces."""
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
from decimate_stl import read_stl,write_stl


def main():
    source=Path('mod/field_meshes/base_153409_black_housing_final')
    out=Path('mod/field_meshes/base_153409_red_strips');out.mkdir(exist_ok=False)
    original=json.loads((source/'colors.json').read_text())
    shift=np.array(json.loads(Path('mod/field_meshes/field_base_153409.json').read_text())['shift_mm'])
    n=np.array([0,-.4617486,.8870108]);groups=[];counts=[0,0]
    for index,g in enumerate(original['groups']):
        v,f=read_stl(source/g['file']);t=v[f]-shift;c=t.mean(1)
        normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
        plane=c@n
        # Existing slender lamp lenses, not the tall outer guard shells.
        mask=(abs(c[:,0])>58)&(abs(c[:,0])<69)&(c[:,1]>-23)&(c[:,1]<33)&(plane>992.2)&(plane<992.7)&(normal@n>.9)
        counts[0]+=int(np.sum(mask&(c[:,0]<0)));counts[1]+=int(np.sum(mask&(c[:,0]>0)))
        for kind,select,rgba in [('body',~mask,g['rgba']),('lamp',mask,[1.,0.,0.,1.])]:
            selected=f[select]
            for start in range(0,len(selected),160000):
                chunk=selected[start:start+160000];file=f'{index}_{kind}_{start//160000}.stl';write_stl(out/file,v,chunk)
                entry=dict(file=file,rgba=rgba,faces=len(chunk))
                if kind=='lamp':entry['emission']=0.2
                groups.append(entry)
    if min(counts)==0:raise ValueError('one of the light strips has no matched faces')
    (out/'colors.json').write_text(json.dumps(dict(source=str(source),groups=groups,strip_faces_left_right=counts),indent=2))
    print('left/right strip faces',counts)


if __name__=='__main__':main()
