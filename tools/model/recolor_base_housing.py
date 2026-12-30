"""Recolour only light-coloured surfaces of the top landing/light housing."""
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
    source=Path('mod/field_meshes/base_153409_colored')
    out=Path('mod/field_meshes/base_153409_black_housing_final');out.mkdir(exist_ok=False)
    meta=json.loads((source/'colors.json').read_text())
    shift=np.array(json.loads(Path('mod/field_meshes/field_base_153409.json').read_text())['shift_mm'])
    groups=[];changed=0
    for index,group in enumerate(meta['groups']):
        v,f=read_stl(source/group['file']);center=v[f].mean(1)-shift
        light=min(group['rgba'][:3])>=.65
        mask=(abs(center[:,0])<160)&(center[:,1]>-200)&(center[:,1]<180)&(center[:,2]>930)
        if not light:mask[:]=False
        changed+=int(mask.sum())
        for kind,selection,rgba in [('original',~mask,group['rgba']),('black',mask,[.2,.2,.2,1])]:
            selected=f[selection]
            for start in range(0,len(selected),160000):
                chunk=selected[start:start+160000];name=f'{index}_{kind}_{start//160000}.stl'
                write_stl(out/name,v,chunk);groups.append(dict(file=name,rgba=rgba,faces=len(chunk)))
    report=dict(source=str(source),groups=groups,changed_faces=changed,
                colour=[.2,.2,.2,1],note='Only light top-housing surfaces; geometry/collision unchanged')
    (out/'colors.json').write_text(json.dumps(report,indent=2))
    print('Recoloured faces:',changed,'total:',sum(g['faces'] for g in groups))


if __name__=='__main__':main()
