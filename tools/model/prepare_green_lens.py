"""Extract the existing curved optical surface, clip a smooth circular emitter.

No vertex is offset out of the source triangle plane. The source STL is untouched.
"""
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
    vertices,faces=read_stl('mod/Base_installation_153409.stl');tri=vertices[faces].astype(float)
    center=tri.mean(1);normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
    selected=(abs(center[:,0])<35)&(center[:,2]>1008)&(center[:,2]<1078)&(center[:,1]<-70)&(normal[:,1]>.1)
    origin=np.array([0.,-91.5,1044.4]);n=np.array([0,-.9715,.237]);n/=np.linalg.norm(n)
    u=np.array([1.,0,0]);v=np.cross(n,u)
    directions=np.array([np.cos(a)*u+np.sin(a)*v for a in np.linspace(0,2*np.pi,128,endpoint=False)])
    output=[]
    for triangle in tri[selected]:
        poly=list(triangle)
        for direction in directions:
            if not poly:break
            clipped=[]
            for a,b in zip(poly,poly[1:]+poly[:1]):
                da=np.dot(a-origin,direction)-29.;db=np.dot(b-origin,direction)-29.
                if da<=0:clipped.append(a)
                if (da<0<db) or (db<0<da):clipped.append(a+(b-a)*da/(da-db))
            poly=clipped
        for i in range(1,len(poly)-1):output.append([poly[0],poly[i+1],poly[i]])
    points=np.array(output).reshape(-1,3)
    shift=np.array(json.loads(Path('mod/field_meshes/field_base_153409.json').read_text())['shift_mm'])
    write_stl('mod/field_meshes/base_green_lens.stl',points+shift,np.arange(len(points)).reshape(-1,3))
    print('curved source-surface triangles',len(output))


if __name__=='__main__':main()
