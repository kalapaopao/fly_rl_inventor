"""Transfer old CAD colours onto exact new STL triangles; run with host scipy."""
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
from scipy.spatial import cKDTree
from decimate_stl import read_stl,write_stl


def main():
    old=Path('mod/field_meshes/base_colors')
    palette=json.loads((old/'colors.json').read_text())['groups']
    points=[];labels=[];normals=[]
    rotation=np.array([[1,0,0],[0,0,-1],[0,1,0]])
    old_shift=np.array([-.25,-575.5259,638.9916])
    for index,group in enumerate(palette):
        v,f=read_stl(old/group['file']);t=((v-old_shift)@rotation.T)[f]
        n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
        # Vertices, edge midpoints and centroid improve matching near thin trim.
        for sample in [t[:,0],t[:,1],t[:,2],(t[:,0]+t[:,1])/2,(t[:,1]+t[:,2])/2,(t[:,2]+t[:,0])/2,t.mean(1)]:
            points.append(sample.astype(np.float32));labels.append(np.full(len(t),index,np.uint8));normals.append(n.astype(np.float32))
        # Large flat CAD triangles otherwise leave grey triangular gaps between
        # sparse reference samples. Add a <=4mm barycentric surface lattice.
        edge=np.maximum.reduce([np.linalg.norm(t[:,1]-t[:,0],axis=1),np.linalg.norm(t[:,2]-t[:,1],axis=1),np.linalg.norm(t[:,0]-t[:,2],axis=1)])
        divisions=np.minimum(256,np.ceil(edge/4).astype(int))
        for count in np.unique(divisions[divisions>2]):
            subset=t[divisions==count];ns=n[divisions==count]
            weights=np.array([(i/count,j/count,1-(i+j)/count) for i in range(count+1) for j in range(count+1-i)])
            sample=np.einsum('wa,tad->twd',weights,subset).reshape(-1,3)
            points.append(sample.astype(np.float32));labels.append(np.full(len(sample),index,np.uint8));normals.append(np.repeat(ns,len(weights),axis=0).astype(np.float32))
    points=np.concatenate(points);labels=np.concatenate(labels);normals=np.concatenate(normals)
    tree=cKDTree(points)
    source=Path('mod/Base_installation_153409.stl');v,f=read_stl(source);t=v[f]
    center=t.mean(1);normal=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
    assigned=np.full(len(f),7,np.uint8);distances=np.full(len(f),np.inf)
    for start in range(0,len(f),50000):
        end=min(start+50000,len(f));dist,ids=tree.query(center[start:end],k=8,workers=-1)
        align=np.abs(np.einsum('ijk,ik->ij',normals[ids],normal[start:end]))
        score=dist+5*(1-align);winner=np.argmin(score,axis=1);rows=np.arange(end-start)
        bestdist=dist[rows,winner];bestalign=align[rows,winner]
        match=(bestdist<=3)&(bestalign>=.9)
        assigned[start:end][match]=labels[ids[rows,winner]][match]
        distances[start:end]=bestdist
    # Retain the previously restored lamp in new-only recess surfaces.
    lamp=(center[:,0]**2+(center[:,2]-1043.9162)**2<28**2)&(center[:,1]>=-98.622)&(center[:,1]<=-20)
    assigned[lamp&(assigned==7)]=0
    shift=np.array(json.loads(Path('mod/field_meshes/field_base_153409.json').read_text())['shift_mm'])
    v+=shift.astype(np.float32)
    out=Path('mod/field_meshes/base_153409_colored');out.mkdir(exist_ok=False)
    groups=[]
    for index in range(8):
        selected=f[assigned==index]
        rgba=palette[index]['rgba'] if index<7 else [.7490196078,.7490196078,.7490196078,1]
        for start in range(0,len(selected),160000):
            chunk=selected[start:start+160000];name=f'colour_{index}_{start//160000:02d}.stl'
            write_stl(out/name,v,chunk);groups.append(dict(file=name,rgba=rgba,faces=len(chunk)))
    report=dict(source=str(source),colour_source=str(old),groups=groups,
                method='old CAD inverse shift then Rx90; nearest surface samples within3mm and normal agreement>=0.9; unmatched neutral grey',
                face_counts={str(i):int(np.sum(assigned==i)) for i in range(8)},
                faces_total=len(f),all_input_triangles_preserved=sum(g['faces'] for g in groups)==len(f),
                match_distance_percentiles_mm=np.percentile(distances,[50,90,99]).tolist())
    (out/'colors.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='groups'},indent=2))


if __name__=='__main__':main()
