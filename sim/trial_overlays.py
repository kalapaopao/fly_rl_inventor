"""Viewer-only launch region, heading/pitch guides and target line."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import math
import numpy as np
from rail_pitch import append_line,green_center


def draw(scene,model,data,config,initial_direction,cached_region_count=None):
    scene.ngeom=0 if cached_region_count is None else cached_region_count
    center=data.xpos[model.body('field_base').id,:2]
    front=data.site_xpos[model.site('field_base_front').id,:2]-center
    front=front/np.linalg.norm(front);side=np.array([-front[1],front[0]])
    if cached_region_count is None and config['show_region']:
        half=math.radians(config['sector_angle_deg']/2)
        c_ang=math.radians(float(config.get('sector_center_deg',0.0)))
        def point(radius,theta):
            xy=center+radius*(math.cos(theta)*front+math.sin(theta)*side)
            return np.r_[xy,.012]
        angles=np.linspace(c_ang-half,c_ang+half,81)
        for radius in (config['inner_radius_m'],config['reference_radius_m'],config['outer_radius_m']):
            for a,b in zip(angles[:-1],angles[1:]):append_line(scene,point(radius,a),point(radius,b),[.8,.8,.8,1],2)
        for theta in np.linspace(c_ang-half,c_ang+half,11):append_line(scene,point(config['inner_radius_m'],theta),point(config['outer_radius_m'],theta),[.65,.65,.65,1],1)
        # RoboMaster 2027 28.0m x 15.0m field boundary rectangle + centerline
        x0,x1,y0,y1,zf=-7.5,7.5,-2.075,25.925,0.03
        corners=[np.array([x0,y0,zf]),np.array([x1,y0,zf]),np.array([x1,y1,zf]),np.array([x0,y1,zf])]
        for i in range(4):append_line(scene,corners[i],corners[(i+1)%4],[.95,.95,.95,1],3)
        append_line(scene,np.array([x0,0.5*(y0+y1),zf]),np.array([x1,0.5*(y0+y1),zf]),[.55,.55,.60,1],1)
        append_line(scene,np.array([0.0,y0,zf]),np.array([0.0,y1,zf]),[.55,.55,.60,1],1)
        # D-shaped landing dispersion zone (R from simulation_randomization.json landing_zone, front flat cut = R * ratio)
        R_lz, fr_lz = 1.5, 2.0 / 3.0
        try:
            import json as _json
            from pathlib import Path as _Path
            _lz = _json.loads((_REPO_ROOT / 'configs' / 'simulation_randomization.json').read_text(encoding='utf-8')).get('landing_zone', {})
            R_lz = float(_lz.get('radius_m', 1.5))
            fr_lz = min(0.95, max(0.1, float(_lz.get('front_flat_ratio', 2.0 / 3.0))))
        except Exception:
            pass
        def draw_d_zone(c_xy, rgba):
            R, d_front = R_lz, R_lz * fr_lz
            a0 = math.acos(d_front / R)
            ths = np.linspace(a0, 2.0 * math.pi - a0, 49)
            pts = [np.array([c_xy[0] + R * math.sin(t), c_xy[1] - R * math.cos(t), 0.035]) for t in ths]
            for a, b in zip(pts[:-1], pts[1:]):
                append_line(scene, a, b, rgba, 3)
            append_line(scene, pts[-1], pts[0], rgba, 3)
        draw_d_zone(center, [.15, .95, .35, 1])  # Base D-zone (green)
        oid_r = model.body('field_outpost').id if 'field_outpost' in [model.body(i).name for i in range(model.nbody)] else -1
        if oid_r >= 0:
            osid_r = model.site('outpost_green_light').id if 'outpost_green_light' in [model.site(i).name for i in range(model.nsite)] else -1
            o_xy = data.site_xpos[osid_r, :2] if osid_r >= 0 else (data.xpos[oid_r, :2] + np.array([-0.283, 0.0]))
            draw_d_zone(o_xy, [1.0, .88, .15, 1])  # Outpost D-zone (gold)
    region_count=scene.ngeom
    origin=data.xpos[model.body('base_link').id].copy()
    nose=-data.xmat[model.body('base_link').id].reshape(3,3)[:,2];target=green_center(model,data)
    reference=target-origin;reference[2]=0
    if np.linalg.norm(reference)>1e-10:reference/=np.linalg.norm(reference)
    horizontal=nose.copy();horizontal[2]=0
    if np.linalg.norm(horizontal)>1e-10:horizontal/=np.linalg.norm(horizontal)
    yaw_reference=origin+reference;yaw_tip=origin+horizontal
    for a,b in [(origin,yaw_reference),(origin,yaw_tip),(yaw_reference,yaw_tip)]:append_line(scene,a,b,[.1,.85,1,1],2)
    tip=origin+nose;projection=tip.copy();projection[2]=origin[2]
    for a,b in [(origin,tip),(tip,projection),(projection,origin)]:append_line(scene,a,b,[1,.5,.08,1],2)
    append_line(scene,origin,target,[.15,.85,.25,1],1)
    oid=model.body('field_outpost').id if 'field_outpost' in [model.body(i).name for i in range(model.nbody)] else -1
    rid=model.body('field_rack').id if 'field_rack' in [model.body(i).name for i in range(model.nbody)] else -1
    if oid>=0:
        osid=model.site('outpost_green_light').id if 'outpost_green_light' in [model.site(i).name for i in range(model.nsite)] else -1
        outpost_top=data.site_xpos[osid].copy() if osid>=0 else (data.xpos[oid]+np.array([-0.283,-0.193,0.603]))
        outpost_xy=outpost_top[:2]
        append_line(scene,origin,outpost_top,[.75,1.0,.15,1],2)
        # Ground triangle connecting the 3 installations: Rack(0,0) <-> Outpost <-> Base
        rack_g=np.r_[data.xpos[rid,:2],0.04] if rid>=0 else np.array([0.0,0.0,0.04])
        out_g=np.r_[outpost_xy,0.04]
        base_g=np.r_[center,0.04]
        append_line(scene,rack_g,base_g,[.10,.95,.30,1],3)    # Rack -> Base (24.443 m)
        append_line(scene,rack_g,out_g,[1.0,.90,.10,1],3)     # Rack -> Outpost (15.204 m, 5.34 deg left)
        append_line(scene,out_g,base_g,[1.0,.35,.15,1],3)     # Outpost -> Base (9.411 m)
        # Vertical center markers at each building
        append_line(scene,rack_g,rack_g+[0,0,1.2],[1.0,1.0,1.0,1],2)
        append_line(scene,out_g,outpost_top,[1.0,.90,.10,1],2)
        append_line(scene,base_g,target,[.10,.95,.30,1],2)
    append_line(scene,np.r_[origin[:2],0],origin,[.95,.95,.95,1],2)
    append_line(scene,origin,origin+initial_direction,[.7,.75,.85,1],1)
    return region_count
