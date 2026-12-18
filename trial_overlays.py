"""Viewer-only launch region, heading/pitch guides and target line."""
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
        def point(radius,theta):
            xy=center+radius*(math.cos(theta)*front+math.sin(theta)*side)
            return np.r_[xy,.012]
        angles=np.linspace(-half,half,81)
        for radius in (config['inner_radius_m'],config['reference_radius_m'],config['outer_radius_m']):
            for a,b in zip(angles[:-1],angles[1:]):append_line(scene,point(radius,a),point(radius,b),[.8,.8,.8,1],2)
        for theta in np.linspace(-half,half,21):append_line(scene,point(config['inner_radius_m'],theta),point(config['outer_radius_m'],theta),[.65,.65,.65,1],1)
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
    append_line(scene,np.r_[origin[:2],0],origin,[.95,.95,.95,1],2)
    append_line(scene,origin,origin+initial_direction,[.7,.75,.85,1],1)
    return region_count
