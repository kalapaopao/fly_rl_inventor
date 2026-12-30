"""Local contact approximation fitted to the Z-up 153409 base, metre units."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

CONFIG=_REPO_ROOT/'configs'/'landing_collision.json'


def settings():
    c=json.loads(CONFIG.read_text(encoding='utf-8'))
    if type(c['enabled']) is not bool:raise ValueError('landing enabled must be boolean')
    for key,count in [('plate_top_center_m',3),('plate_half_size_m',2),('friction',3)]:
        a=np.asarray(c[key],float)
        if a.shape!=(count,) or not np.isfinite(a).all():raise ValueError(f'invalid {key}')
    if np.any(np.asarray(c['plate_half_size_m'])<=0) or np.any(np.asarray(c['friction'])<0):
        raise ValueError('invalid plate dimensions/friction')
    for key in ('plate_thickness_m','lower_body_top_m'):
        if not np.isfinite(c[key]) or c[key]<=0:raise ValueError(f'invalid {key}')
    if not np.isfinite(c['pitch_deg']) or abs(c['pitch_deg'])>=90:raise ValueError('invalid plate pitch')
    return c


def collision_xml():
    c=settings()
    if not c['enabled']:return ''
    angle=np.radians(c['pitch_deg']);normal=np.array([0,-np.sin(angle),np.cos(angle)])
    thickness=c['plate_thickness_m'];center=np.array(c['plate_top_center_m'])-normal*thickness/2
    fmt=lambda v:' '.join(map(str,v))
    holder=ET.Element('holder')
    ET.SubElement(holder,'geom',name='base_landing_plate',type='box',pos=fmt(center),
                  size=fmt([*c['plate_half_size_m'],thickness/2]),euler=fmt([angle,0,0]),
                  friction=fmt(c['friction']),condim='4',group='2',rgba='0.2 0.8 0.3 0.5',
                  contype='1',conaffinity='1')
    # Conservative lower support, deliberately ending below the landing fixture.
    top=c['lower_body_top_m']
    ET.SubElement(holder,'geom',name='base_lower_support',type='box',pos=f'0 0 {top/2}',
                  size=f'0.38 0.38 {top/2}',group='2',contype='1',conaffinity='1')
    # Solid upper head housing around the green light (Z = 0.95..1.09m, strictly below tilted landing plate)
    ET.SubElement(holder,'geom',name='base_upper_housing',type='box',pos='0 -0.090 1.020',
                  size='0.120 0.100 0.070',group='2',rgba='0.2 0.2 0.2 0.35',contype='1',conaffinity='1')
    # Solid left/right upper crossbar arms (|X| = 0.12..0.48m, Z = 0.95..1.14m, clear of central landing plate)
    ET.SubElement(holder,'geom',name='base_upper_wing_left',type='box',pos='-0.300 -0.040 0.985',
                  size='0.180 0.060 0.035',group='2',rgba='0.2 0.2 0.2 0.35',contype='1',conaffinity='1')
    ET.SubElement(holder,'geom',name='base_upper_wing_right',type='box',pos='0.300 -0.040 0.985',
                  size='0.180 0.060 0.035',group='2',rgba='0.2 0.2 0.2 0.35',contype='1',conaffinity='1')
    return ''.join(ET.tostring(node,encoding='unicode') for node in holder)


def base_static_collision_xml():
    """Static lower support + left/right horizontal crossbar arms of field_base."""
    c=settings()
    if not c['enabled']:return ''
    holder=ET.Element('holder')
    top=c['lower_body_top_m']
    ET.SubElement(holder,'geom',name='base_lower_support',type='box',pos=f'0 0 {top/2}',
                  size=f'0.38 0.38 {top/2}',group='2',contype='1',conaffinity='1')
    ET.SubElement(holder,'geom',name='base_upper_wing_left',type='box',pos='-0.300 -0.040 0.985',
                  size='0.180 0.060 0.035',group='2',rgba='0.2 0.2 0.2 0.35',contype='1',conaffinity='1')
    ET.SubElement(holder,'geom',name='base_upper_wing_right',type='box',pos='0.300 -0.040 0.985',
                  size='0.180 0.060 0.035',group='2',rgba='0.2 0.2 0.2 0.35',contype='1',conaffinity='1')
    return ''.join(ET.tostring(node,encoding='unicode') for node in holder)


def base_slider_collision_xml():
    """Moving dart-detection module (tilted landing plate + upper head housing) on field_base_slider."""
    c=settings()
    if not c['enabled']:return ''
    angle=np.radians(c['pitch_deg']);normal=np.array([0,-np.sin(angle),np.cos(angle)])
    thickness=c['plate_thickness_m'];center=np.array(c['plate_top_center_m'])-normal*thickness/2
    fmt=lambda v:' '.join(map(str,v))
    holder=ET.Element('holder')
    ET.SubElement(holder,'geom',name='base_landing_plate',type='box',pos=fmt(center),
                  size=fmt([*c['plate_half_size_m'],thickness/2]),euler=fmt([angle,0,0]),
                  friction=fmt(c['friction']),condim='4',group='2',rgba='0.2 0.8 0.3 0.5',
                  contype='1',conaffinity='1')
    ET.SubElement(holder,'geom',name='base_upper_housing',type='box',pos='0 -0.090 1.020',
                  size='0.120 0.100 0.070',group='2',rgba='0.2 0.2 0.2 0.35',contype='1',conaffinity='1')
    return ''.join(ET.tostring(node,encoding='unicode') for node in holder)


def outpost_collision_xml():
    """Exact tilted scoring plate + lower tower support for field_outpost (identical 27.5 deg fixture)."""
    c=settings()
    if not c['enabled']:return ''
    angle=np.radians(c['pitch_deg']);normal=np.array([0,-np.sin(angle),np.cos(angle)])
    thickness=c['plate_thickness_m']
    # Measured from outpost_colors (color_02 green light at [-0.2829,-0.1905,0.6022], top strips at [-0.2829,-0.0944,0.6729])
    plate_top_center=np.array([-0.2829,-0.0928,0.6789])
    center=plate_top_center-normal*thickness/2
    fmt=lambda v:' '.join(map(str,v))
    holder=ET.Element('holder')
    ET.SubElement(holder,'geom',name='outpost_landing_plate',type='box',pos=fmt(center),
                  size=fmt([*c['plate_half_size_m'],thickness/2]),euler=fmt([angle,0,0]),
                  friction=fmt(c['friction']),condim='4',group='2',rgba='0.2 0.8 0.3 0.5',
                  contype='1',conaffinity='1')
    # Conservative lower tower support (z in [-0.734, +0.520] local -> [0.0, 1.254m] world, strictly below landing fixture)
    ET.SubElement(holder,'geom',name='outpost_lower_support',type='box',pos='-0.2829 0.0 -0.107',
                  size='0.250 0.250 0.627',group='2',contype='1',conaffinity='1')
    # Upper head housing around outpost green light (strictly below tilted plate)
    ET.SubElement(holder,'geom',name='outpost_upper_housing',type='box',pos='-0.2829 -0.090 0.595',
                  size='0.120 0.100 0.065',group='2',rgba='0.2 0.2 0.2 0.35',contype='1',conaffinity='1')
    return ''.join(ET.tostring(node,encoding='unicode') for node in holder)


def base_static_collision_xml():
    """Static lower support + left/right horizontal crossbar arms of field_base."""
    c=settings()
    if not c['enabled']:return ''
    holder=ET.Element('holder')
    top=c['lower_body_top_m']
    ET.SubElement(holder,'geom',name='base_lower_support',type='box',pos=f'0 0 {top/2}',
                  size=f'0.38 0.38 {top/2}',group='2',contype='1',conaffinity='1')
    ET.SubElement(holder,'geom',name='base_upper_wing_left',type='box',pos='-0.300 -0.040 0.985',
                  size='0.180 0.060 0.035',group='2',rgba='0.2 0.2 0.2 0.35',contype='1',conaffinity='1')
    ET.SubElement(holder,'geom',name='base_upper_wing_right',type='box',pos='0.300 -0.040 0.985',
                  size='0.180 0.060 0.035',group='2',rgba='0.2 0.2 0.2 0.35',contype='1',conaffinity='1')
    return ''.join(ET.tostring(node,encoding='unicode') for node in holder)


def base_slider_collision_xml():
    """Moving dart-detection module (tilted landing plate + upper head housing) on field_base_slider."""
    c=settings()
    if not c['enabled']:return ''
    angle=np.radians(c['pitch_deg']);normal=np.array([0,-np.sin(angle),np.cos(angle)])
    thickness=c['plate_thickness_m'];center=np.array(c['plate_top_center_m'])-normal*thickness/2
    fmt=lambda v:' '.join(map(str,v))
    holder=ET.Element('holder')
    ET.SubElement(holder,'geom',name='base_landing_plate',type='box',pos=fmt(center),
                  size=fmt([*c['plate_half_size_m'],thickness/2]),euler=fmt([angle,0,0]),
                  friction=fmt(c['friction']),condim='4',group='2',rgba='0.2 0.8 0.3 0.5',
                  contype='1',conaffinity='1')
    ET.SubElement(holder,'geom',name='base_upper_housing',type='box',pos='0 -0.090 1.020',
                  size='0.120 0.100 0.070',group='2',rgba='0.2 0.2 0.2 0.35',contype='1',conaffinity='1')
    return ''.join(ET.tostring(node,encoding='unicode') for node in holder)
