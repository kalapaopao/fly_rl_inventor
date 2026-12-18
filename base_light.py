"""Non-contact luminous lens at the existing base opening; no shell changes."""
import json
from pathlib import Path
import numpy as np


def settings():
    c=json.loads(Path(__file__).with_suffix('.json').read_text(encoding='utf-8'))
    if type(c['enabled']) is not bool:raise ValueError('lamp enabled must be boolean')
    for key,size in [('center_m',3),('rgba',4)]:
        if np.asarray(c[key]).shape!=(size,) or not np.isfinite(c[key]).all():raise ValueError(f'invalid lamp {key}')
    if not np.isfinite(c['emission']) or not 0<=c['emission']<=1:raise ValueError('invalid emission')
    return c


def material_xml():
    c=settings()
    mesh=Path(__file__).parent/'mod/field_meshes/base_green_lens.stl'
    return ('<material name="base_green_emitter" rgba="{}" emission="{}" specular="0" shininess="0"/>'.format(' '.join(map(str,c['rgba'])),c['emission'])+
            f'<mesh name="base_green_lens_surface" file="{mesh.as_posix()}" scale=".001 .001 .001" inertia="shell"/>') if c['enabled'] else ''


def lens_xml():
    c=settings()
    if not c['enabled']:return ''
    fmt=lambda v:' '.join(map(str,v))
    return (f'<geom name="base_green_lens" type="mesh" mesh="base_green_lens_surface" '
            'material="base_green_emitter" group="1" contype="0" conaffinity="0" mass="0"/>'
            f'<site name="base_green_light_center" pos="{fmt(c["center_m"])}" size="0.001" rgba="0 0 0 0" group="4"/>')
