"""CAD-extracted nonlinear panel/blade-element strip aerodynamics with legacy ellipsoid fallback."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

CONFIG = _REPO_ROOT / 'configs' / 'flight_aerodynamics.json'
FINS = ('link_001', 'link_003', 'link_004', 'link_005')
CUSTOM_TEXT_NAME = 'aero_panel_strip'

DEFAULT_PANEL_STRIP = {
    'fuselage_segments': 8,
    'wing_strips_per_arm': 3,
    'fin_strips_per_fin': 3,
    'fuselage': {
        'cd_axial_form': 0.22,
        'cd_crossflow': 1.15,
        'skin_friction_scale': 1.0,
        'roll_skin_damping': 0.025,
    },
    'fixed_wing': {
        'cl_alpha_per_rad': 3.10,
        'cd0': 0.022,
        'cd90': 1.32,
        'aspect_ratio': 2.20,
        'oswald_efficiency': 0.78,
        'stall_angle_deg': 18.0,
        'stall_sharpness': 40.0,
        'cp_attached_fraction': 0.25,
        'cp_stalled_fraction': 0.50,
        'arm_twist_deg': [0.0, 0.0, 0.0, 0.0],
    },
    'moving_fin': {
        'cl_alpha_per_rad': 3.35,
        'cd0': 0.024,
        'cd90': 1.28,
        'aspect_ratio': 2.40,
        'oswald_efficiency': 0.80,
        'stall_angle_deg': 15.0,
        'stall_sharpness': 45.0,
        'cp_attached_fraction': 0.25,
        'cp_stalled_fraction': 0.50,
        'hinge_load_enabled': True,
    },
    'interaction': {
        'wake_shadowing_enabled': True,
        'wake_origin_z_m': 0.005,
        'wake_radius_m': 0.042,
        'wake_max_deficit': 0.45,
        'forewing_downwash_factor': 0.22,
    },
}


def _merge_panel_defaults(raw):
    out = copy.deepcopy(DEFAULT_PANEL_STRIP)
    if not raw:
        return out
    if not isinstance(raw, dict):
        raise ValueError('panel_strip must be an object')
    for k, v in raw.items():
        if k not in out:
            raise ValueError(f'unknown panel_strip option: {k}')
        if isinstance(out[k], dict):
            if not isinstance(v, dict):
                raise ValueError(f'panel_strip.{k} must be an object')
            extra = set(v) - set(out[k])
            if extra:
                raise ValueError(f'unknown panel_strip.{k} option: {sorted(extra)}')
            out[k].update(v)
        else:
            out[k] = v
    return out


def _validate_panel_strip(ps):
    for key in ('fuselage_segments', 'wing_strips_per_arm', 'fin_strips_per_fin'):
        if type(ps[key]) is not int or not 1 <= ps[key] <= 32:
            raise ValueError(f'invalid panel_strip.{key}')
    fuse = ps['fuselage']
    for k in ('cd_axial_form', 'cd_crossflow', 'skin_friction_scale', 'roll_skin_damping'):
        if not np.isfinite(fuse[k]) or fuse[k] < 0:
            raise ValueError(f'invalid panel_strip.fuselage.{k}')
    for section in ('fixed_wing', 'moving_fin'):
        s = ps[section]
        for k in ('cl_alpha_per_rad', 'cd0', 'cd90', 'aspect_ratio', 'oswald_efficiency', 'stall_angle_deg', 'stall_sharpness'):
            if not np.isfinite(s[k]) or s[k] <= 0:
                raise ValueError(f'invalid panel_strip.{section}.{k}')
        if not 5.0 <= s['stall_angle_deg'] <= 45.0:
            raise ValueError(f'panel_strip.{section}.stall_angle_deg must lie in [5, 45]')
        if 'arm_twist_deg' in s:
            tw = np.asarray(s['arm_twist_deg'], dtype=float)
            if tw.shape != (4,) or not np.isfinite(tw).all() or np.max(np.abs(tw)) > 10.0:
                raise ValueError('fixed_wing.arm_twist_deg must be 4 finite angles within +/-10 deg')
    if type(ps['moving_fin']['hinge_load_enabled']) is not bool:
        raise ValueError('moving_fin.hinge_load_enabled must be boolean')
    inter = ps['interaction']
    if type(inter['wake_shadowing_enabled']) is not bool:
        raise ValueError('interaction.wake_shadowing_enabled must be boolean')
    if not np.isfinite(inter['wake_origin_z_m']):
        raise ValueError('invalid wake_origin_z_m')
    if not np.isfinite(inter['wake_radius_m']) or inter['wake_radius_m'] <= 1e-4:
        raise ValueError('invalid wake_radius_m')
    if not np.isfinite(inter['wake_max_deficit']) or not 0.0 <= inter['wake_max_deficit'] < 1.0:
        raise ValueError('wake_max_deficit must lie in [0, 1)')
    if not np.isfinite(inter['forewing_downwash_factor']) or not 0.0 <= inter['forewing_downwash_factor'] < 1.0:
        raise ValueError('forewing_downwash_factor must lie in [0, 1)')


def settings(path=None):
    c = json.loads(Path(path or CONFIG).read_text(encoding='utf-8'))
    # Old backup configs without explicit model_type preserve legacy ellipsoid semantics.
    c.setdefault('model_type', 'ellipsoid')
    if c['model_type'] not in ('panel_strip', 'ellipsoid'):
        raise ValueError('invalid aerodynamic model_type: ' + str(c['model_type']))
    c.setdefault('fin_neutral_mode', 'cad_zero')
    c.setdefault('fin_neutral_offsets_deg', [0., 0., 0., 0.])
    if c['fin_neutral_mode'] not in ('cad_zero', 'flow_aligned'):
        raise ValueError('invalid fin neutral mode')
    if type(c['enabled']) is not bool or type(c['demo']['enabled']) is not bool:
        raise ValueError('aero enabled must be boolean')
    for key, n in [
        ('wind_world_m_s', 3), ('fluidcoef', 5), ('fuselage_center_m', 3), ('fuselage_half_axes_m', 3),
        ('fixed_tail_center_m', 3), ('fixed_tail_half_axes_m', 3), ('initial_angular_velocity_body_deg_s', 3),
        ('fin_angles_deg', 4), ('fin_neutral_offsets_deg', 4),
    ]:
        v = np.asarray(c[key], float)
        if v.shape != (n,) or not np.isfinite(v).all():
            raise ValueError('invalid ' + key)
    for key in ('fuselage_half_axes_m', 'fixed_tail_half_axes_m'):
        if np.any(np.asarray(c[key]) <= 0):
            raise ValueError('nonpositive ' + key)
    if np.any(np.asarray(c['fluidcoef']) < 0):
        raise ValueError('negative fluid coefficient')
    for key in ('air_density_kg_m3', 'dynamic_viscosity_Pa_s'):
        if not np.isfinite(c[key]) or c[key] < 0:
            raise ValueError('invalid ' + key)
    demo = c['demo']
    if type(demo['fin_index']) is not int or not 0 <= demo['fin_index'] < 4:
        raise ValueError('invalid fin index')
    if not np.isfinite([demo['angle_deg'], demo['start_s'], demo['end_s']]).all() or not 0 <= demo['start_s'] < demo['end_s']:
        raise ValueError('invalid demo interval')
    if max(abs(demo['angle_deg']), np.max(np.abs(c['fin_angles_deg']))) > 30:
        raise ValueError('trial fin commands limited to +/-30 deg; hardware limit not calibrated')
    c['panel_strip'] = _merge_panel_defaults(c.get('panel_strip'))
    _validate_panel_strip(c['panel_strip'])
    return c


def _clip_poly_halfspace(poly, normal, offset):
    if len(poly) == 0:
        return poly
    out = []
    vals = poly @ normal - offset
    n = len(poly)
    for i in range(n):
        cur, nxt = poly[i], poly[(i + 1) % n]
        vc, vn = vals[i], vals[(i + 1) % n]
        if vc >= -1e-12:
            out.append(cur)
        if (vc >= -1e-12) != (vn >= -1e-12):
            t = vc / (vc - vn)
            out.append(cur + t * (nxt - cur))
    return np.asarray(out, dtype=float) if out else np.empty((0, 3), dtype=float)


def _clip_triangles_slab(tris, axis, lo, hi):
    """Exact Sutherland-Hodgman polygon clipping of (M, 3, 3) triangles to lo <= dot(p, axis) <= hi."""
    s_all = tris @ axis
    keep = (s_all.max(axis=1) > lo + 1e-9) & (s_all.min(axis=1) < hi - 1e-9)
    total_area = 0.0
    weighted_centroid = np.zeros(3, dtype=float)
    for tri in tris[keep]:
        poly = _clip_poly_halfspace(tri, axis, lo)
        if len(poly) < 3:
            continue
        poly = _clip_poly_halfspace(poly, -axis, -hi)
        if len(poly) < 3:
            continue
        p0 = poly[0]
        for k in range(1, len(poly) - 1):
            p1, p2 = poly[k], poly[k + 1]
            area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
            if area > 1e-12:
                total_area += area
                weighted_centroid += area * ((p0 + p1 + p2) / 3.0)
    if total_area <= 1e-12:
        raise ValueError(f'empty clipped aerodynamic strip in slab [{lo}, {hi}]')
    return total_area, weighted_centroid / total_area


def _solve_hinge_flow_neutral(longitudinal_local, axis_local, normal_local):
    """Solve longitudinal_local . (R_axis(q) normal_local) = 0, picking the root closest to 0."""
    parallel = axis_local * float(axis_local @ normal_local)
    A = float(longitudinal_local @ (normal_local - parallel))
    B = float(longitudinal_local @ np.cross(axis_local, normal_local))
    C = float(longitudinal_local @ parallel)
    radius = float(np.hypot(A, B))
    if radius < 1e-10 or abs(C) > radius + 1e-10:
        raise ValueError('cannot resolve aerodynamic flow-aligned neutral angle')
    phi = float(np.arctan2(B, A))
    theta = float(np.arccos(np.clip(-C / radius, -1.0, 1.0)))
    roots = [(phi + sign * theta + np.pi) % (2.0 * np.pi) - np.pi for sign in (-1.0, 1.0)]
    neutral_deg = float(np.degrees(min(roots, key=abs)))
    cant_deg = float(np.degrees(np.arcsin(np.clip(float(longitudinal_local @ normal_local), -1.0, 1.0))))
    return neutral_deg, cant_deg


def _extract_panel_strip_geometry(m, d, ps_cfg):
    """Extract outer wetted fuselage segments, clipped fixed X-wing strips, and clipped moving flap strips from CAD."""
    base_id = m.body('base_link').id
    R_base = d.xmat[base_id].reshape(3, 3)

    vis_geoms_base = [
        g for g in range(m.ngeom)
        if m.geom_bodyid[g] == base_id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] == 0
    ]

    wing_geoms = []
    outer_shell_pts = []
    for g in vis_geoms_base:
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
        Rg = np.empty(9)
        mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
        pts = v @ Rg.reshape(3, 3).T + m.geom_pos[g]
        rmax = float(np.hypot(pts[:, 0], pts[:, 1]).max())
        if rmax > 0.060:
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            tri = pts[f]
            cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            areas = 0.5 * np.linalg.norm(cross, axis=1)
            if areas.sum() > 0.015:
                normals = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
                _, evecs = np.linalg.eigh((normals * areas[:, None]).T @ normals)
                n_vec = evecs[:, -1]
                n_xy = np.array([n_vec[0], n_vec[1], 0.0], dtype=float)
                n_xy /= np.linalg.norm(n_xy)
                wing_geoms.append((m.geom(g).name, tri, normals, n_xy))
        elif rmax <= 0.042 and m.geom_rbound[g] > 0.015:
            # True outer structural shell geoms (excluding tiny internal PCBs/screws and outer flap hinge pins)
            outer_shell_pts.append(pts)

    if not outer_shell_pts or len(wing_geoms) < 2:
        raise ValueError('failed to extract outer fuselage shell and fixed X-wings from spacecraft CAD')

    shell_pts = np.concatenate(outer_shell_pts, axis=0)
    z_min, z_max = float(shell_pts[:, 2].min()), float(shell_pts[:, 2].max())
    n_fuse = ps_cfg['fuselage_segments']
    z_edges = np.linspace(z_min, z_max, n_fuse + 1)
    fuselage_Length = z_max - z_min

    fuselage_elements = []
    max_cross_area = 0.0
    for i in range(n_fuse):
        z0, z1 = float(z_edges[i]), float(z_edges[i + 1])
        sub = shell_pts[(shell_pts[:, 2] >= z0 - 1e-6) & (shell_pts[:, 2] <= z1 + 1e-6)]
        if len(sub) == 0:
            sub = shell_pts
        wx = float(sub[:, 0].max() - sub[:, 0].min())
        wy = float(sub[:, 1].max() - sub[:, 1].min())
        cx = 0.5 * float(sub[:, 0].max() + sub[:, 0].min())
        cy = 0.5 * float(sub[:, 1].max() + sub[:, 1].min())
        cz = 0.5 * (z0 + z1)
        dz = z1 - z0
        max_cross_area = max(max_cross_area, 0.85 * wx * wy)  # rounded-box fill factor
        fuselage_elements.append(dict(
            kind='fuselage_segment',
            name=f'hull_seg_{i}',
            body='base_link',
            center_local_m=[cx, cy, cz],
            width_x_m=wx,
            height_y_m=wy,
            length_z_m=dz,
            area_side_x_m2=wy * dz,
            area_plan_y_m2=wx * dz,
            area_wetted_m2=2.0 * (wx + wy) * dz,
        ))

    fuselage_core_radius = 0.018
    n_wstrips = ps_cfg['wing_strips_per_arm']
    wing_elements = []
    wing_arms_meta = []
    chord_base = np.array([0.0, 0.0, 1.0], dtype=float)  # nose is -Z, flow toward tail is +Z

    for gname, tri, normals, n_xy in wing_geoms:
        plan_tris = tri[np.abs(normals @ n_xy) > 0.85]
        span_base = np.cross(n_xy, chord_base)
        span_base /= np.linalg.norm(span_base)
        for sign, tag in ((-1.0, 'neg'), (1.0, 'pos')):
            arm_id = len(wing_arms_meta)
            arm_dir = sign * span_base
            s_max = float((plan_tris @ arm_dir).max())
            s_edges = np.linspace(fuselage_core_radius, s_max, n_wstrips + 1)
            wing_arms_meta.append(dict(
                arm_id=arm_id,
                source_geom=gname,
                normal_base=n_xy.tolist(),
                radial_dir_base=arm_dir.tolist(),
                span_root_m=fuselage_core_radius,
                span_tip_m=s_max,
            ))
            for k in range(n_wstrips):
                s0, s1 = float(s_edges[k]), float(s_edges[k + 1])
                two_sided_area, centroid = _clip_triangles_slab(plan_tris, arm_dir, s0, s1)
                area_one_side = 0.5 * two_sided_area
                c_eff = area_one_side / (s1 - s0)
                le_local = centroid - 0.5 * c_eff * chord_base
                te_local = centroid + 0.5 * c_eff * chord_base
                span_unit = np.cross(n_xy, chord_base)
                span_unit /= np.linalg.norm(span_unit)
                # Optional fixed-wing manufacturing/assembly micro-twist around radial span axis
                twist_rad = float(np.radians(ps_cfg['fixed_wing'].get('arm_twist_deg', [0.0] * 4)[arm_id]))
                if abs(twist_rad) > 1e-9:
                    ct, st = float(np.cos(twist_rad)), float(np.sin(twist_rad))
                    n_strip = ct * n_xy + st * chord_base
                    c_strip = -st * n_xy + ct * chord_base
                    n_strip /= np.linalg.norm(n_strip)
                    c_strip /= np.linalg.norm(c_strip)
                else:
                    n_strip, c_strip = n_xy, chord_base
                wing_elements.append(dict(
                    kind='fixed_wing_strip',
                    name=f'xwing_arm{arm_id}_strip{k}',
                    body='base_link',
                    arm_id=arm_id,
                    area_m2=area_one_side,
                    chord_m=c_eff,
                    normal_local=n_strip.tolist(),
                    chord_dir_local=c_strip.tolist(),
                    span_dir_local=span_unit.tolist(),
                    le_local_m=le_local.tolist(),
                    te_local_m=te_local.tolist(),
                    cp25_local_m=(le_local + 0.25 * (te_local - le_local)).tolist(),
                    cp50_local_m=centroid.tolist(),
                ))

    n_fstrips = ps_cfg['fin_strips_per_fin']
    fin_elements = []
    fin_markers = []
    neutrals = []
    cants = []

    for fin_idx, name in enumerate(FINS):
        bid = m.body(name).id
        jid = m.joint(name + '_joint').id
        g = next(
            g for g in range(m.ngeom)
            if m.geom_bodyid[g] == bid and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] == 0
        )
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        Rg = np.empty(9)
        mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
        pts = v @ Rg.reshape(3, 3).T + m.geom_pos[g]
        tri = pts[f]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        normals = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
        _, evecs = np.linalg.eigh((normals * areas[:, None]).T @ normals)
        n_local = evecs[:, -1].copy()

        axis_local = m.jnt_axis[jid].astype(float)
        axis_local /= np.linalg.norm(axis_local)
        # Project camber-plane normal strictly orthogonal to hinge axis if tiny numerical residual exists
        n_local = n_local - axis_local * float(axis_local @ n_local)
        n_local /= np.linalg.norm(n_local)

        R_fin_in_base = R_base.T @ d.xmat[bid].reshape(3, 3)
        longitudinal_local = R_fin_in_base.T @ np.array([0.0, 0.0, 1.0], dtype=float)
        neutral_deg, cant_deg = _solve_hinge_flow_neutral(longitudinal_local, axis_local, n_local)
        neutrals.append(neutral_deg)
        cants.append(cant_deg)

        chord_dir = np.cross(axis_local, n_local)
        chord_dir /= np.linalg.norm(chord_dir)
        if float(chord_dir @ longitudinal_local) < 0:
            chord_dir = -chord_dir
        span_dir = np.cross(n_local, chord_dir)
        span_dir /= np.linalg.norm(span_dir)

        # Match this flap to its upstream fixed X-wing arm (same radial quadrant & parallel wing plane)
        fin_pos_base = R_base.T @ (d.xpos[bid] - d.xpos[base_id])
        fin_radial_xy = np.array([fin_pos_base[0], fin_pos_base[1], 0.0], dtype=float)
        fin_radial_xy /= np.linalg.norm(fin_radial_xy)
        upstream_arm_id = int(np.argmax([
            float(np.asarray(arm['radial_dir_base']) @ fin_radial_xy) for arm in wing_arms_meta
        ]))

        plan_tris = tri[np.abs(normals @ n_local) > 0.75]
        s_vals = plan_tris @ axis_local
        s_min, s_max = float(s_vals.min()), float(s_vals.max())
        s_edges = np.linspace(s_min, s_max, n_fstrips + 1)

        # Build an orthonormal frame [n_local, chord_dir, span_dir] for non-fluid reference marker geom air_link_00x
        basis = np.column_stack((n_local, chord_dir, span_dir))
        if np.linalg.det(basis) < 0:
            basis[:, 2] *= -1.0
        quat = np.empty(4, dtype=float)
        mujoco.mju_mat2Quat(quat, basis.ravel())
        local_proj = pts @ basis
        lo_b, hi_b = local_proj.min(0), local_proj.max(0)
        marker_center = basis @ (0.5 * (lo_b + hi_b))
        marker_axes = np.maximum(0.5 * (hi_b - lo_b), 1e-4)
        fin_markers.append(dict(
            name='air_' + name,
            body=name,
            center_body_m=marker_center.tolist(),
            half_axes_m=marker_axes.tolist(),
            quat_body_wxyz=quat.tolist(),
            source='Non-fluid CAD camber-plane reference marker (forces computed by panel_strip solver)',
        ))

        for k in range(n_fstrips):
            s0, s1 = float(s_edges[k]), float(s_edges[k + 1])
            two_sided_area, centroid = _clip_triangles_slab(plan_tris, axis_local, s0, s1)
            area_one_side = 0.5 * two_sided_area
            c_eff = area_one_side / (s1 - s0)
            le_local = centroid - 0.5 * c_eff * chord_dir
            te_local = centroid + 0.5 * c_eff * chord_dir
            fin_elements.append(dict(
                kind='moving_fin_strip',
                name=f'{name}_strip{k}',
                body=name,
                fin_index=fin_idx,
                upstream_arm_id=upstream_arm_id,
                area_m2=area_one_side,
                chord_m=c_eff,
                normal_local=n_local.tolist(),
                chord_dir_local=chord_dir.tolist(),
                span_dir_local=span_dir.tolist(),
                le_local_m=le_local.tolist(),
                te_local_m=te_local.tolist(),
                cp25_local_m=(le_local + 0.25 * (te_local - le_local)).tolist(),
                cp50_local_m=centroid.tolist(),
            ))

    summary = dict(
        fuselage_length_m=fuselage_Length,
        fuselage_frontal_ref_area_m2=max_cross_area,
        fuselage_wetted_area_m2=float(sum(e['area_wetted_m2'] for e in fuselage_elements)),
        fixed_xwing_planform_area_m2=float(sum(e['area_m2'] for e in wing_elements)),
        moving_fins_total_planform_area_m2=float(sum(e['area_m2'] for e in fin_elements)),
        total_elements=len(fuselage_elements) + len(wing_elements) + len(fin_elements),
        wing_arms=wing_arms_meta,
    )
    return dict(
        fuselage_elements=fuselage_elements,
        wing_elements=wing_elements,
        fin_elements=fin_elements,
        fin_markers=fin_markers,
        summary=summary,
        neutrals_deg=neutrals,
        cad_zero_cants_deg=cants,
    )


def _cross3(a, b):
    """Fast 3D cross product without numpy.cross Python-wrapper overhead; supports (..., 3) broadcasting."""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return np.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), axis=-1)


class PanelStripSolver:
    """Vectorized 32-element nonlinear CAD aerodynamic solver invoked during mj_passive."""

    def __init__(self, model, payload):
        self.cfg = payload['panel_strip']
        self.summary = payload['summary']
        self.base_id = model.body('base_link').id
        self.root_id = int(model.body_rootid[self.base_id])
        self.fin_body_ids = np.array([model.body(name).id for name in FINS], dtype=int)
        self.fin_joint_ids = np.array([model.joint(name + '_joint').id for name in FINS], dtype=int)
        self.fin_dof_ids = np.array([model.jnt_dofadr[jid] for jid in self.fin_joint_ids], dtype=int)

        # 1. Fuselage outer hull arrays (N_f, ...)
        fe = payload['fuselage_elements']
        self.f_center = np.array([e['center_local_m'] for e in fe], dtype=float)
        self.f_area_x = np.array([e['area_side_x_m2'] for e in fe], dtype=float)
        self.f_area_y = np.array([e['area_plan_y_m2'] for e in fe], dtype=float)
        self.f_area_wet = np.array([e['area_wetted_m2'] for e in fe], dtype=float)
        self.f_len = float(self.summary['fuselage_length_m'])
        self.f_sref = float(self.summary['fuselage_frontal_ref_area_m2'])
        self.f_mean_radius = 0.5 * float(np.mean([0.5 * (e['width_x_m'] + e['height_y_m']) for e in fe]))

        # 2. Fixed X-wing strip arrays (N_w, ...)
        we = payload['wing_elements']
        self.w_arm_id = np.array([e['arm_id'] for e in we], dtype=int)
        self.w_area = np.array([e['area_m2'] for e in we], dtype=float)
        self.w_normal = np.array([e['normal_local'] for e in we], dtype=float)
        self.w_chord_dir = np.array([e['chord_dir_local'] for e in we], dtype=float)
        self.w_le = np.array([e['le_local_m'] for e in we], dtype=float)
        self.w_te = np.array([e['te_local_m'] for e in we], dtype=float)
        self.w_mid = 0.5 * (self.w_le + self.w_te)
        self.arm_normals_base = np.array([a['normal_base'] for a in self.summary['wing_arms']], dtype=float)

        # 3. Moving tail flap strip arrays (N_m, ...)
        me = payload['fin_elements']
        self.m_fin_idx = np.array([e['fin_index'] for e in me], dtype=int)
        self.m_up_arm = np.array([e['upstream_arm_id'] for e in me], dtype=int)
        self.m_area = np.array([e['area_m2'] for e in me], dtype=float)
        self.m_normal = np.array([e['normal_local'] for e in me], dtype=float)
        self.m_chord_dir = np.array([e['chord_dir_local'] for e in me], dtype=float)
        self.m_le = np.array([e['le_local_m'] for e in me], dtype=float)
        self.m_te = np.array([e['te_local_m'] for e in me], dtype=float)
        self.m_mid = 0.5 * (self.m_le + self.m_te)
        self.w_chord_len = np.linalg.norm(self.w_te - self.w_le, axis=1)
        self.m_chord_len = np.linalg.norm(self.m_te - self.m_le, axis=1)
        self.w_ones = np.ones(len(self.w_area), dtype=float)
        self.w_arm_masks = [self.w_arm_id == k for k in range(4)]
        self.m_fin_masks = [self.m_fin_idx == j for j in range(4)]
        self._q_work = np.zeros(model.nv, dtype=float)
        self._q_single = np.zeros(model.nv, dtype=float)

    @staticmethod
    def _strip_forces(u_w, n_w, c_w, le_w, te_w, area, q_scale, rho, mu, chord_len, sec_cfg):
        """Vectorized nonlinear pre/post-stall lift, drag, and dynamic 25%->50% CP for N strips."""
        v_tot = np.linalg.norm(u_w, axis=1)
        u_c = (u_w * c_w).sum(axis=1)
        u_n = (u_w * n_w).sum(axis=1)
        v_perp = np.hypot(u_c, u_n)

        active = v_tot > 1e-10
        safe_vtot = np.where(active, v_tot, 1.0)
        safe_vperp = np.where(v_perp > 1e-10, v_perp, 1.0)

        alpha = np.arctan2(u_n, u_c)
        alpha_abs = np.abs(alpha)
        alpha_s = np.radians(sec_cfg['stall_angle_deg'])
        sharp = float(sec_cfg['stall_sharpness'])

        # Smooth stall separation factor w_sep in [0, 1]: ~0 in attached small-AoA flow, ~1 post-stall & reverse flow
        exponent = np.clip(sharp * (alpha_abs - alpha_s), -40.0, 40.0)
        exponent_0 = np.clip(-sharp * alpha_s, -40.0, 40.0)
        sig_raw = 1.0 / (1.0 + np.exp(-exponent))
        sig_0 = 1.0 / (1.0 + np.exp(-exponent_0))
        w_sep = np.clip((sig_raw - sig_0) / max(1.0 - sig_0, 1e-9), 0.0, 1.0)
        w_sep = np.where(u_c < 0.0, 1.0, w_sep)

        sin_a = u_n / safe_vperp
        cos_a = u_c / safe_vperp
        sin_cos = sin_a * cos_a

        cl_att = sec_cfg['cl_alpha_per_rad'] * sin_cos
        k_ind = 1.0 / (np.pi * sec_cfg['oswald_efficiency'] * sec_cfg['aspect_ratio'])
        cd_att = sec_cfg['cd0'] + k_ind * (cl_att * cl_att)

        cl_sep = sec_cfg['cd90'] * sin_cos
        cd_sep = sec_cfg['cd0'] * (cos_a * cos_a) + sec_cfg['cd90'] * (sin_a * sin_a)

        cl = (1.0 - w_sep) * cl_att + w_sep * cl_sep
        cd = (1.0 - w_sep) * cd_att + w_sep * cd_sep

        # Dynamic pressure modulated by wake factor q_scale
        q_perp = 0.5 * rho * q_scale * (v_perp * v_perp)
        q_tot = 0.5 * rho * q_scale * (v_tot * v_tot)

        # Unit drag vector (+u_hat, strictly opposing surface motion relative to air)
        u_hat = u_w / safe_vtot[:, None]
        # Unit lift vector in (c, n) section plane, strictly orthogonal to 3D relative velocity u_w!
        l_hat = (u_c[:, None] * n_w - u_n[:, None] * c_w) / safe_vperp[:, None]
        l_hat = np.where((v_perp > 1e-10)[:, None], l_hat, 0.0)

        # Low-Re laminar/Stokes viscous shear term so pure viscosity (rho=0, mu>0) remains physical
        f_visc = (2.0 * mu * area / np.maximum(chord_len, 1e-3))[:, None] * u_w

        f_lift = (q_perp * area * cl)[:, None] * l_hat
        f_drag = (q_tot * area * cd)[:, None] * u_hat + f_visc
        f_total = np.where(active[:, None], f_lift + f_drag, 0.0)

        cp_frac = (1.0 - w_sep) * sec_cfg['cp_attached_fraction'] + w_sep * sec_cfg['cp_stalled_fraction']
        r_cp = le_w + cp_frac[:, None] * (te_w - le_w)
        return f_total, r_cp, alpha, w_sep, cp_frac

    def evaluate(self, model, data, apply_passive=False, apply_applied=False):
        rho = float(model.opt.density)
        mu = float(model.opt.viscosity)
        if rho <= 0.0 and mu <= 0.0:
            if apply_passive:
                return None
            return dict(
                total_force_world_N=[0.0, 0.0, 0.0],
                total_torque_base_world_Nm=[0.0, 0.0, 0.0],
                lift_N=0.0, drag_N=0.0, lift_to_drag=0.0,
                fin_wake_factors=[1.0, 1.0, 1.0, 1.0],
                fin_mean_alpha_deg=[0.0, 0.0, 0.0, 0.0],
                fin_stall_fractions=[0.0, 0.0, 0.0, 0.0],
                fin_cp_fractions=[0.25, 0.25, 0.25, 0.25],
                fin_hinge_torque_Nm=[0.0, 0.0, 0.0, 0.0],
            )

        wind_w = np.asarray(model.opt.wind, dtype=float)
        sub_com = data.subtree_com[self.root_id]

        # Base link kinematics
        x_base = data.xpos[self.base_id]
        R_base = data.xmat[self.base_id].reshape(3, 3)
        omega_base_w = data.cvel[self.base_id, 0:3]
        v_root_w = data.cvel[self.base_id, 3:6]

        # ---------------- 1. Fuselage 8 outer-hull axial segments ----------------
        f_pos_w = x_base + self.f_center @ R_base.T
        f_vel_w = v_root_w + _cross3(omega_base_w, f_pos_w - sub_com)
        u_f_w = wind_w - f_vel_w
        u_f_b = u_f_w @ R_base  # in base_link frame (nose=-Z, tail=+Z)
        vf_tot = np.linalg.norm(u_f_b, axis=1)
        f_active = vf_tot > 1e-10
        safe_vf = np.where(f_active, vf_tot, 1.0)

        fuse_cfg = self.cfg['fuselage']
        # Reynolds-blended turbulent/laminar skin friction + axial form drag + crossflow pressure drag
        re_L = rho * safe_vf * self.f_len / max(mu, 1e-12) if mu > 0.0 else np.zeros_like(safe_vf)
        cf_turb = np.where(re_L > 1.0, 0.074 / np.power(np.maximum(re_L, 100.0), 0.2), 0.0)
        cf_lam = np.where(re_L > 1e-6, 1.328 / np.sqrt(np.maximum(re_L, 1.0)), 0.0)
        cf = fuse_cfg['skin_friction_scale'] * np.maximum(cf_turb, np.minimum(cf_lam, 0.15))

        q_f = 0.5 * rho * (vf_tot * vf_tot)
        # Distributed axial form drag along local flow + wetted skin friction along local flow
        f_skin_b = (0.5 * rho * vf_tot * cf * self.f_area_wet)[:, None] * u_f_b + (2.0 * mu * self.f_area_wet / self.f_len)[:, None] * u_f_b
        f_form_z = (0.5 * rho * (self.f_sref / len(self.f_area_wet)) * fuse_cfg['cd_axial_form']) * np.abs(u_f_b[:, 2]) * u_f_b[:, 2]
        f_cross_x = 0.5 * rho * fuse_cfg['cd_crossflow'] * self.f_area_x * np.hypot(u_f_b[:, 0], u_f_b[:, 1]) * u_f_b[:, 0]
        f_cross_y = 0.5 * rho * fuse_cfg['cd_crossflow'] * self.f_area_y * np.hypot(u_f_b[:, 0], u_f_b[:, 1]) * u_f_b[:, 1]
        f_hull_b = f_skin_b + np.column_stack((f_cross_x, f_cross_y, f_form_z))
        f_hull_w = np.where(f_active[:, None], f_hull_b @ R_base.T, 0.0)

        # Axial spin skin-friction roll damping torque around base_link Z
        omega_base_b = R_base.T @ omega_base_w
        v_mean = float(np.mean(vf_tot))
        S_wet_tot = float(np.sum(self.f_area_wet))
        tau_roll_z = -(
            0.5 * rho * v_mean * fuse_cfg['roll_skin_damping'] * S_wet_tot * (self.f_mean_radius ** 2)
            + 2.0 * mu * S_wet_tot * self.f_mean_radius
        ) * float(omega_base_b[2])
        tau_base_extra_w = R_base @ np.array([0.0, 0.0, tau_roll_z], dtype=float)

        # ---------------- 2. Fixed swept X-wing 12 strips ----------------
        w_mid_w = x_base + self.w_mid @ R_base.T
        w_vel_w = v_root_w + _cross3(omega_base_w, w_mid_w - sub_com)
        u_w_w = wind_w - w_vel_w
        n_w_w = self.w_normal @ R_base.T
        c_w_w = self.w_chord_dir @ R_base.T
        le_w_w = x_base + self.w_le @ R_base.T
        te_w_w = x_base + self.w_te @ R_base.T

        f_wing_w, r_wing_cp_w, alpha_wing, _, _ = self._strip_forces(
            u_w_w, n_w_w, c_w_w, le_w_w, te_w_w,
            self.w_area, self.w_ones, rho, mu, self.w_chord_len, self.cfg['fixed_wing']
        )

        # Area-weighted mean incidence per X-wing arm for forewing downwash onto trailing-edge flaps
        arm_alpha = np.zeros(4, dtype=float)
        for arm_id, mask in enumerate(self.w_arm_masks):
            arm_alpha[arm_id] = float(np.sum(alpha_wing[mask] * self.w_area[mask]) / np.sum(self.w_area[mask]))

        # Accumulate total wrench on base_link at x_base
        F_base_w = f_hull_w.sum(axis=0) + f_wing_w.sum(axis=0)
        tau_base_w = (
            tau_base_extra_w
            + _cross3(f_pos_w - x_base, f_hull_w).sum(axis=0)
            + _cross3(r_wing_cp_w - x_base, f_wing_w).sum(axis=0)
        )

        # ---------------- 3. Moving X-tail flap 12 strips (with wake shadowing & downwash) ----------------
        fin_xpos = data.xpos[self.fin_body_ids]                       # (4, 3)
        fin_xmat = data.xmat[self.fin_body_ids].reshape(4, 3, 3)      # (4, 3, 3)
        fin_omega = data.cvel[self.fin_body_ids, 0:3]                 # (4, 3)
        fin_vroot = data.cvel[self.fin_body_ids, 3:6]                 # (4, 3)

        R_strips = fin_xmat[self.m_fin_idx]                           # (12, 3, 3)
        x_strips_body = fin_xpos[self.m_fin_idx]                      # (12, 3)

        m_mid_w = x_strips_body + (R_strips @ self.m_mid[:, :, None])[..., 0]
        m_le_w = x_strips_body + (R_strips @ self.m_le[:, :, None])[..., 0]
        m_te_w = x_strips_body + (R_strips @ self.m_te[:, :, None])[..., 0]
        n_m_w = (R_strips @ self.m_normal[:, :, None])[..., 0]
        c_m_w = (R_strips @ self.m_chord_dir[:, :, None])[..., 0]
        m_vel_w = fin_vroot[self.m_fin_idx] + _cross3(fin_omega[self.m_fin_idx], m_mid_w - sub_com)
        u_m_w = wind_w - m_vel_w

        inter = self.cfg['interaction']
        # Fuselage wake shadowing on tail strips
        v_base_origin_w = v_root_w + _cross3(omega_base_w, x_base - sub_com)
        u_base_b = R_base.T @ (wind_w - v_base_origin_w)
        v_base_norm = float(np.linalg.norm(u_base_b))
        eta_wake = np.ones(len(self.m_area), dtype=float)
        fwd_gate = 0.0
        if v_base_norm > 1e-6:
            u_hat_b = u_base_b / v_base_norm
            # Wake & downwash only stream onto tail when flow has nose-to-tail (+Z_base) component
            fwd_gate = float(np.clip((u_hat_b[2] - 0.15) / 0.50, 0.0, 1.0))
            if inter['wake_shadowing_enabled'] and fwd_gate > 0.0:
                p0_b = np.array([0.0, 0.0, inter['wake_origin_z_m']], dtype=float)
                m_mid_b = (m_mid_w - x_base) @ R_base
                delta_b = m_mid_b - p0_b
                tau = delta_b @ u_hat_b
                perp_b = delta_b - tau[:, None] * u_hat_b
                d_wake = np.linalg.norm(perp_b, axis=1)
                # Baseline radial distance at 0 AoA (u_hat_b = [0,0,1]) so symmetric axial flight has eta = 1.0
                d_ref = np.hypot(m_mid_b[:, 0], m_mid_b[:, 1])
                r_w = inter['wake_radius_m']
                g_cur = np.exp(-0.5 * (d_wake / r_w) ** 2)
                g_ref = np.exp(-0.5 * (d_ref / r_w) ** 2)
                deficit = inter['wake_max_deficit'] * fwd_gate * np.maximum(0.0, g_cur - g_ref) / np.maximum(1.0 - g_ref, 1e-6)
                eta_wake = np.clip(1.0 - deficit, 1.0 - inter['wake_max_deficit'], 1.0)

        # Upstream fixed X-wing downwash reduces transverse crossflow component normal to the upstream wing plane
        if inter['forewing_downwash_factor'] > 0.0 and fwd_gate > 0.0:
            eps = inter['forewing_downwash_factor'] * fwd_gate * arm_alpha[self.m_up_arm]  # (12,)
            arm_n_w = (self.arm_normals_base @ R_base.T)[self.m_up_arm]                     # (12, 3)
            z_base_w = R_base[:, 2]                                                        # (3,)
            u_z_comp = u_m_w @ z_base_w                                                    # (12,)
            # Induced downwash velocity delta_u = -u_z * tan(eps) * arm_n_w (rotates flow toward wing plane)
            u_m_w = u_m_w - (np.maximum(u_z_comp, 0.0) * np.tan(eps))[:, None] * arm_n_w

        f_fin_w, r_fin_cp_w, alpha_fin, w_sep_fin, cp_frac_fin = self._strip_forces(
            u_m_w, n_m_w, c_m_w, m_le_w, m_te_w,
            self.m_area, eta_wake, rho, mu, self.m_chord_len, self.cfg['moving_fin']
        )

        hinge_load = bool(self.cfg['moving_fin']['hinge_load_enabled'])
        qfrc_aero = self._q_work
        qfrc_aero.fill(0.0)
        if not hinge_load:
            F_base_w = F_base_w + f_fin_w.sum(axis=0)
            tau_base_w = tau_base_w + _cross3(r_fin_cp_w - x_base, f_fin_w).sum(axis=0)

        mujoco.mj_applyFT(model, data, F_base_w, tau_base_w, x_base, self.base_id, qfrc_aero)

        fast_only = apply_passive or apply_applied
        fin_hinge_torques = [0.0, 0.0, 0.0, 0.0]
        q_single = self._q_single
        for j, mask in enumerate(self.m_fin_masks):
            Fj = f_fin_w[mask].sum(axis=0)
            xj = fin_xpos[j]
            tau_j = _cross3(r_fin_cp_w[mask] - xj, f_fin_w[mask]).sum(axis=0)
            if hinge_load:
                if fast_only:
                    mujoco.mj_applyFT(model, data, Fj, tau_j, xj, int(self.fin_body_ids[j]), qfrc_aero)
                else:
                    q_single.fill(0.0)
                    mujoco.mj_applyFT(model, data, Fj, tau_j, xj, int(self.fin_body_ids[j]), q_single)
                    qfrc_aero += q_single
                    fin_hinge_torques[j] = float(q_single[self.fin_dof_ids[j]])
            elif not fast_only:
                axis_w = data.xaxis[self.fin_joint_ids[j]]
                fin_hinge_torques[j] = float(axis_w @ tau_j)

        if apply_passive:
            data.qfrc_passive[:] += qfrc_aero
            return None
        if apply_applied:
            data.qfrc_applied[:] = qfrc_aero
            return None

        F_tot_w = F_base_w + (np.sum(f_fin_w, axis=0) if hinge_load else np.zeros(3))
        tau_tot_base_w = tau_base_w + (
            np.sum(np.cross(r_fin_cp_w - x_base, f_fin_w), axis=0) if hinge_load else np.zeros(3)
        )
        # Decompose total aerodynamic force into Drag (along air velocity) and Lift (perpendicular to air velocity)
        u_ship_w = wind_w - v_base_origin_w
        u_ship_norm = float(np.linalg.norm(u_ship_w))
        if u_ship_norm > 1e-8:
            u_ship_hat = u_ship_w / u_ship_norm
            drag_N = float(F_tot_w @ u_ship_hat)
            lift_vec = F_tot_w - drag_N * u_ship_hat
            lift_N = float(np.linalg.norm(lift_vec))
        else:
            drag_N = 0.0
            lift_N = 0.0

        fin_wake = []
        fin_alpha_deg = []
        fin_stall = []
        fin_cp = []
        for j in range(4):
            mask = self.m_fin_idx == j
            weights = self.m_area[mask]
            w_sum = float(np.sum(weights))
            fin_wake.append(float(np.sum(eta_wake[mask] * weights) / w_sum))
            fin_alpha_deg.append(float(np.degrees(np.sum(alpha_fin[mask] * weights) / w_sum)))
            fin_stall.append(float(np.sum(w_sep_fin[mask] * weights) / w_sum))
            fin_cp.append(float(np.sum(cp_frac_fin[mask] * weights) / w_sum))

        return dict(
            qfrc_aero=qfrc_aero.tolist(),
            total_force_world_N=F_tot_w.tolist(),
            total_torque_base_world_Nm=tau_tot_base_w.tolist(),
            lift_N=lift_N,
            drag_N=drag_N,
            lift_to_drag=float(lift_N / drag_N) if abs(drag_N) > 1e-9 else 0.0,
            fin_wake_factors=fin_wake,
            fin_mean_alpha_deg=fin_alpha_deg,
            fin_stall_fractions=fin_stall,
            fin_cp_fractions=fin_cp,
            fin_hinge_torque_Nm=fin_hinge_torques,
        )


_SOLVER_CACHE = {}
_MAX_CACHE = 32


def _get_solver(model):
    ntext = model.ntext
    if ntext == 0:
        return None
    key = (int(model.body_mass.ctypes.data), int(model.jnt_axis.ctypes.data), ntext, int(model.text_size[ntext - 1]))
    if key in _SOLVER_CACHE:
        return _SOLVER_CACHE[key]
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, CUSTOM_TEXT_NAME)
    if tid < 0:
        if len(_SOLVER_CACHE) >= _MAX_CACHE:
            _SOLVER_CACHE.clear()
        _SOLVER_CACHE[key] = None
        return None
    adr = int(model.text_adr[tid])
    size = int(model.text_size[tid])
    raw = bytes(model.text_data[adr:adr + size]).rstrip(b'\x00').decode('utf-8')
    solver = PanelStripSolver(model, json.loads(raw))
    if len(_SOLVER_CACHE) >= _MAX_CACHE:
        _SOLVER_CACHE.clear()
    _SOLVER_CACHE[key] = solver
    return solver


_ORIG_FROM_XML_STRING = mujoco.MjModel.from_xml_string
_ORIG_FROM_XML_PATH = mujoco.MjModel.from_xml_path
_ORIG_FROM_BINARY_PATH = getattr(mujoco.MjModel, 'from_binary_path', None)
_HOOK_INSTALLED = False


def _passive_callback(model, data):
    solver = _get_solver(model)
    if solver is not None:
        solver.evaluate(model, data, apply_passive=True)


def _wrap_compiler(fn):
    def _wrapped(*args, **kwargs):
        # MuJoCo's C XML compiler runs mj_setConst -> mj_forward on an unwrapped C mjModel*
        # before the Python MjModel wrapper exists; suspend callback during compilation.
        mujoco.set_mjcb_control(None)
        try:
            return fn(*args, **kwargs)
        finally:
            mujoco.set_mjcb_control(_passive_callback)
    return staticmethod(_wrapped)


def ensure_passive_callback():
    """Ensure the MuJoCo single-pass aerodynamic hook and safe compiler guards are active."""
    global _HOOK_INSTALLED
    if not _HOOK_INSTALLED:
        mujoco.MjModel.from_xml_string = _wrap_compiler(_ORIG_FROM_XML_STRING)
        mujoco.MjModel.from_xml_path = _wrap_compiler(_ORIG_FROM_XML_PATH)
        if _ORIG_FROM_BINARY_PATH is not None:
            mujoco.MjModel.from_binary_path = _wrap_compiler(_ORIG_FROM_BINARY_PATH)
        _HOOK_INSTALLED = True
    mujoco.set_mjcb_passive(None)
    mujoco.set_mjcb_control(_passive_callback)


ensure_passive_callback()


def disable_passive_callback():
    """Disable global MuJoCo C callbacks (required before mujoco.viewer.launch_passive)."""
    mujoco.set_mjcb_passive(None)
    mujoco.set_mjcb_control(None)


def apply_aerodynamics(model, data):
    """Explicitly compute and write panel_strip aerodynamic forces into data.qfrc_applied (viewer-safe fast path)."""
    solver = _get_solver(model)
    if solver is None:
        return
    solver.evaluate(model, data, apply_passive=False, apply_applied=True)


def evaluate_aerodynamics(model, data):
    """Return detailed nonlinear aerodynamic telemetry for the current (model, data) state, or None if not panel_strip."""
    solver = _get_solver(model)
    if solver is None:
        return None
    return solver.evaluate(model, data, apply_passive=False)


def configure(xml, config):
    ensure_passive_callback()
    c = copy.deepcopy(config)
    model_type = c.get('model_type', 'ellipsoid')
    m = mujoco.MjModel.from_xml_string(xml)
    root = ET.fromstring(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    base_rotation = d.xmat[m.body('base_link').id].reshape(3, 3)

    option = root.find('option')
    if option is None:
        option = ET.SubElement(root, 'option')
    fmt = lambda v: ' '.join(f'{x:.10g}' for x in v)
    option.set('density', str(c['air_density_kg_m3']))
    option.set('viscosity', str(c['dynamic_viscosity_Pa_s']))
    option.set('wind', fmt(c['wind_world_m_s']))
    option.set('integrator', 'implicitfast')

    if model_type == 'ellipsoid':
        proxies = []

        def proxy(body, name, center, axes, quat=(1, 0, 0, 0), source='engineering approximation'):
            node = root.find(f".//body[@name='{body}']")
            ET.SubElement(
                node, 'geom', name=name, type='ellipsoid', pos=fmt(center), size=fmt(axes), quat=fmt(quat),
                mass='0', contype='0', conaffinity='0', group='5', rgba='0 0 0 0',
                fluidshape='ellipsoid', fluidcoef=fmt(c['fluidcoef']),
            )
            proxies.append(dict(
                name=name, body=body, center_body_m=np.asarray(center).tolist(),
                half_axes_m=np.asarray(axes).tolist(), quat_body_wxyz=np.asarray(quat).tolist(), source=source,
            ))

        proxy('base_link', 'air_fuselage', c['fuselage_center_m'], c['fuselage_half_axes_m'])
        proxy('base_link', 'air_fixed_tail_x', c['fixed_tail_center_m'], c['fixed_tail_half_axes_m'])
        axes = np.array(c['fixed_tail_half_axes_m'])[[1, 0, 2]]
        proxy('base_link', 'air_fixed_tail_y', c['fixed_tail_center_m'], axes)
        neutral = []
        cant = []
        for name in FINS:
            b = m.body(name).id
            g = next(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g])
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            R = np.empty(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            v = v @ R.reshape(3, 3).T + m.geom_pos[g]
            _, basis = np.linalg.eigh(np.cov(v.T))
            if np.linalg.det(basis) < 0:
                basis[:, 0] *= -1
            local = v @ basis
            lo, hi = local.min(0), local.max(0)
            center = basis @ ((lo + hi) / 2)
            p_axes = (hi - lo) / 2
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, basis.ravel())
            proxy(
                name, 'air_' + name, center, p_axes, quat,
                source='PCA oriented bounding ellipsoid of existing CAD collision mesh; not measured aerodynamic center',
            )
            longitudinal = d.xmat[b].reshape(3, 3).T @ base_rotation[:, 2]
            axis = m.jnt_axis[m.joint(name + '_joint').id]
            n_deg, c_deg = _solve_hinge_flow_neutral(longitudinal, axis, basis[:, 0])
            neutral.append(n_deg)
            cant.append(c_deg)

        offsets = np.asarray(c.get('fin_neutral_offsets_deg', [0] * 4), dtype=float)
        c['resolved_fin_neutral_deg'] = (
            (np.asarray(neutral) if c.get('fin_neutral_mode', 'cad_zero') == 'flow_aligned' else np.zeros(4)) + offsets
        ).tolist()
        return (ET.tostring(root, encoding='unicode') if c['enabled'] else xml), dict(
            model_type='ellipsoid',
            config=c,
            proxies=proxies if c['enabled'] else [],
            elements=[],
            cad_zero_proxy_cant_deg=cant,
            computed_flow_neutral_joint_deg=neutral,
            neutral_source='Geometric alignment of fitted proxy normals; not measured servo trim.',
        )

    # ---------------- panel_strip mode (CAD outer hull + clipped X-wings + clipped flaps) ----------------
    extracted = _extract_panel_strip_geometry(m, d, c['panel_strip'])
    neutral = extracted['neutrals_deg']
    cant = extracted['cad_zero_cants_deg']
    offsets = np.asarray(c.get('fin_neutral_offsets_deg', [0] * 4), dtype=float)
    c['resolved_fin_neutral_deg'] = (
        (np.asarray(neutral) if c.get('fin_neutral_mode', 'cad_zero') == 'flow_aligned' else np.zeros(4)) + offsets
    ).tolist()

    # Attach non-fluid, invisible camber-plane reference markers on air_link_00x for neutral inspection compatibility
    markers = extracted['fin_markers']
    for mk in markers:
        node = root.find(f".//body[@name='{mk['body']}']")
        ET.SubElement(
            node, 'geom', name=mk['name'], type='ellipsoid',
            pos=fmt(mk['center_body_m']), size=fmt(mk['half_axes_m']), quat=fmt(mk['quat_body_wxyz']),
            mass='0', contype='0', conaffinity='0', group='5', rgba='0 0 0 0',
        )

    payload = dict(
        schema='aero_panel_strip_v1',
        panel_strip=c['panel_strip'],
        summary=extracted['summary'],
        fuselage_elements=extracted['fuselage_elements'],
        wing_elements=extracted['wing_elements'],
        fin_elements=extracted['fin_elements'],
    )
    custom = root.find('custom')
    if custom is None:
        custom = ET.SubElement(root, 'custom')
    for existing in list(custom.findall('text')):
        if existing.get('name') == CUSTOM_TEXT_NAME:
            custom.remove(existing)
    ET.SubElement(custom, 'text', name=CUSTOM_TEXT_NAME, data=json.dumps(payload, separators=(',', ':')))

    elements = extracted['fuselage_elements'] + extracted['wing_elements'] + extracted['fin_elements']
    return (ET.tostring(root, encoding='unicode') if c['enabled'] else xml), dict(
        model_type='panel_strip',
        config=c,
        proxies=markers if c['enabled'] else [],
        elements=elements if c['enabled'] else [],
        summary=extracted['summary'],
        cad_zero_proxy_cant_deg=cant,
        computed_flow_neutral_joint_deg=neutral,
        neutral_source='Geometric alignment of exact CAD area-weighted flap camber normals; not measured servo trim.',
    )


def fin_commands(config, time_s):
    values = np.radians(config['fin_angles_deg']).copy()
    demo = config['demo']
    if demo['enabled'] and demo['start_s'] <= time_s < demo['end_s']:
        values[demo['fin_index']] = np.radians(demo['angle_deg'])
    if config.get('fin_neutral_mode') == 'flow_aligned' and 'resolved_fin_neutral_deg' not in config:
        raise ValueError('configure air model before using flow-aligned commands')
    return values + np.radians(config.get('resolved_fin_neutral_deg', [0] * 4))


def initialize_fins(model, data, config):
    """Start in the specified trim pose, without a hidden servo start-up impulse."""
    commands = fin_commands(config, 0.)
    for name, value in zip(FINS, commands):
        joint = model.joint(name + '_joint').id
        if not model.jnt_range[joint, 0] <= value <= model.jnt_range[joint, 1]:
            raise ValueError('fin trim exceeds ' + name + ' limits')
        data.qpos[model.jnt_qposadr[joint]] = value
        data.ctrl[model.actuator(name + '_joint_position').id] = value


def flight_angles(model, data):
    base_id = model.body('base_link').id
    R_base = data.xmat[base_id].reshape(3, 3)
    nose = -R_base[:, 2]
    dof = model.jnt_dofadr[model.joint('trial_free').id]
    v_world = data.qvel[dof:dof + 3]
    speed = float(np.linalg.norm(v_world))

    # Relative air velocity in body frame (nose is -Z_body, so forward relative airflow moves toward +Z_body)
    v_air_rel_world = v_world - np.asarray(model.opt.wind, dtype=float)
    airspeed = float(np.linalg.norm(v_air_rel_world))
    if airspeed > 1e-6:
        v_body = R_base.T @ v_air_rel_world  # ship velocity relative to air in base_link frame
        # Ship nose is -Z_body: forward airspeed component is u_fwd = -v_body[2], vertical body component is v_body[1], side is v_body[0]
        u_fwd = float(-v_body[2])
        # Pitch nose-up relative to air -> ship moves downward in body frame (v_body[1] < 0, oncoming air moves toward +Y_body) -> AoA > 0
        aoa_deg = float(np.degrees(np.arctan2(-v_body[1], u_fwd)))
        sideslip_deg = float(np.degrees(np.arcsin(np.clip(v_body[0] / airspeed, -1.0, 1.0))))
    else:
        aoa_deg = None
        sideslip_deg = None

    return dict(
        roll_rate_nose_deg_s=float(-np.degrees(data.qvel[dof + 5])),
        nose_elevation_deg=float(np.degrees(np.arcsin(np.clip(nose[2], -1, 1)))),
        velocity_elevation_deg=float(np.degrees(np.arctan2(v_world[2], np.hypot(v_world[0], v_world[1])))),
        nose_velocity_angle_deg=float(np.degrees(np.arccos(np.clip(nose @ v_world / speed, -1, 1)))) if speed > 1e-6 else None,
        airspeed_m_s=airspeed,
        angle_of_attack_deg=aoa_deg,
        sideslip_deg=sideslip_deg,
    )
