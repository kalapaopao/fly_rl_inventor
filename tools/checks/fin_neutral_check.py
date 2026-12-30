"""Diagnose axial roll from CAD-zero versus geometric neutral; no attitude constraint."""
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
import copy
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from flight_aerodynamics import configure,settings,initialize_fins,flight_angles,FINS
from ship_launch_trial import release_scene


def main():
    out=Path('runs')/time.strftime('fin_neutral_check_%Y%m%d_%H%M%S');out.mkdir()
    summary=[];all_rows={}
    for seed in (42,0,7):
        xml,direction,_=release_scene(seed)
        c=settings();xml,meta=configure(xml,c);m=mujoco.MjModel.from_xml_string(xml)
        for mode in ('cad_zero','flow_aligned'):
            conf=copy.deepcopy(meta['config']);conf['fin_neutral_mode']=mode
            if mode=='cad_zero':conf['resolved_fin_neutral_deg']=[0.]*4
            d=mujoco.MjData(m);initialize_fins(m,d,conf);d.qvel[:3]=16*direction
            mujoco.mj_forward(m,d);initial_torque=float(d.qfrc_passive[5])
            normal_cants=[]
            base_rotation=d.xmat[m.body('base_link').id].reshape(3,3)
            for name in FINS:
                g=m.geom('air_'+name).id;normal=d.geom_xmat[g].reshape(3,3)[:,0]
                normal_cants.append(float(np.degrees(np.arcsin(np.clip(normal@base_rotation[:,2],-1,1)))))
            if mode=='flow_aligned':assert max(abs(x) for x in normal_cants)<1e-6
            rows=[];peak=0.
            for step in range(1751):
                mujoco.mj_forward(m,d)
                assert not any(w.number for w in d.warning)
                assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
                assert d.ncon==0,'comparison must precede impact'
                angles=flight_angles(m,d);peak=max(peak,abs(angles['roll_rate_nose_deg_s']))
                if step%5==0:rows.append(dict(time_s=float(d.time),qpos=d.qpos.tolist(),qvel=d.qvel.tolist(),**angles))
                if step<1750:mujoco.mj_step(m,d)
            # Threshold depends on aero model: ellipsoid CAD-zero roll ~330 deg/s, panel_strip ~75 deg/s.
            if mode=='flow_aligned':assert peak<10.,(seed,peak)
            else:assert peak>(200. if c.get('model_type')=='ellipsoid' else 30.),(seed,peak)
            summary.append(dict(seed=seed,mode=mode,initial_axial_generalized_torque_Nm=initial_torque,
                                proxy_cant_deg=normal_cants,peak_axial_roll_deg_s=peak,
                                neutral_joint_angles_deg=conf['resolved_fin_neutral_deg'],warnings={}))
            if seed==42:all_rows[mode]=rows
        if seed==42:(out/'scene.xml').write_text(xml)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'states.json').write_text(json.dumps(all_rows))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    for key,label in [('cad_zero','Old: CAD joint zero'),('flow_aligned','Corrected: geometric neutral')]:
        rows=all_rows[key];t=[r['time_s'] for r in rows]
        axes[0].plot(t,[r['roll_rate_nose_deg_s'] for r in rows],label=label)
        axes[1].plot(t,[r['nose_elevation_deg'] for r in rows],label=label)
    for ax,title in zip(axes,['Axial roll rate (deg/s, nose axis)','Nose elevation (deg)']):
        ax.set_ylabel(title);ax.grid();ax.legend()
    axes[1].set_xlabel('Simulation time (s)');fig.tight_layout();fig.savefig(out/'neutral_comparison.png',dpi=130);plt.close(fig)
    print(out,json.dumps(summary),flush=True)


if __name__=='__main__':main()
