"""Menu routing + CAD-aero provenance/independence. No training or checkpoint IO."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from pathlib import Path
import argparse,hashlib,json,os,sys,tempfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));OUT=ROOT/'runs/warp_menu'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,v):(OUT/name).write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8')

def menu_test():
    import tkinter as tk
    import warp_acceptance_panel as menu
    captured=[];failures=[];dialogs=[]
    class FakeProcess:
        pid=12345
        def __init__(self):self.code=None
        def poll(self):return self.code
    def launch(cmd,**kw):captured.append((cmd,kw));return FakeProcess()
    with tempfile.TemporaryDirectory(dir=OUT) as td,patch.object(menu.subprocess,'Popen',side_effect=launch),patch.object(menu.messagebox,'showerror',side_effect=lambda *a,**kw:failures.append(a)),patch.object(menu.messagebox,'showinfo',side_effect=lambda *a,**kw:dialogs.append(a)):
        root=tk.Tk();root.withdraw();panel=menu.AcceptancePanel(root,run_root=Path(td))
        root.update_idletasks()
        assert panel.var_mode.get()==next(iter(menu.VIEW_MODES)) and not captured
        assert root.title().isascii() and panel.menu_bar.index('end')==4
        modes={}
        for mode in menu.VIEW_MODES:
            panel.start_simulation(mode);cmd=captured[-1][0];modes[mode]=cmd
            assert '--viewer' in cmd and '--seed' in cmd and cmd[cmd.index('--seed')+1]=='42'
            assert all(k not in cmd for k in ['--no-aero','--no-rail','--no-domain-randomization'])
            assert ('--collision-view' in cmd)==('collision-view' in ' '.join(menu.VIEW_MODES[mode]))
        panel.var_fixed.set(False);panel.var_seed.set('not-an-int');panel.start_simulation(next(iter(menu.VIEW_MODES)))
        assert '--seed' not in captured[-1][0]
        panel.var_fixed.set(True)
        count=len(captured);panel.start_simulation();assert len(captured)==count and failures
        panel.var_seed.set('42')
        for _,script,args in menu.TOOLS[:3]:panel.open_tool(script,args)
        panel.start_checks()
        assert all(Path(cmd[2]).name not in ('train_rl_gpu.py','train_rl.py') for cmd,_ in captured)
        count=len(captured)
        try:panel.open_tool('train_rl_gpu.py',[])
        except ValueError:pass
        else:raise AssertionError('direct trainer allowed')
        assert count==len(captured)
        panel.show_model_help();panel.show_controls();assert len(dialogs)==2
        assert '惯性等效盒' in menu.MODEL_HELP and '不是CFD' in menu.MODEL_HELP
        panel.jobs[0]['process'].code=0;panel.jobs[1]['process'].code=1
        root.after_cancel(panel._after);panel._poll_children()
        assert panel.jobs[0]['reported'] and panel.jobs[1]['reported'] and '退出码 1' in panel.events.get('1.0','end')
        root.destroy();assert panel._after is None
    dump('menu_check.json',dict(status='passed',menu_groups=5,display_modes=modes,no_auto_launch=True,
         seed_validation=True,logs_and_exit_status=True,no_direct_training_entry=True,help_explains_approximations=True,
         note='GUI callbacks use intercepted Popen; no trainer/simulation child was started by this test'))

def aero_test():
    import numpy as np,torch,mujoco
    from gpu_dart_env import GpuDartVecEnv,_quat_to_mat_t
    from ship_launch_trial import release_scene
    from flight_aerodynamics import settings,configure,_get_solver
    from simulation_randomization import settings as random_settings
    # Fresh original-CAD extraction, before any Warp collision replacement.
    xml,_,_=release_scene(42,randomization=random_settings())
    xml,meta=configure(xml,settings());cad=mujoco.MjModel.from_xml_string(xml);solver=_get_solver(cad)
    e=GpuDartVecEnv(num_envs=1,device='cuda',backend='warp',use_rail=False,
                     domain_randomization=False,curriculum_level=1.,seed=42)
    fields=['f_center','f_area_x','f_area_y','f_area_wet','w_area','w_normal','w_chord_dir','w_le','w_te',
            'w_chord_len','m_area','m_normal','m_chord_dir','m_le','m_te','m_chord_len']
    errors={}
    for key in fields:
        raw=np.asarray(getattr(solver,key),dtype=np.float32);gpu=getattr(e,key).cpu().numpy()
        errors[key]=float(np.max(np.abs(raw-gpu)));np.testing.assert_array_equal(raw,gpu)
    assert [len(e.f_center),len(e.w_area),len(e.m_area)]==[8,12,12]
    R=_quat_to_mat_t(e.q_bw);xb=e.x_com-torch.bmm(R,e.c_tot[:,:,None]).squeeze(-1)
    velocity=torch.tensor([[4.,12.,-3.]],device='cuda');omega=torch.tensor([[.2,-.3,.4]],device='cuda')
    omega_w=torch.bmm(R,omega[:,:,None]).squeeze(-1);wind=e._wind_at(e.sim_time)
    fins=torch.tensor([[.05,-.05,.03,-.03]],device='cuda')
    def wrench():return e._compute_aero_wrench(xb,R,e.x_com,velocity,omega_w,omega,wind,fins)
    before=tuple(v.clone() for v in wrench())
    sizes=e._wp.to_torch(e._warp_model.geom_size);original=sizes.clone()
    try:
        # Alter the ACTUAL GPU contact-model primitive sizes, but hold state,
        # inertia, wind, fin angles and all aero coefficients fixed. No stepping.
        sizes.mul_(1.35)
        after=wrench()
        changes=[float((a-b).abs().max()) for a,b in zip(before,after)]
        assert changes==[0.,0.,0.] and float(before[0].norm())>0
    finally:sizes.copy_(original)
    result=dict(status='passed',source='fresh original CAD extraction before collision simplification',
        panel_counts=[8,12,12],geometry_fields_equal_to_CAD=errors,collision_geoms=e._warp_mjm.ngeom,
        gpu_collision_size_perturbation_factor=1.35,physics_steps_during_perturbation=0,
        force_torque_hinge_max_change=changes,force_N=before[0][0].tolist(),
        fixed_wing_planform_area_m2=float(e.w_area.sum()),moving_fin_planform_area_m2=float(e.m_area.sum()),
        additional_model='inertia-equivalent-box passive drag; not collision-proxy area',
        limitations='Fixed-state dependency test, not CFD accuracy, all-flight collision independence, or real-airframe validation',training_started=False)
    dump('aero_provenance.json',result);print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=['menu','aero']);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.case:({'menu':menu_test,'aero':aero_test}[a.case])();return
    import subprocess
    source=['warp_acceptance_panel.py','start_acceptance.sh','gpu_dart_env.py','flight_aerodynamics.py','warp_collision_model.py']
    state=dict(status='running',training_started=False,source_sha256={n:sha(ROOT/n) for n in source},steps=[])
    config={p.name:sha(p) for p in ROOT.glob('*.json')};dump('verification.json',state)
    try:
        for case in ['menu','aero']:
            cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--case',case];log=OUT/(case+'.log')
            with log.open('w') as out:r=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT)),stdout=out,stderr=subprocess.STDOUT,timeout=600)
            state['steps'].append(dict(command=cmd,exit_code=r.returncode,log=str(log)));dump('verification.json',state)
            if r.returncode:raise RuntimeError('failed '+case)
        assert all(sha(ROOT/n)==h for n,h in state['source_sha256'].items())
        assert all(sha(ROOT/n)==h for n,h in config.items())
        state.update(status='passed',production_configs_unchanged=True)
    except Exception as exc:state.update(status='failed',error=str(exc));raise
    finally:dump('verification.json',state)
    print('MENU / CAD AERO PROVENANCE / COLLISION-SEPARATION PASSED; NO TRAINING')
if __name__=='__main__':main()
