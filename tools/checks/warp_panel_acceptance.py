"""Warp panel/config/link acceptance. Never constructs PPO or updates weights."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse,copy,gc,hashlib,json,os,subprocess,sys,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/'runs/warp_panel_acceptance'
def dump(name,value):(OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def config_test():
    from simulation_randomization import settings,CONFIG
    from warp_link_settings import nominal_params,validate_warp_config,validate_params
    from link_monitor_panel import save_to_unified_config,PARAM_SPECS
    from initialization_editor import validate
    c=settings();validate(c);p=nominal_params(c)
    assert set(p)=={row[0] for row in PARAM_SPECS}
    p.update(camera_fps=60.,vision_tx_hz=25.,vision_delay_ms=24.,detect_load_ms=9.,servo_pwm_hz=100.,
             link_delay_ms=40.,link_jitter_ms=4.,drop_probability=.2,corrupt_probability=.1,
             watchdog_ms=300.,servo_rate_deg_s=250.,servo_lag_ms=35.,angle_limit_deg=20.)
    main_hash=digest(CONFIG)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        path=Path(td)/'settings.json';path.write_bytes(CONFIG.read_bytes())
        backup=save_to_unified_config(p,path)
        r=settings(path);validate(r)
        assert nominal_params(r)==p and not r['servo_link']['randomization_enabled']
        assert digest(backup)==main_hash
        for bad in [dict(p,link_delay_ms=float('nan')),dict(p,servo_pwm_hz=0),dict(p,angle_limit_deg=80)]:
            old=digest(path)
            try:save_to_unified_config(bad,path)
            except ValueError:pass
            else:raise AssertionError('invalid configuration accepted')
            assert digest(path)==old
    assert digest(CONFIG)==main_hash
    rejected=[]
    for field,val in [('noise_std_rgb',1),('fps_range',[50,80]),('interval_jitter_fraction',.1)]:
        q=copy.deepcopy(c);q['camera_randomization'][field]=val
        try:validate(q)
        except NotImplementedError:rejected.append(field)
        else:raise AssertionError('silent unsupported parameter '+field)
    for sec in ('body_dynamics','servo_link','aero_uncertainty','perception_and_contact'):
        q=copy.deepcopy(c);key=next(k for k,v in q[sec].items() if isinstance(v,dict) and 'range' in v)
        q[sec][key]['range']=[1000,-1000]
        try:validate(q)
        except ValueError:pass
        else:raise AssertionError('editor missed invalid domain range')
    dump('config.json',dict(status='passed',roundtrip_fields=list(p),unsupported_rejected=rejected,production_config_unchanged=True))

def link_test():
    import torch
    from gpu_dart_env import GpuDartVecEnv
    from dart_rl_env import build_fast_scene_bundle
    from simulation_randomization import settings
    from warp_link_bridge import WarpLinkBridge,atomic_json,apply_params
    from warp_link_settings import nominal_params
    from initialization_editor import validate
    # Fixed-value propagation through the shared factory into actual native Warp fields.
    c=settings();c['launch_rail']['enabled']=False;c['launch_speed']['distance_matched']=False
    c['launch_speed'].update(randomization_enabled=True,range_m_s=[12.,12.])
    c['attitude']['randomize_on_start']=False;c['attitude']['yaw']['center_deg']=4.
    for sec in ('body_dynamics','aero_uncertainty','launch_tip_off','perception_and_contact','servo_link'):
        c[sec]['randomization_enabled']=False
    c['body_dynamics']['mass_scale']['value']=1.1;c['body_dynamics']['com_offset_x_m']['value']=.001
    c['aero_uncertainty']['cl_alpha_scale']['value']=1.1
    c['launch_tip_off']['roll_rate_deg_s']['value']=7.
    c['perception_and_contact']['landing_plate_friction']['value']=.7
    c['perception_and_contact']['vision_pixel_jitter_px']['value']=1.5
    c['camera_randomization']['capture_fps']=60.
    validate(c)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td=Path(td);path=td/'config.json';path.write_text(json.dumps(c))
        bundle=build_fast_scene_bundle(use_rail=True,randomization_config_path=str(path))
        e=GpuDartVecEnv(num_envs=1,backend='warp',device='cuda',use_rail=True,
                       domain_randomization=True,curriculum_level=1.,scene_bundle=bundle,seed=71,max_flight_s=4.)
        assert not e.use_rail and not bool(e.rail_on.any())
        assert abs(float(e._warp_body_fields['body_mass'][0,e._warp_base_id])-e.m_base_0*1.1)<1e-6
        assert abs(float(e.c_base_cur[0,0])-float(e.c_base_0[0])-.001)<1e-7
        assert abs(float(e.aero_cl_scale[0])-1.1)<1e-6
        assert abs(float(e.tip_off_rad_s[0,2])-7*3.141592653589793/180)<1e-6
        assert abs(float(e.vis_jitter_px[0])-1.5)<1e-6
        assert abs(float(e._warp_geom_friction[0,e._warp_target_gid,0])-.7)<1e-6
        assert abs(float(e.v_com.norm(dim=-1)[0])-12.)<.02
        def reset_high():
            e.reset_all();e.x_com[:,2]=100.;e.v_com[:]=0.;e.omega_b[:]=0.
            e._warp_reset_ids(e.b_idx);e._mjw.forward(e._warp_model,e._warp_data);e._wp.synchronize()
        reset_high()
        bridge=WarpLinkBridge(e,td/'state.json',td/'override.json');p=nominal_params(c)
        initial_imu_local=float((e.imu_uplink_ms-e.cmd_delay_ms)[0])
        p.update(camera_fps=60.,detect_load_ms=9.,vision_tx_hz=25.,vision_delay_ms=24.,
                 link_delay_ms=40.,link_jitter_ms=4.,drop_probability=.2,corrupt_probability=.1,
                 watchdog_ms=300.,servo_pwm_hz=100.,servo_rate_deg_s=250.,servo_lag_ms=35.,angle_limit_deg=20.)
        atomic_json(bridge.override_path,dict(target_session=bridge.session_id,revision='case1',params=p))
        bridge.service(force=True);snap=json.loads(bridge.state_path.read_text())
        assert snap['applied_revision']=='case1'
        for key in p:assert abs(snap['config'][key]-p[key])<.001,(key,snap['config'][key],p[key])
        assert abs(float(e.imu_uplink_ms[0])-initial_imu_local-p['link_delay_ms'])<1e-5
        for lag in (0.,200.):
            apply_params(e,dict(p,servo_lag_ms=lag))
            assert abs(bridge.snapshot()['config']['servo_lag_ms']-lag)<.01
        apply_params(e,p)
        before=copy.deepcopy(snap['config'])
        atomic_json(bridge.override_path,dict(target_session=bridge.session_id,revision='bad',params=dict(p,servo_pwm_hz=0)))
        bridge.service(force=True);snap=bridge.snapshot()
        assert snap['error'] and snap['applied_revision']=='case1' and snap['config']==before
        atomic_json(bridge.override_path,dict(target_session='another-session',revision='foreign',params=p))
        bridge.service(force=True);assert bridge.applied_revision=='case1'
        # Compare clocks with real Warp integration, no policy/optimizer, free fall at altitude.
        timing=[]
        for fps,tx,pwm in [(50.,25.,100.),(100.,50.,400.)]:
            reset_high();bridge.reset_counters()
            p.update(camera_fps=fps,vision_tx_hz=tx,servo_pwm_hz=pwm,vision_delay_ms=0.,detect_load_ms=0.,
                     link_delay_ms=0.,link_jitter_ms=0.,drop_probability=0.,corrupt_probability=0.)
            apply_params(e,p)
            for _ in range(50):
                obs,r,d,info=e.step(torch.zeros((1,4),device='cuda'));assert not bool(d[0])
                assert all(bool(torch.isfinite(v).all()) for v in obs.values())
            snap=bridge.snapshot();counts=snap['counters']
            assert abs(counts['pwm']-pwm)<=2 and abs(counts['imu']-200)<=2,counts
            assert abs(counts['capture']-fps)<=2 and abs(counts['vision_delivered']-tx)<=2,counts
            assert counts['command_tx']==counts['command_rx']==50,counts
            timing.append(dict(fps=fps,tx_hz=tx,pwm_hz=pwm,observed=counts))
        # 40ms delay must not be clipped to the former 31ms ring capacity.
        reset_high();bridge.reset_counters();p.update(link_delay_ms=40.)
        apply_params(e,p)
        for _ in range(2):e.step(torch.ones((1,4),device='cuda')*.2)
        assert int(e.link_diagnostics['command_rx'][0])==0
        e.step(torch.ones((1,4),device='cuda')*.2);assert int(e.link_diagnostics['command_rx'][0])==1
        # Explicit fault injection beyond panel range: prove watchdog, not a lucky random drop.
        e.cmd_drop_prob[:]=1.;e.cmd_watchdog_ms[:]=20.
        for _ in range(3):e.step(torch.ones((1,4),device='cuda')*.2)
        assert bool((e.servo_cmd_deg==0).all()) and int(e.cmd_watchdog_trips[0])==1
        bridge.close()
        dump('link.json',dict(status='passed',hot_readback_fields=13,session_isolation=True,invalid_request_atomic=True,
             fixed_config_native_fields=True,delay_40ms_not_clipped=True,watchdog_neutral=True,timing=timing,
             note='Warp tensor timing, not byte-level firmware. All timing cases use real Warp integration.'))

def gui_test():
    import tkinter as tk
    from initialization_editor import Editor
    import link_monitor_panel as lm
    import rl_train_panel as rp
    from warp_link_settings import nominal_params
    from simulation_randomization import settings
    from warp_link_bridge import atomic_json
    from types import SimpleNamespace
    result={}
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td=Path(td);root=tk.Tk();root.withdraw()
        editor=Editor(root);editor.preview();root.update_idletasks();assert editor.paths
        result['initialization_editor_fields']=len(editor.paths);root.destroy()
        lm.LIVE_STATE_PATH=td/'state.json';lm.LIVE_OVERRIDE_PATH=td/'override.json'
        root=tk.Tk();root.withdraw();panel=lm.LinkMonitorPanel(root);root.update_idletasks()
        assert len(panel.vars)==13
        # Render a real snapshot produced by the headless link test's field schema.
        from gpu_dart_env import GpuDartVecEnv
        from warp_link_bridge import WarpLinkBridge
        e=GpuDartVecEnv(num_envs=1,backend='warp',device='cuda',use_rail=True,domain_randomization=False,curriculum_level=1.,seed=42)
        bridge=WarpLinkBridge(e,lm.LIVE_STATE_PATH,lm.LIVE_OVERRIDE_PATH);bridge.service(force=True)
        panel._apply_overrides(silent=True);bridge.service(force=True);snap=json.loads(lm.LIVE_STATE_PATH.read_text())
        assert snap['applied_revision']==panel.request_revision
        panel._render_snapshot(snap,True);root.update_idletasks()
        assert '热改已回读' in panel.status_badge.cget('text')
        result['link_panel_hot_apply_and_readback']=True;bridge.close();root.destroy()
        rp.RlTrainPanel._monitor_worker=lambda self:None
        root=tk.Tk();root.withdraw();panel=rp.RlTrainPanel(root);root.update_idletasks()
        budgets=[];presets={}
        for key,p in rp.PRESETS_WARP.items():
            old_total=panel.var_total_steps.get();panel.apply_preset(key)
            assert panel.var_total_steps.get()==old_total
            assert panel.var_n_envs.get()==p['n_envs'] and panel.var_batch_size.get()==p['batch_size']
            assert p['n_envs']*16%p['batch_size']==0
            presets[key]=p
        errors=[];old_error=rp.messagebox.showerror
        rp.messagebox.showerror=lambda *args,**kw:errors.append(args)
        old_batch=panel.var_batch_size.get();panel.var_batch_size.set(123)
        try:panel.start_training()
        finally:panel.var_batch_size.set(old_batch);rp.messagebox.showerror=old_error
        assert len(errors)==1 and panel.proc is None
        # Exercise the real Start callback with process creation intercepted: never launch trainer.
        commands=[]
        class FakeProcess:
            stdout=[]
            def poll(self):return None
        old_popen=rp.subprocess.Popen;old_check=rp.check_warp_runtime;old_stop=rp.STOP_FLAG_PATH
        rp.STOP_FLAG_PATH=td/'stop.flag';rp.check_warp_runtime=lambda:None
        rp.subprocess.Popen=lambda cmd,**kw:(commands.append(cmd) or FakeProcess())
        panel._reader_thread=lambda proc:None
        try:panel.start_training()
        finally:rp.subprocess.Popen=old_popen;rp.check_warp_runtime=old_check;rp.STOP_FLAG_PATH=old_stop
        assert len(commands)==1 and commands[0][commands[0].index('--backend')+1]=='warp'
        assert commands[0][commands[0].index('--eval-episodes')+1]=='50'
        assert '--no-rail' not in commands[0] and all('train_rl.py' not in v for v in commands[0])
        result.update(training_panel_presets=presets,trainer_command_dry_run=commands[0],trainer_process_launched=False)
        panel._stop_monitor=True;panel.proc=None;root.destroy()
        from warp_acceptance_panel import AcceptancePanel,TOOLS
        root=tk.Tk();root.withdraw();hub=AcceptancePanel(root);opened=[]
        old=rp.subprocess.Popen;rp.subprocess.Popen=lambda cmd,**kw:(opened.append(cmd) or object())
        try:
            for _,script,args in TOOLS:hub.open_tool(script,args)
        finally:rp.subprocess.Popen=old
        assert len(opened)==4 and all('train_rl_gpu.py' not in ' '.join(cmd) for cmd in opened)
        result['acceptance_hub_opens_tools_only']=True;root.destroy()
    dump('gui.json',dict(status='passed',**result))

def resource_case(key):
    import torch
    from rl_train_panel import PRESETS_WARP
    from gpu_dart_env import GpuDartVecEnv
    p=PRESETS_WARP[key];torch.set_num_threads(p['cpu_threads'])
    if hasattr(os,'nice'):os.nice(p['nice'])
    torch.cuda.init();free_before,total=torch.cuda.mem_get_info()
    e=GpuDartVecEnv(num_envs=p['n_envs'],backend='warp',device='cuda',use_rail=True,
                     domain_randomization=True,curriculum_level=1.,seed=141,max_flight_s=3.)
    for _ in range(10):e.step(torch.zeros((p['n_envs'],4),device='cuda'))
    torch.cuda.synchronize();start=time.perf_counter();overflow=0
    for _ in range(40):
        obs,r,d,info=e.step(torch.rand((p['n_envs'],4),device='cuda')*.4-.2)
        overflow=max(overflow,int(e._wp.to_torch(e._warp_data.overflow).max()))
        assert all(bool(torch.isfinite(v).all()) for v in obs.values())
    torch.cuda.synchronize();elapsed=time.perf_counter()-start;free_after,_=torch.cuda.mem_get_info()
    assert overflow==0
    dump('resource_'+key+'.json',dict(status='passed',preset=p,steps=40,wall_s=elapsed,
          environment_control_fps=p['n_envs']*40/elapsed,overflow=overflow,
          torch_peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
          device_memory_free_decrease_MiB=(free_before-free_after)/2**20,
          note='Environment-only smoke; excludes PPO/optimizer, not a GPU utilization cap. Device free-memory delta can include other processes.'))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case',choices=['config','link','gui','light','balanced','max'])
    ap.add_argument('--skip-gui',action='store_true');a=ap.parse_args();OUT.mkdir(exist_ok=True,parents=True)
    if a.case:
        {'config':config_test,'link':link_test,'gui':gui_test}.get(a.case,lambda:resource_case(a.case))();return
    sources=['gpu_dart_env.py','dart_rl_env.py','simulation_randomization.py','initialization_editor.py','link_monitor_panel.py',
             'warp_simulation_viewer.py','rl_train_panel.py','warp_link_bridge.py','warp_link_settings.py',
             'warp_acceptance_panel.py','start_acceptance.sh','tools/checks/warp_panel_acceptance.py',
             'train_rl_gpu.py','warp_evaluation.py','warp_visual_scene.py','tools/checks/warp_visual_scene_check.py']
    sources.append('tools/checks/warp_menu_check.py')
    configs=list(ROOT.glob('*.json'));hashes={str(p.name):digest(p) for p in configs}
    status=dict(status='running',training_started=False,source_sha256={n:digest(ROOT/n) for n in sources},steps=[])
    dump('acceptance.json',status)
    cmds=[[sys.executable,'-B',str(Path(__file__).resolve()),'--case',c]
          for c in ['config','link']+([] if a.skip_gui else ['gui'])+['light','balanced','max']]
    # Reuse only Warp physics checks; prior guard expected fixed80Hz and is superseded here.
    for script in ['check_weather.py','check_config_gaps.py','check_fins.py','check_rewards.py','check_rail_imu.py',
                   'check_protocol.py','snapshot_parameters.py','check_regression.py']:
        cmds.append([sys.executable,'-B',str(ROOT/'runs/warp_physics_audit'/script)])
    cmds.append([sys.executable,'-B',str(OUT/'check_preview.py')])
    cmds.append([sys.executable,'-B',str(ROOT/'link_monitor_panel.py'),'--self-test'])
    cmds.append([sys.executable,'-B',str(ROOT/'tools/checks/warp_visual_scene_check.py')])
    menu_check=[sys.executable,'-B',str(ROOT/'tools/checks/warp_menu_check.py')]
    if a.skip_gui:menu_check+=['--case','aero']
    cmds.append(menu_check)
    try:
        for i,cmd in enumerate(cmds):
            log=OUT/f'verify_{i:02d}.log'
            with log.open('w',encoding='utf-8') as out:
                r=subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT)),stdout=out,stderr=subprocess.STDOUT,timeout=1200)
            status['steps'].append(dict(command=cmd,exit_code=r.returncode,log=str(log)))
            print(i,r.returncode,' '.join(cmd[3:]),flush=True);dump('acceptance.json',status)
            if r.returncode:raise RuntimeError('failed: '+str(log))
        assert all(digest(ROOT/n)==v for n,v in status['source_sha256'].items())
        assert all(digest(ROOT/n)==v for n,v in hashes.items())
        status.update(status='passed',configuration_files_unchanged=True,gui_tested=not a.skip_gui)
    except Exception as exc:status.update(status='failed',error=str(exc));raise
    finally:dump('acceptance.json',status)
    print('WARP PANEL ACCEPTANCE PASSED; NO TRAINING',flush=True)
if __name__=='__main__':main()
