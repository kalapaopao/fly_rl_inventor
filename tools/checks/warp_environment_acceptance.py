"""Non-training Warp environment acceptance. Run from the project root.

Default: regressions + 50 fixed/random-action health episodes (NOT policy quality).
Optional --stress: B=4096, full DR/rail, random-action contact/reset pressure.
No optimizer, checkpoint loading or training subprocess is used.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from gpu_dart_env import GpuDartVecEnv,_quat_to_mat_t
from warp_evaluation import evaluate_policy_warp

class FixedActions:
    def predict(self,obs,deterministic=True):
        return np.zeros((len(obs['actor']),4),dtype=np.float32),None

class FrozenNorm:
    def __init__(self):self.obs_rms={'mean':np.zeros(66),'var':np.ones(66),'count':123.}
    def normalize_obs(self,obs):return obs

class Regressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env=GpuDartVecEnv(num_envs=4,device='cuda',backend='warp',use_rail=True,
                    domain_randomization=True,curriculum_level=1.,seed=9)
        cls.measurements={}
    def prepare(self):
        e=self.env;e.reset_all();e.rail_on[:]=False
        e.x_com[:]=e.landing_target_world+torch.tensor([.3,-1.,2.],device='cuda')
        e.v_com[:]=torch.tensor([0.,8.,-.2],device='cuda');e.omega_b[:]=0
        e.min_dist[:]=99.;e.prev_dist[:]=99.;e.entered_red_zone[:]=False
        e._warp_reset_ids(e.b_idx);e._mjw.forward(e._warp_model,e._warp_data);e._wp.synchronize()
        return e
    def test_01_inactive_and_all_inactive(self):
        e=self.prepare();mask=torch.tensor([False,True,False,True],device='cuda');dead=~mask
        raw={k:v[dead].clone() for k,v in e._warp_freeze_views.items()}
        names=['x_com','v_com','q_bw','omega_b','fin_q_rad','_warp_prev_v_origin','_warp_clock']
        parent={k:getattr(e,k)[dead].clone() for k in names};q=e._wq.clone()
        for _ in range(3):
            acc=e._warp_physics_substep(e.fin_neutral_rad,mask)
            for k,v in raw.items():self.assertTrue(torch.equal(e._warp_freeze_views[k][dead],v),k)
            for k,v in parent.items():self.assertTrue(torch.equal(getattr(e,k)[dead],v),k)
            self.assertTrue(bool((acc[dead]==0).all()))
        self.assertFalse(torch.equal(e._wq[mask],q[mask]))
        state=e._wq.clone();old=e._warp_integrate_substep
        def forbidden(*a):raise AssertionError('all-inactive path launched solver')
        e._warp_integrate_substep=forbidden
        try:e._warp_physics_substep(e.fin_neutral_rad,torch.zeros(4,device='cuda',dtype=torch.bool))
        finally:e._warp_integrate_substep=old
        self.assertTrue(torch.equal(e._wq,state));self.measurements['inactive_max_state_change']=0.
    def test_02_control_step_terminal_state_reward_and_reset(self):
        e=self.prepare();original=e._warp_contact_termination;captured={};call=0
        schedule=[1,7,20,3];codes=[1,2,3,4]
        fields=['x_com','v_com','q_bw','omega_b','fin_q_rad','last_accel','last_gyro','vis_det','vis_dx','vis_dy','vis_age_norm']
        def hook(term,upper,free,xb,ty):
            nonlocal call
            call+=1;term=term.clone()
            for i in range(4):
                if i in captured:
                    snap=captured[i]
                    self.assertTrue(torch.equal(e._wq[i],snap['q']),f'qpos drift world {i}')
                    for k in fields:self.assertTrue(torch.equal(getattr(e,k)[i],snap[k]),k)
                    self.assertEqual(float(e.min_dist[i]),snap['min'])
                    self.assertTrue(torch.equal(e.closest_rel_xyz[i],snap['closest']))
                    self.assertEqual(float(e.sim_time[i]),snap['time'])
                elif call==schedule[i]:
                    self.assertTrue(bool(free[i]));term[i]=codes[i]
                    snap={k:getattr(e,k)[i].clone() for k in fields}
                    snap.update(q=e._wq[i].clone(),v=e._wv[i].clone(),min=float(e.min_dist[i]),
                                closest=e.closest_rel_xyz[i].clone(),time=float(e.sim_time[i]),
                                red=bool(e.entered_red_zone[i]))
                    captured[i]=snap
            return term,upper
        e._warp_contact_termination=hook
        try:obs,reward,done,info=e.step(torch.zeros((4,4),device='cuda'))
        finally:e._warp_contact_termination=original
        self.assertTrue(bool(done.all()));self.assertEqual(len(captured),4)
        np.testing.assert_array_equal(info['ep_term_codes'],codes)
        for i,snap in captured.items():
            np.testing.assert_array_equal(info['ep_terminal_qpos'][i],snap['q'].cpu().numpy())
            np.testing.assert_array_equal(info['ep_terminal_qvel'][i],snap['v'].cpu().numpy())
            self.assertEqual(float(info['ep_min_dists'][i]),snap['min'])
            np.testing.assert_array_equal(info['ep_closest_rel_xyz_m'][i],snap['closest'].cpu().numpy())
            self.assertEqual(float(info['ep_term_time'][i]),snap['time'])
            d=snap['min'];prox=80*np.exp(-.5*(d/.8)**2)+160*np.exp(-.5*(d/.3)**2)+200*np.exp(-.5*(d/.12)**2)
            close=240*np.exp(-.5*(d/.2)**2)+80*np.exp(-.5*(d/.5)**2)
            red=snap['red'] or float(e.landing_target_world[2]+snap['closest'][2])>=.87
            want=500+prox if codes[i]==1 else ((20 if red else -5)+close if codes[i]==2 else -30-25*min(d,5))
            self.assertAlmostEqual(float(reward[i]),want,delta=1e-3)
        self.assertTrue(bool((e.sim_time==0).all()));self.assertTrue(bool((e._warp_freeze_views['time']==0).all()))
        self.assertTrue(bool(e.rail_on.all()));self.assertTrue(bool((e._warp_first_contact_time<0).all()))
        self.measurements['terminal_fixture']={'substeps':schedule,'codes':codes,'max_state_metric_drift':0.,'reward_tolerance':1e-3}
    def test_03_real_floor_contact(self):
        e=self.prepare();e.x_com[:,2]+=10
        e.q_bw[0]=torch.tensor([1.,0.,0.,0.],device='cuda')
        e.x_com[0]=torch.tensor([0.,0.,.25],device='cuda')+e.c_tot[0]
        e.v_com[0]=torch.tensor([0.,0.,-2.],device='cuda')
        e._warp_reset_ids(e.b_idx);e._mjw.forward(e._warp_model,e._warp_data);e._wp.synchronize()
        old=e._warp_contact_termination;first={}
        def observe(term,upper,free,xb,ty):
            out,u=old(term,upper,free,xb,ty)
            if int(out[0]) and not int(term[0]) and not first:
                first.update(q=e._wq[0].clone(),min=float(e.min_dist[0]),time=float(e.sim_time[0]))
            return out,u
        e._warp_contact_termination=observe
        try:
            for _ in range(20):
                o,r,d,info=e.step(torch.zeros((4,4),device='cuda'))
                if bool(d[0]):break
            else:self.fail('floor world did not terminate')
        finally:e._warp_contact_termination=old
        self.assertEqual(int(info['ep_term_codes'][0]),3)
        np.testing.assert_array_equal(info['ep_terminal_qpos'][0],first['q'].cpu().numpy())
        self.assertEqual(float(info['ep_min_dists'][0]),first['min'])
        self.assertEqual(float(info['ep_term_time'][0]),first['time'])
        self.assertEqual(int(info['ep_first_contact_code'][0]),3)
        self.measurements['real_floor_contact_time_s']=first['time']
    def test_04_contact_priority_and_no_after_episode_contact(self):
        e=self.prepare();names=['_wnacon','_wcontact_geom','_wcontact_worldid'];original={k:getattr(e,k) for k in names}
        ship=int(torch.nonzero(e._warp_ship_mask)[0]);upper=int(torch.nonzero(e._warp_upper_mask)[0])
        e._wnacon=torch.tensor(2,device='cuda');e._wcontact_geom=torch.tensor([[ship,e._warp_target_gid],[ship,upper]],device='cuda');e._wcontact_worldid=torch.tensor([0,0],device='cuda')
        try:
            term,u=e._warp_contact_termination(torch.zeros(4,device='cuda',dtype=torch.long),torch.zeros(4,device='cuda',dtype=torch.bool),torch.ones(4,device='cuda',dtype=torch.bool),torch.ones((4,3),device='cuda'),25.)
            self.assertEqual(int(term[0]),1);self.assertEqual(int(e._warp_first_contact_other[0]),e._warp_target_gid)
            e._warp_first_contact_time[:]=-1
            e._warp_contact_termination(term,u,torch.zeros(4,device='cuda',dtype=torch.bool),torch.ones((4,3),device='cuda'),25.)
            self.assertTrue(bool((e._warp_first_contact_time<0).all()))
        finally:
            for k,v in original.items():setattr(e,k,v)
    def test_05_timeout(self):
        e=self.prepare();old=e.max_flight_s;e.max_flight_s=.005
        try:_,r,done,info=e.step(torch.zeros((4,4),device='cuda'))
        finally:e.max_flight_s=old
        self.assertTrue(bool(done.all()));np.testing.assert_array_equal(info['ep_term_codes'],[5]*4)
        self.assertTrue(np.isfinite(info['ep_terminal_qpos']).all())
    def test_06_real_plate_contact(self):
        e=GpuDartVecEnv(num_envs=2,device='cuda',backend='warp',use_rail=False,
                        domain_randomization=False,curriculum_level=0.,seed=0)
        angle=np.deg2rad(27.5)
        e.q_bw[0]=torch.tensor([np.cos(angle/2),np.sin(angle/2),0.,0.],device='cuda')
        R=_quat_to_mat_t(e.q_bw)
        e.x_com[0]=torch.tensor([0.,24.9,2.],device='cuda')+R[0]@e.c_tot[0]
        e.x_com[1,2]+=20;e.v_com[:]=0;e.omega_b[:]=0
        e._warp_reset_ids(e.b_idx);e._mjw.forward(e._warp_model,e._warp_data);e._wp.synchronize()
        old=e._warp_contact_termination;first={}
        def observe(term,upper,free,xb,ty):
            out,u=old(term,upper,free,xb,ty)
            if int(out[0]) and not int(term[0]) and not first:
                first.update(q=e._wq[0].clone(),min=float(e.min_dist[0]),time=float(e.sim_time[0]))
            return out,u
        e._warp_contact_termination=observe
        for _ in range(60):
            o,r,d,info=e.step(torch.zeros((2,4),device='cuda'))
            if bool(d[0]):break
        else:self.fail('plate world did not terminate')
        self.assertEqual(int(info['ep_term_codes'][0]),1)
        self.assertEqual(int(info['ep_first_contact_other_geom'][0]),e._warp_target_gid)
        np.testing.assert_array_equal(info['ep_terminal_qpos'][0],first['q'].cpu().numpy())
        self.assertEqual(float(info['ep_min_dists'][0]),first['min'])
        dmin=first['min'];want=500+80*np.exp(-.5*(dmin/.8)**2)+160*np.exp(-.5*(dmin/.3)**2)+200*np.exp(-.5*(dmin/.12)**2)
        self.assertAlmostEqual(float(r[0]),want,delta=1e-3)
        self.measurements['real_plate']={'term_time_s':first['time'],'terminal_reward':float(r[0]),'min_distance_m':dmin,'post_term_state_drift':0.}

    def test_07_torch_default_regression(self):
        spec=importlib.util.spec_from_file_location('acceptance_before',ROOT/'runs/warp_env_acceptance/before/gpu_dart_env.py')
        before=importlib.util.module_from_spec(spec);spec.loader.exec_module(before)
        kw=dict(num_envs=4,device='cpu',domain_randomization=False,use_rail=True,curriculum_level=0.,seed=91)
        a=before.GpuDartVecEnv(**kw);b=GpuDartVecEnv(**kw)
        for k in range(5):
            oa,ra,da,_=a.step(torch.full((4,4),.2));ob,rb,db,_=b.step(torch.full((4,4),.2))
            for name in oa:self.assertTrue(torch.equal(oa[name],ob[name]),name)
            self.assertTrue(torch.equal(ra,rb));self.assertTrue(torch.equal(da,db))
        self.measurements['torch_default_bitwise_regression']='PASS'


def stress(output):
    e=GpuDartVecEnv(num_envs=4096,device='cuda',backend='warp',use_rail=True,domain_randomization=True,curriculum_level=1.,seed=73)
    e._compute_aero_wrench=torch.compile(e._compute_aero_wrench,mode='default')
    gen=torch.Generator(device='cuda').manual_seed(71);peak=0;nefc=0;finished=0;start=time.perf_counter()
    native=e._warp_integrate_substep
    samples={'overflow':0,'nefc':0,'substeps':0}
    def sampled(ctrl,alive):
        result=native(ctrl,alive)
        samples['overflow']=max(samples['overflow'],int(e._wp.to_torch(e._warp_data.overflow).max()))
        samples['nefc']=max(samples['nefc'],int(e._wp.to_torch(e._warp_data.nefc).max()))
        samples['substeps']+=1
        assert not samples['overflow'], f"overflow in native substep: {samples['overflow']}"
        return result
    e._warp_integrate_substep=sampled
    for k in range(120):
        obs,r,d,info=e.step(2*torch.rand((4096,4),device='cuda',generator=gen)-1)
        peak=max(peak,int(e._wp.to_torch(e._warp_data.overflow).max()));nefc=max(nefc,int(e._wp.to_torch(e._warp_data.nefc).max()));finished+=int(d.sum())
        assert all(bool(torch.isfinite(v).all()) for v in obs.values()) and bool(torch.isfinite(r).all())
        assert not peak, f'overflow={peak}'
        if k%20==19:print('stress',k+1,finished,peak,nefc,flush=True)
    result=dict(B=4096,steps=120,episodes_finished=finished,max_overflow_flag=max(peak,samples['overflow']),max_nefc=samples['nefc'],sampled_native_substeps=samples['substeps'],wall_s=time.perf_counter()-start)
    (output/'stress.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def main():
    global ARGS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/warp_env_acceptance')
    parser.add_argument('--stress',action='store_true')
    parser.add_argument('--skip-health',action='store_true')
    ARGS=parser.parse_args();ARGS.output=ARGS.output.resolve();ARGS.output.mkdir(parents=True,exist_ok=True)
    result={'source_sha256':{n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['gpu_dart_env.py','warp_evaluation.py','train_rl_gpu.py','rl_train_panel.py','tools/checks/warp_environment_acceptance.py']},'training_started':False,'status':'running'}
    (ARGS.output/'acceptance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Regressions);r=unittest.TextTestRunner(verbosity=2).run(suite)
    result.update(tests_run=r.testsRun,failures=len(r.failures),errors=len(r.errors),measurements=Regressions.measurements)
    if not r.wasSuccessful():
        result['status']='failed'
        (ARGS.output/'acceptance.json').write_text(json.dumps(result,indent=2));raise SystemExit(1)
    if not ARGS.skip_health:
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from train_rl_gpu import _DummyExportEnv
        normalizer = VecNormalize(DummyVecEnv([_DummyExportEnv]), training=False, norm_reward=False)
        try:
            result['health_50']=evaluate_policy_warp(FixedActions(),normalizer,50,919,1.,True)
        finally:
            normalizer.close()
        result['health_50']['purpose']='fixed zero actions, environment health only; NOT a trained policy evaluation'
    if ARGS.stress:result['stress']=stress(ARGS.output)
    result['status']='passed'
    (ARGS.output/'acceptance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('ACCEPTANCE COMPLETED; NO TRAINING',ARGS.output/'acceptance.json')

if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if 'ARGS' in globals():
            target=ARGS.output/'acceptance.json'
            state=json.loads(target.read_text()) if target.exists() else {}
            state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            target.write_text(json.dumps(state,indent=2),encoding='utf-8')
        raise
