"""Frozen-policy evaluation in the SAME Warp environment; no learning or checkpoint writes.

CLI example (after environment acceptance):
  python -B warp_evaluation.py runs/rl_models/RUN --episodes 50 --output runs/eval.json
CPU full-mesh reference evaluation remains available separately via eval_rl.py.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import numpy as np
import torch
from gpu_dart_env import GpuDartVecEnv


def _normalization_digest(normalizer):
    if normalizer is None:
        return None
    return hashlib.sha256(pickle.dumps((normalizer.obs_rms, getattr(normalizer, 'ret_rms', None)), protocol=4)).hexdigest()


def evaluate_policy_warp(model, train_vec_env, n_episodes, seed, curriculum_level,
                         use_rail, scene_bundle=None, *, device='cuda',
                         warp_nconmax=32, warp_njmax=64, obs_stack=None):
    """Deterministic first episode per world, fixed normalization, no gradient updates.

    Legacy median_min_dist_m means median 3-D closest nose distance, NOT an
    impact-plane CEP50. Both terminal error and closest-approach metrics are named
    explicitly below. A None normalizer is reserved for environment health tests.
    """
    if int(n_episodes) != n_episodes or not 1 <= int(n_episodes) <= 4096:
        raise ValueError('n_episodes must be an integer in [1, 4096]')
    if obs_stack is None:
        if model is not None and hasattr(model, 'observation_space') and hasattr(model.observation_space, 'spaces') and 'actor' in model.observation_space.spaces:
            obs_stack = max(1, int(model.observation_space['actor'].shape[0]) // 22)
        else:
            obs_stack = 10
    n = int(n_episodes)
    norm_before = _normalization_digest(train_vec_env)
    env = GpuDartVecEnv(num_envs=n, device=device, control_hz=50., physics_dt=.001,
                        max_flight_s=3.5, curriculum_level=curriculum_level,
                        use_rail=use_rail, domain_randomization=True, seed=int(seed)+99999,
                        scene_bundle=scene_bundle, backend='warp',
                        warp_nconmax=warp_nconmax, warp_njmax=warp_njmax,
                        obs_stack=int(obs_stack))
    # Evaluate exactly one episode per world; auto-reset episodes are excluded.
    obs = env._build_obs()
    seen = np.zeros(n, dtype=bool)
    action_sq = np.zeros(n); action_count = np.zeros(n)
    free_steps = np.zeros(n); vis_steps = np.zeros(n); roll = np.zeros(n)
    episodes = []; max_overflow = 0
    with torch.no_grad():
        for step in range(math.ceil(env.max_flight_s / env.control_dt)+2):
            inp = {key: value.detach().cpu().numpy() for key, value in obs.items()}
            if train_vec_env is not None:
                inp = train_vec_env.normalize_obs(inp)
            action, _ = model.predict(inp, deterministic=True)
            action = np.asarray(action, dtype=np.float32)
            if action.shape != (n, 4) or not np.isfinite(action).all():
                raise ValueError('policy must return finite (n_episodes, 4) actions')
            active = ~seen
            action_sq[active] += np.square(np.clip(action[active], -1, 1)).mean(axis=1)
            action_count[active] += 1
            # Sample diagnostic coverage before step so auto-reset cannot count as flight.
            free = active & (~env.rail_on.detach().cpu().numpy())
            free_steps[free] += 1
            vis_steps[free] += (env.vis_det.detach().cpu().numpy()[free] > .5)
            omega = np.degrees(env.omega_b[:, 2].detach().cpu().numpy())
            roll[active] = np.maximum(roll[active], np.abs(omega[active]))
            obs, rewards, dones, info = env.step(torch.as_tensor(action, device=env.device))
            if not all(bool(torch.isfinite(value).all()) for value in obs.values()) or not bool(torch.isfinite(rewards).all()):
                raise RuntimeError('non-finite observation/reward during Warp evaluation')
            max_overflow = max(max_overflow, int(env._wp.to_torch(env._warp_data.overflow).max()))
            if max_overflow:
                raise RuntimeError(f'Warp overflow flags: {max_overflow}')
            ids = torch.nonzero(dones, as_tuple=False).squeeze(-1).cpu().numpy()
            for row, wid in enumerate(ids):
                if seen[wid]:
                    continue
                seen[wid] = True
                for field in ('ep_rewards', 'ep_min_dists', 'ep_terminal_qpos',
                              'ep_terminal_qvel', 'ep_closest_rel_xyz_m', 'ep_terminal_nose_rel_xyz_m'):
                    if not np.isfinite(info[field][row]).all():
                        raise RuntimeError(f'non-finite terminal {field}, world={wid}')
                episodes.append(dict(world=int(wid), termination_code=int(info['ep_term_codes'][row]),
                    reward=float(info['ep_rewards'][row]), min_distance_m=float(info['ep_min_dists'][row]),
                    closest_rel_xyz_m=info['ep_closest_rel_xyz_m'][row].tolist(),
                    terminal_rel_xyz_m=info['ep_terminal_nose_rel_xyz_m'][row].tolist(),
                    sim_time_s=float(info['ep_term_time'][row]),
                    first_contact_code=int(info['ep_first_contact_code'][row]),
                    first_contact_time_s=float(info['ep_first_contact_time'][row]),
                    action_rms=float(np.sqrt(action_sq[wid]/action_count[wid])),
                    max_roll_deg_s=float(roll[wid]), vis_pct=float(100*vis_steps[wid]/max(1,free_steps[wid]))))
            if seen.all():
                break
    if not seen.all():
        raise RuntimeError(f'only {seen.sum()}/{n} evaluation episodes finished')
    if _normalization_digest(train_vec_env) != norm_before:
        raise RuntimeError('evaluation changed observation normalization statistics')
    episodes.sort(key=lambda row: row['world'])
    codes = np.array([row['termination_code'] for row in episodes])
    distances = np.array([row['min_distance_m'] for row in episodes])
    closest = np.array([row['closest_rel_xyz_m'] for row in episodes])
    terminal = np.array([row['terminal_rel_xyz_m'] for row in episodes])
    hits = int(np.sum(codes==1)); z=1.959963984540054; p=hits/n
    centre=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    model_fingerprint = hashlib.sha256(b''.join(np.ascontiguousarray(getattr(env._warp_mjm,f)).tobytes()
        for f in ('body_mass','body_inertia','body_ipos','body_iquat','body_pos','body_quat','body_parentid',
                  'geom_type','geom_size','geom_pos','geom_quat','geom_bodyid','geom_contype','geom_conaffinity',
                  'geom_friction','geom_solref','geom_solimp','geom_margin','geom_gap','geom_condim',
                  'jnt_type','jnt_pos','jnt_axis','jnt_range','actuator_gainprm','actuator_biasprm','actuator_gear'))).hexdigest()
    return dict(episodes=n, eval_backend='warp', collision_model_sha256=model_fingerprint,
        environment_source_sha256=hashlib.sha256((_REPO_ROOT / 'sim' / 'gpu_dart_env.py').read_bytes()).hexdigest(),
        use_rail=bool(use_rail), curriculum=float(curriculum_level), domain_randomization=True,
        randomization_config_sha256=hashlib.sha256(json.dumps(env.rand_cfg,sort_keys=True).encode()).hexdigest(),
        physics_dt_s=env.dt, control_dt_s=env.control_dt, noslip_iterations=int(env._warp_mjm.opt.noslip_iterations),
        fingerprint_scope='nominal geometry/body/joint/actuator arrays; DR samples differ per world',
        warp_nconmax=int(warp_nconmax), warp_njmax=int(warp_njmax), max_overflow=max_overflow,
        normalization_unchanged=True, hit_rate_pct=100*hits/n,
        hit_rate_wilson95_pct=[float(100*(centre-half)),float(100*(centre+half))],
        base_hit_rate_pct=float(100*np.mean((codes==1)|(codes==2))),
        base_only_rate_pct=float(100*np.mean(codes==2)), ground_rate_pct=float(100*np.mean(codes==3)),
        overshot_rate_pct=float(100*np.mean((codes==4)|(codes==5))),
        mean_reward=float(np.mean([row['reward'] for row in episodes])),
        mean_min_dist_m=float(distances.mean()), median_min_dist_m=float(np.median(distances)),
        closest_approach_3d_median_m=float(np.median(distances)),
        terminal_horizontal_error_median_m=float(np.median(np.linalg.norm(terminal[:,:2],axis=1))),
        metric_definition='median_min_dist_m is 3-D closest nose distance, not impact-plane CEP50',
        mean_abs_dx_m=float(np.abs(closest[:,0]).mean()), mean_abs_dy_m=float(np.abs(closest[:,1]).mean()),
        mean_abs_dz_m=float(np.abs(closest[:,2]).mean()),
        mean_act_rms=float(np.mean([row['action_rms'] for row in episodes])),
        mean_max_roll_deg_s=float(roll.mean()),
        mean_vis_pct=float(np.mean([row['vis_pct'] for row in episodes])), reward_diagnostics=episodes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    parser.add_argument('--tag',choices=['best','latest'],default='best')
    parser.add_argument('--episodes',type=int,default=50)
    parser.add_argument('--curriculum',type=float,default=1.)
    parser.add_argument('--seed',type=int,default=1000)
    parser.add_argument('--no-rail',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError(f'refusing to overwrite existing output: {args.output}')
    if args.tag == 'best' and not (args.run_dir/'best_model.zip').exists():
        print('best_model.zip not found; falling back to latest_model.zip')
        args.tag = 'latest'
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    from train_rl_gpu import _DummyExportEnv
    norm=VecNormalize.load(str(args.run_dir/f'{args.tag}_vecnorm.pkl'),DummyVecEnv([_DummyExportEnv]))
    norm.training=False;norm.norm_reward=False
    model=PPO.load(str(args.run_dir/f'{args.tag}_model.zip'),device='cpu')
    try:
        result=evaluate_policy_warp(model,norm,args.episodes,args.seed,args.curriculum,not args.no_rail)
    finally:
        norm.close()
    result['checkpoint_tag'] = args.tag
    print(json.dumps(result,indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
