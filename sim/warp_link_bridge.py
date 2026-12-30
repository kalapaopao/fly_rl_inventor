"""Opt-in B=1 preview diagnostics; training never reads live override files."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from pathlib import Path
import json, math, os, time, uuid
import torch
from warp_link_settings import validate_params

ROOT=_REPO_ROOT
LIVE_STATE_PATH=ROOT/'runs/warp_live_link_state.json'
LIVE_OVERRIDE_PATH=ROOT/'runs/warp_live_link_overrides.json'

def atomic_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

def apply_params(env,params):
    """Explicit preview override; milliseconds are not silently clipped by queues."""
    p=validate_params(params)
    env.camera_period_s=1/p['camera_fps'];env.vision_tx_period_s=1/p['vision_tx_hz']
    env.servo_pwm_period_s=1/p['servo_pwm_hz']
    env.vis_base_delay_ms[:]=p['vision_delay_ms'];env.vis_load_delay_ms[:]=p['detect_load_ms']
    imu_local_delay=env.imu_uplink_ms-env.cmd_delay_ms
    env.cmd_delay_ms[:]=p['link_delay_ms'];env.cmd_jitter_ms[:]=p['link_jitter_ms']
    env.imu_uplink_ms[:]=imu_local_delay+p['link_delay_ms']
    env.cmd_drop_prob[:]=p['drop_probability'];env.cmd_corrupt_prob[:]=p['corrupt_probability']
    env.cmd_watchdog_ms[:]=p['watchdog_ms'];env.servo_lim_deg[:]=p['angle_limit_deg']
    env.servo_rate_deg_s[:]=p['servo_rate_deg_s']
    env.servo_lag_alpha[:]=1. if p['servo_lag_ms']==0 else 1-math.exp(-env.dt/(p['servo_lag_ms']*.001))
    # Avoid mixing old queue timings with a new hot configuration.
    env.cmd_ring_valid[:]=False;env.vis_ring_valid[:]=False;env.vis_pending_valid[:]=False
    env.vis_next_cap_t[:]=env.sim_time;env.vis_next_tx_t[:]=env.sim_time
    env.servo_next_pwm_t[:]=env.sim_time
    return p

class WarpLinkBridge:
    def __init__(self,env,state_path=LIVE_STATE_PATH,override_path=LIVE_OVERRIDE_PATH):
        if env.backend!='warp' or env.num_envs!=1:raise ValueError('preview bridge requires B=1 Warp')
        self.env=env;self.state_path=Path(state_path);self.override_path=Path(override_path)
        self.session_id=uuid.uuid4().hex;self.applied_revision=None;self.error=None;self.current_override=None
        self.terminal_snapshot=None
        env._link_terminal_snapshot=lambda:self.snapshot('ENDED')
        self.last_mtime=None;self.last_publish=0.;self.reset_counters()
    def reset_counters(self):
        self.env.link_diagnostics={k:torch.zeros(1,device=self.env.device,dtype=torch.long)
             for k in ('command_tx','command_rx','drop','crc_reject','pwm','imu','capture','vision_delivered')}
    def on_reset(self):
        self.terminal_snapshot=None
        self.reset_counters()
        if self.current_override is not None:apply_params(self.env,self.current_override)
    def poll(self):
        if self.terminal_snapshot is not None:return
        if not self.override_path.exists():return
        stamp=self.override_path.stat().st_mtime_ns
        if stamp==self.last_mtime:return
        self.last_mtime=stamp
        try:
            request=json.loads(self.override_path.read_text(encoding='utf-8'))
            if request.get('target_session')!=self.session_id:return  # stale/other preview
            params=validate_params(request['params'])  # validate all BEFORE changing anything
            self.current_override=apply_params(self.env,params)
            self.applied_revision=request['revision'];self.error=None
        except (ValueError,KeyError,TypeError) as e:self.error=str(e)
    def snapshot(self,phase='PAUSED'):
        if self.terminal_snapshot is not None:
            snap=dict(self.terminal_snapshot,phase=phase,wall_time_s=time.time())
            return snap
        e=self.env
        def f(v):return float(v[0].detach().cpu())
        counts={k:int(v[0].detach().cpu()) for k,v in e.link_diagnostics.items()}
        cfg=dict(camera_fps=1/e.camera_period_s,vision_tx_hz=1/e.vision_tx_period_s,
                 vision_delay_ms=f(e.vis_base_delay_ms),detect_load_ms=f(e.vis_load_delay_ms),
                 servo_pwm_hz=1/e.servo_pwm_period_s,link_delay_ms=f(e.cmd_delay_ms),link_jitter_ms=f(e.cmd_jitter_ms),
                 drop_probability=f(e.cmd_drop_prob),corrupt_probability=f(e.cmd_corrupt_prob),
                 watchdog_ms=f(e.cmd_watchdog_ms),servo_rate_deg_s=f(e.servo_rate_deg_s),
                 servo_lag_ms=0. if f(e.servo_lag_alpha)>=1. else (-e.dt/math.log(1-f(e.servo_lag_alpha)))*1000,
                 angle_limit_deg=f(e.servo_lim_deg))
        return dict(source='warp_preview',session_id=self.session_id,wall_time_s=time.time(),pid=os.getpid(),
                    phase=phase,sim_time_s=f(e.sim_time),applied_revision=self.applied_revision,error=self.error,
                    queue_reset_on_hot_apply=True,link_model='batched tensor timing; no UART bytes/STM32 firmware',
                    config=cfg,counters=counts,command_inflight=int(e.cmd_ring_valid.sum()),
                    watchdog_trips=int(e.cmd_watchdog_trips[0]),
                    fin_target_deg=e.servo_cmd_deg[0].tolist(),servo_actual_deg=e.servo_actual_deg[0].tolist(),
                    joint_actual_deg=((e.fin_q_rad[0]-e.fin_neutral_rad[0])*180/math.pi).tolist(),
                    detected=bool(e.vis_det[0]),imu_accel=e.last_accel[0].tolist(),
                    command_hz=1/e.control_dt,imu_hz=200.)
    def service(self,phase='PAUSED',force=False):
        self.poll()
        now=time.monotonic()
        period=1/float(self.env.rand_cfg.get('display',{}).get('panel_hz',10.))
        if force or now-self.last_publish>=period:
            atomic_json(self.state_path,self.snapshot(phase));self.last_publish=now
    def close(self):self.service('CLOSED',force=True)
