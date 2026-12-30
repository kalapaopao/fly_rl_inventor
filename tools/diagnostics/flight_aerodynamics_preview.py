"""Compare recorded vacuum/air trials; render real model attitude and front-camera views."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import json
from pathlib import Path
import time
import mujoco
import numpy as np


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image,ImageDraw
    from front_camera import FrontCamera
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--air-run',required=True);parser.add_argument('--vacuum-run',required=True)
    parser.add_argument('--demo-run',required=True);args=parser.parse_args()
    runs=[Path(args.vacuum_run),Path(args.air_run),Path(args.demo_run)]
    labels=['Vacuum / neutral','Air / neutral','Air / tail pulse']
    rows=[[json.loads(line) for line in (p/'samples.jsonl').read_text().splitlines()] for p in runs]
    out=Path('runs')/time.strftime('aerodynamics_preview_%Y%m%d_%H%M%S');out.mkdir()
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for rs,label in zip(rows,labels):
        rs=[r for r in rs if r['sim_time_s']<=1.8];t=np.array([r['sim_time_s'] for r in rs]);xyz=np.array([r['position_world_m'] for r in rs])
        axes[0,0].plot(np.linalg.norm(xyz[:,:2]-xyz[0,:2],axis=1),xyz[:,2],label=label)
        axes[0,1].plot(t,[r['nose_elevation_deg'] for r in rs],label=label)
        axes[1,0].plot(t,[np.linalg.norm([r['truth_gyro_'+a] for a in 'xyz'])*180/np.pi for r in rs],label=label)
        axes[1,1].plot(t,np.degrees([r['joint_angles_rad'][0] for r in rs]),label=label)
    for ax,title,xlabel,ylabel in zip(axes.flat,['Trajectory before contact','Actual nose elevation','IMU angular-rate truth','Tail 0 angle'],
        ['Horizontal displacement (m)','Simulation time (s)','Simulation time (s)','Simulation time (s)'],['World height (m)','Degrees','Degrees/s','Degrees']):
        ax.set_title(title);ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.grid();ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=130);plt.close(fig)
    m=mujoco.MjModel.from_xml_path(str(runs[1]/'scene.xml'));d=mujoco.MjData(m)
    renderer=mujoco.Renderer(m,height=240,width=320);cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance=.5;cam.azimuth=0;cam.elevation=-8
    opt=mujoco.MjvOption();opt.geomgroup[2:]=0;opt.sitegroup[:]=0
    def set_state(rs,t):
        r=min(rs,key=lambda r:abs(r['sim_time_s']-t));d.qpos[:]=r['truth_qpos'];d.qvel[:]=r['truth_qvel'];d.time=r['sim_time_s'];mujoco.mj_forward(m,d);return r
    frames=[]
    for t in np.arange(0,1.801,.075):
        frame=Image.new('RGB',(640,270),(245,245,245));draw=ImageDraw.Draw(frame)
        for col in range(2):
            r=set_state(rows[col],t);cam.lookat[:]=d.xpos[m.body('base_link').id]
            renderer.update_scene(d,camera=cam,scene_option=opt);frame.paste(Image.fromarray(renderer.render()),(320*col,30))
            draw.text((320*col+6,6),f'{labels[col]} | {r["sim_time_s"]:.2f}s',fill=(0,0,0))
        frames.append(frame)
    frames[0].save(out/'attitude_comparison.gif',save_all=True,append_images=frames[1:],duration=75,loop=0)
    renderer.close()
    camera=FrontCamera(m);fig,axes=plt.subplots(2,2,figsize=(12,7))
    for ax,t in zip(axes.flat,[0,.5,1.,1.5]):
        r=set_state(rows[1],t);ax.imshow(camera.read(d));ax.set_title(f'Front camera | t={r["sim_time_s"]:.2f}s | nose={r["nose_elevation_deg"]:.1f} deg');ax.axis('off')
    fig.tight_layout();fig.savefig(out/'front_camera_sequence.png',dpi=120);plt.close(fig);camera.close()
    (out/'sources.json').write_text(json.dumps(dict(runs=[str(p) for p in runs],note='Recorded-state rendering; no target tracking or attitude keyframes.'),indent=2))
    print(out,flush=True)


if __name__=='__main__':main()
