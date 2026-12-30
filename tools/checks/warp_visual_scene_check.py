"""Full original CAD scene vs authoritative Warp/collision-only playback; no training."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from pathlib import Path
import hashlib,json,sys,tempfile
from unittest.mock import patch
import numpy as np
import mujoco
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/'runs/warp_visual_restore';OUT.mkdir(parents=True,exist_ok=True)
from warp_simulation_viewer import WarpPreview,parser
from warp_visual_scene import set_camera
from warp_link_bridge import WarpLinkBridge

def no_cpu(*args,**kwargs):raise AssertionError('CPU dynamics invoked')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    state=dict(status='running',training_started=False,source_sha256={n:digest(ROOT/n) for n in
          ['gpu_dart_env.py','warp_simulation_viewer.py','warp_visual_scene.py','warp_collision_model.py']})
    def save():(OUT/'visual_check.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    save();original_init=WarpLinkBridge.__init__
    try:
        with tempfile.TemporaryDirectory(dir=OUT) as td:
            def isolated_init(self,env):original_init(self,env,Path(td)/'state.json',Path(td)/'override.json')
            with patch.object(WarpLinkBridge,'__init__',isolated_init),patch.object(mujoco,'mj_step',side_effect=no_cpu),patch.object(mujoco,'mj_step1',side_effect=no_cpu),patch.object(mujoco,'mj_step2',side_effect=no_cpu):
                full=WarpPreview(parser().parse_args(['--seed','42','--headless']))
                diagnostic=WarpPreview(parser().parse_args(['--seed','42','--headless','--collision-view']))
                m=full.model
                state.update(render_ngeom=m.ngeom,render_nmesh=m.nmesh,render_triangles=int(m.mesh_face.shape[0]),
                             warp_ngeom=full.env._warp_mjm.ngeom,diagnostic_ngeom=diagnostic.model.ngeom,
                             ship_meshes=sum(int(m.geom_type[g])==int(mujoco.mjtGeom.mjGEOM_MESH) for g in range(m.ngeom) if m.geom_bodyid[g]==m.body('base_link').id),
                             colored_base_geoms=sum((m.geom(g).name or '').startswith('field_base_color_') for g in range(m.ngeom)),
                             visual_contact_disabled=bool((m.geom_contype==0).all() and (m.geom_conaffinity==0).all()))
                assert m.nmesh>20 and state['ship_meshes']>10 and state['colored_base_geoms']>0
                assert full.env._warp_mjm.ngeom==diagnostic.model.ngeom==14 and state['visual_contact_disabled']
                with patch.object(mujoco,'mj_forward',side_effect=no_cpu):
                    np.testing.assert_array_equal(full.q,diagnostic.q)
                    base=m.body('base_link').id;cam=m.camera('gc4653_front').id
                    R=full.data.xmat[base].reshape(3,3)
                    expected_pos=full.data.xpos[base]+R@full.env.cam_pos_b.cpu().numpy()
                    expected_R=R@full.env.R_cam_in_body[0].cpu().numpy()
                    np.testing.assert_allclose(full.data.cam_xpos[cam],expected_pos,atol=1e-7)
                    np.testing.assert_allclose(full.data.cam_xmat[cam].reshape(3,3),expected_R,atol=1e-7)
                    state['front_camera_extrinsics_match_warp']=True
                    renderer=mujoco.Renderer(m,height=600,width=900)
                    try:
                        from PIL import Image
                        for view,name in [(1,'scene_overview.png'),(2,'ship_and_rail.png'),(5,'original_base.png'),(3,'nose_camera.png')]:
                            camera=mujoco.MjvCamera();set_camera(camera,full,view)
                            renderer.update_scene(full.data,camera=camera,scene_option=full.visual.options())
                            pixels=renderer.render();assert float(pixels.std())>5
                            Image.fromarray(pixels).save(OUT/name)
                    finally:renderer.close()
                    drift=0.;fin_drift=0.
                    for _ in range(20):
                        full.step();diagnostic.step()
                        drift=max(drift,float(np.max(np.abs(full.q-diagnostic.q))))
                        for name in ('base_link','link_001','link_003','link_004','link_005'):
                            # Native xposes can be pre-integration caches (especially
                            # on the kinematic rail). Compare both independent render
                            # hierarchies recomputed from authoritative post-step qpos.
                            dst=m.body(name).id;src=diagnostic.model.body(name).id
                            reference=diagnostic.data.xpos[src]
                            fin_drift=max(fin_drift,float(np.max(np.abs(full.data.xpos[dst]-reference))))
                        assert not full.finished
                    state.update(full_vs_diagnostic_qpos_max_error=drift,body_and_fin_pose_max_error_m=fin_drift)
                    assert drift<1e-6 and fin_drift<1e-5,(drift,fin_drift)
                    for seed in [43,42]:
                        full.reset(seed);diagnostic.reset(seed)
                        np.testing.assert_array_equal(full.q,diagnostic.q)
                        hook=full.data.site_xpos[m.site('rail_band_slider_l').id]
                        assert np.isfinite(hook).all()
                    # A render/snapshot must leave actual simulation state untouched.
                    before=full.env._wq.clone();full.sync_render()
                    np.testing.assert_array_equal(before.cpu(),full.env._wq.cpu())
                    state.update(reset_same_and_new_seed=True,render_does_not_advance_physics=True,runtime_cpu_dynamics_calls=0)
                full.close();diagnostic.close()
        state['status']='passed';save();print(json.dumps(state,indent=2))
    except Exception as exc:state.update(status='failed',error=str(exc));save();raise
if __name__=='__main__':main()
