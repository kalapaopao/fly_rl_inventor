"""GC4653 sensor-rate preview. Run in the same WSL Python environment as the scene."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from green_light_detector import GreenLightDetector, annotate
from vision_zone import draw_box, native_pixel_box, sensor_pixel_box


def preview_observation(packet, detector):
    if not packet['detection_due']:
        return {'detected': False, 'skipped': True, 'status': 'skipped'}
    result = detector.detect(packet['rgb'])
    if not detector.config['enabled']:
        status = 'disabled'
    else:
        status = 'green_candidate' if result['detected'] else 'not_detected'
    return dict(result, status=status)


def preview_label(result):
    if result['status'] == 'green_candidate':
        return f"GREEN CANDIDATE {result['center_px']}"
    return {'skipped': 'NOT SAMPLED FOR DETECTION',
            'disabled': 'DETECTOR OFF',
            'not_detected': 'NO GREEN CANDIDATE'}[result['status']]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--frames', type=int, default=0, help='0 = interactive; positive = save final PNG and timing report')
    parser.add_argument('--out', default='runs/sensor_preview')
    parser.add_argument('--raw-view', action='store_true',
                        help='display the native camera used by ship_launch_trial key 3')
    parser.add_argument('--pitch', type=float, default=None, help='optional preview pitch in degrees; 0 for a horizontal visibility check')
    args = parser.parse_args()
    if args.frames < 0:
        parser.error('--frames must be non-negative')
    if args.pitch is not None and (not np.isfinite(args.pitch) or not -90<=args.pitch<=90):
        parser.error('--pitch must be within -90..90 degrees')
    import glfw
    import mujoco
    import dart_base_scene as scene
    from front_camera import FrontCamera
    from launcher_position import LauncherPositionRandomizer
    from rail_pitch import sample_pose, heading_at_green, set_target
    with tempfile.TemporaryDirectory(prefix='gc4653_') as directory:
        dart = scene.write_patched_dart(str(Path(directory)/'dart.xml'))
        model = mujoco.MjModel.from_xml_string(scene.build_settling_scene_xml(dart))
    data = mujoco.MjData(model)
    position = LauncherPositionRandomizer(model, data, seed=args.seed).reset(model, data)
    pitch, offset = sample_pose(_REPO_ROOT / 'configs' / 'rail_randomization.json', args.seed)
    if args.pitch is not None:pitch=args.pitch
    yaw, _ = heading_at_green(model, data, 33)
    yaw += offset
    set_target(model, data, pitch, initialize=True, yaw_degrees=yaw)
    mujoco.mj_forward(model, data)
    camera = FrontCamera(model, native_view=args.raw_view)
    detector = None if args.raw_view else GreenLightDetector()
    detection={'detected':False}
    window, context = None, None
    records = []
    frame_count = 0
    started = time.perf_counter()
    try:
        if not args.frames:
            if not glfw.init():
                raise RuntimeError('GLFW initialization failed')
            width = camera.config['width'] if args.raw_view else camera.sensor.get('crop_width',1280)
            window = glfw.create_window(width, camera.config['height'], 'GC4653 sensor', None, None)
            if not window:
                raise RuntimeError('Cannot create preview window')
            glfw.make_context_current(window)
            glfw.swap_interval(0)
            context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
        while window is None or not glfw.window_should_close(window):
            packet = camera.sample(data)
            if packet is not None:
                frame_count += 1
                if detector is not None:
                    detection = preview_observation(packet, detector)
                    packet['green_light'] = detection
                if args.frames:
                    records.append({k:v for k,v in packet.items() if k != 'rgb'})
                if window:
                    glfw.make_context_current(window)
                    width, height = glfw.get_framebuffer_size(window)
                    rgb = packet['rgb'] if args.raw_view else annotate(packet['rgb'],detection)
                    if args.raw_view:
                        box = native_pixel_box(camera.config, rgb.shape[1], rgb.shape[0])
                    else:
                        box = sensor_pixel_box(camera.config)
                    rgb = draw_box(rgb, box)
                    # Display only: nearest-neighbour scaling, observation remains native size.
                    yy = np.minimum(np.arange(height)*rgb.shape[0]//height,rgb.shape[0]-1)
                    xx = np.minimum(np.arange(width)*rgb.shape[1]//width,rgb.shape[1]-1)
                    shown = np.ascontiguousarray(rgb[yy[:,None],xx][::-1])
                    mujoco.mjr_drawPixels(shown.reshape(-1), None, mujoco.MjrRect(0,0,width,height), context)
                    glfw.swap_buffers(window)
                    elapsed = time.perf_counter()-started
                    status = 'VIEW 3 RAW' if args.raw_view else preview_label(detection)
                    mode = "RAW PREVIEW" if args.raw_view else "STANDALONE DETECTOR"
                    glfw.set_window_title(window, f"{mode} | {status} | GC4653 {rgb.shape[1]}x{rgb.shape[0]} | nominal {camera.clock.fps:.1f} Hz | wall {frame_count/max(elapsed,.001):.1f} fps | sim {data.time:.3f}s")
                if args.frames and len(records) >= args.frames:
                    break
            set_target(model, data, pitch, yaw_degrees=yaw)
            mujoco.mj_step(model, data)
            if window:
                glfw.poll_events()
                delay = data.time-(time.perf_counter()-started)
                if delay > 0:
                    time.sleep(min(delay,.01))
        if args.frames:
            out = Path(args.out);out.mkdir(parents=True,exist_ok=True)
            scene.png_io.write_png(out/'sensor.png', camera.latest['rgb'])
            report = dict(config=camera.config, position=position, frames=records,
                          pitch_deg=pitch, yaw_deg=yaw,
                          wall_seconds=time.perf_counter()-started,
                          note='Simulation-time capture cadence; hardware throughput and exposure blur not calibrated.')
            if detector is not None:
                scene.png_io.write_png(out/'detected.png', draw_box(annotate(camera.latest['rgb'],detection), sensor_pixel_box(camera.config)))
                report['detector_config'] = detector.config
            else:
                report['image_mode'] = 'native_view_3'
            (out/'timing.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
            print(f"Saved {len(records)} frames metadata and final RGB to {out}")
    finally:
        if context:
            glfw.make_context_current(window);context.free()
        camera.close()
        if window:
            glfw.destroy_window(window)


if __name__ == '__main__':
    main()
