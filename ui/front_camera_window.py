"""Display the front camera alongside the simulation viewer.

detector=False: native MJCF camera view of this trial, no detector.
detector=True: the nose camera image of the running trial (the picture the old
raw window showed), overlaid with the detector result computed for that same
frame: box when detected, otherwise an explicit on-image status.

Capture + detection run in a worker thread on a copy of the simulator state,
so the display does not slow the physics loop. The main thread only submits
state snapshots and blits finished (frame, result) pairs; a pair is never mixed
with another frame's result.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from pathlib import Path
import threading
import time
import numpy as np

DISPLAY_HZ = 15
# True: the image is the nose camera view itself (same as key 3 / the old "GC4653 Front
# Camera" window, full FOV, no crop). False: the board-matched sensor pipeline image
# (front_camera.json sensor: intrinsics, YUV420, centre crop; much narrower FOV).
NATIVE_VIEW = True
TITLE = 'GC4653 Front Camera'
# status: (text, text colour RGB)
STATUS = {
    'detected': ('已检出 绿色圆形灯 | DETECTED', (90, 255, 90)),
    'candidate': ('候选未确认 | GREEN CANDIDATE - SHAPE UNCONFIRMED', (255, 220, 0)),
    'not_detected': ('未检出 | NOT DETECTED', (255, 110, 110)),
    'skipped': ('本帧未执行检测 | NOT SAMPLED FOR DETECTION', (255, 255, 255)),
    'disabled': ('检测器已关闭 | DETECTOR OFF', (255, 255, 255)),
}
# MuJoCo's own font has no CJK glyphs; these fonts are optional and may be absent.
LABEL_FONTS = ('/mnt/c/Windows/Fonts/msyh.ttc', '/mnt/c/Windows/Fonts/simhei.ttf',
               '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
               '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc')


def resize_display(rgb, width, height):
    """Display-only scaling of a copy (smooth with Pillow, else nearest-neighbour)."""
    if rgb.shape[1] == width and rgb.shape[0] == height:
        return rgb
    try:
        from PIL import Image
        return np.asarray(Image.fromarray(rgb).resize((width, height), Image.BILINEAR))
    except ImportError:
        yy = np.minimum(np.arange(height)*rgb.shape[0]//height, rgb.shape[0]-1)
        xx = np.minimum(np.arange(width)*rgb.shape[1]//width, rgb.shape[1]-1)
        return np.ascontiguousarray(rgb[yy[:, None], xx])


def scaled_result(result, sx, sy):
    """Detector output in display pixels; observation stays at native size."""
    if not result['detected']:
        return result
    x0, y0, x1, y1 = result['bbox_xyxy']
    return dict(result,
                bbox_xyxy=[int(np.floor(x0*sx)), int(np.floor(y0*sy)), int(np.ceil(x1*sx)), int(np.ceil(y1*sy))],
                center_px=[result['center_px'][0]*sx, result['center_px'][1]*sy])


def load_label_font(size=22):
    """(font, has_cjk): a CJK TrueType font if this machine has one, else an ASCII default."""
    from PIL import ImageFont
    for path in LABEL_FONTS:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size), True
            except OSError:
                continue
    return ImageFont.load_default(size), False


def detect_frame(detector, packet):
    """Detector result for one captured frame; an older result is never reused."""
    if not packet['detection_due']:
        return dict(detected=False, status='skipped')
    result = detector.detect(packet['rgb'])
    if not detector.config['enabled']:
        status = 'disabled'
    elif result['detected']:
        status = 'detected' if result['shape_reliable'] else 'candidate'
    else:
        status = 'not_detected'
    return dict(result, status=status)


class FrontCameraWindow:
    def __init__(self, model, detector=False, sensor_overrides=None):
        import glfw
        import mujoco
        from front_camera import NAME, settings

        self.glfw = glfw
        self.mujoco = mujoco
        self.window = None
        self.context = None
        self.next_draw = 0.0
        self.displayed = False
        self.camera = None            # synchronous fallback only
        self.detector = None
        self.sensor_overrides = sensor_overrides
        self.config = None
        self.frame = None
        self.detection = {'status': None}
        self.font = self.cjk = None
        self.drawn = 0
        self.worker = None
        self.snapshot = None
        self.slot = None              # newest finished (packet, result) from the worker
        camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, NAME)
        if camera_id < 0:
            print("Front camera preview unavailable: model has no front camera.", flush=True)
            return
        if detector:
            from green_light_detector import GreenLightDetector
            self.config = settings(sensor_overrides=sensor_overrides)
            self.detector = GreenLightDetector()
            self.font, self.cjk = load_label_font()
        if not glfw.init():
            print("Front camera preview unavailable: GLFW initialization failed.", flush=True)
            self.close()
            return
        self.window = self.create_window()
        if not self.window:
            print("Front camera preview unavailable: could not open window.", flush=True)
            self.close()
            return
        try:
            glfw.make_context_current(self.window)
            glfw.swap_interval(0)
            self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_100)
            self.scene = mujoco.MjvScene(model, maxgeom=10000)
            self.camera_view = mujoco.MjvCamera()
            self.camera_view.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.camera_view.fixedcamid = camera_id
            self.option = mujoco.MjvOption()
            self.option.geomgroup[:2] = 1
            self.option.geomgroup[2:] = 0
            self.option.sitegroup[:] = 0
        except BaseException:
            self.close()
            raise
        finally:
            glfw.make_context_current(None)
        if detector:
            self.lock_aspect()
            self.start_worker(model)

    def create_window(self):
        # Native 1:1 pixels by default, capped to fit comfortably on screen for tall portrait sensors.
        if self.config is None:
            return self.glfw.create_window(640, 360, TITLE, None, None)
        w, h = int(self.config['width']), int(self.config['height'])
        max_h = 800
        if h > max_h:
            scale = max_h / float(h)
            w, h = max(240, round(w * scale)), max_h
        return self.glfw.create_window(w, h, TITLE, None, None)

    def lock_aspect(self):
        """Ask the window manager to keep the image aspect while the user drags (optional hint)."""
        glfw = self.glfw
        if hasattr(glfw, 'set_window_aspect_ratio'):
            try:
                glfw.set_window_aspect_ratio(self.window, self.config['width'], self.config['height'])
            except Exception:
                pass  # not supported by every backend; the drawn image stays undistorted anyway

    def start_worker(self, model):
        """Own the offscreen renderer inside its thread (GL contexts are thread-affine)."""
        self.snapshot = self.mujoco.MjData(model)
        self.request = threading.Event()
        self.stop = threading.Event()
        self.started = threading.Event()
        self.slot_lock = threading.Lock()
        self.worker_error = None
        self.worker = threading.Thread(target=self.worker_loop, args=(model,), name='gc4653-detection', daemon=True)
        self.worker.start()
        self.started.wait(20)
        if self.worker_error is not None:
            # GL in a thread is not supported everywhere: keep working, on the calling thread.
            print(f"Detection worker unavailable ({self.worker_error}); using the synchronous path.", flush=True)
            self.worker = None
            from front_camera import FrontCamera
            self.camera = FrontCamera(model, sensor_overrides=self.sensor_overrides, native_view=NATIVE_VIEW)

    def worker_loop(self, model):
        camera = None
        try:
            from front_camera import FrontCamera
            camera = FrontCamera(model, sensor_overrides=self.sensor_overrides, native_view=NATIVE_VIEW)
            self.started.set()  # unblock the constructor; failures below are logged, never hang startup
            while not self.stop.is_set():
                if not self.request.wait(0.02):
                    continue
                self.request.clear()
                packet = camera.sample(self.snapshot)
                if packet is not None:  # None = no capture tick since the previous snapshot
                    result = detect_frame(self.detector, packet)
                    with self.slot_lock:
                        self.slot = (packet, result)
            camera.close()
        except BaseException as error:
            import traceback
            traceback.print_exc()
            self.worker_error = repr(error)
            if camera is not None:
                camera.close()
        finally:
            self.started.set()

    def draw_label(self, rgb, status):
        """Draw the status text on a display copy; never on the sensor observation."""
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return None
        if self.cjk:
            text = STATUS[status][0]
        else:  # no CJK font on this machine
            text = STATUS[status][0].split('|')[1].strip()
        pad = 10
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        left, top, right, bottom = draw.textbbox((pad, pad), text, font=self.font)
        draw.rectangle([left-6, top-4, right+6, bottom+4], fill=(0, 0, 0))
        draw.text((pad, pad), text, font=self.font, fill=STATUS[status][1])
        return np.asarray(image)

    def show(self, model, data):
        if not self.window:
            return
        now = time.perf_counter()
        if now < self.next_draw:
            return
        self.next_draw = now + 1 / DISPLAY_HZ
        glfw, mujoco = self.glfw, self.mujoco
        if glfw.window_should_close(self.window):
            self.close()
            return
        width, height = glfw.get_framebuffer_size(self.window)
        if not width or not height:
            return
        if self.config is not None:
            self.show_detection(model, data, width, height)
            return
        glfw.make_context_current(self.window)
        try:
            mujoco.mjv_updateScene(model, data, self.option, None, self.camera_view,
                                   mujoco.mjtCatBit.mjCAT_ALL, self.scene)
            mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.scene, self.context)
            glfw.swap_buffers(self.window)
            if not self.displayed:
                glfw.set_window_title(self.window, "GC4653 Front Camera | RAW - NO DETECTOR")
                self.displayed = True
        finally:
            glfw.make_context_current(None)

    def show_detection(self, model, data, width, height):
        glfw, mujoco = self.glfw, self.mujoco
        if self.worker is not None:
            with self.slot_lock:
                item, self.slot = self.slot, None   # show only whole frame/result pairs
            if item is not None:
                self.frame, self.detection = item
        else:
            packet = self.camera.sample(data)
            if packet is not None:
                self.frame = packet
                self.detection = detect_frame(self.detector, packet)
        if self.worker is not None and not self.request.is_set():
            # 0.15 ms state copy; the worker never reads live MjData.
            mujoco.mj_copyData(self.snapshot, model, data)
            self.request.set()
        if self.frame is None:
            return  # nothing captured yet; no frame, no box, no status
        glfw.make_context_current(self.window)
        try:
            rgb = self.frame['rgb']
            # Keep the image aspect ratio inside any window size: scale uniformly and
            # centre it; the remaining border stays black. Display only.
            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            scale = min(width/rgb.shape[1], height/rgb.shape[0])
            dw, dh = max(1, round(rgb.shape[1]*scale)), max(1, round(rgb.shape[0]*scale))
            left, top = (width-dw)//2, (height-dh)//2
            shown = resize_display(rgb, dw, dh)
            # No detection for this frame means no box; an older box is never redrawn.
            if self.detection['detected']:
                from green_light_detector import annotate
                shown = annotate(shown, scaled_result(self.detection, dw/rgb.shape[1], dh/rgb.shape[0]))
            # Vision reward zone: keep the green light inside this centre rectangle.
            # Drawn with the same projection the reward uses.
            from vision_zone import draw_box, native_pixel_box, sensor_pixel_box
            if NATIVE_VIEW:
                box = native_pixel_box(self.config, rgb.shape[1], rgb.shape[0])
            else:
                box = sensor_pixel_box(self.config)
            sx, sy = dw/rgb.shape[1], dh/rgb.shape[0]
            shown = draw_box(shown, (box[0]*sx, box[1]*sy, box[2]*sx, box[3]*sy))
            text = STATUS[self.detection['status']][0]
            if not self.cjk:
                text = text.split('|')[1].strip()
            labelled = self.draw_label(shown, self.detection['status'])
            canvas[top:top+dh, left:left+dw] = labelled if labelled is not None else shown
            mujoco.mjr_drawPixels(np.ascontiguousarray(canvas)[::-1].reshape(-1),
                                  None, mujoco.MjrRect(0, 0, width, height), self.context)
            if labelled is None:  # Pillow unavailable: English status in MuJoCo's own font
                mujoco.mjr_overlay(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                   mujoco.MjrRect(left, height-top-dh, dw, dh), text, '', self.context)
            glfw.swap_buffers(self.window)
            self.drawn += 1
            # Window-manager title fonts often lack CJK glyphs: keep the title ASCII.
            english = STATUS[self.detection['status']][0].split('|')[1].strip()
            glfw.set_window_title(self.window, f"GC4653 Front Camera | {english} | frame {self.frame['frame_index']}"
                                                 f" | sim {self.frame['capture_time_s']:.3f}s")
        finally:
            glfw.make_context_current(None)

    def close(self):
        if self.window:
            self.glfw.make_context_current(self.window)
            if self.context is not None:
                self.context.free()
                self.context = None
            self.glfw.make_context_current(None)
            self.glfw.destroy_window(self.window)
            self.window = None
        worker, self.worker = self.worker, None
        if worker is not None:
            self.stop.set()
            self.request.set()
            worker.join(3)
            if worker.is_alive():
                print('Detection worker did not stop within 3 s.', flush=True)
        if self.camera is not None:
            self.camera.close()
            self.camera = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
