#!/usr/bin/env python3
"""All-in-one LicheeRV Nano GC4653 snapshot capture + chessboard camera calibration tool.

Uses a built-in local web UI (http://127.0.0.1:8090) so it works with opencv-python-headless
without requiring cv2.imshow/highgui.

Usage:
    # 1. Interactive capture + one-click calibration in browser:
    python rl_vision/tools/calibrate_camera.py --host 10.56.72.1 --cols 9 --rows 6 --square-mm 25

    # 2. Calibrate from already saved images only:
    python rl_vision/tools/calibrate_camera.py --calibrate-only --cols 9 --rows 6 --square-mm 25
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np


def fetch_snapshot(url: str, timeout: float = 2.0) -> np.ndarray | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def run_calibration(image_dir: Path, cols: int, rows: int, square_mm: float) -> tuple[int, dict]:
    images = sorted(
        list(image_dir.glob("*.jpg"))
        + list(image_dir.glob("*.jpeg"))
        + list(image_dir.glob("*.png"))
    )
    if not images:
        msg = f"No images found in {image_dir}"
        print(f"[ERROR] {msg}")
        return 1, {"ok": False, "error": msg}

    pattern_size = (cols, rows)
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * (square_mm / 1000.0)

    obj_points: list[np.ndarray] = []
    img_points: list[np.ndarray] = []
    img_size: tuple[int, int] | None = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    print(f"\n[calib] Scanning {len(images)} image(s) for {cols}x{rows} inner corners...")
    used = 0
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = (gray.shape[1], gray.shape[0])
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
        if ok:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners2)
            used += 1
            print(f"  [OK]   {p.name}")
        else:
            print(f"  [SKIP] {p.name} (corners not found)")

    if used < 5 or img_size is None:
        msg = f"Only {used} valid chessboard images found (need at least 5, recommend 15~25)."
        print(f"\n[ERROR] {msg}")
        return 2, {"ok": False, "error": msg, "valid_images": used, "total_images": len(images)}

    rms, mtx, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, img_size, None, None)
    fx = float(mtx[0, 0])
    fy = float(mtx[1, 1])
    cx = float(mtx[0, 2])
    cy = float(mtx[1, 2])
    w, h = img_size
    hfov_deg = 2.0 * math.degrees(math.atan(w / (2.0 * fx)))
    vfov_deg = 2.0 * math.degrees(math.atan(h / (2.0 * fy)))
    dist_list = [float(x) for x in dist.ravel()]

    result = {
        "ok": True,
        "image_size": [w, h],
        "valid_images": used,
        "total_images": len(images),
        "pattern_inner_corners": [cols, rows],
        "square_mm": square_mm,
        "rms_reproj_error_px": round(float(rms), 4),
        "fx": round(fx, 2),
        "fy": round(fy, 2),
        "cx": round(cx, 2),
        "cy": round(cy, 2),
        "hfov_deg": round(hfov_deg, 2),
        "vfov_deg": round(vfov_deg, 2),
        "dist_coeffs": [round(x, 6) for x in dist_list],
    }
    out_json = image_dir / "calibration_result.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"CALIBRATION DONE  (valid={used}/{len(images)}, size={w}x{h})")
    print(f"  RMS Reprojection Error : {rms:.4f} px")
    print(f"  Estimated FOV          : HFOV={hfov_deg:.1f} deg, VFOV={vfov_deg:.1f} deg")
    print(f"  Distortion (k1..k3)    : {result['dist_coeffs']}")
    print("-" * 60)
    print(f"cam_fx: {fx:.1f}\ncam_fy: {fy:.1f}\ncam_cx: {cx:.1f}\ncam_cy: {cy:.1f}")
    print("=" * 60)
    print(f"Saved full report to: {out_json}")
    return 0, result


HTML_PAGE = """<!doctype html>
<html lang="zh"><meta charset="utf-8">
<title>LicheeRV Nano 相机内参标定</title>
<style>
  body { margin:0; background:#111923; color:#eef5ff; font:15px/1.5 system-ui,sans-serif; }
  main { max-width:1100px; margin:0 auto; padding:16px; }
  .bar { display:flex; gap:12px; align-items:center; flex-wrap:wrap; margin-bottom:12px; }
  button { padding:10px 18px; border:0; border-radius:8px; font-size:15px; font-weight:600; cursor:pointer; }
  #btnSave { background:#10b981; color:#041c13; }
  #btnCalib { background:#3b82f6; color:#fff; }
  .badge { padding:6px 12px; border-radius:6px; background:#1e293b; color:#cbd5e1; }
  img { width:100%; max-height:70vh; object-fit:contain; background:#000; border-radius:8px; border:1px solid #334155; }
  pre { background:#0b1220; padding:12px; border-radius:8px; overflow:auto; color:#86efac; }
</style>
<main>
  <div class="bar">
    <button id="btnSave" onclick="saveSnap()">拍照保存 (空格)</button>
    <button id="btnCalib" onclick="runCalib()">开始标定 (C)</button>
    <span class="badge" id="status">连接中...</span>
    <span class="badge" id="count">已保存: 0 张</span>
  </div>
  <img id="preview" src="/stream.mjpg" alt="实时标定预览">
  <pre id="out">提示：当画面上出现彩色棋盘格连线时，按【空格】或点击【拍照保存】，从不同角度拍 15~25 张后点【开始标定】。</pre>
</main>
<script>
async function pollStatus() {
  try {
    const r = await fetch('/status');
    const s = await r.json();
    document.getElementById('count').textContent = '已保存: ' + s.saved + ' 张';
    const st = document.getElementById('status');
    st.textContent = s.corners_ok ? '检测到棋盘格 (可拍照)' : '未检测到棋盘格 (' + s.pattern + ')';
    st.style.background = s.corners_ok ? '#065f46' : '#7c2d12';
  } catch (e) {}
}
setInterval(pollStatus, 300);

async function saveSnap() {
  const r = await fetch('/capture', {method:'POST'});
  const j = await r.json();
  document.getElementById('out').textContent = j.ok
    ? ('已保存: ' + j.file + ' (角点检测=' + j.corners_ok + ', 总计 ' + j.saved + ' 张)')
    : ('保存失败: ' + j.error);
}

async function runCalib() {
  document.getElementById('out').textContent = '正在计算相机内参，请稍候...';
  const r = await fetch('/calibrate', {method:'POST'});
  const j = await r.json();
  if (!j.ok) {
    document.getElementById('out').textContent = '标定失败: ' + j.error;
    return;
  }
  document.getElementById('out').textContent =
    '标定成功! 有效图片: ' + j.valid_images + '/' + j.total_images +
    ' | 重投影误差 RMS: ' + j.rms_reproj_error_px + ' px' +
    ' | 视场角: HFOV=' + j.hfov_deg + '° VFOV=' + j.vfov_deg + '°\\n\\n' +
    '可直接复制到 config.yaml:\\n' +
    'cam_fx: ' + j.fx + '\\n' +
    'cam_fy: ' + j.fy + '\\n' +
    'cam_cx: ' + j.cx + '\\n' +
    'cam_cy: ' + j.cy + '\\n\\n' +
    '畸变系数: ' + JSON.stringify(j.dist_coeffs);
}

document.addEventListener('keydown', (e) => {
  if (e.code === 'Space') { e.preventDefault(); saveSnap(); }
  else if (e.key === 'c' || e.key === 'C') { runCalib(); }
});
</script></html>
"""


def run_web_ui(url: str, save_dir: Path, cols: int, rows: int, square_mm: float, ui_port: int) -> int:
    save_dir.mkdir(parents=True, exist_ok=True)
    pattern_size = (cols, rows)
    lock = threading.Lock()
    state: dict = {
        "raw_img": None,
        "preview_jpg": b"",
        "corners_ok": False,
        "saved": len(list(save_dir.glob("calib_*.jpg"))),
    }
    stop_evt = threading.Event()

    def poller():
        while not stop_evt.is_set():
            img = fetch_snapshot(url)
            if img is not None:
                disp = img.copy()
                # Detect corners on 640x360 half-res for smooth live preview (full-res used during final calibrate)
                small = cv2.resize(img, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                ok, corners = cv2.findChessboardCorners(
                    gray, pattern_size, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK
                )
                if ok:
                    cv2.drawChessboardCorners(disp, pattern_size, corners * 2.0, ok)
                ok_enc, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok_enc:
                    with lock:
                        state["raw_img"] = img
                        state["preview_jpg"] = buf.tobytes()
                        state["corners_ok"] = bool(ok)
            time.sleep(0.03)

    th = threading.Thread(target=poller, daemon=True)
    th.start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.startswith("/stream.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last_jpg = b""
                try:
                    while not stop_evt.is_set():
                        with lock:
                            jpg = state["preview_jpg"]
                        if jpg and jpg is not last_jpg:
                            last_jpg = jpg
                            hdr = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n".encode()
                            self.wfile.write(hdr + jpg + b"\r\n")
                        time.sleep(0.03)
                except Exception:
                    pass
                return
            if self.path.startswith("/preview.jpg"):
                with lock:
                    jpg = state["preview_jpg"]
                if not jpg:
                    self.send_error(503, "Waiting for camera")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            elif self.path.startswith("/status"):
                with lock:
                    self._send_json({
                        "corners_ok": state["corners_ok"],
                        "saved": state["saved"],
                        "pattern": f"{cols}x{rows}",
                    })
            else:
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            if self.path == "/capture":
                with lock:
                    img = None if state["raw_img"] is None else state["raw_img"].copy()
                    ok = state["corners_ok"]
                if img is None:
                    self._send_json({"ok": False, "error": "尚未收到摄像头画面"})
                    return
                ts = time.strftime("%Y%m%d_%H%M%S")
                with lock:
                    state["saved"] += 1
                    idx = state["saved"]
                out_path = save_dir / f"calib_{idx:03d}_{ts}.jpg"
                cv2.imwrite(str(out_path), img)
                print(f"[saved] {out_path.name} (corners_ok={ok}, total={idx})")
                self._send_json({"ok": True, "file": out_path.name, "corners_ok": ok, "saved": idx})
            elif self.path == "/calibrate":
                _, res = run_calibration(save_dir, cols, rows, square_mm)
                self._send_json(res)
            else:
                self.send_error(404)

    srv = ThreadingHTTPServer(("127.0.0.1", ui_port), Handler)
    ui_url = f"http://127.0.0.1:{ui_port}/"
    print(f"[web] Calibration UI ready at {ui_url} (source: {url})")
    print("[web] Press Ctrl+C in terminal when finished.")
    webbrowser.open(ui_url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        srv.server_close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Capture snapshots from LicheeRV Nano and calibrate camera intrinsics")
    ap.add_argument("--host", default="10.56.72.1", help="LicheeRV Nano IP (default: 10.56.72.1)")
    ap.add_argument("--port", type=int, default=8081, help="Board HTTP preview port (default: 8081)")
    ap.add_argument("--ui-port", type=int, default=8090, help="Local web UI port (default: 8090)")
    ap.add_argument("--save-dir", default="rl_vision/calib_images", help="Directory to save snapshots")
    ap.add_argument("--cols", type=int, default=9, help="Chessboard inner corners per row (default: 9)")
    ap.add_argument("--rows", type=int, default=6, help="Chessboard inner corners per col (default: 6)")
    ap.add_argument("--square-mm", type=float, default=25.0, help="Chessboard square size in mm (default: 25.0)")
    ap.add_argument("--calibrate-only", action="store_true", help="Skip capture and calibrate existing images")
    args = ap.parse_args()

    save_dir = Path(args.save_dir).resolve()
    if args.calibrate_only:
        rc, _ = run_calibration(save_dir, args.cols, args.rows, args.square_mm)
        return rc

    url = f"http://{args.host}:{args.port}/snapshot.jpg"
    return run_web_ui(url, save_dir, args.cols, args.rows, args.square_mm, args.ui_port)


if __name__ == "__main__":
    raise SystemExit(main())
