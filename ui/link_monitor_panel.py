"""Desktop monitor & live-tuning panel for LicheeRV Nano <-> UART v2 <-> STM32 <-> 330Hz 4-Fin link.

Run in WSL:
    ~/.venvs/licheerv-sim/bin/python -B link_monitor_panel.py

Connects the current Warp B=1 preview using session-scoped warp_live_link JSON.
Warp is a statistical tensor timing model, not UART bytes/STM32 firmware.
The independent built-in UART byte exercise remains explicitly separate.
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import datetime
import json
import math
from pathlib import Path
import time
import numpy as np

from simulation_randomization import CONFIG as RANDOM_CONFIG, SERVO_LINK, settings as random_settings
from uart_v2_frames import encode_target
from vision_mcu_link import (
    LIVE_OVERRIDE_PATH,
    LIVE_STATE_PATH,
    VisionMcuFlightLoop,
    write_json_atomic,
)

from warp_link_bridge import LIVE_STATE_PATH,LIVE_OVERRIDE_PATH,atomic_json
from warp_link_settings import nominal_params,validate_params,RUNTIME_DEFAULTS

ROOT = _REPO_ROOT

# Parameter definitions: (key, label, unit, min_val, max_val, step, group)
PARAM_SPECS = [
    ("camera_fps", "相机标称采集帧率", "FPS", 20.0, 100.0, 1.0, "link"),
    ("detect_load_ms", "检出目标负载降帧耗时", "ms", 0.0, 35.0, 0.5, "link"),
    ("vision_tx_hz", "上位机串口发送频率", "Hz", 10.0, 100.0, 1.0, "link"),
    ("vision_delay_ms", "视觉基础处理延迟", "ms", 0.0, 60.0, 1.0, "link"),
    ("link_delay_ms", "串口基础延迟", "ms", 0.0, 50.0, 0.5, "link"),
    ("link_jitter_ms", "串口延迟抖动 (±)", "ms", 0.0, 20.0, 0.5, "link"),
    ("drop_probability", "链路丢包率", "prob", 0.0, 0.50, 0.01, "link"),
    ("corrupt_probability", "链路错帧率 (CRC)", "prob", 0.0, 0.20, 0.01, "link"),
    ("watchdog_ms", "STM32 看门狗超时", "ms", 20.0, 1000.0, 10.0, "servo"),
    ("servo_pwm_hz", "舵机 PWM 刷新频率", "Hz", 50.0, 500.0, 10.0, "servo"),
    ("servo_rate_deg_s", "舵机转速上限", "°/s", 10.0, SERVO_LINK["servo_rate_deg_s"][2], 1.0, "servo"),
    ("servo_lag_ms", "舵机一阶滞后", "ms", 0.0, 200.0, 2.0, "servo"),
    ("angle_limit_deg", "尾板角度限幅 (±)", "°", 1.0, 60.0, 1.0, "servo"),
]

PRESETS = {
    "标准默认": dict(
        camera_fps=80.0, detect_load_ms=6.0, vision_tx_hz=50.0, vision_delay_ms=11.0,
        link_delay_ms=3.0, link_jitter_ms=1.0, drop_probability=0.0, corrupt_probability=0.0,
        watchdog_ms=200.0, servo_pwm_hz=330.0, servo_rate_deg_s=180.0, servo_lag_ms=35.0, angle_limit_deg=25.0,
    ),
    "重载视觉降帧 (45FPS)": dict(
        camera_fps=80.0, detect_load_ms=15.0, vision_tx_hz=50.0, vision_delay_ms=12.0,
        link_delay_ms=5.0, link_jitter_ms=2.0, drop_probability=0.01, corrupt_probability=0.0,
        watchdog_ms=200.0, servo_pwm_hz=330.0, servo_rate_deg_s=180.0, servo_lag_ms=35.0, angle_limit_deg=25.0,
    ),
    "高延迟压力 (35ms)": dict(
        camera_fps=80.0, detect_load_ms=8.0, vision_tx_hz=50.0, vision_delay_ms=20.0,
        link_delay_ms=15.0, link_jitter_ms=4.0, drop_probability=0.02, corrupt_probability=0.01,
        watchdog_ms=200.0, servo_pwm_hz=330.0, servo_rate_deg_s=150.0, servo_lag_ms=50.0, angle_limit_deg=25.0,
    ),
    "恶劣丢包/错帧": dict(
        camera_fps=80.0, detect_load_ms=6.0, vision_tx_hz=50.0, vision_delay_ms=11.0,
        link_delay_ms=6.0, link_jitter_ms=3.0, drop_probability=0.15, corrupt_probability=0.08,
        watchdog_ms=120.0, servo_pwm_hz=330.0, servo_rate_deg_s=150.0, servo_lag_ms=40.0, angle_limit_deg=25.0,
    ),
}


def load_initial_params():
    base = dict(PRESETS["标准默认"])
    try:
        cfg = random_settings()
        sl = cfg.get("servo_link", {})
        for k in ("angle_limit_deg", "servo_rate_deg_s", "servo_lag_ms", "link_delay_ms",
                  "link_jitter_ms", "drop_probability", "corrupt_probability", "watchdog_ms"):
            if k in sl and "value" in sl[k]:
                base[k] = float(sl[k]["value"])
    except Exception:
        pass
    base.update(nominal_params(random_settings()))
    if False:  # never adopt stale overrides from a different preview session
        try:
            ov = json.loads(LIVE_OVERRIDE_PATH.read_text(encoding="utf-8"))
            for k in base:
                if k in ov:
                    base[k] = float(ov[k])
        except Exception:
            pass
    return base


def save_to_unified_config(params, config_path=None):
    """Save servo_link parameters back into simulation_randomization.json with automatic backup."""
    params=validate_params(params)
    target=Path(config_path or RANDOM_CONFIG)
    cfg = random_settings(target)
    sl = cfg["servo_link"]
    sl["randomization_enabled"]=False  # sliders describe fixed values, not unseen random samples
    cfg["camera_randomization"]["capture_fps"]=params["camera_fps"]
    cfg["link_runtime"]={k:params[k] for k in RUNTIME_DEFAULTS}
    for k in ("angle_limit_deg", "servo_rate_deg_s", "servo_lag_ms", "link_delay_ms",
              "link_jitter_ms", "drop_probability", "corrupt_probability", "watchdog_ms"):
        if k in sl and k in params:
            val = float(params[k])
            sl[k]["value"] = round(val, 4)
            lo, hi = sl[k]["range"]
            if val < lo:
                sl[k]["range"][0] = round(val, 4)
            if val > hi:
                sl[k]["range"][1] = round(val, 4)
    backup_dir = target.parent / "runs" / "link_panel_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / (datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
    backup.write_bytes(target.read_bytes())
    tmp = target.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    random_settings(tmp)  # validate before atomic replace
    tmp.replace(target)
    return backup


class BuiltinLinkSimulator:
    """Self-contained 1000 Hz link exercise driving the real UART v2 + STM32 + 330Hz Servo classes."""

    def __init__(self, params):
        self.params = dict(params)
        self.loop = VisionMcuFlightLoop(
            params, mode="guided", seed=42, vision_delay_ms=params["vision_delay_ms"]
        )
        self.sim_time_s = 0.0
        self.seq = 0
        self.next_cap_s = 0.0
        self.next_tx_s = 0.0
        self.next_imu_s = 0.0
        self._rng = np.random.default_rng(77)

    def reset(self):
        self.loop.reset()
        self.sim_time_s = 0.0
        self.seq = 0
        self.next_cap_s = 0.0
        self.next_tx_s = 0.0
        self.next_imu_s = 0.0
        self._rng = np.random.default_rng(77)
        self.loop.live_effective_fps = float(self.params.get("camera_fps", 80.0))
        self.loop.live_proc_delay_ms = float(self.params.get("vision_delay_ms", 11.0))
        self.loop.live_load_overruns = 0

    def apply_params(self, params):
        self.params = dict(params)
        self.loop.apply_live_config(params)

    def advance(self, dt_wall_s=0.05):
        steps = max(1, min(100, int(round(dt_wall_s / 0.001))))
        tx_hz = max(5.0, float(self.params.get("vision_tx_hz", 50.0)))
        cam_fps = max(15.0, float(self.params.get("camera_fps", 80.0)))
        base_ms = float(self.params.get("vision_delay_ms", 11.0))
        load_ms = float(self.params.get("detect_load_ms", 6.0))
        for _ in range(steps):
            t = self.sim_time_s
            detected = (t % 4.0) < 3.65
            # Dynamic camera capture + detection load (blob area grows as ship approaches target)
            if t + 1e-9 >= self.next_cap_s:
                area_px = 40.0 + 180.0 * (0.5 + 0.5 * math.sin(2.0 * math.pi * 0.25 * t)) if detected else 0.0
                jitter_ms = float(self._rng.uniform(-1.0, 1.5))
                if detected:
                    area_scale = min(1.8, 0.75 + 0.04 * math.sqrt(area_px))
                    proc_ms = max(2.0, base_ms + load_ms * area_scale + jitter_ms)
                else:
                    proc_ms = max(2.0, base_ms + jitter_ms)
                nom_ms = 1000.0 / cam_fps
                act_ms = max(nom_ms, proc_ms)
                if proc_ms > nom_ms:
                    self.loop.live_load_overruns += 1
                self.loop.live_effective_fps = 0.75 * self.loop.live_effective_fps + 0.25 * (1000.0 / act_ms)
                self.loop.live_proc_delay_ms = proc_ms
                self.next_cap_s = t + act_ms / 1000.0

            if t + 1e-9 >= self.next_tx_s:
                while self.next_tx_s <= t + 1e-9:
                    self.next_tx_s += 1.0 / tx_hz
                yaw_err = 8.0 * math.sin(2.0 * math.pi * 0.45 * t) if detected else 0.0
                pitch_err = 6.0 * math.cos(2.0 * math.pi * 0.35 * t) if detected else 0.0
                vyaw = 8.0 * 2.0 * math.pi * 0.45 * math.cos(2.0 * math.pi * 0.45 * t) if detected else 0.0
                vpitch = -6.0 * 2.0 * math.pi * 0.35 * math.sin(2.0 * math.pi * 0.35 * t) if detected else 0.0
                self.seq = (self.seq + 1) % 256
                self.loop.downlink.send(
                    encode_target(self.seq, detected, yaw_err, pitch_err, vyaw, vpitch, 15.0),
                    t,
                    extra_delay_s=self.loop.live_proc_delay_ms / 1000.0,
                )
            imu_row = None
            if t + 1e-9 >= self.next_imu_s:
                while self.next_imu_s <= t + 1e-9:
                    self.next_imu_s += 0.005  # 200 Hz IMU
                imu_row = dict(measured_gyro_x=0.05 * math.sin(t), measured_gyro_y=0.05 * math.cos(t), measured_gyro_z=0.02)
            self.loop.step(None, None, t, 0.001, imu_row=imu_row)
            self.sim_time_s += 0.001
        return self.loop.live_snapshot(self.sim_time_s, phase="DEMO_RUN", source="builtin_demo")


class LinkMonitorPanel:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk, messagebox
        import tkinter.font as tkfont

        self.tk = tk
        self.ttk = ttk
        self.messagebox = messagebox
        self.root = root

        families = tkfont.families(root)
        family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei") if f in families), "sans-serif")
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont"):
            tkfont.nametofont(name).configure(family=family, size=10)
        self.font_title = (family, 13, "bold")
        self.font_card = (family, 11, "bold")
        self.font_body = (family, 10)
        self.font_mono = (family, 10, "bold")

        root.title("上下位机通信与四尾板链路监控调参面板")
        root.geometry("1260x820")
        root.configure(bg="#F1F5F9")

        self.params = load_initial_params()
        self.vars = {}
        self.auto_apply = tk.BooleanVar(value=True)
        self.demo_running = False
        self.demo_sim = BuiltinLinkSimulator(self.params)

        self._build_header()
        self._build_pipeline_cards()
        self._build_controls()
        self._apply_overrides(silent=True)
        self._refresh_loop()

    def _build_header(self):
        tk = self.tk
        hdr = tk.Frame(self.root, bg="#0F172A", padx=16, pady=10)
        hdr.pack(fill="x")
        tk.Label(
            hdr, text="上下位机全链路实时监控与延迟/频率调参面板",
            font=self.font_title, fg="#FFFFFF", bg="#0F172A",
        ).pack(side="left")
        self.status_badge = tk.Label(
            hdr, text=" 等待 3D 试飞连接（可点击下方启动内置演练） ",
            font=self.font_body, fg="#E2E8F0", bg="#334155", padx=10, pady=3,
        )
        self.status_badge.pack(side="right")

    def _make_card(self, parent, title, header_bg):
        tk = self.tk
        outer = tk.Frame(parent, bg="#FFFFFF", highlightbackground="#CBD5E1", highlightthickness=1)
        head = tk.Frame(outer, bg=header_bg, padx=10, pady=6)
        head.pack(fill="x")
        tk.Label(head, text=title, font=self.font_card, fg="#FFFFFF", bg=header_bg).pack(anchor="w")
        body = tk.Frame(outer, bg="#FFFFFF", padx=10, pady=8)
        body.pack(fill="both", expand=True)
        return outer, body

    def _kv_row(self, parent, label_text):
        tk = self.tk
        row = tk.Frame(parent, bg="#FFFFFF")
        row.pack(fill="x", pady=2)
        tk.Label(row, text=label_text, font=self.font_body, fg="#475569", bg="#FFFFFF").pack(side="left")
        val_lbl = tk.Label(row, text="--", font=self.font_mono, fg="#0F172A", bg="#FFFFFF")
        val_lbl.pack(side="right")
        return val_lbl

    def _build_pipeline_cards(self):
        tk = self.tk
        wrap = tk.Frame(self.root, bg="#F1F5F9", padx=14, pady=10)
        wrap.pack(fill="x")
        for col in (0, 2, 4, 6):
            wrap.grid_columnconfigure(col, weight=1, uniform="cards")

        # Card 1: LicheeRV Nano (Upper)
        c1, b1 = self._make_card(wrap, "① 上位机 LicheeRV Nano (视觉)", "#15803D")
        c1.grid(row=0, column=0, sticky="nsew")
        self.lbl_nano_cap = self._kv_row(b1, "采集帧率 (标称/实时):")
        self.lbl_nano_hz = self._kv_row(b1, "串口发送 (CMD 0x01):")
        self.lbl_nano_det = self._kv_row(b1, "绿灯识别 / 耗时:")
        self.lbl_nano_los = self._kv_row(b1, "视线角 Yaw / Pitch:")
        self.lbl_nano_tx = self._kv_row(b1, "TX(0x01) / RX(0x02):")

        tk.Label(wrap, text="──▶\n0x01\n◀──\n0x02", font=self.font_mono, fg="#0369A1", bg="#F1F5F9").grid(row=0, column=1, padx=4)

        # Card 2: UART v2 Channel
        c2, b2 = self._make_card(wrap, "② UART v2 拟真通信链路", "#0369A1")
        c2.grid(row=0, column=2, sticky="nsew")
        self.lbl_uart_total_lat = self._kv_row(b2, "端到端平均总延迟:")
        self.lbl_uart_cfg_lat = self._kv_row(b2, "视觉+串口配置延迟:")
        self.lbl_uart_inflight = self._kv_row(b2, "在途缓冲帧数:")
        self.lbl_uart_drop = self._kv_row(b2, "丢包数 (Drop):")
        self.lbl_uart_crc = self._kv_row(b2, "错帧 / CRC 拦截:")

        tk.Label(wrap, text="──▶\nA5 5A\nCRC16", font=self.font_mono, fg="#0369A1", bg="#F1F5F9").grid(row=0, column=3, padx=4)

        # Card 3: STM32 MCU (Lower)
        c3, b3 = self._make_card(wrap, "③ 下位机 STM32 电控", "#1D4ED8")
        c3.grid(row=0, column=4, sticky="nsew")
        self.lbl_mcu_state = self._kv_row(b3, "当前状态机:")
        self.lbl_mcu_hz = self._kv_row(b3, "内环 / 回传频率:")
        self.lbl_mcu_rx = self._kv_row(b3, "有效收包 (RX_OK):")
        self.lbl_mcu_wdg = self._kv_row(b3, "看门狗超时次数:")
        self.lbl_mcu_vcmd = self._kv_row(b3, "三轴指令 P / Y / R:")

        tk.Label(wrap, text="──▶\nPWM\n330Hz", font=self.font_mono, fg="#7C3AED", bg="#F1F5F9").grid(row=0, column=5, padx=4)

        # Card 4: 4 Tail Servos
        c4, b4 = self._make_card(wrap, "④ 四尾板舵机 PTK7350MG-D", "#6D28D9")
        c4.grid(row=0, column=6, sticky="nsew")
        self.lbl_srv_hz = self._kv_row(b4, "PWM 刷新频率 / 次数:")
        self.lbl_srv_dyn = self._kv_row(b4, "限速 / 滞后:")
        self.fin_canvas = tk.Canvas(b4, height=112, bg="#F8FAFC", highlightthickness=0)
        self.fin_canvas.pack(fill="x", pady=(6, 0))

    def _build_controls(self):
        tk, ttk = self.tk, self.ttk
        main = tk.Frame(self.root, bg="#F1F5F9", padx=14, pady=4)
        main.pack(fill="both", expand=True)
        main.grid_columnconfigure(0, weight=1)
        main.grid_columnconfigure(1, weight=1)

        left_box = tk.LabelFrame(main, text=" 上位机与 UART v2 串口链路实时调参 ", font=self.font_card, bg="#FFFFFF", fg="#0F172A", padx=12, pady=8)
        left_box.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        right_box = tk.LabelFrame(main, text=" 下位机 STM32 与四尾板舵机实时调参 ", font=self.font_card, bg="#FFFFFF", fg="#0F172A", padx=12, pady=8)
        right_box.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        for key, label, unit, lo, hi, step, group in PARAM_SPECS:
            parent = left_box if group == "link" else right_box
            row = tk.Frame(parent, bg="#FFFFFF")
            row.pack(fill="x", pady=5)
            tk.Label(row, text=f"{label} ({unit})", width=22, anchor="w", font=self.font_body, bg="#FFFFFF", fg="#1E293B").pack(side="left")
            var = tk.DoubleVar(value=self.params[key])
            self.vars[key] = var
            val_lbl = tk.Label(row, text=f"{self.params[key]:g}", width=7, anchor="e", font=self.font_mono, bg="#FFFFFF", fg="#0369A1")
            val_lbl.pack(side="right")

            def _on_slide(v, k=key, lbl=val_lbl, st=step):
                fv = round(float(v) / st) * st
                self.params[k] = round(fv, 4)
                lbl.config(text=f"{self.params[k]:.2f}" if st < 0.5 else f"{self.params[k]:.1f}")
                if self.auto_apply.get():
                    self._apply_overrides(silent=True)

            scale = ttk.Scale(row, from_=lo, to=hi, variable=var, command=_on_slide)
            scale.pack(side="left", fill="x", expand=True, padx=8)
            var._val_lbl = val_lbl
            var._step = step

        # Quick Presets inside right_box
        preset_frame = tk.Frame(right_box, bg="#FFFFFF", pady=10)
        preset_frame.pack(fill="x", pady=(10, 0))
        tk.Label(preset_frame, text="快速测试场景预设：", font=self.font_card, bg="#FFFFFF", fg="#334155").pack(anchor="w", pady=(0, 6))
        btn_row = tk.Frame(preset_frame, bg="#FFFFFF")
        btn_row.pack(fill="x")
        for pname in PRESETS:
            ttk.Button(btn_row, text=pname, command=lambda n=pname: self._load_preset(n)).pack(side="left", padx=(0, 6), pady=2)

        tk.Label(
            right_box,
            text="提示：bash start_simulation.sh 启动同训练Warp预览。参数热改只针对当前预览会话，\n"
                 "Warp为张量等效链路（非UART字节/STM32固件）；内置演练是独立UART台架。训练不热改。",
            font=self.font_body, fg="#64748B", bg="#FFFFFF", justify="left",
        ).pack(anchor="w", pady=(12, 0))

        # Bottom Action Bar
        bar = tk.Frame(self.root, bg="#E2E8F0", padx=14, pady=10)
        bar.pack(fill="x")
        self.btn_demo = ttk.Button(bar, text="▶ 开始内置链路演练（无需开 3D 窗口）", command=self._toggle_demo)
        self.btn_demo.pack(side="left", padx=(0, 10))
        ttk.Button(bar, text="重置内置统计", command=self._reset_demo).pack(side="left", padx=(0, 14))
        ttk.Checkbutton(bar, text="拖动滑块实时生效", variable=self.auto_apply).pack(side="left", padx=(0, 12))
        ttk.Button(bar, text="立即应用到运行中的仿真", command=lambda: self._apply_overrides(silent=False)).pack(side="left", padx=(0, 10))
        ttk.Button(bar, text="保存到统一配置 (自动备份)", command=self._save_config).pack(side="right")

    def _load_preset(self, name):
        for k, v in PRESETS[name].items():
            self.params[k] = float(v)
            if k in self.vars:
                self.vars[k].set(v)
                st = self.vars[k]._step
                self.vars[k]._val_lbl.config(text=f"{v:.2f}" if st < 0.5 else f"{v:.1f}")
        self._apply_overrides(silent=True)

    def _apply_overrides(self, silent=True):
        try:
            params=validate_params(self.params)
            self.demo_sim.apply_params(params)
            state=json.loads(LIVE_STATE_PATH.read_text(encoding="utf-8")) if LIVE_STATE_PATH.exists() else {}
            connected=time.time()-state.get("wall_time_s",0)<2.5 and state.get("phase")!="CLOSED"
            self.request_revision=str(time.time_ns())
            if connected:
                atomic_json(LIVE_OVERRIDE_PATH,dict(target_session=state["session_id"],revision=self.request_revision,params=params))
            if not silent:
                self.messagebox.showinfo("请求已提交" if connected else "仅台架已应用", "等待Warp状态回读确认；热改会清空旧时序队列。" if connected else "未连接Warp预览；只应用到内置UART台架，没有修改仿真或训练。")
        except Exception as exc:
            if not silent:self.messagebox.showerror("未应用",str(exc))

    def _save_config(self):
        try:
            backup = save_to_unified_config(self.params)
            self._apply_overrides(silent=True)
            self.messagebox.showinfo("保存成功", f"已保存全部13项参数；servo_link随机化已关闭以使用滑块固定值。重启预览/训练生效。\n原配置备份：{backup.name}")
        except Exception as e:
            self.messagebox.showerror("保存失败", str(e))

    def _toggle_demo(self):
        self.demo_running = not self.demo_running
        self.btn_demo.config(text="⏸ 暂停内置链路演练" if self.demo_running else "▶ 开始内置链路演练（无需开 3D 窗口）")

    def _reset_demo(self):
        self.demo_sim.reset()
        self.demo_sim.apply_params(self.params)

    def _draw_fin_bars(self, targets, actuals, limit_deg):
        c = self.fin_canvas
        c.delete("all")
        w = max(c.winfo_width(), 240)
        mid = int(w * 0.54)
        half_span = max(35, int(w * 0.28))
        names = ("尾板1 (001)", "尾板2 (003)", "尾板3 (004)", "尾板4 (005)")
        lim = max(float(limit_deg), 5.0)
        for i in range(4):
            y = 14 + i * 26
            c.create_text(4, y, text=names[i], anchor="w", font=self.font_body, fill="#334155")
            c.create_rectangle(mid - half_span, y - 7, mid + half_span, y + 7, fill="#E2E8F0", outline="")
            c.create_line(mid, y - 9, mid, y + 9, fill="#94A3B8")
            # Target bar (light purple)
            t_px = int(np.clip(targets[i] / lim, -1.0, 1.0) * half_span)
            c.create_rectangle(mid, y - 6, mid + t_px, y + 6, fill="#C4B5FD", outline="")
            # Actual servo bar (deep purple)
            a_px = int(np.clip(actuals[i] / lim, -1.0, 1.0) * half_span)
            c.create_rectangle(mid, y - 3, mid + a_px, y + 3, fill="#6D28D9", outline="")
            c.create_text(w - 4, y, text=f"{actuals[i]:+5.1f}°", anchor="e", font=self.font_mono, fill="#4C1D95")

    def _render_warp_snapshot(self,snap):
        cfg=snap['config'];c=snap['counters']
        ack=(getattr(self,'request_revision',None)==snap.get('applied_revision') and snap.get('applied_revision') is not None)
        msg='热改已回读' if ack else '读取实际参数；尚未确认本次热改'
        if snap.get('error'):msg='请求失败: '+snap['error']
        self.status_badge.config(text=f"Warp张量等效链路 | {snap['phase']} | {msg}",bg='#15803D',fg='#FFFFFF')
        self.lbl_nano_cap.config(text=f"{cfg['camera_fps']:.0f} FPS / 捕获{c['capture']}")
        self.lbl_nano_hz.config(text=f"视觉交付 {cfg['vision_tx_hz']:.0f}Hz / {c['vision_delivered']}")
        self.lbl_nano_det.config(text=f"{snap['detected']} / 解析感知（非RGB）")
        self.lbl_nano_los.config(text='本模式不运行UART视线角控制器')
        self.lbl_nano_tx.config(text=f"策略指令 {c['command_tx']} / 无0x02字节回传")
        self.lbl_uart_total_lat.config(text='统计等效队列，非逐字节UART')
        self.lbl_uart_cfg_lat.config(text=f"{cfg['vision_delay_ms']:.1f}ms视觉 / {cfg['link_delay_ms']:.1f}ms指令")
        self.lbl_uart_inflight.config(text=str(snap['command_inflight']))
        self.lbl_uart_drop.config(text=str(c['drop']))
        self.lbl_uart_crc.config(text=f"等效损坏拒收 {c['crc_reject']}")
        self.lbl_mcu_state.config(text='PPO/开环动作→四尾板；非STM32内环')
        self.lbl_mcu_hz.config(text=f"IMU {snap['imu_hz']:.0f} / 指令{snap['command_hz']:.0f}Hz")
        self.lbl_mcu_rx.config(text=str(c['command_rx']))
        self.lbl_mcu_wdg.config(text=str(snap['watchdog_trips']))
        self.lbl_mcu_vcmd.config(text='未建模MCU固件；不伪造三轴指令')
        self.lbl_srv_hz.config(text=f"{cfg['servo_pwm_hz']:.0f}Hz / {c['pwm']}")
        self.lbl_srv_dyn.config(text=f"{cfg['servo_rate_deg_s']:.0f}°/s / {cfg['servo_lag_ms']:.1f}ms")
        self._draw_fin_bars(snap['fin_target_deg'],snap['joint_actual_deg'],cfg['angle_limit_deg'])

    def _render_snapshot(self, snap, connected_3d=False):
        if snap.get("source")=="warp_preview":
            return self._render_warp_snapshot(snap)
        nano = snap["nano"]
        dl = snap["downlink"]
        mcu = snap["stm32"]
        cfg = snap["config"]

        if connected_3d:
            self.status_badge.config(text=f" ● 已连接 3D 试飞仿真 | {snap['phase']} | t={snap['sim_time_s']:.2f}s ", bg="#15803D", fg="#FFFFFF")
        elif self.demo_running:
            self.status_badge.config(text=f" ● 内置链路演练中 | t={snap['sim_time_s']:.2f}s ", bg="#0369A1", fg="#FFFFFF")
        else:
            self.status_badge.config(text=" ○ 等待 3D 试飞连接（可点左下角开始内置演练） ", bg="#334155", fg="#E2E8F0")

        nom_fps = float(nano.get("nominal_camera_fps", cfg.get("camera_fps", 80.0)))
        eff_fps = float(nano.get("effective_camera_fps", nom_fps))
        proc_ms = float(nano.get("proc_delay_ms", cfg.get("vision_delay_ms", 11.0)))
        self.lbl_nano_cap.config(
            text=f"{nom_fps:.0f} → {eff_fps:.1f} FPS",
            fg="#B45309" if eff_fps < 0.85 * nom_fps else "#15803D",
        )
        self.lbl_nano_hz.config(text=f"{nano['tx_hz']:.0f} Hz (超载 {nano.get('load_overruns', 0)})")
        det_txt = f"已检出 ({proc_ms:.1f}ms)" if nano["detected"] else f"未检出 ({proc_ms:.1f}ms)"
        self.lbl_nano_det.config(text=det_txt, fg="#15803D" if nano["detected"] else "#DC2626")
        los = "-- / --" if nano["yaw_deg"] is None else f"{nano['yaw_deg']:+.1f}° / {nano['pitch_deg']:+.1f}°"
        self.lbl_nano_los.config(text=los)
        self.lbl_nano_tx.config(text=f"{nano['tx_frames']} / {nano['rx_mcu_frames']}")

        self.lbl_uart_total_lat.config(text=f"{dl['mean_latency_ms']:.1f} ms")
        self.lbl_uart_cfg_lat.config(text=f"{cfg['vision_delay_ms']:.0f} + {cfg['link_delay_ms']:.1f} ± {cfg['link_jitter_ms']:.1f} ms")
        self.lbl_uart_inflight.config(text=str(dl.get("in_flight", 0)))
        self.lbl_uart_drop.config(text=f"{dl['dropped_frames']} ({cfg['drop_probability']*100:.0f}%)")
        self.lbl_uart_crc.config(text=f"{dl['corrupted_frames']} / 拦截 {mcu['rx_crc_errors']}")

        st_color = "#15803D" if mcu["state"] == "VISION_GUIDED" else ("#B45309" if mcu["state"] == "GLIDE_HOLD" else "#1D4ED8")
        self.lbl_mcu_state.config(text=mcu["state"], fg=st_color)
        self.lbl_mcu_hz.config(text=f"{mcu['imu_hz']:.0f} Hz / {mcu['tx_hz']:.0f} Hz")
        self.lbl_mcu_rx.config(text=str(mcu["rx_valid_frames"]))
        self.lbl_mcu_wdg.config(text=str(mcu["watchdog_trips"]), fg="#DC2626" if mcu["watchdog_trips"] > 0 else "#0F172A")
        vc = mcu["virtual_cmd_deg"]
        self.lbl_mcu_vcmd.config(text=f"{vc[0]:+.1f} / {vc[1]:+.1f} / {vc[2]:+.1f}°")

        self.lbl_srv_hz.config(text=f"{mcu['servo_pwm_hz']:.0f} Hz / {mcu['servo_pwm_updates']}")
        self.lbl_srv_dyn.config(text=f"{mcu['servo_rate_deg_s']:.0f}°/s / {mcu['servo_lag_ms']:.0f}ms")
        self._draw_fin_bars(mcu["fin_target_deg"], mcu["servo_actual_deg"], cfg["angle_limit_deg"])

    def _refresh_loop(self):
        snap = None
        connected_3d = False
        if LIVE_STATE_PATH.exists():
            try:
                cand = json.loads(LIVE_STATE_PATH.read_text(encoding="utf-8"))
                if cand.get("source")=="warp_preview" and cand.get("phase")!="CLOSED" and time.time() - float(cand.get("wall_time_s", 0.0)) <= 2.5:
                    snap = cand
                    connected_3d = True
            except Exception:
                pass
        if snap is None:
            if self.demo_running:
                snap = self.demo_sim.advance(0.05)
            else:
                snap = self.demo_sim.loop.live_snapshot(self.demo_sim.sim_time_s, phase="IDLE", source="idle")
        self._render_snapshot(snap, connected_3d=connected_3d)
        self.root.after(60, self._refresh_loop)


def self_test():
    """Headless built-in UART exercise; never touches live preview override files."""
    params = load_initial_params()
    sim = BuiltinLinkSimulator(params)
    for _ in range(6):
        snap1 = sim.advance(0.05)
    assert snap1["downlink"]["tx_frames"] >= 14, snap1["downlink"]
    assert snap1["stm32"]["servo_pwm_updates"] >= 95, snap1["stm32"]
    assert max(abs(x) for x in snap1["stm32"]["servo_actual_deg"]) > 0.5, snap1["stm32"]
    # Hot-update delay and PWM frequency mid-run!
    params["link_delay_ms"] = 25.0
    params["servo_pwm_hz"] = 100.0
    sim.apply_params(params)
    for _ in range(4):
        snap2 = sim.advance(0.05)
    assert snap2["config"]["link_delay_ms"] == 25.0
    assert snap2["config"]["servo_pwm_hz"] == 100.0
    print("PASS link_monitor_panel self-test:", json.dumps(dict(
        t_s=round(snap2["sim_time_s"], 3),
        tx=snap2["downlink"]["tx_frames"],
        rx_ok=snap2["stm32"]["rx_valid_frames"],
        mean_latency_ms=snap2["downlink"]["mean_latency_ms"],
        pwm_hz=snap2["config"]["servo_pwm_hz"],
        servo_deg=snap2["stm32"]["servo_actual_deg"],
    ), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run headless verification without opening GUI")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    from initialization_editor import chinese_fonts
    import tkinter as tk
    chinese_fonts()
    root = tk.Tk()
    LinkMonitorPanel(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
