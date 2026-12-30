"""RL Training & Resource Control Panel (Tkinter Chinese GUI).

Allows adjusting CPU workers, PyTorch threads, batch size, process niceness, GPU/CPU device,
starting/pausing/resuming PPO training safely with checkpoints, and monitoring live
CPU/RAM/RTX 5060 GPU utilization plus training KPIs (FPS, Hit Rate, CEP miss distance).
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import argparse
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

PROJECT_ROOT = _REPO_ROOT
RUNS_ROOT = PROJECT_ROOT / "runs"
LIVE_STATUS_PATH = RUNS_ROOT / "live_train_status.json"
STOP_FLAG_PATH = RUNS_ROOT / "rl_train_stop.flag"

ENGINE_GPU = "GPU极速 (PyTorch CUDA)"
ENGINE_CPU = "CPU原生 (MuJoCo)"
ENGINE_WARP = "MuJoCo Warp (GPU)"
ENGINE_WARP_HIER = "MuJoCo Warp 分层 (Stage 2 外环)"

PRESETS_CPU = {
    "light": dict(label="轻量后台 (边用电脑边训)", n_envs=4, cpu_threads=2, batch_size=128, nice=10, device="cuda", save_freq=50_000, total_steps=3_000_000),
    "balanced": dict(label="日常均衡 (推荐)", n_envs=8, cpu_threads=4, batch_size=256, nice=5, device="cuda", save_freq=50_000, total_steps=5_000_000),
    "max": dict(label="全速挂机 (人离开/通宵)", n_envs=12, cpu_threads=6, batch_size=512, nice=0, device="cuda", save_freq=50_000, total_steps=5_000_000),
}

PRESETS_GPU = {
    # Benchmarked on the RTX 5060 (raw training loop, no eval): 8192 envs ~27k FPS,
    # 16384 ~52k FPS, 32768 ~77k FPS. save_freq is also the evaluation interval, and
    # one 15-episode CPU eval costs ~22 s, so keep it much larger than the old 500k.
    "light": dict(label="轻量后台 (边用电脑边训)", n_envs=4096, cpu_threads=2, batch_size=4096, nice=10, device="cuda", save_freq=1_000_000, total_steps=5_000_000),
    "balanced": dict(label="日常均衡 (推荐)", n_envs=16384, cpu_threads=4, batch_size=8192, nice=5, device="cuda", save_freq=2_000_000, total_steps=20_000_000),
    "max": dict(label="全速挂机 (人离开/通宵)", n_envs=32768, cpu_threads=4, batch_size=16384, nice=0, device="cuda", save_freq=5_000_000, total_steps=350_000_000),
}

# All three presets use identical Warp physics; resource scale only.
# Keep batch_size <= 4096 for high PPO update frequency and save_freq >= 2M to avoid eval overhead.
PRESETS_WARP = {
    "light": dict(PRESETS_GPU["light"], n_envs=2048, batch_size=2048, cpu_threads=2, save_freq=1_000_000),
    "balanced": dict(PRESETS_GPU["balanced"], n_envs=4096, batch_size=4096, cpu_threads=4, save_freq=2_000_000),
    "max": dict(PRESETS_GPU["max"], n_envs=8192, batch_size=4096, cpu_threads=4, save_freq=2_500_000),
}

for _preset in PRESETS_WARP.values():
    _preset.pop("total_steps",None)  # resource selection is not a training-duration policy

PRESETS = PRESETS_WARP


def check_warp_runtime() -> str | None:
    """Check the same interpreter used by the launched trainer; never install packages."""
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c",
             "import torch, warp, mujoco_warp; "
             "assert torch.cuda.is_available(), 'CUDA is not available to PyTorch'"],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)
    if result.returncode:
        return (result.stderr or result.stdout or f"exit={result.returncode}").strip()[-2000:]
    return None


def setup_chinese_fonts():
    if sys.platform.startswith("linux") and Path("/mnt/c/Windows/Fonts/msyh.ttc").exists():
        from xml.sax.saxutils import escape
        folder = RUNS_ROOT / "editor_fontconfig"
        folder.mkdir(parents=True, exist_ok=True)
        cfg = folder / "fonts.conf"
        cfg.write_text(
            '<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>'
            '<include ignore_missing="yes">/etc/fonts/fonts.conf</include>'
            '<dir>/mnt/c/Windows/Fonts</dir><cachedir>'
            + escape(str(folder / "cache"))
            + "</cachedir></fontconfig>",
            encoding="utf-8",
        )
        os.environ["FONTCONFIG_FILE"] = str(cfg)
        try:
            import ctypes
            import ctypes.util
            lib = ctypes.CDLL(ctypes.util.find_library("fontconfig"))
            lib.FcInitReinitialize()
        except Exception:
            pass


def resolve_run_dir(raw_path: str | Path | None) -> Path | None:
    """Resolve a run directory path across WSL (/mnt/x/...) and Windows (X:/...) environments."""
    if not raw_path:
        return None
    s = str(raw_path).strip()
    if not s:
        return None
    candidates: list[Path] = [Path(s)]
    # Translate WSL /mnt/<drive>/... <-> Windows <DRIVE>:/...
    m_wsl = re.match(r"^/mnt/([a-zA-Z])/(.*)$", s)
    if m_wsl:
        candidates.append(Path(f"{m_wsl.group(1).upper()}:/{m_wsl.group(2)}"))
    m_win = re.match(r"^([a-zA-Z]):[\\/](.*)$", s)
    if m_win:
        rest = m_win.group(2).replace("\\", "/")
        candidates.append(Path(f"/mnt/{m_win.group(1).lower()}/{rest}"))
    # Fallback by directory basename under local RUNS_ROOT
    base_name = re.split(r"[\\/]", s.rstrip("\\/"))[-1]
    if base_name:
        candidates.append(RUNS_ROOT / "rl_models" / base_name)
        candidates.append(RUNS_ROOT / base_name)
    for cand in candidates:
        try:
            if cand.exists() and cand.is_dir():
                return cand
        except OSError:
            continue
    return None


def _safe_float(val, default: float = float("nan")) -> float:
    if val is None:
        return default
    try:
        v = float(val)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def read_system_stats() -> dict:
    """Read Linux/WSL CPU load, RAM usage, and NVIDIA GPU utilization/VRAM."""
    stats = dict(cpu_pct=0.0, ram_used_gb=0.0, ram_total_gb=0.0, gpu_name="--", gpu_pct=0, vram_used=0, vram_total=0)
    try:
        # 1-min load average / cpu count as lightweight non-blocking CPU estimate
        ncpu = max(1, os.cpu_count() or 1)
        load1 = os.getloadavg()[0]
        stats["cpu_pct"] = min(100.0, 100.0 * load1 / ncpu)
    except Exception:
        pass
    try:
        meminfo = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                meminfo[parts[0].strip()] = int(parts[1].strip().split()[0])
        tot_kb = meminfo.get("MemTotal", 0)
        avail_kb = meminfo.get("MemAvailable", 0)
        stats["ram_total_gb"] = tot_kb / (1024 * 1024)
        stats["ram_used_gb"] = (tot_kb - avail_kb) / (1024 * 1024)
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            text=True,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 4:
                stats["gpu_name"] = parts[0]
                stats["gpu_pct"] = int(float(parts[1]))
                stats["vram_used"] = int(float(parts[2]))
                stats["vram_total"] = int(float(parts[3]))
    except Exception:
        pass
    return stats


def scan_checkpoints() -> list[tuple[str, str]]:
    """Return list of (display_label, run_dir_str) for existing resumable RL runs."""
    items = [("【新建一次全新训练】", "")]
    search_roots = [RUNS_ROOT / "rl_models", RUNS_ROOT]
    found: dict[Path, Path] = {}
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.iterdir():
            if p.is_dir() and (
                (p / "latest_model.zip").exists()
                or (p / "latest_outer_loop.pt").exists()
                or (p / "best_outer_loop.pt").exists()
            ):
                found[p.resolve()] = p
    dirs = sorted(found.values(), key=lambda p: p.stat().st_mtime, reverse=True)
    for d in dirs:
        step_txt = "?"
        rew_txt = "--"
        tgt_tag = ""
        st_path = d / "train_state.json"
        if st_path.exists():
            try:
                st = json.loads(st_path.read_text(encoding="utf-8"))
                tm = str(st.get("target_mode", "")).lower()
                if tm == "outpost":
                    tgt_tag = "[前哨] "
                elif tm == "base":
                    tgt_tag = "[基地] "
                step_txt = f"{int(st.get('num_timesteps', 0)):,}步"
                best = st.get("best_eval_metrics")
                last = st.get("last_eval")
                if best:
                    metric = (f"顶板{best.get('hit_rate_pct', 0):.0f}%/基地{best.get('base_hit_rate_pct', 0):.0f}% "
                              f"CEP {best.get('median_min_dist_m', 0):.2f}m")
                    if st.get("best_eval_step") is not None and st.get("best_eval_curriculum") is not None:
                        rew_txt = (f"best@{int(st['best_eval_step'])/1e6:.1f}M步 "
                                   f"cur={float(st['best_eval_curriculum']):.2f} {metric}")
                    else:
                        rew_txt = f"旧口径最佳 {metric}"
                elif last:
                    rew_txt = (f"尚无完整难度最佳 | 最近 顶板{last.get('hit_rate_pct', 0):.0f}% "
                               f"CEP {last.get('median_min_dist_m', 0):.2f}m")
            except Exception:
                pass
        items.append((f"{tgt_tag}{d.name}  ({step_txt} | {rew_txt})", str(d)))
    return items


class RlTrainPanel:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("RL Training & Resource Panel (RTX 5060 / PPO)")
        self.root.geometry("980x740")
        self.root.minsize(880, 660)

        self.proc: subprocess.Popen | None = None
        self.viewer_proc: subprocess.Popen | None = None
        self._viewer_err_tail: list[str] = []
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.sys_stats = dict(cpu_pct=0.0, ram_used_gb=0.0, ram_total_gb=0.0, gpu_name="--", gpu_pct=0, vram_used=0, vram_total=0)
        self._stop_monitor = False
        self._ckpt_map: dict[str, str] = {}
        self._active_run_dir: Path | None = None
        self._last_hist_sig: tuple[int, int] = (0, 0)
        self._last_poll_t: float = 0.0
        self._hist_rollout = {"step": [], "rew": [], "succ": [], "base_succ": [], "ev": [], "std": []}
        self._hist_eval = {
            "step": [], "rew": [], "hit": [], "base_hit": [], "cep": [], "mean_d": [], "cur": [],
            "base_only": [], "ground": [], "overshot": [],
            "dx": [], "dy": [], "dz": [], "act_rms": [], "roll_max": [], "vis_pct": [],
        }
        self._cur_rollout_buf: dict[str, float] = {}
        self._plot_dirty = False
        self._last_plot_t = 0.0

        # Variables (default to RTX 5060 GPU CUDA engine)
        self.var_engine = tk.StringVar(value=ENGINE_WARP_HIER)
        self.var_n_envs = tk.IntVar(value=1024)
        self.var_cpu_threads = tk.IntVar(value=4)
        self.var_batch_size = tk.IntVar(value=2048)
        self.var_nice = tk.IntVar(value=5)
        self.var_device = tk.StringVar(value="cuda")
        self.var_total_steps = tk.IntVar(value=20_000_000)
        self.var_save_freq = tk.IntVar(value=2_000_000)
        self.var_eval_freq = tk.IntVar(value=2_000_000)
        self.var_lr = tk.StringVar(value="0.0003")
        self.var_ent_coef = tk.StringVar(value="0.0015")
        self.var_reset_std = tk.StringVar(value="0.0")
        self.var_init_cur = tk.StringVar(value="1")
        self.var_curriculum = tk.BooleanVar(value=False)
        self.var_use_rail = tk.BooleanVar(value=True)
        self.var_resume = tk.StringVar(value="【新建一次全新训练】")

        self._build_ui()
        self.refresh_checkpoints()

        self._mon_thread = threading.Thread(target=self._monitor_worker, daemon=True)
        self._mon_thread.start()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        if self._plot_dirty and (time.perf_counter() - self._last_plot_t >= 1.5):
            self._plot_dirty = False
            self._last_plot_t = time.perf_counter()
            self._redraw_plots()

        self.root.after(250, self._ui_tick)

    def _build_ui(self):
        pad = dict(padx=8, pady=5)

        # 1. System hardware resource bar
        hw_frame = ttk.LabelFrame(self.root, text="电脑资源实时占用 (可据此随时暂停并切换资源档位后继续训练)")
        hw_frame.pack(fill="x", **pad)
        self.lbl_hw = ttk.Label(hw_frame, text="正在读取 CPU / 内存 / GPU 状态...", font=("Microsoft YaHei", 10, "bold"))
        self.lbl_hw.pack(anchor="w", padx=10, pady=6)

        # 2. Resource presets + fine-grained tuning
        cfg_frame = ttk.LabelFrame(self.root, text="资源分配与训练参数")
        cfg_frame.pack(fill="x", **pad)

        preset_row = ttk.Frame(cfg_frame)
        preset_row.pack(fill="x", padx=8, pady=(6, 4))
        ttk.Label(preset_row, text="仿真引擎：").pack(side="left")
        cb_eng = ttk.Combobox(preset_row, values=[ENGINE_WARP_HIER, ENGINE_WARP], textvariable=self.var_engine, width=28, state="readonly")
        cb_eng.pack(side="left", padx=(2, 10))
        cb_eng.bind("<<ComboboxSelected>>", lambda _e: self._on_engine_changed())
        ttk.Label(preset_row, text="一键资源档位：").pack(side="left")
        for key, p in PRESETS.items():
            ttk.Button(preset_row, text=p["label"], command=lambda k=key: self.apply_preset(k)).pack(side="left", padx=4)

        grid = ttk.Frame(cfg_frame)
        grid.pack(fill="x", padx=8, pady=6)

        # Row 0
        ttk.Label(grid, text="并行环境数:").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        ttk.Spinbox(grid, from_=1, to=32768, textvariable=self.var_n_envs, width=7).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(grid, text="PyTorch 线程数:").grid(row=0, column=2, sticky="w", padx=8)
        ttk.Spinbox(grid, from_=1, to=16, textvariable=self.var_cpu_threads, width=7).grid(row=0, column=3, sticky="w", padx=4)
        ttk.Label(grid, text="Batch Size:").grid(row=0, column=4, sticky="w", padx=8)
        ttk.Combobox(grid, values=[64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536], textvariable=self.var_batch_size, width=7, state="readonly").grid(row=0, column=5, sticky="w", padx=4)
        ttk.Label(grid, text="后台优先级 (nice):").grid(row=0, column=6, sticky="w", padx=8)
        ttk.Spinbox(grid, from_=0, to=19, textvariable=self.var_nice, width=5).grid(row=0, column=7, sticky="w", padx=4)

        # Row 1
        ttk.Label(grid, text="计算设备:").grid(row=1, column=0, sticky="w", padx=4, pady=3)
        ttk.Combobox(grid, values=["cuda"], textvariable=self.var_device, width=7, state="readonly").grid(row=1, column=1, sticky="w", padx=4)
        ttk.Label(grid, text="目标总步数:").grid(row=1, column=2, sticky="w", padx=8)
        ttk.Entry(grid, textvariable=self.var_total_steps, width=11).grid(row=1, column=3, sticky="w", padx=4)
        ttk.Label(grid, text="断点/评估间隔:").grid(row=1, column=4, sticky="w", padx=8)
        ttk.Entry(grid, textvariable=self.var_save_freq, width=9).grid(row=1, column=5, sticky="w", padx=4)
        ttk.Checkbutton(grid, text="课程学习 (由易到难)", variable=self.var_curriculum).grid(row=1, column=6, columnspan=2, sticky="w", padx=8)

        # Row 2: Core PPO Algorithm Hyperparameters
        ttk.Label(grid, text="学习率 (lr):").grid(row=2, column=0, sticky="w", padx=4, pady=3)
        ttk.Entry(grid, textvariable=self.var_lr, width=9).grid(row=2, column=1, sticky="w", padx=4)
        ttk.Label(grid, text="熵系数 (ent):").grid(row=2, column=2, sticky="w", padx=8)
        ttk.Entry(grid, textvariable=self.var_ent_coef, width=9).grid(row=2, column=3, sticky="w", padx=4)
        ttk.Label(grid, text="重置Std(0=不改):").grid(row=2, column=4, sticky="w", padx=8)
        ttk.Entry(grid, textvariable=self.var_reset_std, width=7).grid(row=2, column=5, sticky="w", padx=4)
        ttk.Label(grid, text="起始难度(-1=自动):").grid(row=2, column=6, sticky="w", padx=8)
        ttk.Entry(grid, textvariable=self.var_init_cur, width=6).grid(row=2, column=7, sticky="w", padx=4)

        # Row 3: RM2027 Target Mode (Base 24.44m vs Outpost 15.20m) & Scene Config shortcut
        self._target_mode_map = {
            "敌方基地顶板 (24.44m, 15.85°)": "base",
            "前哨站顶板 (15.20m, 10.51°)": "outpost",
        }
        self.var_target_mode = tk.StringVar(value="敌方基地顶板 (24.44m, 15.85°)")
        ttk.Label(grid, text="RM2027 训练目标:").grid(row=3, column=0, sticky="w", padx=4, pady=3)
        ttk.Combobox(
            grid,
            values=list(self._target_mode_map.keys()),
            textvariable=self.var_target_mode,
            width=26,
            state="readonly",
        ).grid(row=3, column=1, columnspan=3, sticky="w", padx=4)
        ttk.Button(
            grid,
            text="⚙ 打开场景/起飞区参数面板",
            command=lambda: subprocess.Popen([sys.executable, "-B", str(PROJECT_ROOT / "ui" / "initialization_editor.py")], cwd=str(PROJECT_ROOT)),
        ).grid(row=3, column=4, columnspan=4, sticky="w", padx=8)

        # 3. Checkpoint & Run controls
        run_frame = ttk.LabelFrame(self.root, text="断点续训与运行控制")
        run_frame.pack(fill="x", **pad)

        row_ckpt = ttk.Frame(run_frame)
        row_ckpt.pack(fill="x", padx=8, pady=5)
        ttk.Label(row_ckpt, text="选择训练目录 / 断点：").pack(side="left")
        self.cb_resume = ttk.Combobox(row_ckpt, textvariable=self.var_resume, width=68, state="readonly")
        self.cb_resume.pack(side="left", padx=6, fill="x", expand=True)
        self.cb_resume.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_history())
        ttk.Button(row_ckpt, text="刷新列表", command=self.refresh_checkpoints).pack(side="left", padx=4)

        row_btn = ttk.Frame(run_frame)
        row_btn.pack(fill="x", padx=8, pady=(2, 6))
        self.btn_start = ttk.Button(row_btn, text="▶ 开始 / 续训", command=self.start_training)
        self.btn_start.pack(side="left", padx=4)
        self.btn_pause = ttk.Button(row_btn, text="⏸ 安全暂停并保存断点", command=self.pause_training, state="disabled")
        self.btn_pause.pack(side="left", padx=4)
        self.btn_eval = ttk.Button(row_btn, text="📊 评估选中模型 (20局)", command=self.run_evaluation)
        self.btn_eval.pack(side="left", padx=4)
        self.btn_watch = ttk.Button(row_btn, text="🎬 3D回放最佳模型", command=self.watch_in_3d)
        self.btn_watch.pack(side="left", padx=4)
        self.lbl_state = ttk.Label(row_btn, text="状态：空闲待机", foreground="#1b5e20", font=("Microsoft YaHei", 10, "bold"))
        self.lbl_state.pack(side="right", padx=8)

        # 4. Live training KPI & Progress
        kpi_frame = ttk.LabelFrame(self.root, text="实时训练进度与核心指标")
        kpi_frame.pack(fill="x", **pad)
        self.progress = ttk.Progressbar(kpi_frame, orient="horizontal", mode="determinate", maximum=100.0)
        self.progress.pack(fill="x", padx=10, pady=(6, 4))
        self.lbl_kpi = ttk.Label(
            kpi_frame,
            text="步数: 0 / 0  |  速度: 0 FPS  |  课程难度: --  |  基地命中: --  |  顶板命中: --  |  机头CEP: --",
            font=("Microsoft YaHei", 9),
        )
        self.lbl_kpi.pack(anchor="w", padx=10, pady=(0, 6))

        # 5. Tabbed Live Analytics Curves (Core + Engineering Diagnostics) + Console Log
        self.nb = ttk.Notebook(self.root)
        nb = self.nb
        nb.pack(fill="both", expand=True, **pad)
        nb.bind("<<NotebookTabChanged>>", lambda _e: self._on_tab_changed())

        # Tab 1: Core Training Curves (2x2)
        tab_plot = ttk.Frame(nb)
        nb.add(tab_plot, text="📈 核心进度曲线")
        self.fig = Figure(figsize=(9.2, 4.2), dpi=92, facecolor="#f5f6f8")
        self.ax_rew = self.fig.add_subplot(2, 2, 1)
        self.ax_hit = self.fig.add_subplot(2, 2, 2)
        self.ax_cep = self.fig.add_subplot(2, 2, 3)
        self.ax_hlth = self.fig.add_subplot(2, 2, 4)
        self.fig.subplots_adjust(left=0.07, right=0.97, top=0.91, bottom=0.11, wspace=0.22, hspace=0.54)
        self.canvas = FigureCanvasTkAgg(self.fig, master=tab_plot)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

        # Tab 2: Engineering Diagnostics Curves (2x2)
        tab_diag = ttk.Frame(nb)
        nb.add(tab_diag, text="📊 工程诊断曲线")
        self.fig_diag = Figure(figsize=(9.2, 4.2), dpi=92, facecolor="#f5f6f8")
        self.ax_term = self.fig_diag.add_subplot(2, 2, 1)
        self.ax_xyz = self.fig_diag.add_subplot(2, 2, 2)
        self.ax_ctrl = self.fig_diag.add_subplot(2, 2, 3)
        self.ax_ctrl2 = self.ax_ctrl.twinx()
        self.ax_vis = self.fig_diag.add_subplot(2, 2, 4)
        self.fig_diag.subplots_adjust(left=0.07, right=0.93, top=0.91, bottom=0.11, wspace=0.28, hspace=0.54)
        self.canvas_diag = FigureCanvasTkAgg(self.fig_diag, master=tab_diag)
        self.canvas_diag.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
        self._redraw_plots()

        # Tab 3: Live scrollable console log
        tab_log = ttk.Frame(nb)
        nb.add(tab_log, text="📝 训练与评估实时日志")
        self.txt_log = tk.Text(tab_log, height=16, bg="#16191d", fg="#e4e8ee", font=("Consolas", 9), wrap="word")
        scroll = ttk.Scrollbar(tab_log, command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.txt_log.pack(fill="both", expand=True, padx=4, pady=4)

    def _on_engine_changed(self):
        self.apply_preset("balanced")

    def apply_preset(self, key: str):
        engine = self.var_engine.get()
        is_warp = engine in (ENGINE_WARP, ENGINE_WARP_HIER)
        is_gpu = engine in (ENGINE_GPU, ENGINE_WARP, ENGINE_WARP_HIER)
        presets = PRESETS_WARP if is_warp else (PRESETS_GPU if is_gpu else PRESETS_CPU)
        p = presets[key]
        ncpu = os.cpu_count() or 8
        self.var_n_envs.set(p["n_envs"] if is_gpu else min(p["n_envs"], max(1, ncpu)))
        self.var_cpu_threads.set(p["cpu_threads"])
        self.var_batch_size.set(p["batch_size"])
        self.var_nice.set(p["nice"])
        self.var_device.set(p["device"])
        self.var_save_freq.set(p["save_freq"])
        self.var_eval_freq.set(p["save_freq"])
        if self.proc is not None and self.proc.poll() is None:
            self._append_log(
                f"[面板] 已预设 [{self.var_engine.get()}] {p['label']} (n_envs={self.var_n_envs.get()}, batch={p['batch_size']}, save_freq={p['save_freq']:,})\n"
                f"[提示] 当前训练正在运行中，新档位不会实时生效；如需生效请先点「安全暂停并保存断点」，再选中断点点「开始 / 续训」。\n"
            )
        else:
            self._append_log(f"[面板] 已切换 [{self.var_engine.get()}] {p['label']} (n_envs={self.var_n_envs.get()}, batch={p['batch_size']}, save_freq={p['save_freq']:,})\n")

    def _sync_target_mode_for_dir(self, run_dir: Path) -> str:
        """Infer target mode ('base' or 'outpost') from a run directory and sync the UI dropdown."""
        t_mode = "outpost" if "outpost" in run_dir.name.lower() else "base"
        st_path = run_dir / "train_state.json"
        if st_path.exists():
            try:
                tm = str(json.loads(st_path.read_text(encoding="utf-8")).get("target_mode", "")).lower()
                if tm in ("base", "outpost"):
                    t_mode = tm
            except Exception:
                pass
        for label, val in self._target_mode_map.items():
            if val == t_mode:
                self.var_target_mode.set(label)
                break
        return t_mode

    def refresh_checkpoints(self):
        items = scan_checkpoints()
        self._ckpt_map = {label: path for label, path in items}
        labels = [label for label, _ in items]
        self.cb_resume["values"] = labels
        if self.var_resume.get() not in self._ckpt_map:
            self.var_resume.set(labels[0])

    def _append_log(self, msg: str):
        self.txt_log.insert("end", msg)
        self.txt_log.see("end")
        self._parse_log_line(msg)

    def _on_tab_changed(self):
        self._plot_dirty = True
        self._redraw_plots()

    def _clear_history(self):
        self._hist_rollout = {"step": [], "rew": [], "succ": [], "base_succ": [], "ev": [], "std": []}
        self._hist_eval = {
            "step": [], "rew": [], "hit": [], "base_hit": [], "cep": [], "mean_d": [], "cur": [],
            "base_only": [], "ground": [], "overshot": [],
            "dx": [], "dy": [], "dz": [], "act_rms": [], "roll_max": [], "vis_pct": [],
        }
        self._cur_rollout_buf = {}
        self._last_hist_sig = (0, 0)
        self._plot_dirty = True

    def _load_history_from_dir(self, run_dir: Path, force: bool = False) -> bool:
        hp = run_dir / "metrics_history.jsonl"
        if not hp.exists():
            return False
        try:
            st = hp.stat()
            sig = (int(st.st_mtime_ns), int(st.st_size))
            if (not force) and sig == self._last_hist_sig and self._active_run_dir == run_dir:
                return False
            raw_text = hp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return False

        hr = {"step": [], "rew": [], "succ": [], "base_succ": [], "ev": [], "std": []}
        he = {
            "step": [], "rew": [], "hit": [], "base_hit": [], "cep": [], "mean_d": [], "cur": [],
            "base_only": [], "ground": [], "overshot": [],
            "dx": [], "dy": [], "dz": [], "act_rms": [], "roll_max": [], "vis_pct": [],
        }
        parsed_any = False
        for line in raw_text.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except Exception:
                # Skip partially flushed trailing line while trainer is appending
                continue
            if not isinstance(rec, dict):
                continue
            rtype = rec.get("type")
            step_raw = rec.get("step")
            if step_raw is None:
                continue
            try:
                step_i = int(step_raw)
            except (TypeError, ValueError):
                continue
            if rtype == "eval":
                hit_v = _safe_float(rec.get("hit_rate_pct"))
                he["step"].append(step_i)
                he["rew"].append(_safe_float(rec.get("mean_reward")))
                he["hit"].append(hit_v)
                he["base_hit"].append(_safe_float(rec.get("base_hit_rate_pct"), hit_v))
                he["cep"].append(_safe_float(rec.get("median_min_dist_m")))
                he["mean_d"].append(_safe_float(rec.get("mean_min_dist_m")))
                he["cur"].append(_safe_float(rec.get("curriculum"), 0.0))
                he["base_only"].append(_safe_float(rec.get("base_only_rate_pct")))
                he["ground"].append(_safe_float(rec.get("ground_rate_pct")))
                he["overshot"].append(_safe_float(rec.get("overshot_rate_pct")))
                he["dx"].append(_safe_float(rec.get("mean_abs_dx_m")))
                he["dy"].append(_safe_float(rec.get("mean_abs_dy_m")))
                he["dz"].append(_safe_float(rec.get("mean_abs_dz_m")))
                he["act_rms"].append(_safe_float(rec.get("mean_act_rms")))
                he["roll_max"].append(_safe_float(rec.get("mean_max_roll_deg_s")))
                he["vis_pct"].append(_safe_float(rec.get("mean_vis_pct")))
                parsed_any = True
            elif rtype == "rollout":
                hr["step"].append(step_i)
                hr["rew"].append(_safe_float(rec.get("ep_rew_mean")))
                succ_v = _safe_float(rec.get("success_rate"))
                hr["succ"].append(succ_v * 100.0 if math.isfinite(succ_v) else float("nan"))
                bsucc_v = _safe_float(rec.get("base_hit_rate"))
                hr["base_succ"].append(bsucc_v * 100.0 if math.isfinite(bsucc_v) else float("nan"))
                hr["ev"].append(_safe_float(rec.get("explained_variance")))
                hr["std"].append(_safe_float(rec.get("std")))
                parsed_any = True

        if not parsed_any:
            return False

        self._hist_rollout = hr
        self._hist_eval = he
        self._active_run_dir = run_dir
        self._last_hist_sig = sig
        self._plot_dirty = True
        return True

    def _load_selected_history(self):
        resume_dir = self._ckpt_map.get(self.var_resume.get(), "")
        self._clear_history()
        self._active_run_dir = resolve_run_dir(resume_dir) if resume_dir else None
        if not self._active_run_dir:
            self._redraw_plots()
            return
        self._sync_target_mode_for_dir(self._active_run_dir)
        # Auto-bump total_steps if the selected checkpoint already reached it
        st_path = self._active_run_dir / "train_state.json"
        if st_path.exists():
            try:
                st = json.loads(st_path.read_text(encoding="utf-8"))
                prev_steps = int(st.get("num_timesteps", 0))
                if int(self.var_total_steps.get()) <= prev_steps:
                    next_target = ((prev_steps // 1_000_000) + 3) * 1_000_000
                    self.var_total_steps.set(next_target)
            except Exception:
                pass
        self._load_history_from_dir(self._active_run_dir, force=True)
        self._redraw_plots()

    def _parse_log_line(self, line: str):
        # Detect active run directory from train_rl.py / train_rl_gpu.py / train_outer_loop_gpu.py startup line
        m_run = re.search(
            r"(?:Starting new PPO run in|Resuming run from|\[Stage 2 (?:New|Resume)\])\s+([^\s(]+)",
            line,
        )
        if m_run:
            p = resolve_run_dir(m_run.group(1))
            if p is not None:
                self._active_run_dir = p
                self._last_hist_sig = (0, 0)
        # Live fallback progress parser for Stage 2 stdout (works even before live_train_status.json updates)
        m_s2 = re.search(
            r"step=\s*([0-9,]+)\s+cur=([0-9.]+)\s*\|\s*FPS=\s*([0-9,]+)"
            r"(?:\s*\|\s*rew=\s*([-+0-9.]+)\s*\|\s*plate=\s*([0-9.]+)%\s+base=\s*([0-9.]+)%"
            r"\s*\|\s*ev=\s*([-+0-9.]+)\s+std=\s*([0-9.]+))?",
            line,
        )
        if m_s2:
            step_v = int(m_s2.group(1).replace(",", ""))
            cur_v = float(m_s2.group(2))
            fps_v = float(m_s2.group(3).replace(",", ""))
            tot_v = max(1, int(self.var_total_steps.get()))
            self.progress["value"] = min(100.0, 100.0 * step_v / tot_v)
            loaded = False
            if self._active_run_dir is not None:
                loaded = self._load_history_from_dir(self._active_run_dir)
            # If metrics_history.jsonl hasn't updated yet, push rollout point directly from stdout
            if (not loaded) and m_s2.group(4) is not None:
                if not self._hist_rollout["step"] or step_v > self._hist_rollout["step"][-1]:
                    self._hist_rollout["step"].append(step_v)
                    self._hist_rollout["rew"].append(float(m_s2.group(4)))
                    self._hist_rollout["succ"].append(float(m_s2.group(5)))
                    self._hist_rollout["base_succ"].append(float(m_s2.group(6)))
                    self._hist_rollout["ev"].append(float(m_s2.group(7)))
                    self._hist_rollout["std"].append(float(m_s2.group(8)))
                    self._plot_dirty = True
            he = self._hist_eval
            hit_s = f"{he['hit'][-1]:.1f}%" if he["hit"] else (f"{float(m_s2.group(5)):.1f}%" if m_s2.group(5) else "--")
            bhit_s = f"{he['base_hit'][-1]:.1f}%" if he["base_hit"] else (f"{float(m_s2.group(6)):.1f}%" if m_s2.group(6) else hit_s)
            cep_s = f"{he['cep'][-1]:.2f}m" if he["cep"] else "--"
            self.lbl_kpi.configure(
                text=(
                    f"步数: {step_v:,} / {tot_v:,} ({100.0*step_v/tot_v:.1f}%)  |  "
                    f"速度: {fps_v:.0f} FPS  |  "
                    f"课程难度: {cur_v:.2f}  |  "
                    f"基地命中: {bhit_s}  |  顶板命中: {hit_s}  |  机头CEP: {cep_s}"
                )
            )
            return
        # Trigger fresh metrics_history.jsonl sync right after any Eval line
        if ("[Eval @" in line or "[PPO-" in line or "[Teacher-" in line or "[DAgger-" in line) and self._active_run_dir is not None:
            if self._load_history_from_dir(self._active_run_dir):
                return
        # Parse SB3 rollout/train table lines live (for immediate sub-eval updates)
        m_kv = re.search(r"\|\s+(ep_rew_mean|success_rate|total_timesteps|explained_variance|std)\s+\|\s+([-+0-9.eE]+)\s+\|", line)
        if m_kv:
            k, v = m_kv.group(1), float(m_kv.group(2))
            self._cur_rollout_buf[k] = v
            if k == "std" and "total_timesteps" in self._cur_rollout_buf:
                b = self._cur_rollout_buf
                st_i = int(b["total_timesteps"])
                if not self._hist_rollout["step"] or st_i > self._hist_rollout["step"][-1]:
                    self._hist_rollout["step"].append(st_i)
                    self._hist_rollout["rew"].append(b.get("ep_rew_mean", float("nan")))
                    self._hist_rollout["succ"].append(b.get("success_rate", 0.0) * 100.0)
                    self._hist_rollout["base_succ"].append(float("nan"))
                    self._hist_rollout["ev"].append(b.get("explained_variance", float("nan")))
                    self._hist_rollout["std"].append(b.get("std", float("nan")))
                    self._plot_dirty = True
                self._cur_rollout_buf = {}
            return

    def _redraw_plots(self):
        hr = self._hist_rollout
        he = self._hist_eval
        xr = [s / 1000.0 for s in hr["step"]]
        xe = [s / 1000.0 for s in he["step"]]
        r_mk = "o" if len(xr) <= 2 else None
        r_ms = 3.5 if r_mk else 0

        def _has_finite(vals: list[float]) -> bool:
            return any(math.isfinite(v) for v in vals)

        # === Tab 1: Core Training Curves ===
        # 1. Reward
        self.ax_rew.clear()
        if xr and _has_finite(hr["rew"]):
            self.ax_rew.plot(xr, hr["rew"], color="#1976d2", lw=1.4, marker=r_mk, ms=r_ms, label="Rollout Rew")
        if xe and _has_finite(he["rew"]):
            self.ax_rew.plot(xe, he["rew"], color="#e65100", lw=1.8, marker="o", ms=3, label="Eval Rew")
        run_tag = f" [{self._active_run_dir.name}]" if self._active_run_dir is not None else ""
        self.ax_rew.set_title(f"Reward{run_tag}", fontsize=9)
        self.ax_rew.set_xlabel("Steps (k)", fontsize=8)
        self.ax_rew.grid(True, alpha=0.3)
        if (xr and _has_finite(hr["rew"])) or (xe and _has_finite(he["rew"])):
            self.ax_rew.legend(fontsize=7, loc="upper left")

        # 2. Dual Hit Rates (Base+Plate % and Plate %) & Curriculum
        self.ax_hit.clear()
        hit_plotted = False
        if xr and _has_finite(hr["base_succ"]):
            self.ax_hit.plot(xr, hr["base_succ"], color="#64b5f6", lw=1.0, alpha=0.65, marker=r_mk, ms=r_ms, label="Train Base+Plate %")
            hit_plotted = True
        if xr and _has_finite(hr["succ"]):
            self.ax_hit.plot(xr, hr["succ"], color="#81c784", lw=1.1, alpha=0.75, marker=r_mk, ms=r_ms, label="Train Plate %")
            hit_plotted = True
        if xe and _has_finite(he["hit"]):
            self.ax_hit.plot(xe, he["base_hit"], color="#1565c0", lw=1.8, marker="s", ms=3, label="Eval Base+Plate %")
            self.ax_hit.plot(xe, he["hit"], color="#1b5e20", lw=1.8, marker="o", ms=3, label="Eval Plate %")
            self.ax_hit.plot(xe, [c * 100.0 for c in he["cur"]], color="#6a1b9a", lw=1.3, ls="--", label="Curriculum %")
            hit_plotted = True
        self.ax_hit.axhline(45.0, color="#1b5e20", ls=":", lw=1.0, alpha=0.7)
        self.ax_hit.set_ylim(-2, 105)
        self.ax_hit.set_title("Hit Rates (Plate % & Base+Plate %)", fontsize=9)
        self.ax_hit.set_xlabel("Steps (k)", fontsize=8)
        self.ax_hit.grid(True, alpha=0.3)
        if hit_plotted:
            self.ax_hit.legend(fontsize=7, loc="upper left")

        # Preserve legacy CPU labels, but do not call closest-approach distance CEP in Warp runs.
        distance_label = "Closest 3D" if self.var_engine.get() in (ENGINE_WARP, ENGINE_WARP_HIER) else "CEP"
        self.ax_cep.clear()
        if xe and _has_finite(he["cep"]):
            self.ax_cep.plot(xe, he["cep"], color="#c62828", lw=1.8, marker="o", ms=3, label=f"Nose {distance_label} Median (m)")
            if _has_finite(he["mean_d"]):
                self.ax_cep.plot(xe, he["mean_d"], color="#ef9a9a", lw=1.2, ls="--", label="Nose Mean Dist (m)")
        self.ax_cep.axhline(0.25, color="#2e7d32", ls=":", lw=1.0, label="0.25m Target")
        self.ax_cep.set_title(f"Nose-Tip {distance_label} (m, lower is better)", fontsize=9)
        self.ax_cep.set_xlabel("Steps (k)", fontsize=8)
        self.ax_cep.grid(True, alpha=0.3)
        if xe and _has_finite(he["cep"]):
            self.ax_cep.legend(fontsize=7, loc="upper right")

        # 4. PPO Health (explained_variance & std)
        self.ax_hlth.clear()
        hlth_plotted = False
        if xr and _has_finite(hr["ev"]):
            self.ax_hlth.plot(xr, hr["ev"], color="#00838f", lw=1.5, marker=r_mk, ms=r_ms, label="Explained Var (Critic)")
            hlth_plotted = True
        if xr and _has_finite(hr["std"]):
            self.ax_hlth.plot(xr, hr["std"], color="#ad1457", lw=1.5, marker=r_mk, ms=r_ms, label="Action Std (Explore)")
            hlth_plotted = True
        self.ax_hlth.axhline(0.18, color="#ad1457", ls=":", lw=0.9, alpha=0.6, label="Std Floor (0.18)")
        self.ax_hlth.set_ylim(-0.1, 1.15)
        self.ax_hlth.set_title("PPO Health (Critic EV -> 1.0, Std >= 0.18)", fontsize=9)
        self.ax_hlth.set_xlabel("Steps (k)", fontsize=8)
        self.ax_hlth.grid(True, alpha=0.3)
        if hlth_plotted:
            self.ax_hlth.legend(fontsize=7, loc="best")
        elif xe:
            self.ax_hlth.text(
                0.5, 0.5,
                "Legacy eval-only run\n(no rollout EV/Std logged;\nnew runs log every 2s)",
                transform=self.ax_hlth.transAxes,
                ha="center", va="center", fontsize=8, color="#666666",
            )
        self.canvas.draw_idle()

        # === Tab 2: Engineering Diagnostics Curves ===
        self.ax_term.clear()
        self.ax_xyz.clear()
        self.ax_ctrl.clear()
        self.ax_ctrl2.clear()
        self.ax_vis.clear()

        if xe:
            self.ax_term.plot(xe, he["hit"], color="#1b5e20", lw=1.7, marker="o", ms=3, label="Plate (hit_target)")
            self.ax_term.plot(xe, he["base_only"], color="#1976d2", lw=1.5, marker="s", ms=3, label="Base (hit_base)")
            self.ax_term.plot(xe, he["ground"], color="#d84315", lw=1.3, ls="--", label="Ground")
            self.ax_term.plot(xe, he["overshot"], color="#757575", lw=1.2, ls=":", label="Overshot/Timeout")
            self.ax_term.legend(fontsize=7, loc="upper right")
        self.ax_term.set_ylim(-2, 105)
        self.ax_term.set_title("Termination Breakdown (%)", fontsize=9)
        self.ax_term.set_xlabel("Steps (k)", fontsize=8)
        self.ax_term.grid(True, alpha=0.3)

        if xe:
            self.ax_xyz.plot(xe, he["dx"], color="#1976d2", lw=1.5, marker="o", ms=3, label="|dX| Lateral")
            self.ax_xyz.plot(xe, he["dy"], color="#e65100", lw=1.5, marker="s", ms=3, label="|dY| Range")
            self.ax_xyz.plot(xe, he["dz"], color="#2e7d32", lw=1.5, marker="^", ms=3, label="|dZ| Altitude")
            self.ax_xyz.legend(fontsize=7, loc="upper right")
        self.ax_xyz.axhline(0.08, color="#9e9e9e", ls=":", lw=0.9)
        self.ax_xyz.set_title("Per-Axis Closest Nose Error (m)", fontsize=9)
        self.ax_xyz.set_xlabel("Steps (k)", fontsize=8)
        self.ax_xyz.grid(True, alpha=0.3)

        self.ax_ctrl.set_ylabel("Action RMS", color="#6a1b9a", fontsize=8)
        self.ax_ctrl.set_ylim(0.0, 1.05)
        self.ax_ctrl2.yaxis.set_label_position("right")
        self.ax_ctrl2.yaxis.tick_right()
        self.ax_ctrl2.set_ylabel("Max Roll (deg/s)", color="#c62828", fontsize=8)
        if xe:
            l1 = self.ax_ctrl.plot(xe, he["act_rms"], color="#6a1b9a", lw=1.5, marker="o", ms=3, label="Act RMS")
            l2 = self.ax_ctrl2.plot(xe, he["roll_max"], color="#c62828", lw=1.5, ls="--", marker="x", ms=4, label="Max Roll deg/s")
            lines = l1 + l2
            self.ax_ctrl.legend(lines, [ln.get_label() for ln in lines], fontsize=7, loc="upper right")
        self.ax_ctrl.set_title("Control Effort & Roll Stability", fontsize=9)
        self.ax_ctrl.set_xlabel("Steps (k)", fontsize=8)
        self.ax_ctrl.grid(True, alpha=0.3)

        if xe:
            self.ax_vis.plot(xe, he["vis_pct"], color="#00897b", lw=1.8, marker="o", ms=3, label="Vision Lock %")
            self.ax_vis.legend(fontsize=7, loc="lower right")
        self.ax_vis.set_ylim(-2, 105)
        self.ax_vis.set_title("Green Beacon Vision Lock Coverage (%)", fontsize=9)
        self.ax_vis.set_xlabel("Steps (k)", fontsize=8)
        self.ax_vis.grid(True, alpha=0.3)
        self.canvas_diag.draw_idle()

    def _reader_thread(self, proc: subprocess.Popen):
        assert proc.stdout is not None
        for line in proc.stdout:
            self.log_queue.put(line)
        rc = proc.wait()
        self.log_queue.put(f"\n[进程结束] 退出码={rc}\n")

    def start_training(self):
        if self.proc is not None and self.proc.poll() is None:
            messagebox.showwarning("正在运行", "训练进程正在运行中，如需调整资源请先点击「安全暂停并保存断点」。")
            return
        try:
            n,b=int(self.var_n_envs.get()),int(self.var_batch_size.get())
            threads,nice=int(self.var_cpu_threads.get()),int(self.var_nice.get())
            if not 1<=n<=32768 or b<2 or (n*16)%b:raise ValueError("环境数须1~32768；batch须整除环境数×16")
            if threads<1 or threads>max(1,os.cpu_count() or 1) or not 0<=nice<=19:raise ValueError("线程数或nice无效")
            if int(self.var_total_steps.get())<=0 or int(self.var_save_freq.get())<=0:raise ValueError("步数/保存间隔须为正整数")
            vals=[float(v.get()) for v in (self.var_lr,self.var_ent_coef,self.var_reset_std,self.var_init_cur)]
            if not all(math.isfinite(v) for v in vals) or vals[0]<=0 or min(vals[1:3])<0 or not -1<=vals[3]<=1.25:raise ValueError("学习率/熵/Std/课程数值无效")
        except (ValueError,tk.TclError) as exc:
            messagebox.showerror("参数无效",str(exc));return
        resume_dir = self._ckpt_map.get(self.var_resume.get(), "")
        engine = self.var_engine.get()
        is_hier = (engine == ENGINE_WARP_HIER)
        is_warp = engine in (ENGINE_WARP, ENGINE_WARP_HIER)
        is_gpu_engine = engine in (ENGINE_GPU, ENGINE_WARP, ENGINE_WARP_HIER)
        if is_warp:
            if not self.var_device.get().startswith("cuda"):
                messagebox.showerror("Warp 需要 CUDA", "MuJoCo Warp (GPU) 需要 CUDA 设备，请将设备设为 cuda。")
                return
            error = check_warp_runtime()
            if error:
                messagebox.showerror("Warp 环境不可用", f"当前 Python：{sys.executable}\n{error}\n请使用已安装 Warp/CUDA 依赖的 Python 环境启动面板。")
                return
        trainer_script = "rl/train_outer_loop_gpu.py" if is_hier else ("rl/train_rl_gpu.py" if is_gpu_engine else "rl/train_rl.py")
        save_fq = int(self.var_save_freq.get())
        cmd = [
            sys.executable, "-B", "-u", str(PROJECT_ROOT / trainer_script),
            "--total-timesteps", str(int(self.var_total_steps.get())),
            "--n-envs", str(int(self.var_n_envs.get())),
            "--cpu-threads", str(int(self.var_cpu_threads.get())),
            "--batch-size", str(int(self.var_batch_size.get())),
            "--nice", str(int(self.var_nice.get())),
            "--device", self.var_device.get(),
            "--save-freq", str(save_fq),
            "--eval-freq", str(save_fq),
            "--eval-episodes", "50",
            "--lr", str(float(self.var_lr.get())),
            "--ent-coef", str(float(self.var_ent_coef.get())),
            "--reset-std", str(float(self.var_reset_std.get())),
            "--init-curriculum", str(float(self.var_init_cur.get())),
        ]
        if is_warp:
            if int(self.var_n_envs.get())*16 % int(self.var_batch_size.get()) != 0:
                messagebox.showerror("参数无效", "Batch size须整除并行环境数×16的rollout大小。")
                return
            if is_hier:
                t_mode = self._target_mode_map.get(self.var_target_mode.get(), "base")
                cmd += ["--target-mode", t_mode]
                self._append_log(f"[Warp 分层 v3 | 目标={t_mode}] 冻结 Stage 1 过载内环 + 256×256 机载记忆/惯性LOS视觉外环（RM2027 赛场对齐布局）。\n")
            else:
                cmd += ["--backend", "warp"]
                self._append_log("[Warp] 刚体/接触由 MuJoCo Warp 求解；气动、传感器和 PPO 仍为混合链路。周期评估使用同一 Warp 碰撞/rail/DR 环境；不运行旧 CPU 评估。\n")
        from simulation_randomization import settings as environment_settings
        configured_seed=environment_settings().get("seed")
        cmd += ["--seed",str(configured_seed if configured_seed is not None else 42)]
        if resume_dir:
            cmd += ["--resume", resume_dir]
        if not self.var_curriculum.get():
            cmd.append("--no-curriculum")
        if (not is_hier) and (not self.var_use_rail.get()):
            cmd.append("--no-rail")

        if STOP_FLAG_PATH.exists():
            try:
                STOP_FLAG_PATH.unlink()
            except OSError:
                pass

        if not resume_dir:
            self._clear_history()
        else:
            self._load_selected_history()
        self._append_log(f"\n>>> 启动训练: {' '.join(cmd)}\n")
        env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT))
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._reader_thread, args=(self.proc,), daemon=True).start()
        self.btn_start.configure(state="disabled")
        self.btn_pause.configure(state="normal")
        self.lbl_state.configure(text=f"状态：训练中... [{engine}]", foreground="#c62828")

    def pause_training(self):
        if self.proc is None or self.proc.poll() is not None:
            return
        STOP_FLAG_PATH.parent.mkdir(parents=True, exist_ok=True)
        STOP_FLAG_PATH.write_text("stop", encoding="utf-8")
        self._append_log("[面板] 已发送安全暂停信号，正在等待当前步保存断点并退出...\n")
        self.lbl_state.configure(text="状态：正在保存断点并暂停...", foreground="#ef6c00")

    def run_evaluation(self):
        if self.proc is not None and self.proc.poll() is None:
            messagebox.showwarning("正在运行", "请先暂停训练再运行评估。")
            return
        resume_dir = self._ckpt_map.get(self.var_resume.get(), "")
        if not resume_dir:
            messagebox.showinfo("请选择断点", "请先在下拉框中选择一个已保存的训练目录再评估。")
            return
        if self.var_engine.get() == ENGINE_WARP:
            cmd = [sys.executable, "-B", "-u", str(PROJECT_ROOT / "rl" / "warp_evaluation.py"), resume_dir,
                   "--episodes", "50", "--curriculum", str(float(self.var_init_cur.get()))]
            if not self.var_use_rail.get():
                cmd.append("--no-rail")
            self._append_log("[Warp] 冻结策略与归一化，在相同 Warp 碰撞/rail/DR 配置下评估50局；不训练、不修改checkpoint。\n")
        else:
            cmd = [sys.executable, "-B", "-u", str(PROJECT_ROOT / "rl" / "eval_rl.py"), resume_dir, "--episodes", "20"]
        self._append_log(f"\n>>> 运行评估: {' '.join(cmd)}\n")
        env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT))
        self.proc = subprocess.Popen(
            cmd, cwd=str(PROJECT_ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        threading.Thread(target=self._reader_thread, args=(self.proc,), daemon=True).start()
        self.btn_start.configure(state="disabled")
        self.lbl_state.configure(text="状态：评估中...", foreground="#1565c0")

    def _viewer_reader_thread(self, proc: subprocess.Popen):
        assert proc.stdout is not None
        tail: list[str] = []
        for line in proc.stdout:
            self.log_queue.put(line)
            s = line.strip()
            if s:
                tail.append(s)
                if len(tail) > 15:
                    tail.pop(0)
        rc = proc.wait()
        self._viewer_err_tail = tail
        self.log_queue.put(f"\n[3D回放结束] 退出码={rc}\n")

    def watch_in_3d(self):
        # Clean up any previous/stuck 3D viewer process before launching a new one
        if self.viewer_proc is not None and self.viewer_proc.poll() is None:
            try:
                self.viewer_proc.terminate()
                self.viewer_proc.wait(timeout=1.5)
            except Exception:
                try:
                    self.viewer_proc.kill()
                except Exception:
                    pass
            self.viewer_proc = None

        resume_dir = self._ckpt_map.get(self.var_resume.get(), "")
        if not resume_dir:
            # Auto-pick the newest trained checkpoint if dropdown is on "New run"
            for label, path in self._ckpt_map.items():
                if path:
                    resume_dir = path
                    self.var_resume.set(label)
                    break
        if not resume_dir:
            messagebox.showinfo("暂无模型", "runs/ 目录下还没有已保存的训练模型。")
            return
        run_path = resolve_run_dir(resume_dir) or Path(resume_dir)
        has_best = (run_path / "best_model.zip").exists() or (run_path / "best_outer_loop.pt").exists()
        has_latest = (run_path / "latest_model.zip").exists() or (run_path / "latest_outer_loop.pt").exists()
        tag = "best" if has_best else "latest"
        t_mode = self._sync_target_mode_for_dir(run_path)
        st_file = run_path / "train_state.json"
        if st_file.exists():
            try:
                st_data = json.loads(st_file.read_text(encoding="utf-8"))
                # If a resumed polish run has no recorded PPO best_eval_metrics (best_eval_step < 0)
                # play the stronger latest checkpoint instead of stale best.
                if has_latest and (not st_data.get("best_eval_metrics") or int(st_data.get("best_eval_step", -1)) < 0):
                    tag = "latest"
            except Exception:
                pass
        ckpt_name = f"{tag}_outer_loop.pt" if (run_path / f"{tag}_outer_loop.pt").exists() else f"{tag}_model.zip"
        cmd = [
            sys.executable, "-B", "-u", str(PROJECT_ROOT / "sim" / "ship_launch_trial.py"),
            "--viewer", "--no-front-preview",
            "--rl-model", str(run_path), "--rl-tag", tag,
            "--target-mode", t_mode,
        ]
        if not self.var_use_rail.get():
            cmd.append("--no-rail")
        t_label = "前哨站" if t_mode == "outpost" else "基地"
        self._append_log(f"\n>>> 启动 3D 仿真回放 [{t_label}] ({run_path.name} / {ckpt_name}): 按 SPACE 发射, N 随机下一局, R 重放, 1/2/3 切视角\n")
        if self.proc is None or self.proc.poll() is not None:
            self.lbl_state.configure(text=f"状态：正在启动 3D 回放 [{t_label} | {tag}]...", foreground="#1565c0")
        env = dict(
            os.environ,
            PYTHONPATH=str(PROJECT_ROOT),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        self._viewer_err_tail = []
        try:
            self.viewer_proc = subprocess.Popen(
                cmd, cwd=str(PROJECT_ROOT), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
        except Exception as exc:
            self._append_log(f"[3D回放启动失败] {exc}\n")
            messagebox.showerror("3D 回放启动失败", str(exc))
            if self.proc is None or self.proc.poll() is not None:
                self.lbl_state.configure(text="状态：空闲待机", foreground="#1b5e20")
            return
        threading.Thread(target=self._viewer_reader_thread, args=(self.viewer_proc,), daemon=True).start()

    def _monitor_worker(self):
        while not self._stop_monitor:
            self.sys_stats = read_system_stats()
            time.sleep(1.5)

    def _ui_tick(self):
        # Flush stdout log lines
        while True:
            try:
                line = self.log_queue.get_nowait()
                self._append_log(line)
            except queue.Empty:
                break

        # Update hardware stats label
        s = self.sys_stats
        self.lbl_hw.configure(
            text=(
                f"CPU 负载: {s['cpu_pct']:4.1f}%  |  "
                f"内存: {s['ram_used_gb']:.1f} / {s['ram_total_gb']:.1f} GB  |  "
                f"GPU ({s['gpu_name']}): 利用率 {s['gpu_pct']}%  显存 {s['vram_used']} / {s['vram_total']} MiB"
            )
        )

        # Check 3D viewer process completion / crash feedback
        if self.viewer_proc is not None and self.viewer_proc.poll() is not None:
            vrc = self.viewer_proc.poll()
            self.viewer_proc = None
            if self.proc is None or self.proc.poll() is not None:
                self.lbl_state.configure(text="状态：空闲待机", foreground="#1b5e20")
            if vrc not in (0, -15, -9):
                err_txt = "\n".join(self._viewer_err_tail[-8:]) if self._viewer_err_tail else f"退出码={vrc}"
                try:
                    self.nb.select(2)  # switch to console log tab so traceback is immediately visible
                except Exception:
                    pass
                messagebox.showerror("3D 回放异常退出", f"ship_launch_trial.py 异常退出 (code={vrc})：\n\n{err_txt}")

        # Check subprocess completion
        if self.proc is not None and self.proc.poll() is not None:
            rc = self.proc.poll()
            self.proc = None
            self.btn_start.configure(state="normal")
            self.btn_pause.configure(state="disabled")
            if rc == 0:
                self.lbl_state.configure(text="状态：已停止 (断点已保存)", foreground="#1b5e20")
            else:
                self.lbl_state.configure(text=f"状态：异常退出 (退出码={rc}，请看日志)", foreground="#b71c1c")
            self.refresh_checkpoints()

        # Update live training KPIs from runs/live_train_status.json
        live_running = False
        if LIVE_STATUS_PATH.exists():
            try:
                st = json.loads(LIVE_STATUS_PATH.read_text(encoding="utf-8"))
                wall_age = time.time() - float(st.get("wall_time", 0.0))
                live_running = bool(st.get("running")) and (wall_age < 120.0)
                if live_running or self._active_run_dir is None:
                    step = int(st.get("step", 0))
                    tot = max(1, int(st.get("total_steps", 1)))
                    self.progress["value"] = min(100.0, 100.0 * step / tot)
                    ev = st.get("last_eval") or st.get("best_eval") or {}
                    hit_s = f"{ev['hit_rate_pct']:.1f}%" if "hit_rate_pct" in ev else "--"
                    bhit_s = f"{ev['base_hit_rate_pct']:.1f}%" if "base_hit_rate_pct" in ev else hit_s
                    cep_s = f"{ev['median_min_dist_m']:.2f}m" if "median_min_dist_m" in ev else "--"
                    phase_s = f" [{st['phase']}]" if st.get("phase") else ""
                    self.lbl_kpi.configure(
                        text=(
                            f"步数: {step:,} / {tot:,} ({100.0*step/tot:.1f}%){phase_s}  |  "
                            f"速度: {st.get('fps', 0):.0f} FPS  |  "
                            f"课程难度: {st.get('curriculum', 0):.2f}  |  "
                            f"基地命中: {bhit_s}  |  顶板命中: {hit_s}  |  机头CEP: {cep_s}"
                        )
                    )
                if live_running and st.get("run_dir"):
                    rd = resolve_run_dir(st["run_dir"])
                    if rd is not None:
                        self._load_history_from_dir(rd)
            except Exception:
                pass

        # Periodically poll the currently selected/active run directory even if
        # live_train_status.json is absent or belongs to another process.
        now_t = time.perf_counter()
        if now_t - self._last_poll_t >= 1.0:
            self._last_poll_t = now_t
            if self._active_run_dir is not None:
                self._load_history_from_dir(self._active_run_dir)
            elif (not live_running) and (self.proc is not None and self.proc.poll() is None):
                # Fallback: attach to the newest metrics_history.jsonl modified since panel start
                models_root = RUNS_ROOT / "rl_models"
                if models_root.exists():
                    newest_hp = None
                    newest_mt = 0.0
                    for d in models_root.iterdir():
                        hp = d / "metrics_history.jsonl"
                        if d.is_dir() and hp.exists():
                            try:
                                mt = hp.stat().st_mtime
                                if mt > newest_mt:
                                    newest_mt = mt
                                    newest_hp = d
                            except OSError:
                                pass
                    if newest_hp is not None and (time.time() - newest_mt) < 30.0:
                        self._load_history_from_dir(newest_hp)

        if self._plot_dirty and (now_t - self._last_plot_t >= 1.0):
            self._plot_dirty = False
            self._last_plot_t = now_t
            self._redraw_plots()

        self.root.after(250, self._ui_tick)

    def _on_close(self):
        if self.proc is not None and self.proc.poll() is None:
            if not messagebox.askyesno("确认退出", "训练正在进行中，退出前将先发送安全暂停信号保存断点。确定退出吗？"):
                return
            self.pause_training()
            try:
                self.proc.wait(timeout=8.0)
            except Exception:
                self.proc.terminate()
        self._stop_monitor = True
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description="RL Training & Resource Control Panel")
    parser.add_argument("--self-test", action="store_true", help="Headless verification of system stats & checkpoint scanner")
    args = parser.parse_args()

    if args.self_test:
        stats = read_system_stats()
        ckpts = scan_checkpoints()
        print("SELF-TEST System stats:", stats)
        print("SELF-TEST Checkpoints found:", len(ckpts), [c[0] for c in ckpts[:3]])
        assert stats["ram_total_gb"] > 0
        print("RL TRAIN PANEL SELF-TEST PASSED.")
        return

    setup_chinese_fonts()
    root = tk.Tk()
    RlTrainPanel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
