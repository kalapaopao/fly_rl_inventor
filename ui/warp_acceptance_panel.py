"""Minimal Warp GPU launcher: single flight preview + 3 configuration/training panels."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
from pathlib import Path
import argparse, datetime, os, subprocess, sys, tkinter as tk
from tkinter import ttk

ROOT = _REPO_ROOT

ITEMS = [
    ("单次流畅试飞（60 FPS 原生 MuJoCo）", "sim/ship_launch_trial.py", ["--viewer"]),
    ("场景随机化参数面板", "ui/initialization_editor.py", []),
    ("通讯链路面板", "ui/link_monitor_panel.py", []),
    ("训练面板（MuJoCo Warp GPU）", "ui/rl_train_panel.py", []),
]
ALLOWED_SCRIPTS = {script for _, script, _ in ITEMS}


class AcceptancePanel:
    def __init__(self, root, run_root=None):
        self.root = root
        self.children = []
        self.jobs = []
        self.run_root = Path(run_root or ROOT / "runs/warp_menu")

        root.title("Warp GPU 工作台")
        root.geometry("460x360")
        root.minsize(420, 330)

        import tkinter.font as tkfont
        families = tkfont.families(root)
        family = next(
            (f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei") if f in families),
            "sans-serif",
        )
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            tkfont.nametofont(name).configure(family=family, size=10)

        style = ttk.Style(root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure(".", font=(family, 10))
        style.configure("Page.TFrame", background="#eef2f6")
        style.configure("Title.TLabel", background="#eef2f6", foreground="#10253e", font=(family, 16, "bold"))
        style.configure("Sub.TLabel", background="#eef2f6", foreground="#53657c", font=(family, 9))
        style.configure("Primary.TButton", font=(family, 11, "bold"), padding=(14, 12))
        style.configure("Tool.TButton", font=(family, 10), padding=(12, 10))

        self.status = tk.StringVar(value="就绪")

        page = ttk.Frame(root, style="Page.TFrame", padding=20)
        page.pack(fill="both", expand=True)

        ttk.Label(page, text="Warp GPU 仿真工作台", style="Title.TLabel").pack(anchor="w", pady=(0, 14))

        for idx, (label, script, args) in enumerate(ITEMS):
            btn_style = "Primary.TButton" if idx == 0 else "Tool.TButton"
            ttk.Button(
                page,
                text=label,
                style=btn_style,
                command=lambda s=script, a=args: self.open_tool(s, a),
            ).pack(fill="x", pady=6)

        ttk.Label(page, textvariable=self.status, style="Sub.TLabel").pack(anchor="w", pady=(14, 0))

        self._after = root.after(500, self._poll_children)
        root.bind("<Destroy>", self._on_destroy, add="+")
        root.protocol("WM_DELETE_WINDOW", root.destroy)

    def open_tool(self, script, args):
        if script not in ALLOWED_SCRIPTS:
            raise ValueError("unapproved menu entry")
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.run_root.mkdir(parents=True, exist_ok=True)
        log = self.run_root / f"{Path(script).stem}_{stamp}.log"
        cmd = [sys.executable, "-B", str(ROOT / script), *args]
        try:
            with log.open("w", encoding="utf-8") as out:
                p = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1"),
                )
        except OSError as exc:
            self.status.set("启动失败：" + str(exc))
            return
        self.children.append(p)
        self.jobs.append(dict(process=p, script=script, log=log, reported=False))
        self.status.set(f"已打开：{Path(script).name} (PID {getattr(p, 'pid', '--')})")

    def _poll_children(self):
        for job in self.jobs:
            poll = getattr(job["process"], "poll", None)
            if job["reported"] or poll is None:
                continue
            rc = poll()
            if rc is not None:
                job["reported"] = True
                if rc == 0:
                    self.status.set(f"{Path(job['script']).name} 已关闭")
                else:
                    self.status.set(f"{Path(job['script']).name} 异常退出({rc})，日志：{job['log'].name}")
        self._after = self.root.after(500, self._poll_children)

    def _on_destroy(self, event):
        if event.widget is self.root and self._after:
            try:
                self.root.after_cancel(self._after)
            except tk.TclError:
                pass
            self._after = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    a = parser.parse_args()
    if a.self_test:
        assert len(ITEMS) == 4
        for _, script, _ in ITEMS:
            assert (ROOT / script).exists(), f"Missing {script}"
        print("Minimal Warp menu self-test passed.")
        return
    from initialization_editor import chinese_fonts
    chinese_fonts()
    root = tk.Tk()
    AcceptancePanel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
