"""Separate-Process Win11 Tkinter Command & Chat Console for RUA V2 Midbrain Cockpit.

Communicates with ``midbrain_cockpit.py`` over UTF-8 JSON lines (JSONL):
- ``stdin``  -> UI updates from cockpit:
  * ``{"type": "status", "sim_time_s": ..., "task_epoch": ..., "obs_mode": ...,
       "target": ..., "active_skill": ..., "manip_phase": ..., "goal_status": ...,
       "occupied_slots": [bool, bool], "stowed_items": [...],
       "obstacle_active": bool, "takeover_active": bool}``
  * ``{"type": "event", "level": "player|midbrain|success|warn|phase|system", "text": "..."}``
  * ``{"type": "clear"}``
  * ``{"type": "shutdown"}``
- ``stdout`` -> User commands & quick-control actions to cockpit:
  * ``{"type": "cmd", "text": "..."}``
  * ``{"type": "action", "action": "RESET|PRESET_MAIN|PRESET_MIND_CHANGE|PRESET_BALL_BOTTLE|PRESET_FAR_PURPLE|PAUSE_HOLD|CANCEL_RELEASE|MOVE_PROP|TOGGLE_OBSTACLE"}``
  * ``{"type": "panel_closed"}``

Supports ``--smoke-screenshot <path>`` for deterministic Win11 UI self-test & screenshot capture.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import font as tkfont
from typing import Any


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _capture_win32_printwindow(root: tk.Tk) -> Any:
    """Capture Tk window deterministically on Win11 via PrintWindow(PW_RENDERFULLCONTENT)."""
    from ctypes import wintypes
    from PIL import Image

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

    user32.GetParent.argtypes = [wintypes.HWND]
    user32.GetParent.restype = wintypes.HWND
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowDC.argtypes = [wintypes.HWND]
    user32.GetWindowDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL

    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

    gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.POINTER(_BITMAPINFO),
        wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int

    inner_hwnd = int(root.winfo_id())
    hwnd = int(user32.GetParent(inner_hwnd) or inner_hwnd)

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise OSError("GetWindowRect failed")
    w = int(rect.right - rect.left)
    h = int(rect.bottom - rect.top)
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Invalid window rect: {(w, h)}")

    hdc_win = user32.GetWindowDC(hwnd)
    if not hdc_win:
        raise OSError("GetWindowDC failed")
    hdc_mem = None
    hbmp = None
    old_obj = None
    try:
        hdc_mem = gdi32.CreateCompatibleDC(hdc_win)
        hbmp = gdi32.CreateCompatibleBitmap(hdc_win, w, h)
        old_obj = gdi32.SelectObject(hdc_mem, hbmp)
        pw_renderfullcontent = 2
        ok = user32.PrintWindow(hwnd, hdc_mem, pw_renderfullcontent)
        if not ok:
            raise OSError("PrintWindow returned 0")

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB

        buf = ctypes.create_string_buffer(w * h * 4)
        lines = gdi32.GetDIBits(hdc_mem, hbmp, 0, h, buf, ctypes.byref(bmi), 0)
        if lines != h:
            raise OSError(f"GetDIBits returned {lines} != {h}")

        return Image.frombuffer("RGB", (w, h), buf.raw, "raw", "BGRX", 0, 1).copy()
    finally:
        if hdc_mem and old_obj:
            gdi32.SelectObject(hdc_mem, old_obj)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if hdc_mem:
            gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(hwnd, hdc_win)


def _compute_image_pixel_stats(img: Any) -> dict[str, Any]:
    """Compute lightweight dark-mode sanity metrics (mean_rgb, rgb_std, dark_frac)."""
    import numpy as np

    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return {"mean_rgb": None, "rgb_std": 0.0, "dark_frac": 0.0}
    rgb = arr[:, :, :3]
    mean_rgb = [round(float(rgb[:, :, c].mean()), 2) for c in range(3)]
    rgb_std = round(float(rgb.std()), 3)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    dark_frac = round(float((lum < 64.0).mean()), 4)
    return {"mean_rgb": mean_rgb, "rgb_std": rgb_std, "dark_frac": dark_frac}


def _enable_win_dpi_awareness() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


# Dark-mode Win11 color palette
_BG_ROOT = "#0d1117"
_BG_CARD = "#161b22"
_BG_BTN = "#21262d"
_BG_BTN_ACTIVE = "#30363d"
_BG_ENTRY = "#0d1117"
_BG_SEND = "#238636"
_BG_SEND_ACTIVE = "#2ea043"
_BORDER = "#30363d"
_FG_TEXT = "#e6edf3"
_FG_MUTED = "#8b949e"

_LEVEL_COLORS: dict[str, str] = {
    "player": "#58a6ff",
    "midbrain": "#e3b341",
    "success": "#3fb950",
    "warn": "#f85149",
    "phase": "#9ea7b3",
    "system": "#e6edf3",
}

_LEVEL_PREFIX: dict[str, str] = {
    "player": "[玩家] ",
    "midbrain": "[中脑] ",
    "success": "[成功] ",
    "warn": "[警示] ",
    "phase": "[阶段] ",
    "system": "[系统] ",
}

_ROW1_BUTTONS: tuple[tuple[str, str, int], ...] = (
    ("1: 小瓶→小球", "PRESET_MAIN", 2),
    ("2: 中途停住", "PRESET_MIND_CHANGE", 2),
    ("3: 小球→小瓶", "PRESET_BALL_BOTTLE", 2),
    ("4: 最远紫球", "PRESET_FAR_PURPLE", 2),
    ("5: 取出黄球到黄面", "PRESET_UNLOAD_YELLOW_SURFACE", 3),
)

_ROW2_BUTTONS: tuple[tuple[str, str, int], ...] = (
    ("重置场景 R", "RESET", 2),
    ("暂停夹持 P", "PAUSE_HOLD", 2),
    ("松爪放下 C", "CANCEL_RELEASE", 2),
    ("挪动物体 M", "MOVE_PROP", 2),
    ("障碍墙 O", "TOGGLE_OBSTACLE", 2),
    ("清空日志", "LOCAL_CLEAR", 2),
)

_HINT_EXAMPLES: tuple[tuple[str, str], ...] = (
    ("把黄色小球放到黄色平台上", "把黄色小球放到黄色平台上"),
    ("后退到起点位置", "后退到起点位置"),
    ("后退3米", "后退3米"),
    ("重置", "重置"),
)


def _pick_ui_font(root: tk.Misc) -> str:
    try:
        fams = set(tkfont.families(root))
    except Exception:
        fams = set()
    for cand in ("Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "SimHei", "Arial"):
        if cand in fams:
            return cand
    return "TkDefaultFont"


def _emit_jsonl(obj: dict[str, Any]) -> None:
    try:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def _start_stdin_json_reader(in_q: queue.Queue[dict[str, Any]], stop_ev: threading.Event) -> threading.Thread:
    def _worker() -> None:
        while not stop_ev.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                time.sleep(0.05)
                continue
            if not line:
                in_q.put({"type": "shutdown"})
                break
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
                if isinstance(msg, dict):
                    in_q.put(msg)
            except Exception:
                continue

    t = threading.Thread(target=_worker, name="chat-panel-stdin", daemon=True)
    t.start()
    return t


class ChatConsoleApp:
    """Tkinter dark-mode bilingual command & telemetry console."""

    def __init__(
        self,
        *,
        x: int | None = None,
        y: int | None = None,
        width: int = 480,
        height: int = 760,
        title: str = "RUA V2 指挥对话窗 / Command Console",
        listen_stdin: bool = True,
    ) -> None:
        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg=_BG_ROOT)
        self.root.minsize(420, 560)
        if x is not None and y is not None:
            self.root.geometry(f"{int(width)}x{int(height)}+{int(x)}+{int(y)}")
        else:
            self.root.geometry(f"{int(width)}x{int(height)}")

        self.ui_font = _pick_ui_font(self.root)
        self._in_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stop_ev = threading.Event()
        self._closed = False
        self._history: list[str] = []
        self._hist_idx: int = 0
        self._events_rendered: int = 0
        self._status_updates: int = 0

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        if listen_stdin:
            _start_stdin_json_reader(self._in_queue, self._stop_ev)
            self.root.after(40, self._poll_queue)

    def _build_ui(self) -> None:
        f_hdr = (self.ui_font, 10, "bold")
        f_lbl = (self.ui_font, 9)
        f_val = (self.ui_font, 9, "bold")
        f_btn = (self.ui_font, 8)
        f_log = (self.ui_font, 9)
        f_entry = (self.ui_font, 11)
        f_send = (self.ui_font, 10, "bold")
        f_hint = (self.ui_font, 8)

        # 1. Top Live Telemetry Card
        card = tk.Frame(self.root, bg=_BG_CARD, highlightbackground=_BORDER, highlightthickness=1)
        card.pack(fill="x", padx=8, pady=(8, 6))

        hdr_row = tk.Frame(card, bg=_BG_CARD)
        hdr_row.pack(fill="x", padx=8, pady=(6, 3))
        tk.Label(hdr_row, text="RUA V2 实时状态", bg=_BG_CARD, fg="#58a6ff", font=f_hdr).pack(side="left")
        self._var_clock = tk.StringVar(value="sim=0.00s | epoch=0 | engine_assisted")
        tk.Label(hdr_row, textvariable=self._var_clock, bg=_BG_CARD, fg=_FG_MUTED, font=f_lbl).pack(side="right")

        mode_row = tk.Frame(card, bg=_BG_CARD)
        mode_row.pack(fill="x", padx=8, pady=(0, 3))
        tk.Label(mode_row, text="模式:", bg=_BG_CARD, fg=_FG_MUTED, font=f_lbl).pack(side="left")
        self._var_mode = tk.StringVar(value="local_rule (离线规则)")
        self._lbl_mode = tk.Label(mode_row, textvariable=self._var_mode, bg=_BG_CARD, fg="#e3b341", font=f_val, anchor="w")
        self._lbl_mode.pack(side="left", padx=(4, 0))

        grid = tk.Frame(card, bg=_BG_CARD)
        grid.pack(fill="x", padx=8, pady=(0, 6))
        grid.columnconfigure(1, weight=1)
        grid.columnconfigure(3, weight=1)

        self._var_target = tk.StringVar(value="-")
        self._var_skill = tk.StringVar(value="IDLE / IDLE")
        self._var_bay = tk.StringVar(value="0/2  []")
        self._var_obs_takeover = tk.StringVar(value="障碍墙: 关 | 接管: 关")
        self._var_pose = tk.StringVar(value="(+0.00m, +0.00m, +0.0°)")

        tk.Label(grid, text="目标:", bg=_BG_CARD, fg=_FG_MUTED, font=f_lbl).grid(row=0, column=0, sticky="w", pady=1)
        self._lbl_target = tk.Label(grid, textvariable=self._var_target, bg=_BG_CARD, fg="#3fb950", font=f_val, anchor="w")
        self._lbl_target.grid(row=0, column=1, sticky="ew", padx=(4, 8), pady=1)

        tk.Label(grid, text="技能/阶段:", bg=_BG_CARD, fg=_FG_MUTED, font=f_lbl).grid(row=0, column=2, sticky="w", pady=1)
        tk.Label(grid, textvariable=self._var_skill, bg=_BG_CARD, fg=_FG_TEXT, font=f_val, anchor="w").grid(
            row=0, column=3, sticky="ew", padx=(4, 0), pady=1
        )

        tk.Label(grid, text="货仓:", bg=_BG_CARD, fg=_FG_MUTED, font=f_lbl).grid(row=1, column=0, sticky="w", pady=1)
        self._lbl_bay = tk.Label(grid, textvariable=self._var_bay, bg=_BG_CARD, fg="#58a6ff", font=f_val, anchor="w")
        self._lbl_bay.grid(row=1, column=1, sticky="ew", padx=(4, 8), pady=1)

        tk.Label(grid, text="环境:", bg=_BG_CARD, fg=_FG_MUTED, font=f_lbl).grid(row=1, column=2, sticky="w", pady=1)
        tk.Label(grid, textvariable=self._var_obs_takeover, bg=_BG_CARD, fg=_FG_TEXT, font=f_lbl, anchor="w").grid(
            row=1, column=3, sticky="ew", padx=(4, 0), pady=1
        )

        tk.Label(grid, text="位姿:", bg=_BG_CARD, fg=_FG_MUTED, font=f_lbl).grid(row=2, column=0, sticky="w", pady=1)
        tk.Label(grid, textvariable=self._var_pose, bg=_BG_CARD, fg="#79c0ff", font=f_val, anchor="w").grid(
            row=2, column=1, columnspan=3, sticky="ew", padx=(4, 0), pady=1
        )

        # 2. Quick Control Buttons (2 compact rows)
        btn_wrap = tk.Frame(self.root, bg=_BG_ROOT)
        btn_wrap.pack(fill="x", padx=8, pady=(0, 6))

        for row_idx, row_spec in enumerate((_ROW1_BUTTONS, _ROW2_BUTTONS)):
            rframe = tk.Frame(btn_wrap, bg=_BG_ROOT)
            rframe.pack(fill="x", pady=(0 if row_idx == 0 else 4, 0))
            for col_idx, (label, act_id, weight) in enumerate(row_spec):
                rframe.columnconfigure(col_idx, weight=weight)
                bg_c = (
                    "#2b1d20"
                    if act_id == "RESET"
                    else (
                        "#2c2414"
                        if act_id in ("PAUSE_HOLD", "PRESET_UNLOAD_YELLOW_SURFACE")
                        else _BG_BTN
                    )
                )
                fg_c = (
                    "#ff7b72"
                    if act_id == "RESET"
                    else (
                        "#f0b429"
                        if act_id == "PRESET_UNLOAD_YELLOW_SURFACE"
                        else ("#e3b341" if act_id == "PAUSE_HOLD" else _FG_TEXT)
                    )
                )
                btn = tk.Button(
                    rframe,
                    text=label,
                    font=f_btn,
                    bg=bg_c,
                    fg=fg_c,
                    activebackground=_BG_BTN_ACTIVE,
                    activeforeground="#ffffff",
                    relief="flat",
                    bd=0,
                    highlightthickness=1,
                    highlightbackground=_BORDER,
                    padx=2,
                    pady=5,
                    cursor="hand2",
                    command=lambda a=act_id: self._on_quick_action(a),
                )
                btn.grid(row=0, column=col_idx, sticky="ew", padx=(0 if col_idx == 0 else 3, 0))

        # 3. Scrollable Bilingual Chat / Event Feed
        log_frame = tk.Frame(self.root, bg=_BG_CARD, highlightbackground=_BORDER, highlightthickness=1)
        log_frame.pack(fill="both", expand=True, padx=8, pady=(0, 6))

        self.log_text = tk.Text(
            log_frame,
            bg=_BG_CARD,
            fg=_FG_TEXT,
            font=f_log,
            wrap="word",
            relief="flat",
            bd=0,
            padx=8,
            pady=6,
            state="disabled",
            insertbackground=_FG_TEXT,
            selectbackground="#264f78",
        )
        scroll = tk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="both", expand=True)

        for lvl, color in _LEVEL_COLORS.items():
            self.log_text.tag_configure(lvl, foreground=color)

        # 4. Bottom Input Area + Clickable Example Hint Bar
        input_card = tk.Frame(self.root, bg=_BG_CARD, highlightbackground=_BORDER, highlightthickness=1)
        input_card.pack(fill="x", padx=8, pady=(0, 8))

        in_row = tk.Frame(input_card, bg=_BG_CARD)
        in_row.pack(fill="x", padx=6, pady=(6, 4))

        self.entry = tk.Entry(
            in_row,
            font=f_entry,
            bg=_BG_ENTRY,
            fg="#f0f6fc",
            insertbackground="#58a6ff",
            relief="flat",
            bd=4,
            highlightthickness=1,
            highlightbackground=_BORDER,
            highlightcolor="#58a6ff",
        )
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.entry.bind("<Return>", self._on_send_event)
        self.entry.bind("<Up>", self._on_hist_up)
        self.entry.bind("<Down>", self._on_hist_down)

        send_btn = tk.Button(
            in_row,
            text="发送 Enter",
            font=f_send,
            bg=_BG_SEND,
            fg="#ffffff",
            activebackground=_BG_SEND_ACTIVE,
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            padx=12,
            pady=5,
            cursor="hand2",
            command=self._on_send,
        )
        send_btn.pack(side="right")

        # 1-row clickable example hint bar
        hint_row = tk.Frame(input_card, bg=_BG_CARD)
        hint_row.pack(fill="x", padx=6, pady=(0, 6))
        for idx, (label, cmd_txt) in enumerate(_HINT_EXAMPLES):
            chip = tk.Label(
                hint_row,
                text=label,
                font=f_hint,
                bg="#1f2937",
                fg="#93c5fd",
                padx=6,
                pady=2,
                cursor="hand2",
            )
            chip.pack(side="left", padx=(0 if idx == 0 else 5, 0))
            chip.bind("<Button-1>", lambda _e, t=cmd_txt: self._send_text(t))

        self.entry.focus_set()

    def update_status(self, payload: dict[str, Any]) -> None:
        self._status_updates += 1
        sim_t = float(payload.get("sim_time_s", 0.0) or 0.0)
        epoch = int(payload.get("task_epoch", 0) or 0)
        obs_mode = str(payload.get("obs_mode", "engine_assisted"))
        self._var_clock.set(f"sim={sim_t:.2f}s | epoch={epoch} | {obs_mode}")

        raw_mode_lbl = str(payload.get("midbrain_label") or "").strip()
        if raw_mode_lbl:
            if raw_mode_lbl.startswith("live_model"):
                self._var_mode.set(raw_mode_lbl)
                self._lbl_mode.configure(fg="#3fb950")
            elif raw_mode_lbl.startswith("local_rule"):
                disp = "local_rule (离线规则)" if raw_mode_lbl == "local_rule" else f"{raw_mode_lbl} (离线规则)"
                self._var_mode.set(disp)
                self._lbl_mode.configure(fg="#e3b341")
            else:
                self._var_mode.set(raw_mode_lbl)
                self._lbl_mode.configure(fg="#f85149")

        target = str(payload.get("target") or "-")
        self._var_target.set(target)

        skill = str(payload.get("active_skill") or "idle")
        phase = str(payload.get("manip_phase") or "IDLE")
        goal = str(payload.get("goal_status") or "IDLE")
        self._var_skill.set(f"{skill} / {phase} ({goal})")

        slots = payload.get("occupied_slots") or [False, False]
        used = sum(1 for x in slots if x)
        cap = max(1, len(slots))
        stowed = payload.get("stowed_items") or []
        stowed_txt = ",".join(str(x) for x in stowed) if stowed else "空"
        bay_str = f"{used}/{cap} [{stowed_txt}]" + (" (已满)" if used >= cap else "")
        self._var_bay.set(bay_str)
        self._lbl_bay.configure(fg="#f85149" if used >= cap else ("#3fb950" if used > 0 else "#58a6ff"))

        obs_on = "开" if payload.get("obstacle_active") else "关"
        tk_on = "WASD" if payload.get("takeover_active") else "关"
        self._var_obs_takeover.set(f"障碍墙:{obs_on} | 接管:{tk_on}")

        pose = payload.get("robot_xy_yaw")
        if isinstance(pose, (list, tuple)) and len(pose) >= 3:
            self._var_pose.set(f"({float(pose[0]):+.2f}m, {float(pose[1]):+.2f}m, {float(pose[2]):+.1f}°)")

    def append_event(self, level: str, text: str) -> None:
        lvl = str(level).strip().lower()
        if lvl not in _LEVEL_COLORS:
            lvl = "system"
        prefix = _LEVEL_PREFIX.get(lvl, "")
        self._events_rendered += 1
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{prefix}{text}\n", (lvl,))
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def clear_log(self) -> None:
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")

    def _send_text(self, text: str) -> None:
        clean = str(text).strip()
        if not clean:
            return
        if not self._history or self._history[-1] != clean:
            self._history.append(clean)
        self._hist_idx = len(self._history)
        _emit_jsonl({"type": "cmd", "text": clean})
        self.entry.delete(0, "end")
        self.entry.focus_set()

    def _on_send(self) -> None:
        self._send_text(self.entry.get())

    def _on_send_event(self, _event: tk.Event[Any]) -> str:
        self._on_send()
        return "break"

    def _on_hist_up(self, _event: tk.Event[Any]) -> str:
        if not self._history:
            return "break"
        self._hist_idx = max(0, self._hist_idx - 1)
        self.entry.delete(0, "end")
        self.entry.insert(0, self._history[self._hist_idx])
        return "break"

    def _on_hist_down(self, _event: tk.Event[Any]) -> str:
        if not self._history:
            return "break"
        self._hist_idx = min(len(self._history), self._hist_idx + 1)
        self.entry.delete(0, "end")
        if self._hist_idx < len(self._history):
            self.entry.insert(0, self._history[self._hist_idx])
        return "break"

    def _on_quick_action(self, action_id: str) -> None:
        if action_id == "LOCAL_CLEAR":
            self.clear_log()
            self.entry.focus_set()
            return
        _emit_jsonl({"type": "action", "action": action_id})
        self.entry.focus_set()

    def _poll_queue(self) -> None:
        if self._closed:
            return
        try:
            for _ in range(64):
                msg = self._in_queue.get_nowait()
                mtype = str(msg.get("type", "")).strip().lower()
                if mtype == "shutdown":
                    self._shutdown_quietly()
                    return
                if mtype == "status":
                    self.update_status(msg)
                elif mtype == "event":
                    self.append_event(str(msg.get("level", "system")), str(msg.get("text", "")))
                elif mtype == "clear":
                    self.clear_log()
                elif mtype == "submit_test":
                    self.entry.delete(0, "end")
                    self.entry.insert(0, str(msg.get("text", "")))
                    self._on_send()
        except queue.Empty:
            pass
        if not self._closed:
            self.root.after(40, self._poll_queue)

    def _shutdown_quietly(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_ev.set()
        try:
            self.root.destroy()
        except Exception:
            pass

    def _on_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_ev.set()
        _emit_jsonl({"type": "panel_closed"})
        try:
            self.root.destroy()
        except Exception:
            pass

    def run_smoke_screenshot(self, screenshot_path: Path) -> dict[str, Any]:
        """Populate sample bilingual telemetry & events, grab screenshot if available, and exit 0."""
        self.update_status(
            {
                "sim_time_s": 12.40,
                "task_epoch": 2,
                "obs_mode": "engine_assisted",
                "midbrain_label": "live_model:qwen3.5:9b",
                "robot_xy_yaw": [-2.98, 0.04, 1.2],
                "target": "Bottle6g",
                "active_skill": "PICK_ENTITY",
                "manip_phase": "CLAMPING",
                "goal_status": "ACTIVE",
                "occupied_slots": [True, False],
                "stowed_items": ["Bottle6g"],
                "obstacle_active": False,
                "takeover_active": False,
            }
        )
        self.append_event("system", "指挥对话窗已就绪：支持原生中文输入法，输入 \"帮助\" 查看指令速查，输入 \"重置\" 清空货仓。")
        self.append_event("player", "把黄色小球放到黄色平台上")
        self.append_event("midbrain", "[live_model:qwen3.5:9b] 规划 2 步 (780ms, tok=412+58): PICK Ball10g -> UNLOAD Bin10g")
        self.append_event("phase", "DOCKING -> GRASPING -> LIFT -> CARRYING -> DEPOSITING -> CLAMPING")
        self.append_event("success", "Bottle6g 已物理入舱并锁紧 (slots=1/2, pads=3.1/3.2 N)")
        self.append_event("warn", "提示：货仓已满(2/2)时可点击上方 [重置场景 R] 或输入 \"重置\" 清空并开始新任务。")

        self.entry.insert(0, "球先别拿，停在这儿等我")
        self.root.lift()
        try:
            self.root.attributes("-topmost", True)
        except Exception:
            pass
        self.root.update_idletasks()
        self.root.update()
        time.sleep(0.15)
        self.root.update()

        rx = int(self.root.winfo_rootx())
        ry = int(self.root.winfo_rooty())
        rw = int(self.root.winfo_width())
        rh = int(self.root.winfo_height())

        grab_ok = False
        grab_error = ""
        grab_size: list[int] | None = None
        capture_method = "none"
        pixel_stats: dict[str, Any] = {"mean_rgb": None, "rgb_std": 0.0, "dark_frac": 0.0}
        img = None

        if os.name == "nt":
            try:
                img = _capture_win32_printwindow(self.root)
                capture_method = "win32_printwindow"
            except Exception as exc:
                grab_error = f"printwindow:{type(exc).__name__}: {exc}"

        if img is None:
            try:
                from PIL import ImageGrab

                img = ImageGrab.grab(bbox=(rx, ry, rx + rw, ry + rh))
                capture_method = "pil_imagegrab"
                grab_error = ""
            except Exception as exc:
                grab_error = f"{grab_error}; imagegrab:{type(exc).__name__}: {exc}".strip("; ")

        if img is not None:
            screenshot_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(screenshot_path)
            grab_ok = True
            grab_size = [int(img.width), int(img.height)]
            pixel_stats = _compute_image_pixel_stats(img)

        summary = {
            "mode": "smoke_screenshot",
            "tk_version": str(tk.TkVersion),
            "ui_font": self.ui_font,
            "geometry": [rx, ry, rw, rh],
            "events_rendered": self._events_rendered,
            "status_updates": self._status_updates,
            "sample_chinese_ok": self.entry.get() == "球先别拿，停在这儿等我",
            "screenshot_saved": grab_ok,
            "capture_method": capture_method,
            "screenshot_path": str(screenshot_path),
            "grab_size": grab_size,
            "mean_rgb": pixel_stats["mean_rgb"],
            "rgb_std": pixel_stats["rgb_std"],
            "dark_frac": pixel_stats["dark_frac"],
            "grab_error": grab_error,
        }
        self._shutdown_quietly()
        return summary

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    _configure_utf8_stdio()
    _enable_win_dpi_awareness()

    parser = argparse.ArgumentParser(description="RUA V2 Tkinter Command & Chat Console")
    parser.add_argument("--x", type=int, default=None)
    parser.add_argument("--y", type=int, default=None)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=760)
    parser.add_argument("--title", default="RUA V2 指挥对话窗 / Command Console")
    parser.add_argument("--smoke-screenshot", type=Path, default=None)
    args = parser.parse_args()

    is_smoke = args.smoke_screenshot is not None
    app = ChatConsoleApp(
        x=args.x if args.x is not None else (80 if is_smoke else None),
        y=args.y if args.y is not None else (60 if is_smoke else None),
        width=args.width,
        height=args.height,
        title=args.title,
        listen_stdin=not is_smoke,
    )
    if is_smoke:
        assert args.smoke_screenshot is not None
        summary = app.run_smoke_screenshot(args.smoke_screenshot)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
        return
    app.run()


if __name__ == "__main__":
    main()
