"""Optional desktop keyboard speed panel; no training dependencies or global key hooks."""

import math

KEYS = ("i", "k", "j", "l", "u", "o")
LABELS = ("Forward", "Backward", "Left", "Right", "Turn left", "Turn right")


def directional_maxima(bounds):
    return tuple(max(0.0, float(x)) for lo, hi in bounds for x in (hi, -lo))


def slider_command(keys, speeds, bounds):
    """Opposite held keys cancel even if their slider values differ."""
    if "x" in keys:
        return (0.0, 0.0, 0.0)
    maxima = directional_maxima(bounds)
    values = [min(max(float(s), 0.0), m) for s, m in zip(speeds, maxima, strict=True)]
    result = []
    for i in range(0, 6, 2):
        p, n = KEYS[i:i+2]
        result.append(values[i] if p in keys and n not in keys else
                      -values[i+1] if n in keys and p not in keys else 0.0)
    # Same planar norm constraint as legacy stage1, using directional X bounds.
    x_cap = maxima[1] if result[0] < 0 else maxima[0]
    if result[0] == 0:
        x_cap = max(maxima[:2])
    norm = math.hypot(*result[:2])
    factor = min(1.0, x_cap / max(norm, 1e-9))
    return (result[0] * factor, result[1] * factor, result[2])


class SpeedPanel:
    """Tk panel is pumped by playback on the main thread; keys only while focused."""

    def __init__(self, term, capability_limits, untrained=False, raw=False):
        try:
            import tkinter as tk
            from tkinter import ttk
            self.root = tk.Tk()
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError("속도 GUI에는 Tk (Ubuntu: python3-tk) 및 데스크톱이 필요합니다.") from exc
        except Exception as exc:
            raise RuntimeError("속도 GUI를 열 수 없습니다. --speed-ui 없이 기존 재생을 사용하세요.") from exc
        self.tk = tk
        self.root.title("S10 speed controller")
        self.keys = set()
        self.closed = False
        self.term = term
        self.capability_limits = capability_limits
        ranges = term.cfg.ranges
        self.bounds = (ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z)
        self.maxima = directional_maxima(self.bounds)
        self.defaults = tuple(min(a, b) for a, b in zip(
            directional_maxima(term.cfg.initial_ranges), self.maxima, strict=True))
        self.values = [tk.DoubleVar(value=x) for x in self.defaults]
        self.entries = [tk.StringVar(value=f"{x:.2f}") for x in self.defaults]
        self.limit = tk.BooleanVar(value=not untrained)
        self.raw = tk.BooleanVar(value=raw)
        self.raw_commands = raw
        self.target_text = tk.StringVar(value="Target: 0 / 0 / 0")
        self.command_text = tk.StringVar(value="Command: 0 / 0 / 0")
        self.limit_text = tk.StringVar()
        self.status = tk.StringVar(value="Click panel background to drive; release keys to stop.")
        ttk.Label(self.root, text="S10 — " + ("Walk" if term.cfg.walking else "Drive")).grid(
            row=0, column=0, columnspan=3, pady=8)
        for i, (key, label, maximum) in enumerate(zip(KEYS, LABELS, self.maxima, strict=True)):
            row = i + 1
            ttk.Label(self.root, text=f"[{key.upper()}] {label}").grid(row=row, column=0, sticky="w", padx=8)
            scale = ttk.Scale(self.root, from_=0, to=max(maximum, 0.01), variable=self.values[i],
                              length=230, command=lambda v, i=i: self.set_value(i, float(v)))
            scale.grid(row=row, column=1, padx=5, pady=4)
            entry = ttk.Entry(self.root, textvariable=self.entries[i], width=7)
            entry.grid(row=row, column=2, padx=8)
            entry.bind("<Return>", lambda e, i=i: self.commit_entry(i))
            entry.bind("<FocusOut>", lambda e, i=i: self.commit_entry(i))
            if not maximum:
                scale.state(["disabled"])
                entry.state(["disabled"])
        ttk.Checkbutton(self.root, text="Limit to learned range", variable=self.limit).grid(row=7, columnspan=3)
        ttk.Checkbutton(self.root, text="Raw commands (no ramp where supported)", variable=self.raw).grid(row=8, columnspan=3)
        ttk.Label(self.root, textvariable=self.limit_text, wraplength=450).grid(row=9, columnspan=3)
        ttk.Label(self.root, textvariable=self.status, wraplength=450).grid(row=10, columnspan=3)
        ttk.Label(self.root, textvariable=self.target_text).grid(row=11, columnspan=3)
        ttk.Label(self.root, textvariable=self.command_text).grid(row=12, columnspan=3)
        ttk.Button(self.root, text="STOP", command=self.stop).grid(row=13, column=0, pady=10)
        ttk.Button(self.root, text="Reset speeds", command=self.reset).grid(row=13, column=2)
        self.root.bind("<KeyPress>", self.press)
        self.root.bind("<KeyRelease>", self.release)
        self.root.bind("<FocusOut>", lambda e: self.keys.clear(), add="+")
        self.root.bind("<Unmap>", lambda e: self.keys.clear(), add="+")
        self.root.bind("<Button-1>", self.click, add="+")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.focus_set()

    def click(self, event):
        # Entry text editing must not generate locomotion commands.
        if event.widget == self.root:
            self.root.focus_set()
        else:
            self.keys.clear()

    def press(self, event):
        if event.widget.winfo_class() in ("Entry", "TEntry", "Spinbox", "TSpinbox"):
            return
        key = event.keysym.lower()
        if key in KEYS or key == "x":
            self.keys.add(key)
            if key == "x":
                self.keys.intersection_update({"x"})
            return "break"

    def release(self, event):
        self.keys.discard(event.keysym.lower())

    def set_value(self, index, value):
        if not math.isfinite(value):
            value = self.defaults[index]
        value = min(self.maxima[index], max(0.0, round(value, 2)))
        self.values[index].set(value)
        self.entries[index].set(f"{value:.2f}")

    def commit_entry(self, index):
        try:
            self.set_value(index, float(self.entries[index].get()))
        except ValueError:
            self.set_value(index, self.values[index].get())
        self.keys.clear()

    def stop(self):
        self.keys.clear()
        if not self.closed:
            self.root.focus_set()

    def reset(self):
        self.stop()
        for i, value in enumerate(self.defaults):
            self.set_value(i, value)

    def pump(self):
        if self.closed:
            return
        try:
            self.root.update_idletasks()
            self.root.update()
            if not self.closed:
                self.raw_commands = bool(self.raw.get())
                if self.root.focus_get() is None:
                    self.keys.clear()
        except self.tk.TclError:
            self.close()

    def target(self, term):
        if self.closed:
            return (0.0, 0.0, 0.0)
        speeds = [var.get() for var in self.values]
        requested = slider_command(self.keys, speeds, self.bounds)
        if hasattr(term, "keyboard_speed_stages"):
            learned = self.capability_limits(term, requested)
            label = "Learned (direction-specific)"
        elif term.cfg.improved_control:
            learned = term.limits.tolist()
            label = "Learned"
        else:
            learned = term.cfg.initial_ranges
            label = "Initial range (learned limit unavailable)"
        limited = slider_command(self.keys, speeds, learned)
        target = limited if self.limit.get() else requested
        outside = any(abs(a-b) > 1e-8 for a, b in zip(requested, limited, strict=True))
        self.limit_text.set(label + ": " + " / ".join(f"{a:.2f}..{b:.2f}" for a,b in learned))
        self.status.set(("Outside learned range: " + ("clamped" if self.limit.get() else "unclamped"))
                        if outside else "Hold I/K/J/L/U/O; X or release to stop.")
        self.target_text.set("Target (vx, vy, yaw): " + " / ".join(f"{v:+.2f}" for v in target))
        return target

    def show_command(self, command):
        if not self.closed:
            self.command_text.set("Ramp command: " + " / ".join(f"{v:+.2f}" for v in command))

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.keys.clear()
        try:
            self.root.destroy()
        except self.tk.TclError:
            pass
