"""Optional Newton viewer speed panel; no training dependencies or separate window."""

import math

KEYS = ("i", "k", "j", "l", "u", "o")
LABELS = ("Forward", "Backward", "Left", "Right", "Turn left", "Turn right")


def directional_maxima(bounds):
    return tuple(max(0.0, float(x)) for lo, hi in bounds for x in (hi, -lo))


def slider_command(keys, speeds, bounds, *, limit_planar=True):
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
    if not limit_planar:
        return tuple(result)
    # Same planar norm constraint as legacy stage1, using directional X bounds.
    x_cap = maxima[1] if result[0] < 0 else maxima[0]
    if result[0] == 0:
        x_cap = max(maxima[:2])
    norm = math.hypot(*result[:2])
    factor = min(1.0, x_cap / max(norm, 1e-9))
    return (result[0] * factor, result[1] * factor, result[2])


class SpeedPanel:
    """Floating speed controls inside Newton, initially positioned on the right."""

    def __init__(self, term, capability_limits, viewer, raw=False):
        self.term = term
        self.viewer = viewer
        self.capability_limits = capability_limits
        ranges = term.cfg.ranges
        self.bounds = (ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z)
        self.maxima = directional_maxima(self.bounds)
        self.defaults = tuple(min(a, b) for a, b in zip(
            directional_maxima(term.cfg.initial_ranges), self.maxima, strict=True))
        self.speeds = list(self.defaults)
        # Explicit slider values are diagnostic commands, not curriculum samples.
        self.limit = False
        self.raw_commands = bool(raw)
        self.requested = (0.0, 0.0, 0.0)
        self.applied = self.requested
        self.command = self.requested
        self.learned = term.cfg.initial_ranges
        self.learned_label = "Initial range"
        self.outside = False
        self.block_keyboard = False
        self.dragging_speed = False
        self.stop_latched = False
        self.closed = False
        self.active = False

    def attach(self):
        if not hasattr(self.viewer, "register_ui_callback"):
            raise RuntimeError("Newton viewer does not expose register_ui_callback")
        self.viewer.register_ui_callback(self.draw, position="free")

    def set_value(self, index, value):
        if not math.isfinite(value):
            value = self.defaults[index]
        self.speeds[index] = min(self.maxima[index], max(0.0, round(value, 2)))

    def target(self, term):
        if self.closed:
            return (0.0, 0.0, 0.0)
        keys = {key for key in (*KEYS, "x") if self.viewer.is_key_down(key)}
        moving_keys = keys.intersection(KEYS)
        if "x" in keys:
            self.stop_latched = True
        elif not moving_keys:
            self.stop_latched = False
        if self.block_keyboard or self.stop_latched:
            keys = set()
        self.requested = slider_command(keys, self.speeds, self.bounds)
        if hasattr(term, "keyboard_speed_stages"):
            self.learned = self.capability_limits(term, self.requested)
            self.learned_label = "Learned (direction-specific)"
        elif term.cfg.improved_control:
            self.learned = term.limits.tolist()
            self.learned_label = "Learned"
        else:
            self.learned = term.cfg.initial_ranges
            self.learned_label = "Initial range (learned limit unavailable)"
        limited = slider_command(keys, self.speeds, self.learned)
        self.outside = any(abs(a-b) > 1e-8 for a,b in zip(self.requested, limited, strict=True))
        self.applied = limited if self.limit else self.requested
        return self.applied

    def show_command(self, command):
        self.command = tuple(command)

    @staticmethod
    def _format(values):
        return " / ".join(f"{value:+.2f}" for value in values)

    def draw(self, imgui, plotter=None):
        # Live mouse drags may adjust a held key. Text input and focus loss
        # still stop the robot and require a fresh key press.
        io = imgui.get_io()
        self.dragging_speed = False
        self.block_keyboard = bool(getattr(io, "want_text_input", False)
                                   or getattr(io, "app_focus_lost", False))
        # Initial placement in the viewer, not a new OS window. Users can move
        # or resize it afterwards; do not force the position every frame.
        viewport = imgui.get_main_viewport()
        pos, size = viewport.work_pos, viewport.work_size
        width = min(360.0, max(220.0, float(size.x) - 24.0))
        imgui.set_next_window_pos(
            imgui.ImVec2(max(float(pos.x), float(pos.x + size.x) - width - 12.0),
                         float(pos.y) + 48.0),
            imgui.Cond_.once,
        )
        imgui.set_next_window_size(imgui.ImVec2(width, 0.0), imgui.Cond_.once)
        visible, _ = imgui.begin("S10 Keyboard Control")
        try:
            if visible:
                self.draw_controls(imgui)
        finally:
            imgui.end()
        self.block_keyboard |= bool(imgui.is_any_item_active()) and not self.dragging_speed
        if self.block_keyboard:
            self.stop_latched = True

    def draw_controls(self, imgui):
        imgui.text("Hold I/K/J/L/U/O in the viewer; X or release to stop.")
        imgui.text("Ctrl+click a slider to type a value.")
        for index, (key, label, maximum) in enumerate(zip(KEYS, LABELS, self.maxima, strict=True)):
            unit = "m/s" if index < 4 else "rad/s"
            title = f"[{key.upper()}] {label} ({unit})##s10_{key}"
            if maximum <= 0:
                imgui.text(f"[{key.upper()}] {label}: disabled")
                continue
            changed, value = imgui.slider_float(title, float(self.speeds[index]), 0.0, maximum, "%.2f")
            if changed:
                self.set_value(index, value)
        changed, value = imgui.checkbox("Limit to learned range##s10_limit", self.limit)
        if changed:
            self.limit = bool(value)
        changed, value = imgui.checkbox("Raw commands##s10_raw", self.raw_commands)
        if changed:
            self.raw_commands = bool(value)
        if imgui.button("STOP##s10_stop"):
            self.stop_latched = True
        imgui.same_line()
        if imgui.button("Reset speeds##s10_reset"):
            self.speeds[:] = self.defaults
            self.stop_latched = True
        imgui.text(self.learned_label + ":")
        imgui.text(" / ".join(f"{lo:.2f}..{hi:.2f}" for lo,hi in self.learned))
        imgui.text("Requested: " + self._format(self.requested))
        imgui.text("Target: " + self._format(self.applied))
        imgui.text("Ramp command: " + self._format(self.command))
        if self.outside:
            imgui.text("Outside learned range: " + ("clamped" if self.limit else "unclamped"))

    def close(self):
        self.closed = True


def sensor_keyboard_ranges(term):
    """Leave the saved controller contract untouched when choosing V21 Play defaults."""
    if hasattr(term, "walk_target"):
        from s10_locomotion.tasks.locomotion.config.s10.stage2.mode_transition import DRIVE_LIMITS, WALK_LIMITS

        limits = WALK_LIMITS if getattr(term, "keyboard_walk", False) else DRIVE_LIMITS
        return tuple((-v, v) for v in limits)
    if hasattr(term, "full_hold"):
        r = term.cfg.ranges
        return r.lin_vel_x, r.lin_vel_y, r.ang_vel_z
    return term.cfg.keyboard_ranges


class SensorSpeedPanel(SpeedPanel):
    """Play-only slider bounds. Never change the saved command distribution."""

    def __init__(self, term, viewer, display=None, *, extended=False):
        from types import SimpleNamespace

        # Reuse viewer lifecycle and slider initialization only.
        adapter = SimpleNamespace(cfg=SimpleNamespace(ranges=term.cfg.ranges,
            initial_ranges=sensor_keyboard_ranges(term), improved_control=False))
        super().__init__(adapter, None, viewer)
        self.display = display
        self.term = term
        self.training_bounds = self.bounds
        self.extended = extended
        if hasattr(term, "walk_target"):
            self._mode_speeds = {}
            self.select_mode(getattr(term, "keyboard_walk", False))
        elif self.extended:
            self.bounds = tuple((2 * lo, 2 * hi) for lo, hi in self.training_bounds)
            self.maxima = directional_maxima(self.bounds)

    def select_mode(self, walk):
        """Keep separate speed sliders per mode, including during a held-key transition."""
        self.term.keyboard_walk = walk
        self.training_bounds = sensor_keyboard_ranges(self.term)
        self.defaults = directional_maxima(self.training_bounds)
        scale = 2 if self.extended else 1
        self.bounds = tuple((scale * lo, scale * hi) for lo, hi in self.training_bounds)
        self.maxima = directional_maxima(self.bounds)
        self.speeds = self._mode_speeds.setdefault(walk, list(self.defaults))

    def draw_mode(self, imgui):
        walk = self.term.keyboard_walk
        if imgui.button("[M] Switch to Drive" if walk else "[M] Switch to Walk"):
            self.select_mode(not walk)
        # A held movement key must survive a click on the mode button.
        if imgui.is_item_active() and imgui.is_mouse_down(0):
            self.dragging_speed = True
        target = "Walk" if self.term.keyboard_walk else "Drive"
        actor = "Walk" if self.term.walk_requested[0] else "Drive"
        imgui.text(f"Target {target}   Actor {actor}   Gait {float(self.term.gait_amplitude[0]):.0%}")
        if self.term.transition_active[0]:
            imgui.text("Transition in progress")
        elif target != actor:
            imgui.text("Mode change pending")

    def target(self, term):
        keys = {key for key in (*KEYS, "x") if self.viewer.is_key_down(key)}
        if "x" in keys:
            self.stop_latched = True
        elif not keys.intersection(KEYS):
            self.stop_latched = False
        if self.closed or self.block_keyboard or self.stop_latched:
            keys = set()
        self.requested = slider_command(keys, self.speeds, self.bounds, limit_planar=not self.extended)
        self.outside = any(not lo <= v <= hi for v, (lo, hi) in zip(self.requested, self.training_bounds, strict=True))
        return self.requested

    def reset_speeds(self):
        self.speeds[:] = self.defaults
        self.stop_latched = True

    def draw_controls(self, imgui):
        if self.display is not None:
            self.display.draw(imgui)
        elif hasattr(self.term, "full_hold"):
            state = int(self.term.controller.state[0])
            hold = "Full Holding" if self.term.full_hold.active[0] else "Wheel Holding"
            version = "Stage2 V1" if hasattr(self.term, "walk_target") else f"V{self.term._env.cfg.stage1_revision}"
            imgui.text(version + "  " + ("Moving", "Deceleration", hold, "Recovery")[state])
        else:
            imgui.text("V17: fixed training bounds; immediate command changes.")
        if hasattr(self.term, "walk_target"):
            self.draw_mode(imgui)
        imgui.text("Hold I/K/J/L/U/O; release or X to stop.")
        for index, (key, label, maximum) in enumerate(zip(KEYS, LABELS, self.maxima, strict=True)):
            if maximum <= 0:
                continue
            unit = "m/s" if index < 4 else "rad/s"
            changed, value = imgui.slider_float(f"[{key.upper()}] {label} ({unit})##v17_{key}",
                                                float(self.speeds[index]), 0.0, maximum, "%.2f")
            if self.extended and imgui.is_item_active() and imgui.is_mouse_down(0):
                self.dragging_speed = True
            if changed:
                self.set_value(index, value)
        if imgui.button("STOP##v17_stop"):
            self.stop_latched = True
        if self.extended:
            imgui.same_line()
            if imgui.button("Reset speeds##sensor_reset"):
                self.reset_speeds()
            imgui.text("Training max X/Y/yaw: " + self._format(self.defaults[::2]))
            if getattr(self.term, "keyboard_walk", self.term.cfg.walking) and not bool(self.term.gait.feasible[0]):
                imgui.text("WARNING: current gait cannot match command")
            if self.outside or any(v > d for v, d in zip(self.speeds, self.defaults, strict=True)):
                imgui.text("WARNING: outside training range")
        imgui.text("Requested: " + self._format(self.requested))
        imgui.text("Policy command: " + self._format(self.command))
        if self.term.cfg.walking and not self.extended:
            imgui.text("Walk combinations may be scaled to the gait workspace.")
