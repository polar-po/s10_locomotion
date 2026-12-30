"""V21 keyboard playback decorations. Only the Newton display buffers are written."""

import torch

# Keep the controller's four indices. The final holding phase uses a fifth display index.
STATES = (
    ("Moving", (0.02, 0.85, 0.13)),
    ("Deceleration", (1.00, 0.90, 0.01)),
    ("Wheel Holding", (1.00, 0.20, 0.65)),
    ("Recovery", (0.02, 0.30, 1.00)),
    ("Full Holding", (1.00, 0.01, 0.02)),
)
V23_STATES = (
    *STATES[:2],
    ("Wheel Holding", (0.03, 0.44, 1.00)),
    ("Recovery", (1.00, 0.02, 0.01)),
    ("Full Holding", (0.03, 0.44, 1.00)),
)
V3_STATES = (*V23_STATES[:4], ("Stable Holding", V23_STATES[4][1]))
DEFAULT_RGB = (0.27, 0.46, 0.66)


def display_states(cfg):
    if getattr(cfg, "stage2_revision", None) == 3:
        return V3_STATES
    return V23_STATES if cfg.stage1_revision in (23, 24, 25, 26, 27, 28) else STATES


def display_version(cfg):
    stage2 = getattr(cfg, "stage2_revision", None)
    return f"Stage2 V{stage2}" if stage2 in (1, 3) else f"V{cfg.stage1_revision}"


def marker_cfg(states=STATES):
    import isaaclab.sim as sim
    from isaaclab.markers import VisualizationMarkersCfg

    return VisualizationMarkersCfg(
        prim_path="/Visuals/S10Holding",
        markers={
            name.replace(" ", "_"): sim.SphereCfg(radius=0.04, visual_material=sim.PreviewSurfaceCfg(diffuse_color=rgb))
            for name, rgb in states
        },
    )


def display_indices(term):
    state = term.controller.state
    return torch.where((state == 2) & term.full_hold.active, 4, state)


class HoldingDisplay:
    def __init__(self, term):
        from isaaclab.markers import VisualizationMarkers
        from isaaclab_newton.physics.newton_manager import NewtonManager

        self.term = term
        self.states = display_states(term._env.cfg)
        self.marker = VisualizationMarkers(marker_cfg(self.states))
        self.rgb = DEFAULT_RGB
        self.model = NewtonManager.get_model
        names = tuple(name for name in term.robot.body_names if not name.endswith("_wheel"))
        self.writer = NewtonManager.create_visual_shape_color_writer(term.robot, names)
        self.env_ids = torch.arange(len(term.controller.state), dtype=torch.int32, device=self.writer.device)
        self.color_dirty = True
        self.update()

    def update(self):
        position = self.term.robot.data.root_pos_w.torch.clone()
        position[:, 2] += 0.25
        indices = display_indices(self.term)
        if self.states is not STATES:
            full = indices == 4
            extra = position[full]
            extra[:, 2] += 0.105
            position = torch.cat((position, extra))
            indices = torch.cat((indices, indices[full]))
        self.marker.visualize(translations=position, marker_indices=indices)
        model = self.model()
        if self.writer.model is not model:
            self.writer.rebind(model)
            self.color_dirty = True
        if self.color_dirty:
            # ImGui edits sRGB. The Newton shape writer takes linear RGB and converts back to sRGB.
            linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in self.rgb]
            colors = torch.tensor(linear, dtype=torch.float32, device=self.writer.device)
            self.writer(colors.expand(len(self.env_ids), self.writer.body_count, 3).contiguous(), self.env_ids)
            self.color_dirty = False

    def draw(self, imgui):
        code = int(display_indices(self.term)[0])
        name, rgb = self.states[code]
        version = display_version(self.term._env.cfg)
        imgui.text_colored(imgui.ImVec4(*rgb, 1.0), f"{version}  {name}")
        if self.states is not STATES:
            c, h = self.term.controller, self.term.full_hold
            seconds = c.mode_seconds[0]
            if code in (2, 4):
                seconds = h.state_time[0]
            noise = self.term._env.cfg.observations.policy.enable_corruption
            imgui.text(f"{float(seconds):.2f} s   PD estimate max {float(h.peak_load[0]):.1f} Nm")
            imgui.text("Actor observation noise " + ("ON" if noise else "OFF"))
            if code in (1, 3):
                labels = ("gait", "wheel", "leg speed", "tilt rate", "yaw", "tilt")
                failed = [key for key, ok in zip(labels, c.last_entry_flags[0].tolist(), strict=True) if not ok]
                imgui.text("Wheel wait  " + (", ".join(failed) or "dwell"))
            if code == 2:
                labels = ("body", "legs", "load RMS", "peak", "load variation", "wheel")
                failed = [key for key, ok in zip(labels, h.checks[0].tolist(), strict=True) if not ok]
                if h.age[0] < h.minimum:
                    failed = ["adjusting"]
                elif not failed:
                    failed = ["capture" if h.capture_age[0] else "stance"]
                prefix = "Stable wait  " if self.states is V3_STATES else "Full wait  "
                imgui.text(prefix + ", ".join(failed))
            if self.states is V3_STATES and code in (2, 4):
                imgui.text("Wheels: PD hold / Legs: actor")
        changed, value = imgui.color_edit3("Body + legs", list(self.rgb))
        if changed:
            self.rgb = tuple(value)
            self.color_dirty = True
        if imgui.button("Reset color##s10"):
            self.rgb = DEFAULT_RGB
            self.color_dirty = True
