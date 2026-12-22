"""V21 keyboard playback decorations. Only the Newton display buffers are written."""

import torch

# Keep the controller's existing four mode indices. Full Holding is a display-only fifth color.
STATES = (
    ("Moving", (0.02, 0.30, 1.00)),
    ("Deceleration", (1.00, 0.90, 0.01)),
    ("Wheel Holding", (1.00, 0.23, 0.01)),
    ("Recovery", (1.00, 0.01, 0.02)),
    ("Full Holding", (0.02, 0.85, 0.13)),
)
DEFAULT_RGB = (0.27, 0.46, 0.66)


def marker_cfg():
    import isaaclab.sim as sim
    from isaaclab.markers import VisualizationMarkersCfg

    return VisualizationMarkersCfg(
        prim_path="/Visuals/S10Holding",
        markers={
            name.replace(" ", "_"): sim.SphereCfg(radius=0.04, visual_material=sim.PreviewSurfaceCfg(diffuse_color=rgb))
            for name, rgb in STATES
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
        self.marker = VisualizationMarkers(marker_cfg())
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
        self.marker.visualize(translations=position, marker_indices=display_indices(self.term))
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
        name, rgb = STATES[int(display_indices(self.term)[0])]
        imgui.text_colored(imgui.ImVec4(*rgb, 1.0), f"V{self.term._env.cfg.stage1_revision}  " + name)
        changed, value = imgui.color_edit3("Body + legs", list(self.rgb))
        if changed:
            self.rgb = tuple(value)
            self.color_dirty = True
        if imgui.button("Reset color##s10"):
            self.rgb = DEFAULT_RGB
            self.color_dirty = True
