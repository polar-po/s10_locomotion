"""Playback-only UI and CPU mesh contracts; no physics or policy inference."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_stage1_v17 import fixture

from isaaclab.utils import replace

from s10_locomotion.baseline_runner import control_contract
from s10_locomotion.playback import configure_keyboard
from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.sensor_diagnostics import SensorControlTelemetry
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v17 import (
    S10Stage1DriveV17EnvCfg,
    S10Stage1WalkV17EnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v18 import S10Stage1DriveV18EnvCfg

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("cls", [S10Stage1DriveV17EnvCfg, S10Stage1WalkV17EnvCfg])
def test_expanded_preview_is_play_only_and_preserves_control_contract(cls):
    original = cls()
    original.validate()
    saved = copy.deepcopy(original.to_dict())
    contract = control_contract(original)
    preview = copy.deepcopy(original)
    configure_keyboard(preview)
    configure_compact_terrain(preview)
    preview.validate()
    generator = preview.scene.terrain.terrain_generator
    assert (generator.num_rows, generator.num_cols, generator.size) == (4, 5, (8.0, 8.0))
    assert list(generator.sub_terrains) == ["flat", "low_rough", "waves", "slope", "slope_inv"]
    assert original.to_dict() == saved
    assert generator.num_rows * generator.size[0] < original.scene.terrain.terrain_generator.num_rows * 4
    assert generator.num_cols * generator.size[1] < original.scene.terrain.terrain_generator.num_cols * 4
    assert control_contract(preview) == contract
    # Reapplying preview preparation cannot progressively alter geometry or gains.
    first = copy.deepcopy(preview.to_dict())
    configure_compact_terrain(preview)
    assert preview.to_dict() == first
    assert cls().to_dict() == saved


@pytest.mark.parametrize("name,sign", [("slope", 1), ("slope_inv", -1)])
def test_top_preview_row_reaches_training_slope_limit_without_enlarging_pyramid_height(name, sign):
    cfg = S10Stage1DriveV17EnvCfg()
    configure_compact_terrain(cfg)
    generator = cfg.scene.terrain.terrain_generator
    sub = replace(
        generator.sub_terrains[name],
        size=generator.size,
        horizontal_scale=generator.horizontal_scale,
        vertical_scale=generator.vertical_scale,
        slope_threshold=generator.slope_threshold,
    )
    mesh, _ = sub.function(0.76, sub)
    assert len(mesh) == 1
    heights = mesh[0].vertices[:, 2] * sign
    assert heights.max() == pytest.approx(np.tan(np.deg2rad(15)), abs=0.002)
    assert heights.min() == pytest.approx(0, abs=0.001)
    vertices = mesh[0].vertices
    # The larger tile contains four separate 4m pyramids, each with a plateau.
    for x, y in ((2, 2), (2, 6), (6, 2), (6, 6)):
        nearest = np.argmin(np.linalg.norm(vertices[:, :2] - [x, y], axis=1))
        assert heights[nearest] == pytest.approx(heights.max())
    low_mesh, _ = sub.function(0.01, sub)
    assert np.ptp(low_mesh[0].vertices[:, 2]) == 0


def test_waves_and_rough_preview_have_bounded_height_and_explicit_maximum():
    cfg = S10Stage1DriveV17EnvCfg()
    configure_compact_terrain(cfg)
    generator = cfg.scene.terrain.terrain_generator
    for name in ("waves", "low_rough"):
        sub = replace(
            generator.sub_terrains[name],
            size=generator.size,
            horizontal_scale=generator.horizontal_scale,
            vertical_scale=generator.vertical_scale,
            slope_threshold=generator.slope_threshold,
        )
        low, _ = sub.function(0.01, sub)
        high, _ = sub.function(0.76, sub)
        assert np.max(abs(high[0].vertices[:, 2])) <= 0.031
        assert np.ptp(high[0].vertices[:, 2]) > np.ptp(low[0].vertices[:, 2])
        assert np.max(abs(high[0].vertices[:, 2])) >= 0.028


def test_v18_preview_has_five_evenly_spaced_difficulties_in_half_the_area():
    cfg = S10Stage1DriveV18EnvCfg()
    configure_compact_terrain(cfg)
    generator = cfg.scene.terrain.terrain_generator
    generator.seed = 42
    terrain = generator.class_type(generator, device="cpu")
    assert list(generator.sub_terrains) == ["flat", "low_rough", "waves", "slope", "slope_inv"]
    assert generator.num_rows * generator.num_cols * np.prod(generator.size) == 32 * 40 / 2
    tile_count = generator.num_rows * generator.num_cols
    heights = np.array([np.max(np.abs(mesh.vertices[:, 2])) for mesh in terrain.terrain_meshes[:tile_count]])
    heights = heights.reshape(generator.num_cols, generator.num_rows)
    assert heights[:2] == pytest.approx(np.zeros((2, 5)))
    for height_by_row in heights[2:4]:
        assert height_by_row == pytest.approx(np.linspace(0.005, 0.03, 5), abs=0.002)
    slope_height = np.tan(np.deg2rad(15))
    for height_by_row in heights[4:]:
        assert height_by_row == pytest.approx(np.linspace(0.0, slope_height, 5), abs=0.002)


def recorder():
    env, term, _ = fixture(count=1)
    registered, sources = [], []
    env.sim.visualizers = [
        SimpleNamespace(
            cfg=SimpleNamespace(visualizer_type="newton_gl"),
            add_live_plots=lambda *a, **kw: sources.append((a, kw)),
            register_ui_callback=lambda callback, position: registered.append((callback, position)),
        )
    ]
    telemetry = SensorControlTelemetry(env)
    telemetry.attach_live_plots()
    return env, term, telemetry, registered, sources


def fake_ui():
    opened, text = [], []
    return (
        SimpleNamespace(
            Cond_=SimpleNamespace(once="once"),
            set_next_item_open=lambda state, condition: opened.append((state, condition)),
            collapsing_header=lambda title: title == "S10 Speed",
            text=lambda value: text.append(value),
            ImVec2=lambda *xy: xy,
        ),
        opened,
        text,
    )


def test_default_speed_panel_shows_three_body_axes_and_mode_without_recomputing_observations():
    env, term, telemetry, registered, _ = recorder()
    assert len(registered) == 1 and registered[0][1] == "panel"
    term.command[:] = torch.tensor([[0.5, 0.1, 0.4]])
    env.scene["robot"].data.root_lin_vel_b.torch[:] = torch.tensor([[0.6, 0.2, 0]])
    env.scene["robot"].data.root_ang_vel_b.torch[:, 2] = 0.45
    for _ in range(2):
        telemetry.begin({}, torch.zeros(1, 16))
        telemetry.end(torch.tensor([False]))
        env.common_step_counter += 1
    telemetry.values["mode_0"] = 2
    plots, lines = [], []
    ui, opened, text = fake_ui()
    plotter = SimpleNamespace(
        AxisFlags_=SimpleNamespace(auto_fit=SimpleNamespace(value=1)),
        begin_plot=lambda title, size: plots.append(title) or True,
        setup_axes=lambda *args: None,
        setup_finish=lambda: None,
        plot_line=lambda label, times, values: lines.append((label, times.copy(), values.copy())),
        end_plot=lambda: None,
    )
    env.command_manager.get_term = lambda _: pytest.fail("UI must not query or advance control")
    registered[0][0](ui, plotter=plotter)
    assert opened == [(True, "once")]
    assert len(plots) == 3 and len(lines) == 6
    assert [line[0] for line in lines] == ["cmd", "act"] * 3
    for i, expected in enumerate((0.5, 0.6, 0.1, 0.2, 0.4, 0.45)):
        np.testing.assert_allclose(lines[i][2], [expected, expected])
        np.testing.assert_allclose(lines[i][1], [0, 0.02])
    assert any("Holding (2)" in line for line in text)
    assert any("simulator truth" in line for line in text)


def test_speed_history_reset_and_fallback_share_command_actual_scale():
    env, _, telemetry, _, _ = recorder()
    telemetry.begin({}, torch.zeros(1, 16))
    telemetry.end(torch.tensor([False]))
    telemetry.begin({}, torch.zeros(1, 16))
    telemetry.end(torch.tensor([True]))
    assert not telemetry._speed_history
    telemetry.begin({}, torch.zeros(1, 16))
    telemetry.end(torch.tensor([False]))
    lines = []
    ui, _, _ = fake_ui()
    ui.plot_lines = lambda label, values, **kwargs: lines.append((label, kwargs))
    telemetry.draw_speed_panel(ui, plotter=False)
    assert len(lines) == 6
    for i in range(0, 6, 2):
        assert lines[i][1]["scale_min"] == lines[i + 1][1]["scale_min"]
        assert lines[i][1]["scale_max"] == lines[i + 1][1]["scale_max"]
    # A bounded ten-second buffer cannot grow during a long keyboard session.
    assert telemetry._speed_history.maxlen == 501
