"""Isolated V21 playback and scripted checks, with no viewer, simulation or trained policy."""

import contextlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_stage1 import tensor_view
from test_stage1_v21 import control_fixture, motor_step

from s10_locomotion import stop_recovery_evaluation as evaluation
from s10_locomotion import stop_recovery_holding as bench
from s10_locomotion.baseline_runner import control_contract
from s10_locomotion.playback import configure_keyboard, stage1_keyboard_velocity
from s10_locomotion.playback_holding import DEFAULT_RGB, HoldingDisplay, display_indices
from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.playback_ui import SensorSpeedPanel, sensor_keyboard_ranges
from s10_locomotion.stop_recovery_cases import phase
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v21 import S10Stage1DriveV21EnvCfg

pytestmark = pytest.mark.unit


def test_play_defaults_and_five_lanes_preserve_training_contract():
    cfg = S10Stage1DriveV21EnvCfg()
    cfg.validate()
    saved = control_contract(cfg)
    configure_keyboard(cfg)
    configure_compact_terrain(cfg)
    assert control_contract(cfg) == saved
    term = SimpleNamespace(cfg=cfg.commands.base_velocity, full_hold=object())
    keys = {"i", "o"}
    viewer = SimpleNamespace(is_key_down=keys.__contains__)
    panel = SensorSpeedPanel(term, viewer)
    assert panel.defaults == panel.maxima == (1.5, 1.5, 0, 0, 1, 1)
    assert panel.target(term) == (1.5, 0, -1)
    plain = SimpleNamespace(ranges=term.cfg.ranges, initial_ranges=sensor_keyboard_ranges(term))
    assert stage1_keyboard_velocity(viewer.is_key_down, plain) == panel.target(term)
    panel.set_value(0, 0.65)
    assert panel.target(term) == (0.65, 0, -1)
    assert SensorSpeedPanel(SimpleNamespace(cfg=term.cfg), viewer).target(term) == (0.3, 0, -0.3)
    generator = cfg.scene.terrain.terrain_generator
    assert (generator.num_rows, generator.num_cols, generator.size) == (5, 5, (4, 4))
    generator.seed = 42
    terrain = generator.class_type(generator, device="cpu")
    heights = np.array([np.max(np.abs(mesh.vertices[:, 2])) for mesh in terrain.terrain_meshes[:25]]).reshape(5, 5)
    np.testing.assert_allclose(heights[0], 0)
    for row in heights[1:3]:
        np.testing.assert_allclose(row, np.linspace(0.005, 0.03, 5), atol=0.002)
    for row in heights[3:]:
        np.testing.assert_allclose(row, np.linspace(0, np.tan(np.deg2rad(15)), 5), atol=0.002)


def test_marker_tracks_world_height_and_only_body_color_changes(monkeypatch):
    import isaaclab.markers as markers
    from isaaclab_newton.physics.newton_manager import NewtonManager

    env, term, *_ = control_fixture(5)
    term.controller.state[:] = torch.tensor([0, 1, 2, 2, 3])
    term.full_hold.active[3] = True
    assert display_indices(term).tolist() == [0, 1, 2, 4, 3]
    term.robot.body_names += ["base", "fl_knee"]
    initial = term.robot.data.root_pos_w.torch.clone()
    model = object()
    frames, colors = [], []

    class Marker:
        def __init__(self, cfg):
            assert [m.radius for m in cfg.markers.values()] == [0.04] * 5
            self.palette = [(name, m.visual_material.diffuse_color) for name, m in cfg.markers.items()]

        def visualize(self, **values):
            frames.append(values)

    class Writer:
        body_count = 2
        device = "cpu"

        def __call__(self, values, ids):
            assert ids.dtype == torch.int32 and ids.tolist() == list(range(5))
            colors.append(values.clone())

    def create_writer(asset, names):
        assert asset is term.robot and names == ("base", "fl_knee")
        writer = Writer()
        writer.model = model
        return writer

    monkeypatch.setattr(markers, "VisualizationMarkers", Marker)
    monkeypatch.setattr(NewtonManager, "get_model", lambda: model)
    monkeypatch.setattr(NewtonManager, "create_visual_shape_color_writer", create_writer)
    display = HoldingDisplay(term)
    assert display.rgb == DEFAULT_RGB and len(colors) == 1
    assert [display.marker.palette[i] for i in frames[-1]["marker_indices"].tolist()] == [
        ("Moving", (0.02, 0.85, 0.13)),
        ("Deceleration", (1.00, 0.90, 0.01)),
        ("Wheel_Holding", (1.00, 0.20, 0.65)),
        ("Full_Holding", (1.00, 0.01, 0.02)),
        ("Recovery", (0.02, 0.30, 1.00)),
    ]
    torch.testing.assert_close(frames[-1]["translations"], initial + torch.tensor([0, 0, 0.25]))
    torch.testing.assert_close(term.robot.data.root_pos_w.torch, initial)
    term.robot.data.root_pos_w.torch[:, 0] += 5
    display.update()
    assert len(colors) == 1 and len(frames) == 2
    assert frames[-1]["translations"][0, 0] == initial[0, 0] + 5
    ui = SimpleNamespace(
        text_colored=lambda *a: None,
        ImVec4=lambda *a: a,
        button=lambda *a: False,
        color_edit3=lambda *a: (True, [1.0, 0.0, 0.0]),
    )
    display.draw(ui)
    display.update()
    torch.testing.assert_close(colors[-1], torch.tensor([1.0, 0.0, 0.0]).expand(5, 2, 3))


def test_check_plan_and_restrictions(capsys):
    evaluation.main(["--holding-check", "--plan"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["task"] == bench.TASK and plan["checkpoint"] is None and plan["physics_trace"]
    assert plan["total_cases"] == 32 and plan["total_batches"] == 4
    assert plan["candidates"][0]["leg_controller"] == "scripted"
    for terrain in bench.TERRAINS:
        cases = [c for c in plan["cases"] if c["terrain"] == terrain]
        assert len({c["sample_seed"] for c in cases}) == 1
        assert {c["profile"] for c in cases} == {"steady", "adjust", "restart", "push_roll"}
    for args in (["--profiles", "restart"], ["--task", "x"], ["--checkpoint", "x"], ["--leg-controller", "nominal_pd"]):
        with pytest.raises(SystemExit):
            evaluation.main(["--holding-check", "--plan", *args])
    with pytest.raises(SystemExit):
        evaluation.main(["--output", "unused", "--task", bench.TASK])


def test_check_parent_worker_no_policy_natural_entry_and_release(tmp_path, monkeypatch):
    import gymnasium

    import isaaclab.app

    import isaaclab_rl.entrypoints.common
    import isaaclab_rl.rsl_rl

    import s10_locomotion.sensor_evaluation as sensor
    import s10_locomotion.training as training
    import s10_locomotion.validation.training_guard as guard

    env, _, leg, wheel, _ = control_fixture()
    env._sim_step_counter = env.common_step_counter = 0
    env.unwrapped = env
    env.scene.terrain.terrain_types = torch.arange(4)
    robot = env.scene["robot"]
    robot.data.root_vel_w = tensor_view(torch.zeros(4, 6))
    actuator = robot.actuators["wheel"]
    pushes = []
    robot.write_root_velocity_to_sim_index = lambda root_velocity, env_ids: pushes.append(env_ids.tolist())

    def fake_make(task, cfg):
        assert task == bench.TASK
        env.cfg = cfg
        env.scene.terrain.cfg = cfg.scene.terrain
        cmd = cfg.commands.base_velocity
        term = cmd.class_type(cmd, env)
        env.command_manager.get_term = lambda _: term
        term._update_command()
        # A noisy sensor prevents Full Holding in the control case.
        robot.data.joint_vel.torch[3, term.leg_ids[0]] = 0.2
        return env

    class Wrapper:
        def __init__(self, base, **kwargs):
            self.term = base.command_manager.get_term("base_velocity")

        def get_observations(self):
            return {}

        def step(self, action):
            leg.process_actions(action[:, :12])
            wheel.process_actions(action[:, 12:])
            for _ in range(env.cfg.decimation):
                env._sim_step_counter += 1
                wheel.apply_actions()
                motor_step(leg.motor, leg.processed_actions.flip(1))
                zeros = torch.zeros_like(wheel.reference_used)
                actuator.diagnostic_callback(zeros, zeros, zeros, zeros, zeros, zeros)
            env.common_step_counter += 1
            self.term._update_command()
            return {}, None, torch.zeros(4, dtype=torch.bool), {}

    def short_cases(terrains, repeats, seed):
        cases = original(terrains, repeats, seed)
        for case in cases:
            case.update(duration_s=5.0, phases=[phase(5.0)])
            if case["profile"] == "restart":
                case["phases"] = [phase(1.7), phase(2.0, (0.3, 0, 0)), phase(5.0)]
            if case["profile"] == "push_roll":
                case["impulse"].update(earliest_s=1.8, deadline_s=2.2)
        return cases

    original = bench.holding_cases
    monkeypatch.setattr(bench, "holding_cases", short_cases)
    monkeypatch.setattr(guard, "active_training", lambda: False)
    monkeypatch.setattr(isaaclab.app, "launch_simulation", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(gymnasium, "make", fake_make)
    monkeypatch.setattr(isaaclab_rl.rsl_rl, "RslRlVecEnvWrapper", Wrapper)
    monkeypatch.setattr(isaaclab_rl.entrypoints.common, "close_env", lambda env: None)
    monkeypatch.setattr(training, "create_playback_runner", lambda *a: pytest.fail("Unexpected policy load"))
    monkeypatch.setattr(sensor, "nominal_actuators", lambda base: None)
    monkeypatch.setattr(evaluation.subprocess, "run", lambda argv, **kw: evaluation.main(argv[5:]))
    out = tmp_path / "check"
    evaluation.main(["--holding-check", "--output", str(out), "--terrains", "flat", "--viz", "none"])
    assert json.loads((out / "status.json").read_text())["status"] == "complete"
    assert "V21 학습 전" in (out / "report.md").read_text()
    report = {r["case"]["profile"]: r["summary"] for r in json.loads((out / "summary.json").read_text())}
    assert report["steady"]["full_entries"] == 0 and report["steady"]["full_latch_error_rad"] is None
    assert report["adjust"]["full_entries"] == 1
    assert report["adjust"]["adjust_wheel_error_rad"] == 0
    assert report["adjust"]["adjust_leg_rms_nm"] > 0
    assert report["adjust"]["full_latch_error_rad"] == 0 and report["adjust"]["wheel_reference_step_rad"] == 0
    assert report["restart"]["full_to_moving"] == 1 and report["restart"]["full_after_moving"]
    assert report["push_roll"]["push_full_result"] == "maintained" and pushes == [[1]]
    assert all(r["ownership_mismatch_steps"] == r["nonfinite_steps"] == 0 for r in report.values())
    with np.load(out / "batch_000/physics.npz") as wave:
        assert wave["leg_torque_applied"].shape == (1000, 4, 12)
        assert np.ptp(wave["leg_target"][:, 0, 1]) > 0.009
    assert not hasattr(leg.motor, "diagnostic_callback") and not hasattr(actuator, "diagnostic_callback")


def test_handover_metrics_detect_latch_faults_and_censor_reset():
    n = 40
    mode = np.full((n, 1), 2)
    full = np.zeros((n, 1), bool)
    full[12:18] = full[20:] = True
    wave = {
        "valid": np.ones_like(full),
        "mode": mode,
        "full_holding": full,
        "legs_frozen": full.copy(),
        "wheels_held": mode == 2,
        "time_s": np.arange(n)[:, None] / 10,
        **{key: np.zeros((n, 1, 4)) for key in ("torque_applied", "wheel_q", "reference_used")},
        **{key: np.zeros((n, 1, 12)) for key in ("leg_target", "latched_target", "leg_torque_applied")},
    }
    wave["valid"][-1] = False
    wave["legs_frozen"][14] = False
    wave["wheel_q"][-1] = np.nan
    wave["leg_target"][13, 0, 7] = 0.003
    wave["leg_target"][-1] = 999
    wave["reference_used"][20:] = 0.006
    wave["leg_torque_applied"][12] = 4
    wave["torque_applied"][13] = 2
    wave["torque_applied"][16] = 99
    result = bench.handover_metrics(wave, 0, 2, {"status": "not_requested"}, 0.1, "completed")
    assert result["ownership_mismatch_steps"] == 1 and result["nonfinite_steps"] == 0
    assert result["full_latch_error_rad"] == 0.003
    assert result["wheel_reference_step_rad"] == 0.006
    assert result["full_entry_leg_step_nm"] == 4 and result["full_entry_wheel_step_nm"] == 2
    event = {"status": "applied", "time_s": 1.3}
    assert bench.handover_metrics(wave, 0, 2, event, 0.1, "reset")["push_full_result"] == "incomplete"
