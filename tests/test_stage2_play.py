"""Stage2 keyboard, fixed cases, and switch timing with CPU tensors and synthetic traces only."""

import csv
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import test_stage1_v17 as sensor
import test_stop_recovery_evaluation as stop_test

from s10_locomotion import stop_recovery_evaluation as evaluation
from s10_locomotion.baseline_runner import control_contract
from s10_locomotion.playback import UnifiedKeyboardCommand, configure_keyboard
from s10_locomotion.playback_ui import SensorSpeedPanel
from s10_locomotion.stop_recovery_analysis import mode_switches, write_report
from s10_locomotion.stop_recovery_cases import make_cases

pytestmark = pytest.mark.unit


def play_config():
    return evaluation.prepare(SimpleNamespace(task=evaluation.UNIFIED_TASK, checkpoint=None))[0]


@pytest.mark.parametrize("speed_ui", [False, True])
def test_keyboard_toggles_once_and_waits_at_stop(monkeypatch, speed_ui):
    cfg = play_config()
    saved = control_contract(cfg)
    configure_keyboard(cfg)
    assert cfg.commands.base_velocity.class_type is UnifiedKeyboardCommand
    keys = set()
    viewer = SimpleNamespace(cfg=SimpleNamespace(visualizer_type="newton_gl"), is_key_down=keys.__contains__)
    original = sensor.fake_env

    def keyboard_env(*args, **kwargs):
        env, command = original(*args, **kwargs)
        env.sim.visualizers = [viewer]
        return env, command

    monkeypatch.setattr(sensor, "fake_env", keyboard_env)
    _, term, _ = sensor.fixture(walking=True, count=1, cfg=cfg)
    assert not term.walk_requested.any() and not term.walk_target.any()
    if speed_ui:
        panel = term.speed_panel = SensorSpeedPanel(term, viewer, extended=True)
        assert panel.defaults[::2] == (1.5, 0, 1.0)
        assert panel.maxima[::2] == (3.0, 0, 2.0)
        panel.set_value(0, 2.2)
    keys.update(["i", "j", "shift"])
    term._update_command()
    assert term.command[0, 0] == pytest.approx(2.2 if speed_ui else 1.5)
    assert not term.command[:, 1].any()
    keys.clear()
    keys.add("m")
    for _ in range(3):
        term._update_command()
        assert term.walk_target.all() and not term.walk_requested.any()
        assert term.stop.all() and not term.gait_amplitude.any()
    if speed_ui:
        assert panel.defaults[::2] == (1.0, 0.25, 0.8)
        assert panel.maxima[::2] == (2.0, 0.5, 1.6)
        panel.set_value(0, 2.0)
    keys.clear()
    keys.add("i")
    term._update_command()
    assert term.walk_requested.all() and term.command[0, 0] == (2.0 if speed_ui else 1.0)
    if speed_ui:
        ui = MagicMock()
        ui.button.return_value = ui.is_item_active.return_value = ui.is_mouse_down.return_value = True
        panel.draw_mode(ui)
        assert panel.dragging_speed and not panel.stop_latched and panel.speeds[0] == 2.2
    else:
        keys.add("m")
    term._update_command()
    assert not term.walk_requested.any() and not term.stop.any()
    assert control_contract(cfg) == saved


@pytest.mark.parametrize("mode", ["walk", "drive"])
def test_evaluation_control_switches_with_identical_command(mode):
    cases = make_cases(["flat"], ["forward_08_stop7"], 1)
    evaluation.configure_mode_sequence(cases, mode, [4, 6], 0.02)
    cfg = play_config()
    saved = control_contract(cfg)
    evaluation.configure_evaluation(cfg, cases, 42)
    assert control_contract(cfg) == saved
    cfg._v26_trial = "step"
    env, term, _ = sensor.fixture(walking=True, count=1, cfg=cfg)
    initial_walk = mode == "walk"
    assert term.walk_requested.item() == initial_walk and term.stop.all()
    for step in range(100, 400):
        env.common_step_counter = step
        term._update_command()
        walk = initial_walk ^ (200 <= step < 300)
        assert term.walk_requested.item() == walk
        assert term.command[0, 0] == pytest.approx(0.8)
        if step in (199, 299, 399):
            assert term.gait_amplitude[0] == float(walk) and not term.transition_active.any()
        if step in (200, 300):
            assert term.transition_active.all()


def test_fixed_drive_accel_ramp_keeps_full_drive_range():
    cfg = play_config()
    cases = make_cases(["flat"], ["forward_15"], 1)
    evaluation.configure_mode_sequence(cases, "drive", [], 0.02)
    evaluation.configure_evaluation(cfg, cases, 42)
    cfg._v26_trial = "accel_ramp"
    env, term, _ = sensor.fixture(walking=True, count=1, cfg=cfg)
    for step in range(100, 121):
        env.common_step_counter = step
        term._update_command()
    assert term.command[0, 0] == 1.5 and not term.gait_amplitude.any()


def test_stage2_plan_and_mode_bounds(capsys):
    args = ["--plan", "--task", evaluation.UNIFIED_TASK, "--terrains", "flat", "--repeats", "1"]
    evaluation.main([*args, "--profiles", "forward_15"])
    drive = json.loads(capsys.readouterr().out)
    assert drive["cases"][0]["locomotion_mode"] == "drive"
    evaluation.main([*args, "--profiles", "lateral_left", "--mode", "walk"])
    assert json.loads(capsys.readouterr().out)["cases"][0]["locomotion_mode"] == "walk"
    evaluation.main(
        [
            *args,
            "--profiles",
            "forward_08_stop7",
            "--switch-at",
            "4",
            "6",
            "--holding-trial",
            "baseline",
            "obs",
            "--compact",
            "--command-shape",
            "step",
        ]
    )
    switches = json.loads(capsys.readouterr().out)
    assert switches["total_cases"] == 2
    assert switches["cases"][0]["switch_at_s"] == [4, 6]
    assert all(c["conditions"].startswith("Stage2 V1") for c in switches["candidates"])
    for flags in (
        ["--profiles", "forward_15", "--mode", "walk"],
        ["--profiles", "lateral_left"],
        ["--profiles", "forward_15", "--switch-at", "4"],
        ["--switch-at", "4", "4"],
        ["--task", evaluation.WALK_V28, "--mode", "walk"],
    ):
        with pytest.raises(SystemExit):
            evaluation.main([*args, *flags])


def test_switch_report_distinguishes_queued_interrupted_and_unobserved_requests(tmp_path):
    case = dict(locomotion_mode="drive", switch_at_s=[0.1, 0.6, 1.1])
    rows = {
        "valid": np.ones((10, 1), dtype=bool),
        "walk_target": np.array([0, 1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)[:, None],
        "walk_requested": np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=bool)[:, None],
        "transition_active": np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0], dtype=bool)[:, None],
        "mode": np.array([2, 2, 2, 0, 0, 0, 0, 0, 1, 0])[:, None, None],
        "gait": np.zeros((10, 1, 4)),
        "command_body": np.zeros((10, 1, 3)),
        "velocity_body": np.zeros((10, 1, 3)),
        "roll_pitch": np.zeros((10, 1, 2)),
    }
    rows["gait"][4:6, 0, 1] = 1
    first, interrupted, lost = mode_switches(rows, 0, case, 0.1)
    assert first["at_stop"] and first["actor_delay_s"] == pytest.approx(0.2)
    assert first["gait_reached_s"] == pytest.approx(0.3)
    assert interrupted["observed"] and interrupted["gait_reached_s"] is None
    assert not lost["observed"] and lost["gait_reached_s"] is None
    report = stop_test.analyze(stop_test.arrays())
    report["mode_switches"] = [first, interrupted, lost]
    metadata = dict(protocol="synthetic", protocol_sha256="test", locomotion_mode="drive", task=evaluation.UNIFIED_TASK)
    write_report(tmp_path, [report], metadata)
    with (tmp_path / "mode_switches.csv").open() as stream:
        switches = list(csv.DictReader(stream))
    assert len(switches) == 3 and switches[1]["gait_reached_s"] == "" and switches[2]["observed"] == "False"
    assert "Stage2 V1" in (tmp_path / "report.md").read_text()


def test_training_control_contract_survives_keyboard_and_fixed_sources():
    from test_stage2_rewards import config

    from s10_locomotion.baseline_runner import prepare_playback_contract

    cfg, _ = config()
    cfg.validate()
    saved = control_contract(cfg)
    play = play_config()
    configure_keyboard(play)
    prepare_playback_contract(play, saved)
    fixed = play_config()
    cases = make_cases(["flat", "up8", "rough3cm", "up15"], ["forward_08_stop7"], 1)
    evaluation.configure_mode_sequence(cases, "walk", [4, 6], 0.02)
    evaluation.configure_evaluation(fixed, cases, 42)
    prepare_playback_contract(fixed, saved)
