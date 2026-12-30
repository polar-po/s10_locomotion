"""Synthetic Stage2 V3 Play and evaluation checks. No simulator or checkpoint required."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import test_stage1_v17 as sensor
import test_stop_recovery_evaluation as stop_test
import torch
from rsl_rl.modules.distribution import GaussianDistribution

from s10_locomotion import stop_recovery_evaluation as evaluation
from s10_locomotion.baseline_runner import control_contract
from s10_locomotion.playback import UnifiedKeyboardCommand, configure_keyboard
from s10_locomotion.playback_holding import display_indices, display_states, display_version
from s10_locomotion.sensor_diagnostics import SensorControlTelemetry
from s10_locomotion.stop_recovery_analysis import analyze_case, stable_posture_drift, write_report
from s10_locomotion.stop_recovery_cases import make_cases
from s10_locomotion.stop_recovery_holding import stable_ownership_metrics

pytestmark = pytest.mark.unit


def config():
    return evaluation.prepare(SimpleNamespace(task=evaluation.UNIFIED_V3_TASK, checkpoint=None))[0]


def test_keyboard_and_speed_panel_show_stable_actor(monkeypatch):
    cfg = config()
    contract = control_contract(cfg)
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
    env, term, _ = sensor.fixture(walking=True, count=1, cfg=cfg)
    assert term.full_hold.active_legs and display_version(cfg) == "Stage2 V3"
    term.controller.state.fill_(2)
    term.full_hold.active.fill_(True)
    code = int(display_indices(term)[0])
    assert display_states(cfg)[code][0] == "Stable Holding"
    assert display_states(SimpleNamespace(stage1_revision=28, stage2_revision=1))[code][0] == "Full Holding"
    telemetry = SensorControlTelemetry(env)
    telemetry.values.update(mode_0=2, diagnostic_full_holding_0=1)
    ui = MagicMock()
    telemetry.draw_speed_panel(ui)
    ui.text.assert_any_call("State: Stable Holding (2)")
    keys.add("i")
    term._update_command()
    assert term.command[0, 0] == pytest.approx(1.5 / 21)
    keys.clear()
    keys.add("m")
    term._update_command()
    assert term.stop.all() and term.walk_target.all()
    assert control_contract(cfg) == contract


@pytest.mark.parametrize("shape", [None, "accel_ramp", "step", "ramp"])
def test_v3_applies_one_profile_in_fixed_cases(shape):
    cfg = config()
    cases = make_cases(["flat"], ["forward_08_stop7"], 1)
    evaluation.configure_mode_sequence(cases, "drive", [4.0], 0.02)
    contract = control_contract(cfg)
    evaluation.configure_evaluation(cfg, cases, 42)
    assert control_contract(cfg) == contract
    cfg._v26_trial = shape
    env, term, _ = sensor.fixture(walking=True, count=1, cfg=cfg)
    for tick in range(21):
        env.common_step_counter = 100 + tick
        term._update_command()
        expected = 0.8 if shape == "step" else 0.8 * (tick + 1) / 21
        assert term.command[0, 0] == pytest.approx(expected)
        assert not term.stop.any()
    env.common_step_counter = 200
    term._update_command()
    assert term.walk_requested.all()
    env.common_step_counter = 400
    term._update_command()
    assert term.stop.item() == (shape != "ramp")


def test_v3_plan_metadata(capsys):
    args = [
        "--task",
        evaluation.UNIFIED_V3_TASK,
        "--plan",
        "--terrains",
        "flat",
        "--profiles",
        "forward_08_stop7",
        "--mode",
        "walk",
        "--switch-at",
        "4",
        "--repeats",
        "1",
    ]
    evaluation.main(args)
    candidate = json.loads(capsys.readouterr().out)["candidates"][0]
    assert candidate["locomotion_mode"] == "walk" and candidate["command_shape"] == "accel_ramp"
    assert candidate["stable_leg_control"] == "actor" and candidate["stage2_revision"] == 3
    evaluation.main([*args, "--command-shape", "step", "accel_ramp", "--holding-trial", "obs"])
    comparison = json.loads(capsys.readouterr().out)["candidates"]
    assert {c["command_shape"] for c in comparison} == {"step", "accel_ramp"}
    assert all(c["conditions"].startswith("Stage2 V3") for c in comparison)
    with pytest.raises(SystemExit):
        evaluation.main([*args, "--leg-controller", "nominal_pd"])


@pytest.mark.parametrize("active_legs", [False, True])
def test_action_noise_respects_final_leg_control(active_legs):
    h = SimpleNamespace(active_legs=active_legs, seconds=torch.ones(3), active=torch.tensor([False, True, False]))
    term = SimpleNamespace(full_hold=h, controller=SimpleNamespace(holding=torch.tensor([True, True, False])))
    policy = MagicMock(return_value=torch.zeros(3, 16))
    policy.is_recurrent = False
    policy.distribution = GaussianDistribution(16)
    settings = dict(start=0.25, taper_start_s=0.15, taper_end_s=0.5, noise_floor=0.05)
    actions, scale = evaluation.holding_action_sampler(policy, term, "cpu", 42, settings)(None)
    torch.testing.assert_close(scale, torch.tensor([0.05, 0.05 if active_legs else 0, 0]))
    assert bool(actions[1, :12].any()) == active_legs
    assert not actions[:, 12:].any() and not actions[2].any()


def test_stable_ownership_counts_only_valid_physics_ticks():
    wave = {
        "mode": np.array([0, 2, 2, 2, 3, 3])[:, None],
        "valid": np.array([1, 1, 1, 1, 1, 0])[:, None],
        "full_holding": np.array([0, 0, 1, 1, 1, 1])[:, None],
        "wheels_held": np.array([0, 1, 1, 0, 0, 1])[:, None],
        "legs_frozen": np.array([0, 0, 0, 1, 0, 1])[:, None],
    }
    assert stable_ownership_metrics({}, 0) == {}
    assert stable_ownership_metrics(wave, 0) == dict(
        ownership_checked_steps=5, stable_checked_steps=3, ownership_mismatch_steps=2
    )


def test_pose_drift_anchors_on_first_stable_tick_and_restarts_after_wheel_unlock(tmp_path):
    rows = stop_test.arrays()
    rows.update(
        diagnostic_leg_position_rad=np.zeros((100, 1, 12)),
        diagnostic_leg_pd_applied_rad=np.zeros((100, 1, 12)),
        diagnostic_full_target_rad=np.ones((100, 1, 12)),
        diagnostic_full_holding=np.zeros((100, 1), bool),
        diagnostic_slip_approx=np.zeros((100, 1, 4)),
        diagnostic_full_span_m=np.ones((100, 1, 2)),
        diagnostic_wheel_since_full_rad=np.zeros((100, 1, 4)),
    )
    rows["diagnostic_full_holding"][10:] = True
    rows["diagnostic_full_holding"][20:30] = False
    rows["diagnostic_leg_position_rad"][20:, :, 5] = 0.3
    rows["diagnostic_leg_position_rad"][30:, :, 5] = 0.2
    rows["mode"][70] = 3
    rows["diagnostic_leg_position_rad"][70:, :, 5] = 1.5
    case = make_cases(["flat"], ["initial_stop"], 1)[0]
    report = analyze_case(rows, 0, case, 0.1, {"status": "not_requested"}, {"status": "completed"}, active_legs=True)
    summary = report["summary"]
    assert summary["stable_leg_drift_peak_rad"] == pytest.approx(0.3)
    assert summary["stable_leg_drift_5s_rad"] == pytest.approx(0.2)
    assert summary["stable_leg_drift_30s_rad"] is None
    assert summary["stable_leg_drift_observed_s"] == pytest.approx(5.9)
    assert summary["full_to_adjust"] == 1
    assert all("latch_error_peak_rad" not in interval for interval in report["state_intervals"])
    meta = dict(protocol="synthetic", protocol_sha256="test", locomotion_mode="drive", task=evaluation.UNIFIED_V3_TASK)
    write_report(tmp_path, [report], meta)
    text = (tmp_path / "report.md").read_text()
    assert "Stage2 V3" in text and "Stable Holding" in text and "다리 고정" not in text
    never = stable_posture_drift(np.zeros((10, 12)), np.ones(10, bool), np.zeros(10, bool), 0.1)
    assert all(value is None for value in never.values())
