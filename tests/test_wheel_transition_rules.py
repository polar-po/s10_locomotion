"""Synthetic/CPU validation only; no physics, training, or saved-policy inference."""

import copy
import csv
import json
from pathlib import Path

import pytest
import torch
from test_stage1_v17 import fixture, inputs
from test_wheel_benchmark import case, trace_fixture

from s10_locomotion.wheel_benchmark import (
    TRANSITION_RULES,
    benchmark_cases,
    child_arguments,
    main,
    make_controller,
    sensor_guard_checks,
    summarize,
)
from s10_locomotion.wheel_control import PostureWheelReferenceController, WheelReferenceController

pytestmark = pytest.mark.unit


def controller(rule):
    env, _, _ = fixture(count=1)
    return make_controller(torch.zeros(1, 4), 0.005, 0.005, env.cfg.commands.base_velocity.stop_profile, rule)


def test_normal_training_uses_approved_posture_rule():
    _, term, _ = fixture(count=1)
    assert type(term.controller) is PostureWheelReferenceController
    assert not term.controller.wheel_exit and term.controller.displacement_exit
    x = inputs(term.controller)
    x["wheel_velocity"].fill_(2)
    for _ in range(30):
        term.controller.update(**x)
    assert term.controller.holding.all()


@pytest.mark.parametrize("rule", list(TRANSITION_RULES))
def test_guard_checks_apply_the_selected_rule(rule):
    c = controller(rule)
    report = sensor_guard_checks(c.profile, 0.005, 0.005, 0.02, rule)
    assert report["all_passed"], [r for r in report["checks"] if not r["passed"]]
    assert report["transition_rule"] == rule


@pytest.mark.parametrize("rule", list(TRANSITION_RULES)[1:])
def test_rolling_entry_and_reentry_capture_current_angle(rule):
    c = controller(rule)
    x = inputs(c)
    x["wheel_velocity"].fill_(3)
    for _ in range(9):
        x["q"] += 0.06
        c.update(**x)
    assert not c.holding.any()
    x["q"] += 0.06
    c.update(**x)
    assert c.holding.all()
    torch.testing.assert_close(c.hold, x["q"])
    # Simulate an actual recovery from excessive tilt, then stable posture with rolling wheels.
    x["roll_pitch"][:, 0] = c.profile["exit_tilt"] + 0.01
    c.update(**x)
    assert c.state.item() == c.RECOVERY
    x["roll_pitch"].zero_()
    x["q"] += 1
    for _ in range(10):
        c.update(**x)
    assert c.holding.all()
    torch.testing.assert_close(c.hold, x["q"])
    x["stop"].fill_(False)
    c.update(**x)
    assert c.state.item() == c.MOVING


@pytest.mark.parametrize("failure", ["gait", "leg", "gyro_xy", "gyro_z", "tilt", "command"])
def test_posture_entry_still_requires_other_guards(failure):
    c = controller("posture_only")
    x = inputs(c)
    x["wheel_velocity"].fill_(10)
    if failure == "gait":
        x["gait_settled"].fill_(False)
    elif failure == "leg":
        x["leg_velocity"].fill_(c.profile["entry_leg_speed"] + 0.01)
    elif failure == "gyro_xy":
        x["gyro"][:, 0] = c.profile["entry_gyro_xy"] + 0.01
    elif failure == "gyro_z":
        x["gyro"][:, 2] = c.profile["entry_gyro_z"] + 0.01
    elif failure == "tilt":
        x["roll_pitch"][:, 0] = c.profile["entry_tilt"] + 0.01
    else:
        x["stop"].fill_(False)
    for _ in range(50):
        c.update(**x)
    assert not c.holding.any()


@pytest.mark.parametrize("rule", list(TRANSITION_RULES)[1:])
@pytest.mark.parametrize("signal", ["wheel", "displacement"])
def test_each_optional_exit_has_its_own_switch(rule, signal):
    c = controller(rule)
    c.state.fill_(c.HOLDING)
    x = inputs(c)
    if signal == "wheel":
        x["wheel_velocity"].fill_(1.1)
        enabled = TRANSITION_RULES[rule]["wheel_exit"]
    else:
        x["q"].fill_(0.6)
        enabled = TRANSITION_RULES[rule]["displacement_exit"]
    # The same 60ms pulse should release only candidates with this guard enabled.
    for _ in range(3):
        c.update(**x)
    assert c.state.item() == (c.RECOVERY if enabled else c.HOLDING)


def test_rolling_does_not_reset_frozen_reference_until_a_real_mode_change():
    c = controller("posture_only")
    x = inputs(c)
    for _ in range(10):
        c.update(**x)
    hold = c.hold.clone()
    x["wheel_velocity"].fill_(2)
    for _ in range(50):
        x["q"] += 0.02
        c.sample_before_physics(x["q"])
        c.update(**x)
    assert c.holding.all()
    torch.testing.assert_close(c.reference, hold)
    torch.testing.assert_close(c.hold, hold)


def test_entry_dwell_resets_on_posture_motion_and_partial_reset_stays_local():
    c = controller("posture_only")
    x = inputs(c)
    for _ in range(9):
        c.update(**x)
    x["gyro"][:, 0] = 0.2
    c.update(**x)
    x["gyro"].zero_()
    for _ in range(9):
        c.update(**x)
    assert not c.holding.any()
    c.update(**x)
    assert c.holding.all()
    profile = c.profile
    c = PostureWheelReferenceController(
        torch.zeros(2, 4), 0.005, 0.005, profile, wheel_exit=False, displacement_exit=False
    )
    c.hold[1] = 7
    c.state[1] = c.HOLDING
    c.reset(torch.tensor([0]), torch.full((1, 4), 5.0))
    assert c.hold[1].eq(7).all()
    assert c.state[1] == c.HOLDING
    assert c.history[0].eq(5).all()
    assert not c.wheel_exit and not c.displacement_exit


def test_transition_suite_is_natural_only_with_identical_conditions_for_all_rules():
    cases = benchmark_cases(transition_suite=True)
    assert len(cases) == 55
    assert {c["fixture"] for c in cases} == {"natural"}
    assert {c["name"] for c in cases} >= {"natural_push_strong", "natural_gyro_push_strong", "natural_stop"}
    assert len(benchmark_cases()) == 80  # Original benchmark retains its scenarios.


def test_initial_two_seconds_do_not_hide_mode_cycling():
    rows, physical = trace_fixture([1, 2, 3, 2, 3, 2, 2, 2])
    rows["time_s"] -= 2
    physical["time_s"] -= 2
    result = summarize(rows, physical, [case("natural_stop")], 1)[0]
    assert result["first_holding_time_s"] == 1
    assert result["all_transition_counts"]["Deceleration->Holding"] == 1
    assert result["all_transition_counts"]["Holding->Recovery"] == 2
    assert len(result["holding_intervals"]) == 3


def test_initial_holding_torque_is_not_hidden_by_settle_window():
    rows, physical = trace_fixture([1, 2, 2, 2, 2, 2, 2, 2])
    rows["time_s"] -= 2
    physical["time_s"] -= 2
    physical["applied_torque"][:4] = 9
    result = summarize(rows, physical, [case("natural_stop")], 1)[0]
    assert result["whole_test_applied_torque_peak_nm"] == 9
    assert result["applied_torque_peak_nm"] == 2


def test_transition_plan_and_child_args_do_not_launch_simulator(tmp_path, capsys, monkeypatch):
    import isaaclab.app

    monkeypatch.setattr(isaaclab.app, "launch_simulation", lambda *a, **k: pytest.fail("No simulation"))
    output = tmp_path / "unused"
    main(["--transition-sweep", "--plan", "--output", str(output)])
    plan = json.loads(capsys.readouterr().out)
    assert plan["case_count"] == 55
    assert plan["transition_sweep_candidates"] == TRANSITION_RULES
    assert not output.exists()
    forwarded = child_arguments(
        ["--output", "old", "--transition-sweep", "--device", "cpu"], "new", 10, 0.25, 0.005, "posture_only"
    )
    assert "--transition-sweep" not in forwarded
    assert forwarded[forwarded.index("--transition-rule") + 1] == "posture_only"
    assert forwarded[forwarded.index("--suite") + 1] == "transitions"


@pytest.mark.parametrize("mode", ["Drive", "Walk"])
@pytest.mark.parametrize("rule", list(TRANSITION_RULES))
def test_actual_benchmark_command_selects_rule_before_observation_without_physics(tmp_path, monkeypatch, mode, rule):
    import isaaclab.app

    from s10_locomotion.validation import training_guard

    class LaunchBlocked(Exception):
        pass

    captured = {}

    def blocked(cfg, args):
        captured["cfg"] = cfg
        raise LaunchBlocked

    monkeypatch.setattr(isaaclab.app, "launch_simulation", blocked)
    monkeypatch.setattr(training_guard, "active_training", lambda: False)
    output = tmp_path / f"{mode}_{rule}"
    with pytest.raises(LaunchBlocked):
        main(
            [
                "--task",
                f"Research-S10-Stage1V17-{mode}",
                "--transition-rule",
                rule,
                "--suite",
                "transitions",
                "--angles",
                "0",
                "--output",
                str(output),
                "--viz",
                "none",
            ]
        )
    cfg = captured["cfg"]
    env, _, action = fixture(walking=mode == "Walk", count=11)
    env.cfg = cfg
    term = cfg.commands.base_velocity.class_type(cfg.commands.base_velocity, env)
    env.command_manager.get_term = lambda _: term
    env.command_manager.get_command = lambda _: term.command
    term.reset()
    env.scene["robot"].data.joint_vel.torch[:, term.wheel_joint_ids] = 2
    for step in range(10):
        env.common_step_counter = step
        term._update_command()
    assert bool(term.controller.holding[0]) == (rule != "original")
    assert type(term.controller) is (
        WheelReferenceController if rule == "original" else PostureWheelReferenceController
    )
    action.process_actions(torch.zeros(11, 4))
    torch.testing.assert_close(action.reference_used, term.controller.reference)
    meta = json.loads((output / "metadata.json").read_text())
    assert meta["transition_guards"] == TRANSITION_RULES[rule]
    assert meta["checkpoint_sha256"] is None
    assert not (output / "trace.npz").exists()


def test_transition_sweep_uses_same_gains_and_collects_rules_without_launching(tmp_path, monkeypatch):
    from s10_locomotion import wheel_benchmark
    from s10_locomotion.validation import training_guard

    commands = []
    rows, physical = trace_fixture([1, 2, 3, 2, 2, 2, 2, 2])
    synthetic = summarize(rows, physical, [case("natural_stop")], 1)

    def fake_run(command, check):
        assert check
        commands.append(command)
        assert "--transition-sweep" not in command
        assert command[command.index("--wheel-stiffness") + 1] == "10.0"
        out = Path(command[command.index("--output") + 1])
        out.mkdir()
        (out / "summary.json").write_text(json.dumps(synthetic))

    monkeypatch.setattr(training_guard, "active_training", lambda: False)
    monkeypatch.setattr(wheel_benchmark.subprocess, "run", fake_run)
    out = tmp_path / "matrix"
    main(["--transition-sweep", "--output", str(out)])
    assert len(commands) == 5
    assert {c[c.index("--transition-rule") + 1] for c in commands} == set(TRANSITION_RULES)
    with (out / "comparison.csv").open() as stream:
        comparison = list(csv.DictReader(stream))
    assert len(comparison) == 5
    assert comparison[0]["holding_to_recovery_count"] == "1"


def test_checkpoint_cannot_be_used_in_a_transition_sweep(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["--checkpoint", "never-loaded.pt", "--output", str(tmp_path / "out"), "--transition-sweep"])
    assert error.value.code == 2


@pytest.mark.parametrize("walking", [False, True])
def test_checkpoint_contract_rejects_old_rules_and_retains_explicit_legacy_playback(walking):
    from s10_locomotion.baseline_runner import control_contract, validate_contract

    env, _, _ = fixture(walking, count=1)
    cfg = env.cfg
    saved = control_contract(cfg)
    assert saved["command"]["transition_rule"] == "posture_no_wheel_exit"
    original = copy.deepcopy(cfg)
    original.commands.base_velocity.transition_rule = "original"
    legacy = control_contract(original)
    legacy["command"].pop("transition_rule")
    with pytest.raises(ValueError, match="transition rule"):
        validate_contract(cfg, legacy)
    validate_contract(original, legacy)
    assert "transition_rule" not in legacy["command"]  # Validation must not mutate loaded metadata.
    with pytest.raises(ValueError):
        validate_contract(original, saved)
    for rule in TRANSITION_RULES:
        other = copy.deepcopy(cfg)
        other.commands.base_velocity.transition_rule = rule
        if rule == "posture_no_wheel_exit":
            validate_contract(other, saved)
        else:
            with pytest.raises(ValueError):
                validate_contract(other, saved)


def test_checkpoint_plan_matches_task_default_without_simulation(tmp_path, capsys):
    from isaaclab_tasks.utils import resolve_task_config

    from s10_locomotion.baseline_runner import control_contract

    # Match the real training CLI's resolved physics preset, not a raw fixture config.
    cfg, _ = resolve_task_config("Research-S10-Stage1V17-Drive", "rsl_rl_cfg_entry_point", overrides=())
    saved = control_contract(cfg)
    checkpoint = tmp_path / "metadata_only.pt"
    torch.save({"infos": {"s10_control_contract": saved}}, checkpoint)
    capsys.readouterr()
    main(["--checkpoint", str(checkpoint), "--plan", "--output", str(tmp_path / "unused")])
    output = capsys.readouterr().out
    plan = json.loads(output[output.index("{\n") :])
    assert plan["transition_rule"] == "posture_no_wheel_exit"
    assert plan["learned_policy"]
    # No actor weights exist; successfully printing a plan proves no inference runner was loaded.
    assert not (tmp_path / "unused").exists()
    with pytest.raises(ValueError, match="transition rule"):
        main(
            [
                "--checkpoint",
                str(checkpoint),
                "--transition-rule",
                "posture_only",
                "--plan",
                "--output",
                str(tmp_path / "unused"),
            ]
        )


def test_legacy_checkpoint_cannot_silently_select_original_rule(tmp_path, capsys):
    from isaaclab_tasks.utils import resolve_task_config

    from s10_locomotion.baseline_runner import control_contract

    cfg, _ = resolve_task_config("Research-S10-Stage1V17-Drive", "rsl_rl_cfg_entry_point", overrides=())
    saved = control_contract(cfg)
    saved["command"].pop("transition_rule")
    checkpoint = tmp_path / "legacy_metadata_only.pt"
    torch.save({"infos": {"s10_control_contract": saved}}, checkpoint)
    with pytest.raises(ValueError, match="transition rule"):
        main(["--checkpoint", str(checkpoint), "--plan", "--output", str(tmp_path / "unused")])
    capsys.readouterr()
    main(
        [
            "--checkpoint",
            str(checkpoint),
            "--transition-rule",
            "original",
            "--plan",
            "--output",
            str(tmp_path / "unused"),
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["transition_rule"] == "original"


def test_unknown_rule_fails_before_environment_creation():
    env, _, _ = fixture(count=1)
    env.cfg.commands.base_velocity.transition_rule = "unknown"
    with pytest.raises(ValueError, match="transition rule"):
        env.cfg.validate()
