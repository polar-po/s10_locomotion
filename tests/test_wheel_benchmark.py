"""CPU-only benchmark logic; never launches physics or an existing policy."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v17 import S10Stage1DriveV17EnvCfg
from s10_locomotion.wheel_benchmark import (
    apply_reference_fixtures,
    benchmark_cases,
    child_arguments,
    event_due,
    main,
    sensor_guard_checks,
    stimulus,
    summarize,
)
from s10_locomotion.wheel_control import WheelReferenceController

pytestmark = pytest.mark.unit


def case(name):
    return next(c for c in benchmark_cases([0]) if c["name"] == name)


def test_policy_bench_never_forces_controller_state():
    assert len(benchmark_cases()) == 80
    learned = benchmark_cases(learned=True)
    assert len(learned) == 45
    assert {c["fixture"] for c in learned} == {"natural"}
    assert {c["angle"] for c in learned} == {0, 8, -8, 15, -15}


@pytest.mark.parametrize("angles,repeats", [([], 1), ([float("nan")], 1), ([30], 1), ([0], 0)])
def test_invalid_plan(angles, repeats):
    with pytest.raises(ValueError):
        benchmark_cases(angles, repeats)


def test_known_scripted_steps_and_stop_windows():
    c = case("natural_restart_slow")
    for time, vx, action in [(1.98, 0, 0), (2, 0.3, -0.1), (6, 0, 0), (10, -0.3, 0.1), (14, 0, 0)]:
        command, residual = stimulus(c, time)
        assert command[0] == pytest.approx(vx)
        assert residual == pytest.approx(action)
    assert stimulus(case("fixed_hold_step"), 3)[1] * 0.2 == pytest.approx(0.02)
    assert stimulus(case("fixed_hold_step"), 4)[1] == 0
    assert stimulus(case("natural_initial_fast"), 1.98)[0][0] > 0
    assert not stimulus(case("natural_initial_fast"), 2)[0].any()


def test_holding_disturbance_is_not_injected_when_entry_failed():
    c = case("natural_push_large")
    assert not event_due(c, 4, 1, False)
    assert not event_due(c, 3.98, 2, False)
    assert event_due(c, 12, 2, False)
    assert not event_due(c, 12, 2, True)
    assert event_due(case("natural_initial_fast"), 2, 1, False)


def test_forced_reference_latches_once_and_never_changes_natural_case():
    cfg = S10Stage1DriveV17EnvCfg().commands.base_velocity
    q = torch.arange(12, dtype=torch.float).reshape(3, 4)
    controller = WheelReferenceController(q, 0.005, 0.005, cfg.stop_profile)
    controller.state[2] = controller.RECOVERY
    controller.ready_age[2] = 0.12
    cases = [case("fixed_hold_zero"), case("delayed_zero"), case("natural_stop")]
    latched = torch.zeros(3, dtype=torch.bool)
    stop = torch.ones(3, dtype=torch.bool)
    apply_reference_fixtures(controller, q, stop, latched, cases, 1.98)
    assert not latched.any()
    apply_reference_fixtures(controller, q, stop, latched, cases, 2)
    assert controller.state.tolist() == [2, 1, 3]
    assert controller.ready_age[2] == pytest.approx(0.12)
    apply_reference_fixtures(controller, q + 5, stop, latched, cases, 3)
    torch.testing.assert_close(controller.reference[0], q[0])
    torch.testing.assert_close(controller.reference[1], q[1])
    # Simulated partial reset must allow a NEW fixed reference capture.
    latched[0] = False
    apply_reference_fixtures(controller, q + 5, stop, latched, cases, 4)
    torch.testing.assert_close(controller.reference[0], q[0] + 5)


@pytest.mark.parametrize("dt", [0.02, 0.01])
def test_actual_controller_guard_boundary_report(dt):
    cfg = S10Stage1DriveV17EnvCfg().commands.base_velocity
    report = sensor_guard_checks(cfg.stop_profile, 0.005, 0.005, dt)
    assert report["all_passed"], [r for r in report["checks"] if not r["passed"]]
    assert len(report["checks"]) >= 24


def trace_fixture(modes, reset=None):
    count = len(modes)
    times = np.arange(count, dtype=float) + 2
    rows = dict(
        time_s=times[:, None],
        mode=np.array(modes)[:, None, None],
        reset=np.zeros((count, 1), dtype=bool) if reset is None else np.array(reset)[:, None],
        command_body=np.zeros((count, 1, 3)),
        velocity_body=np.zeros((count, 1, 3)),
        root_position=np.zeros((count, 1, 3)),
        roll_pitch=np.zeros((count, 1, 2)),
        hip_torque=np.zeros((count, 1, 4)),
        torque_target_jump=np.zeros((count, 1, 4)),
    )
    # Four physical samples per control interval; hand-set a known applied-torque jump.
    torque = np.zeros((count * 4, 1, 4))
    torque[8:] = 2
    physics = dict(
        time_s=(2 + np.arange(count * 4) * 0.25)[:, None],
        control_step=np.repeat(np.arange(count), 4)[:, None],
        wheel_qd=np.zeros_like(torque),
        requested_torque=torque.copy(),
        applied_torque=torque,
    )
    return rows, physics


def test_transition_and_recovery_metrics_do_not_cross_a_reset():
    rows, physics = trace_fixture([1, 1, 2, 3, 2, 1, 2, 2], [0, 0, 0, 1, 0, 0, 0, 0])
    # A teleport at reset must not be counted as stop displacement/path length.
    rows["root_position"][4:, 0, 0] = 100
    result = summarize(rows, physics, [case("natural_stop")], 1)[0]
    assert result["transition_counts"]["Deceleration->Holding"] == 2
    assert result["transition_counts"]["Recovery->Holding"] == 0
    assert result["recoveries"][0]["outcome"] == "reset"
    assert result["recoveries"][0]["return_latency_s"] is None
    assert len(result["stop_segments"]) == 2
    assert all(s["max_displacement_m"] == 0 for s in result["stop_segments"])
    assert result["transitions"][0]["applied_torque_boundary_jump_nm"] == 2
    json.dumps(result, allow_nan=False)


def test_missing_holding_and_missing_recovery_are_not_successes():
    rows, physics = trace_fixture([1] * 8)
    rows["entry_guard_ok"] = np.ones((8, 1, 6), dtype=bool)
    rows["entry_guard_ok"][:, :, 1] = False
    result = summarize(rows, physics, [case("natural_stop")], 1)[0]
    assert not result["stop_segments"][0]["holding_observed"]
    assert result["stop_segments"][0]["first_holding_latency_s"] is None
    assert result["recoveries"] == []
    assert result["state_fraction_after_settle"]["Holding"] == 0
    assert result["entry_guard_rejection_fraction_while_waiting"]["wheel_speed"] == 1
    assert result["entry_guard_rejection_fraction_while_waiting"]["tilt"] == 0


def test_spectrum_does_not_interpret_reset_as_oscillation():
    rows, physics = trace_fixture([1] * 8, [0, 0, 0, 0, 0, 0, 1, 0])
    result = summarize(rows, physics, [case("natural_stop")], 1)[0]
    assert result["final_2s_spectrum_excluded_due_to_reset"]
    assert result["final_2s_velocity_spectrum"] is None


def test_nonfinite_physical_data_is_reported_instead_of_invalid_json():
    rows, physics = trace_fixture([1] * 8)
    physics["wheel_qd"][-1] = float("nan")
    result = summarize(rows, physics, [case("natural_stop")], 1)[0]
    assert result["nonfinite_physics_samples"] == 1
    assert result["final_2s_spectrum_excluded_due_to_nonfinite"]
    assert result["final_2s_velocity_spectrum"] is None
    assert result["wheel_speed_rms_radps"] is None
    json.dumps(result, allow_nan=False)


def test_recovery_return_latency():
    rows, physics = trace_fixture([1, 2, 3, 3, 2, 2, 2, 2])
    result = summarize(rows, physics, [case("natural_push_large")], 1)[0]
    assert result["recoveries"] == [
        dict(start_s=4.0, returned_to_holding=True, return_latency_s=2.0, outcome="returned")
    ]


def test_sweep_children_preserve_device_and_launcher_arguments():
    argv = ["--output=old", "--sweep", "--device", "cpu", "--viz", "none", "--angles", "0", "-8"]
    child = child_arguments(argv, "new", 5, 0.25, 0.005)
    assert "--sweep" not in child
    assert "--output=old" not in child
    assert child[:7] == ["--device", "cpu", "--viz", "none", "--angles", "0", "-8"]
    assert child[child.index("--output") + 1] == "new"


def test_cli_plan_has_no_output_files_or_simulator(tmp_path, capsys, monkeypatch):
    import isaaclab.app

    def forbidden(*args, **kwargs):
        pytest.fail("CPU plan must never create a simulator")

    monkeypatch.setattr(isaaclab.app, "launch_simulation", forbidden)
    output = tmp_path / "uncreated"
    main(["--output", str(output), "--plan", "--sweep"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["case_count"] == 80
    assert len(plan["sweep_candidates"]) == 6
    assert not output.exists()


def test_cli_refuses_checkpoint_parameter_changes(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["--output", str(tmp_path / "out"), "--checkpoint", "unused.pt", "--wheel-stiffness", "20"])
    assert error.value.code == 2


@pytest.mark.parametrize("mode", ["Drive", "Walk"])
def test_cli_reaches_launch_with_valid_metadata_but_no_simulation(tmp_path, monkeypatch, mode):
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
    output = tmp_path / mode
    with pytest.raises(LaunchBlocked):
        main(
            [
                "--task",
                f"Research-S10-Stage1V17-{mode}",
                "--output",
                str(output),
                "--wheel-stiffness",
                "20",
                "--reference-delay",
                "0.015",
                "--viz",
                "none",
            ]
        )
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["source"] == "scripted_actions_nominal_leg_PD"
    assert metadata["checkpoint_sha256"] is None
    assert len(metadata["cases"]) == 80
    assert json.loads((output / "guard_checks.json").read_text())["all_passed"]
    assert captured["cfg"].scene.num_envs == 80
    assert captured["cfg"].commands.base_velocity.class_type.__name__ == "BenchmarkCommand"
    assert captured["cfg"].scene.robot.actuators["wheel"].stiffness == 20
    assert not (output / "trace.npz").exists()


def test_existing_results_are_never_overwritten(tmp_path):
    sentinel = tmp_path / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(SystemExit) as error:
        main(["--output", str(tmp_path)])
    assert error.value.code == 2
    assert sentinel.read_text() == "keep"


def test_sweep_collects_six_isolated_candidates_without_running_them(tmp_path, monkeypatch):
    from s10_locomotion import wheel_benchmark
    from s10_locomotion.validation import training_guard

    commands = []
    rows, physics = trace_fixture([1] * 8)
    synthetic = summarize(rows, physics, [case("natural_stop")], 1)

    def fake_subprocess(command, check):
        assert check
        commands.append(command)
        assert "--sweep" not in command
        assert command[command.index("--device") + 1] == "cpu"
        output = Path(command[command.index("--output") + 1])
        output.mkdir()
        (output / "summary.json").write_text(json.dumps(synthetic))

    monkeypatch.setattr(training_guard, "active_training", lambda: False)
    monkeypatch.setattr(wheel_benchmark.subprocess, "run", fake_subprocess)
    output = tmp_path / "sweep"
    main(["--sweep", "--angles", "0", "--device", "cpu", "--output", str(output)])
    assert len(commands) == 6
    with (output / "comparison.csv").open() as stream:
        comparison = list(csv.DictReader(stream))
    assert len(comparison) == 6
    assert {row["candidate"] for row in comparison} == {"baseline", "kp5", "kp20", "kd0125", "kd05", "delay15ms"}
