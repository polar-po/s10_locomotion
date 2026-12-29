"""No policy inference or simulation. Exercise the same parser, guards and reports with CPU tensors."""

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from s10_locomotion import stop_recovery_evaluation as evaluation
from s10_locomotion.baseline_runner import control_contract
from s10_locomotion.stop_recovery_cases import make_cases, suite_profiles, transition_profiles
from s10_locomotion.stop_recovery_trial_metrics import command_metrics, pd_metrics, record_study
from s10_locomotion.stop_recovery_trials import CommandShape, EntryWindow, apply_motor_draws, motor_draws, settings
from s10_locomotion.wheel_control import make_wheel_reference_controller

pytestmark = pytest.mark.unit
WALK = "Research-S10-Stage1V26-Walk"


@pytest.fixture
def cfg():
    return evaluation.prepare(SimpleNamespace(task=WALK, checkpoint=None))[0]


def test_entry_guards_and_partial_reset(cfg):
    q = torch.zeros(2, 4)
    c = cfg.commands.base_velocity
    base = make_wheel_reference_controller(q, 0.005, c.reference_delay_s, c.stop_profile, c.transition_rule)
    window = EntryWindow(base, 0.005, c.reference_delay_s, "window")
    delayed = EntryWindow(base, 0.005, c.reference_delay_s, "window_after1")

    def step(controller, sign, speed=0.0, stop=True, magnitude=0.08):
        controller.update(
            torch.full((2,), stop),
            torch.ones(2, dtype=torch.bool),
            q,
            q,
            q + speed,
            torch.tensor([[0, 0, sign * magnitude], [0, 0, 0.08]]),
            q[:, :2],
            0.02,
        )

    for i in range(10):
        for obj in (base, window, delayed):
            step(obj, (-1) ** i)
    assert window.holding.tolist() == [True, False]
    assert not base.holding.any() and not delayed.holding.any()
    for i in range(40):
        step(delayed, (-1) ** i)
    assert delayed.holding.tolist() == [True, False]
    window.state[0] = window.RECOVERY
    for i in range(20):
        step(window, (-1) ** i)
    assert not window.holding.any()
    window.reset([0], q[:1])
    for i in range(9):
        step(window, (-1) ** i)
    for kwargs in [dict(magnitude=0.21), dict(stop=False), dict(speed=1.0)]:
        step(window, 1, **kwargs)
        for i in range(9):
            step(window, (-1) ** i)
        assert not window.holding.any()
    step(window, -1)
    assert window.holding.tolist() == [True, False]


@pytest.mark.parametrize("kind", ["step", "ramp", "scurve"])
def test_shapes_stops_reversal_and_interruption(kind):
    v = torch.tensor([[0.8, 0.0, 0.0], [0.8, 0.0, 0.0]])
    shape = CommandShape(v, kind)
    values = []
    for _ in range(21):
        cmd, stop = shape.update(v)
        assert not stop.any()
        values.append(float(cmd[0, 0]))
    assert values == sorted(values) and torch.equal(cmd, v)
    if kind != "step":
        assert values[0] < 0.05 and sum(values) / 0.8 == pytest.approx(11)
    for _ in range(21):
        cmd, stop = shape.update(-v)
        assert not stop.any()
    shape.reset([1])
    for i in range(21):
        cmd, stop = shape.update(v * 0)
        assert stop.tolist() == [kind == "step" or i == 20, True]
    assert (cmd == 0).all()


def test_matched_delays_and_axes(cfg):
    cases = make_cases(["flat"], ["change_reverse"], 9, 42)
    m = cfg.scene.robot.actuators["joint"]
    draws = motor_draws(cases, m, "varied", 1.5)
    assert draws == motor_draws(cases[::-1], m, "varied", 1.5)[::-1]
    assert len(set(x["lag_ms"] for x in draws)) > 1
    assert set(transition_profiles()).isdisjoint(suite_profiles("extended"))

    class Buffer:
        def set_time_lag(self, lag):
            self.time_lags = lag

    motor = SimpleNamespace(
        positions_delay_buffer=Buffer(),
        velocities_delay_buffer=Buffer(),
        efforts_delay_buffer=Buffer(),
        random_stiffness=torch.zeros(9, 12),
        random_damping=torch.zeros(9, 12),
        pos_bias=torch.zeros(9, 12),
        motor_strength=torch.zeros(9, 12),
    )
    for variant in ("original", "pd200x4", "pd400x2"):
        opts = settings(variant, "varied")
        order = list(reversed(range(12)))
        apply_motor_draws(motor, order, draws, opts["physics_dt"])
        assert torch.equal(motor.random_damping[:, order], torch.tensor([r["kd"] for r in draws]))
        assert (motor.positions_delay_buffer.time_lags * opts["physics_dt"] * 1000).tolist() == pytest.approx(
            [r["lag_ms"] for r in draws]
        )


@pytest.mark.parametrize("tick", [0.005, 0.0025])
def test_delayed_trials_start_with_actor_targets_and_keep_survivors(cfg, tick):
    from isaaclab.utils.buffers.delay_buffer import DelayBuffer

    draws = motor_draws(
        make_cases(["flat"], ["change_reverse"], 3, 42), cfg.scene.robot.actuators["joint"], "varied", 1.5
    )
    for row, lag in zip(draws, (0, 5, 25), strict=True):
        row["lag_ms"] = lag
    buffers = [DelayBuffer(10, 3, "cpu") for _ in range(3)]
    motor = SimpleNamespace(
        positions_delay_buffer=buffers[0],
        velocities_delay_buffer=buffers[1],
        efforts_delay_buffer=buffers[2],
        random_stiffness=torch.zeros(3, 12),
        random_damping=torch.zeros(3, 12),
        pos_bias=torch.zeros(3, 12),
        motor_strength=torch.zeros(3, 12),
    )
    q = torch.tensor([0.0, -0.5, 1.0] * 4).repeat(3, 1)
    for buf in buffers:
        buf.compute(torch.zeros_like(q))  # write_data_to_sim during initial reset
    apply_motor_draws(motor, list(range(12)), draws, tick, initialize=True)
    for t in range(13):
        if t == 4:
            # Reapply motor gains after another case terminates, retaining live history.
            apply_motor_draws(motor, list(range(12)), draws, tick)
        expected = torch.stack([q[i] + max(0, t - round(r["lag_ms"] / (1000 * tick))) for i, r in enumerate(draws)])
        for buf in buffers:
            torch.testing.assert_close(buf.compute(q + t), expected)


def test_full_yaw_trial_keeps_drift_peak_load_and_reset_guards(cfg):
    from s10_locomotion.tasks.locomotion.config.s10.stage1.full_holding import LoadAwareFullHolding

    q = torch.tensor([0.0, -0.5, 1.0] * 4).repeat(6, 1)
    trial = LoadAwareFullHolding(q, 0.02, cfg.full_hold)
    default = LoadAwareFullHolding(q, 0.02, cfg.full_hold)
    trial.enable_yaw_trial(0.045)
    assert default.trial_yaw is None and cfg.full_hold["gyro_z"] == 0.03
    holding = torch.ones(6, dtype=torch.bool)
    applied = q.clone()
    applied[4, 0] += 0.4
    for i in range(70):
        gyro = torch.zeros(6, 3)
        gyro[:, 2] = torch.tensor([0.04 * (-1) ** i, 0.04, 0.05 * (-1) ** i, 0.0, 0.0, 0.0])
        if i % 20 == 0:
            gyro[3, 2] = 0.205
        for h in (trial, default):
            h.advance(
                holding,
                holding,
                q,
                applied,
                gyro=gyro,
                leg_velocity=torch.zeros_like(q),
                roll_pitch=torch.zeros(6, 2),
                wheels=torch.zeros(6, 4),
            )
    assert trial.active.tolist() == [True, False, False, False, False, True]
    assert default.active.tolist() == [False, False, False, False, False, True]
    trial.reset(torch.tensor([0]))
    assert not trial.trial_yaw[:, 0].any() and trial.trial_yaw[:, 1].all()
    assert not trial.active[0] and trial.active[5]


def test_flip_windows_clip_and_reset(tmp_path):
    n = 16
    wave = {
        key: np.zeros((n, 12))
        for key in ("leg_qd", "leg_q", "leg_target", "leg_p", "leg_d", "leg_requested", "leg_torque_applied")
    }
    wave.update(mode=np.zeros(n), full_holding=np.zeros(n, bool), valid=np.ones(n, bool))
    wave["leg_torque_applied"][:, 8] = [20, -22, 23, -24, 21, 0, 0, 0, 0, 0, 0, 0, 22, -22, 22, -22]
    wave["leg_requested"][:] = wave["leg_torque_applied"] / 0.8
    wave["leg_requested"][2, 8] = 45
    wave["leg_d"][:] = wave["leg_requested"]
    trace = {
        k: np.zeros((4, 3)) for k in ("requested", "command_body", "velocity_body", "root_position", "diagnostic_gyro")
    }
    trace.update(
        diagnostic_contact=np.ones((4, 4)),
        mode=np.array([0, 0, 2, 2]),
        diagnostic_full_holding=np.array([0, 0, 0, 1]),
        action=np.zeros((4, 16)),
        valid=np.array([1, 1, 1, 0]),
    )
    trace["requested"][0, 0] = 0.8
    trace["command_body"][:2, 0] = 0.8
    trace["root_position"][2, 0] = 0.034
    draw = dict(strength=[0.8] * 12, kp=[80] * 12, kd=[1.5] * 12, lag_ms=15, bias=[0] * 12)
    result, _ = command_metrics(trace, 0.02)
    assert result["request_full_s_max"] == pytest.approx(0.04)
    assert result["request_brake_displacement_m_max"] == pytest.approx(0.034)
    fast, _, _ = pd_metrics(wave, trace, draw, 0.0025, 0.02)
    assert fast["flips_5ms"] == 0
    reports = [dict(case=dict(id="example"), summary={})]
    record_study(
        tmp_path,
        reports,
        {k: v[:, None] for k, v in trace.items()},
        {k: v[:, None] for k, v in wave.items()},
        [draw],
        0.005,
        0.02,
    )
    summary = reports[0]["summary"]
    assert summary["native_flip_hl_knee"] == 3 and summary["native_consecutive_pairs"] == 2
    assert summary["native_flip_first_policy"] == 2 and summary["native_flip_after_first_policy"] == 1
    assert summary["initial_zero_leg_target"] is True
    assert summary["native_clipped"] == 1 and summary["native_d_larger"] == 3
    assert summary["request_full_s_max"] is None
    assert np.load(tmp_path / "peak_windows.npz")["example/t"].shape == (12,)
    json.dumps(summary, allow_nan=False)


@pytest.mark.parametrize("task", [WALK, "Research-S10-Stage1V26-Drive"])
def test_cli_round_trip(tmp_path, monkeypatch, task):
    import s10_locomotion.validation.training_guard as guard

    cfg, _ = evaluation.prepare(SimpleNamespace(task=task, checkpoint=None))
    checkpoint = tmp_path / "synthetic.pt"
    torch.save({"infos": {"s10_control_contract": control_contract(cfg)}}, checkpoint)

    def worker(args, cfg, agent, cases, output):
        assert args.physics_trace and args.compact
        evaluation.configure_evaluation(cfg, cases, args.seed)
        assert len(args.v26_trial) == len(args.holding_trial) == 1
        output.mkdir()
        (output / "summary.json").write_text(json.dumps([dict(case=c, summary=dict(case_id=c["id"])) for c in cases]))

    monkeypatch.setattr(evaluation, "run_batch", worker)
    monkeypatch.setattr(evaluation, "write_report", lambda *a: None)
    monkeypatch.setattr(evaluation, "write_diagnostic_plots", lambda *a: None)
    monkeypatch.setattr(guard, "active_training", lambda: False)
    monkeypatch.setattr(evaluation.subprocess, "run", lambda command, **kw: evaluation.main(command[5:]))
    output = tmp_path / "comparison"
    evaluation.main(
        [
            "--task",
            task,
            "--output",
            str(output),
            "--checkpoint",
            str(checkpoint),
            "--terrains",
            "flat",
            "--profiles",
            "change_turn",
            "change_yaw",
            "change_speed",
            "change_interrupt",
            "change_reverse",
            "change_restart",
            "change_lateral" if task == WALK else "change_fast",
            "--repeats",
            "1",
            "--v26-trial",
            "original",
            "pd400x2",
            "--holding-trial",
            "baseline",
            "obs",
            "--compact",
            "--leg-domain",
            "varied",
            "--viz",
            "none",
        ]
    )
    with (output / "comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 28
    assert set(r["pd_hz"] for r in rows) == {"200", "400"}


def test_verify_suite_plans_without_simulation(tmp_path, capsys):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    launcher = scripts / "evaluate_v26.sh"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / launcher.name, launcher)
    stub = tmp_path / "uv"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> plans\n')
    stub.chmod(0o755)
    subprocess.run(
        ["bash", str(launcher), "verify"], check=True, env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    )
    capsys.readouterr()
    plans = []
    for line in (tmp_path / "plans").read_text().splitlines():
        args = line.split("scripts/evaluate_stop_recovery.py ")[1].split()
        checkpoint = args.index("--checkpoint")
        del args[checkpoint : checkpoint + 2]
        evaluation.main([*args, "--plan"])
        plans.append(json.loads(capsys.readouterr().out))
    torque, full = plans
    assert torque["case_count"] == 16 and len(torque["candidates"]) == 5
    assert full["case_count"] == 20 and len(full["candidates"]) == 4
    assert {s["v26_trial"] for s in full["candidates"]} == {"window", "window_full045"}
    assert sum(s.get("full_yaw_rms_radps") == 0.045 for s in full["candidates"]) == 2


@pytest.mark.parametrize(
    "variant", ["original", "pd200x4", "pd400x2", "window", "window_after1", "window_full045", "scurve", "ramp", "step"]
)
def test_evaluation_term_and_runtime_config_cpu(cfg, variant):
    from test_stage1_v17 import fixture

    from s10_locomotion.physics_diagnostics import configure_solver_substeps

    cases = make_cases(["flat"], ["change_reverse"], 2, 42)
    evaluation.configure_evaluation(cfg, cases, 42)
    cfg._v26_trial = variant
    if variant == "pd400x2":
        cfg.sim.dt = 0.0025
        cfg.decimation *= 2
        cfg.sim.render_interval *= 2
        cfg.scene.robot.actuators["joint"].max_delay *= 2
    configure_solver_substeps(cfg, settings(variant, "nominal")["substeps"])
    env, term, _ = fixture(walking=True, count=2, cfg=cfg)
    assert term.controller.delay_steps * cfg.sim.dt == pytest.approx(0.005)
    assert isinstance(term.controller, EntryWindow) == variant.startswith("window")
    assert (term.full_hold.trial_yaw is not None) == (variant == "window_full045")
    for counter in (*range(200, 222), *range(400, 422)):
        env.common_step_counter = counter
        term._update_command()
        assert not term.stop.any()
    assert (term.command[:, 0] < -0.75).all()
    term.reset(torch.tensor([1]))
    if term.shape is not None:
        assert not term.shape.history[:, 1].any()
        assert term.shape.history[:, 0].any()
