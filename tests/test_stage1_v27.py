"""CPU tensors only. No saved project policies or physics."""

import json
import os
import shlex
import shutil
import subprocess
from copy import deepcopy
from functools import partial
from pathlib import Path

import pytest
import test_stage1_v21 as prior
import test_stage1_v25 as v25
import test_stage1_v26 as v26
import torch

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion import stop_recovery_evaluation as evaluation
from s10_locomotion.baseline_runner import control_contract, prepare_playback_contract, validate_contract
from s10_locomotion.experiment_reports import _v19_progress
from s10_locomotion.playback import configure_keyboard
from s10_locomotion.sensor_measurements import sample_snapshot
from s10_locomotion.stop_recovery_cases import make_cases
from s10_locomotion.stop_recovery_trials import CommandShape
from s10_locomotion.tasks.locomotion.config.s10.stage1.full_holding import LoadAwareFullHolding
from s10_locomotion.training import v19_training_args
from s10_locomotion.wheel_control import EntryWindow

pytestmark = pytest.mark.unit
TASK = "Research-S10-Stage1V27-Walk"


def config(kind="Walk", play=False):
    assert kind == "Walk"
    args = () if play else tuple(v19_training_args(["--task", TASK])[2:])
    return resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=args, play_mode=play)


def fixture(monkeypatch):
    monkeypatch.setattr(v26, "config", config)
    return v26.fixture(monkeypatch)


def test_v27_contract():
    old, _ = v26.config("Walk")
    original = control_contract(old)
    cfg, agent = config()
    cfg.validate()
    assert cfg.stage1_revision == 27 and cfg.balanced_training and cfg.deceleration_noise_scale == 0.05
    assert agent.experiment_name == "s10_stage1_walk_v27" and agent.max_iterations == 5000
    expected = deepcopy(original)
    expected.update(revision=27, wheel_first_entry="xy_yaw_window_v1")
    expected["full_hold"]["gyro_z_rms"] = 0.045
    expected["rewards"]["track_lin_vel_xy_exp"]["params"]["lateral_error_scale"] = 1.8
    assert control_contract(cfg) == expected
    assert original == control_contract(v26.config("Walk")[0])
    play, _ = config(play=True)
    prepare_playback_contract(play, expected)
    configure_keyboard(play)
    play.validate()
    validate_contract(play, expected)
    with pytest.raises(ValueError, match="contract differs"):
        validate_contract(play, original)
    with pytest.raises(ValueError, match="balanced"):
        v19_training_args(["--task", TASK, "env.balanced_training=false"])
    cfg.full_hold["gyro_z_rms"] = 0.02
    with pytest.raises(ValueError, match="V27"):
        cfg.validate_control_contract()


def test_yaw_parity_signed_drift_and_subset_reset(monkeypatch):
    _, t, *_ = fixture(monkeypatch)
    assert isinstance(t.controller, EntryWindow) and t.controller.wait == 0
    t.coverage.start(500)
    t.stop.fill_(True)
    t.controller.state.fill_(2)
    q = torch.tensor([0.0, -0.5, 1.0] * 4).repeat(4, 1)
    v26_trial = LoadAwareFullHolding(q, 0.02, v26.config("Walk")[0].full_hold)
    v26_trial.enable_yaw_trial(0.045)
    active = torch.ones(4, dtype=torch.bool)
    gyro = torch.zeros(4, 3)
    for i in range(65):
        gyro[:, 2] = torch.tensor([0.04 * (-1) ** i, 0.04, 0.05 * (-1) ** i, 0.0])
        for h in (t.full_hold, v26_trial):
            h.advance(active, active, q, q, gyro=gyro, leg_velocity=q * 0, roll_pitch=q[:, :2] * 0, wheels=q[:, :4] * 0)
        assert torch.equal(t.full_hold.active, v26_trial.active)
        if i == 53:
            # In Wheel Holding, before capture. Alternating ±0.04 should
            # pass while steady 0.04 and alternating ±0.05 both block.
            snap = sample_snapshot(t)
            assert snap["full_yaw_ok"].tolist() == [True, False, False, True]
            t.coverage.quality.sample(t, snap, active)
            assert t.coverage.live["capture_n"] == 4
            assert t.coverage.live["capture_yaw_fail"] == 2
    assert t.full_hold.active.tolist() == [True, False, False, True]
    assert t.full_hold.yaw_ok.tolist() == [True, False, False, True]
    t.full_hold.reset(torch.tensor([0]))
    assert not t.full_hold.yaw_history[:, 0].any() and t.full_hold.yaw_history[:, 1].all()
    assert t.full_hold.active.tolist() == [False, False, False, True]


def test_ppo_masks_update_and_resume(monkeypatch, tmp_path):
    monkeypatch.setattr(v25, "config", config)
    v25.test_ppo(monkeypatch, "Walk", tmp_path)


def test_v27_pd_events(monkeypatch):
    env, t, leg, wheel, _ = fixture(monkeypatch)
    cov = t.coverage
    cov.start(500)
    t.stop.zero_()
    t.vel_command_b[:, 1] = 0.2
    leg.process_actions(torch.zeros(4, 12))
    wheel.process_actions(torch.zeros(4, 4))
    target = torch.zeros(4, 12)
    target[1, leg.order[8]] = 1
    prior.motor_step(leg.motor, target)
    prior.motor_step(leg.motor, -target)
    cov.sample(t, sample_snapshot(t), torch.ones(4, dtype=torch.bool))
    leg.motor.reset([1])
    ev = cov.iteration_events()
    assert ev["reversals_reset"] == ev["large_torque_flips"] == ev["flip_hl_knee"] == 1
    assert ev["exposure_reset"] == 4 * 12 * 2 and ev["reversals_running"] == 0
    assert sum(ev[f"exposure_lag{n}"] for n in range(0, 26, 5)) == ev["exposure_reset"]
    assert not any(cov.iteration_events().values())
    report = "\n".join(_v19_progress({f"V27/Events/{k}": [(1, v, 0)] for k, v in ev.items()}))
    assert "V27 큰 반전" in report and "V27 순수 횡이동" in report and "V27 반전 빈도" in report
    assert "V26" not in report


def _leg_writes(monkeypatch, delay, make=fixture):
    monkeypatch.setattr(prior, "motor", partial(prior.motor, delay=delay))
    _, term, leg, *_ = make(monkeypatch)
    term.coverage.start(500)
    term.stop.zero_()
    target = torch.zeros_like(leg.processed_actions)

    def publish(*, target, joint_ids):
        # The CPU fixture deliberately reverses the actuator's joint order.
        term.robot.position_target = target.flip(1)

    term.robot.set_joint_position_target_index = publish

    def tick(value):
        leg.processed_actions.fill_(value)
        leg.apply_actions()
        return prior.motor_step(leg.motor, term.robot.position_target)

    return leg, target, tick


@pytest.mark.parametrize("delay", [0, 1, 5])
def test_explicit_reset_write_does_not_seed_leg_history(monkeypatch, delay):
    leg, zero, tick = _leg_writes(monkeypatch, delay)
    motor = leg.motor
    buffers = (motor.positions_delay_buffer, motor.velocities_delay_buffer, motor.efforts_delay_buffer)
    motor.reset(None)
    leg.reset()
    # Isaac Lab publishes a scene write before the first action, without integrating.
    assert not prior.motor_step(motor, zero).any()
    assert not motor.computed_effort.any() and not motor.last_torque.any()
    assert not motor.reversals.samples
    for buffer in buffers:
        assert not buffer.num_pushes.any()
        assert buffer.time_lags.eq(delay).all()

    for i in range(5 + delay):
        if i % 4 == 0:
            leg.process_actions(zero)
        tick(1.0 if i < 4 else -1.0)
        assert motor.applied_target.eq(1.0 if i < 4 + delay else -1.0).all()
    for buffer in buffers:
        assert buffer.num_pushes.eq(5 + delay).all()
        assert buffer.time_lags.eq(delay).all()
    counters = motor.reversals.counters()
    assert counters["reset_zero_leg_target"] == 0
    assert counters["exposure_reset"] == 4 * zero.numel()
    assert counters["exposure_running"] == (1 + delay) * zero.numel()
    assert motor.flip_count == zero.numel()


@pytest.mark.parametrize("explicit", [False, True])
def test_partial_leg_reset_preserves_peers_and_accepts_real_zero(monkeypatch, explicit):
    leg, zero, tick = _leg_writes(monkeypatch, 5)
    motor = leg.motor
    leg.process_actions(zero)
    for i in range(8):
        tick(float(i + 1))
    peer_torque = motor.applied_effort[0].clone()
    ids = torch.tensor([1, 3])
    motor.reset(ids)
    leg.reset(ids)
    if explicit:
        written = prior.motor_step(motor, zero)
        assert not written[ids].any()
        torch.testing.assert_close(written[0], peer_torque)
    # Automatic episode resets omit the extra write. Both paths must agree.
    leg.process_actions(zero)
    tick(0.0)
    assert motor.applied_target[ids].eq(0).all()
    assert motor.applied_target[[0, 2]].eq(4).all()
    for buffer in (motor.positions_delay_buffer, motor.velocities_delay_buffer, motor.efforts_delay_buffer):
        assert buffer.num_pushes.tolist() == [9, 1, 9, 1]
    for _ in range(5):
        tick(-1.0)
        assert motor.applied_target[ids].eq(0).all()
    tick(-1.0)
    assert motor.applied_target[ids].eq(-1).all()
    assert motor.reversals.counters()["reset_zero_leg_target"] == 2


def test_v26_still_records_explicit_reset_write(monkeypatch):
    leg, zero, tick = _leg_writes(monkeypatch, 1, v26.fixture)
    leg.motor.reset(None)
    leg.reset()
    prior.motor_step(leg.motor, zero)
    assert leg.motor.positions_delay_buffer.num_pushes.eq(1).all()
    tick(1.0)
    assert not leg.motor.applied_target.any()
    tick(1.0)
    assert leg.motor.applied_target.eq(1.0).all()


def test_protocol(capsys):
    v25.test_protocol_plan_no_checkpoint_or_physics("V27-Walk", ["lateral_left", "forward_08_stop7"], capsys)


def test_documented_evaluation_plans(capsys):
    doc = Path(__file__).resolve().parents[1] / "docs/stage1_v27.md"
    runs = []
    for cmd in doc.read_text().split("scripts/evaluate_stop_recovery.py ")[1:]:
        argv = shlex.split(cmd.split("```")[0].replace("\\\n", " "))
        k = argv.index("--checkpoint")
        del argv[k : k + 2]
        evaluation.main([*argv, "--plan"])
        plan = json.loads(capsys.readouterr().out)
        assert plan["control_contract"]["revision"] == 27 and plan["compact"]
        assert plan["control_contract"]["full_hold"]["gyro_z_rms"] == 0.045
        runs.append(plan["total_cases"])
    assert runs == [40, 42]


def test_walk_stop_reentry(monkeypatch):
    monkeypatch.setattr(v25, "config", config)
    v25.test_walk_stop_waits_for_last_swing_and_restores_control(monkeypatch)


def test_reward_scales_only_pure_lateral(monkeypatch):
    env, t, *_ = fixture(monkeypatch)
    t.stop.zero_()
    t.stop[-1] = True
    t.vel_command_b[:] = torch.tensor([[0, 0.2, 0], [0, -0.2, 0], [0.3, 0.2, 0.1], [0, 0, 0]])
    t.robot.data.root_lin_vel_b.torch.zero_()
    r = env.cfg.rewards.track_lin_vel_xy_exp
    reward = r.func(env, **r.params)
    old = r.func(env, **dict(r.params, lateral_error_scale=1.0))
    assert (reward[:2] < old[:2]).all() and reward[0] == reward[1]
    torch.testing.assert_close(reward[2:], old[2:])


@pytest.mark.parametrize(("swing_phase", "swing_free"), [(0.8, 0), (0.3, 9)])
def test_restart_shock_and_contact_counters(monkeypatch, swing_phase, swing_free):
    _, t, leg, *_ = fixture(monkeypatch)
    t.coverage.start(500)
    counter = leg.motor.reversals
    t.stop.fill_(True)
    t.controller.state.fill_(2)
    t.full_hold.active[0] = True
    leg.process_actions(torch.zeros(4, 12))
    valid = torch.tensor([True, True, True, False])
    contact = torch.zeros(4, 4, dtype=torch.bool)
    contact[:, 1] = True
    counter.contact(contact, valid)
    counter.contact(~contact, valid)
    t.stop.zero_()
    t.controller.state.zero_()
    t.full_hold.active.zero_()
    t.gait.amplitude.fill_(1)
    # FR is off the ground. It is in planned swing only on the second diagonal.
    t.gait.phase.fill_(swing_phase)
    leg.process_actions(torch.zeros(4, 12))
    motor = leg.motor
    motor.last_torque.fill_(22.0)
    motor.applied_effort.fill_(-22.0)
    flip = torch.ones_like(motor.applied_effort, dtype=torch.bool)
    counter.sample_pd(flip, motor, flip.float(), flip.float())
    counter.sample(flip, motor.applied_target)
    ev = counter.counters()
    assert ev["restart_full_count"] == 1 and ev["restart_wheel_count"] == 3
    assert ev["restart_full_jump_sum"] == 44 and ev["restart_wheel_jump_sum"] == 132
    assert ev["reversals_running"] == 48 and ev["reversals_reset"] == 0
    assert ev["reversals_touchdown"] == 27 and ev["reversals_liftoff"] == 9
    assert ev["reversals_swing"] == 24
    assert ev["reversals_swing_free"] == swing_free
    assert ev["exposure_kd_low"] + ev["exposure_kd_high"] == 48
    assert ev["exposure_kp_low"] + ev["exposure_kp_high"] == 48
    counter.clear()
    assert all(float(v) == 0 for v in counter.counters().values())


def test_accel_ramp_brakes_reverses_and_resets():
    x = torch.tensor([[0.8, 0, 0.6], [1.0, 0, 0]])
    shape = CommandShape(x, "accel_ramp")
    for i in range(21):
        y, stop = shape.update(x)
        torch.testing.assert_close(y, x * ((i + 1) / 21))
        assert not stop.any()
    y, _ = shape.update(x / 2)
    torch.testing.assert_close(y, x / 2)
    y, stop = shape.update(-x)
    torch.testing.assert_close(y, -x / 21)
    assert not stop.any()
    shape.reset(torch.tensor([1]))
    y, _ = shape.update(-x)
    torch.testing.assert_close(y[0], -2 * x[0] / 21)
    torch.testing.assert_close(y[1], -x[1] / 21)
    y, stop = shape.update(torch.zeros_like(x))
    assert not y.any() and stop.all()


def test_evaluation_shapes_use_native_capture(capsys):
    from test_stage1_v17 import fixture as make_env

    args = ["--plan", "--task", TASK, "--terrains", "flat", "--profiles", "change_restart", "--repeats", "1"]
    evaluation.main([*args, "--command-shape", "step", "accel_ramp", "--holding-trial", "baseline", "obs", "--compact"])
    metadata = json.loads(capsys.readouterr().out)
    assert metadata["total_cases"] == 4
    for shape in ("step", "accel_ramp"):
        cfg, _ = config(play=True)
        evaluation.configure_evaluation(cfg, make_cases(["flat"], ["change_restart"], 2, 42), 42)
        cfg._v26_trial = shape
        env, term, _ = make_env(walking=True, count=2, cfg=cfg)
        assert isinstance(term.controller, EntryWindow)
        assert term.full_hold.yaw_rms_limit == 0.045
        env.common_step_counter = 200
        term._update_command()
        assert not term.stop.any()
        assert term.command[0, 0].item() == pytest.approx(0.8 if shape == "step" else 0.8 / 21)
        env.common_step_counter = 350
        term._update_command()
        assert term.stop.all()
    with pytest.raises(SystemExit):
        evaluation.main([*args, "--v26-trial", "original"])


def test_launch_script_mock_only(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    path = scripts / "train_stage1_v27.sh"
    shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / path.name, path)
    stub = tmp_path / "uv"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> jobs\nexit "${MOCK_STATUS:-0}"\n')
    stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", MOCK_STATUS="0")
    subprocess.run(["bash", str(path), "walk"], env=env, check=True)
    env["MOCK_STATUS"] = "8"
    assert subprocess.run(["bash", str(path), "walk", "50"], env=env).returncode == 8
    assert subprocess.run(["bash", str(path), "drive"], env=env).returncode == 2
    fresh, short = (tmp_path / "jobs").read_text().splitlines()
    assert TASK in fresh and "--max_iterations 5000" in fresh and "--num_envs 4096" in fresh
    assert "--checkpoint" not in fresh and "--max_iterations 50" in short
