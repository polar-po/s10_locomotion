"""CPU tensors and synthetic inputs. No trained policy or scene is loaded."""

import inspect
import math
from types import SimpleNamespace

import pytest
import test_stage1_v25 as v25
import test_stage1_v26 as v26
import test_stage1_v27 as v27
import torch
from test_sensor_metrics import RecordingLogger

from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils.types import ArticulationActions

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.baseline_runner import control_contract
from s10_locomotion.drive_diagnostics import WalkReversals
from s10_locomotion.sensor_measurements import sample_snapshot
from s10_locomotion.sensor_metrics import SensorMetrics, SensorMetricsLogger
from s10_locomotion.tasks.locomotion.config.s10.events import SynchronizedActuatorGains
from s10_locomotion.training import v19_training_args

pytestmark = pytest.mark.unit
TASK = "Research-S10-Stage1V28-Walk"


def config(kind="Walk"):
    assert kind == "Walk"
    args = tuple(v19_training_args(["--task", TASK])[2:])
    return resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=args)


def fixture(monkeypatch):
    monkeypatch.setattr(v26, "config", config)
    return v26.fixture(monkeypatch)


def test_only_intended_contract_differences():
    old, _ = v27.config()
    cfg, _ = config()
    # Both validations install the balanced spawn event before comparing them.
    old.validate()
    cfg.validate()
    expected = control_contract(old)
    expected.update(revision=28, fixed_leg_kd=1.5)
    actual = control_contract(cfg)
    posture = expected["rewards"]["posture"]
    posture["func"] = actual["rewards"]["posture"]["func"]
    posture["params"].update(knee_onset_rad=math.radians(25), knee_cost_per_leg=0.25)
    assert expected == actual
    assert old.events.to_dict() == cfg.events.to_dict()
    assert old.scene.terrain.to_dict() == cfg.scene.terrain.to_dict()
    r = cfg.rewards.posture
    assert set(list(inspect.signature(r.func).parameters)[1:]) == set(r.params)
    r.params["knee_onset_rad"] = 0
    with pytest.raises(ValueError, match="V28"):
        cfg.validate_config()
    cfg.fixed_leg_kd = 1.8
    with pytest.raises(ValueError, match="V28"):
        cfg.validate_control_contract()


def test_posture_preserves_stop_and_penalizes_only_extension(monkeypatch):
    env, term, *_ = fixture(monkeypatch)
    old = v27.config()[0].rewards.posture
    new = env.cfg.rewards.posture
    knees = term.leg_ids[2::3]
    q = term.robot.data.joint_pos.torch
    sign = torch.tensor([1.0, 1.0, -1.0, -1.0])

    def extra():
        return new.func(env, **new.params) - old.func(env, **old.params)

    term.stop.zero_()
    term.controller.state.fill_(term.controller.MOVING)
    q[:, knees] = sign * math.radians(25)
    assert extra().eq(0).all()
    # Each row tests a different leg, including the opposite rear sign.
    for angle, cost in ((60, 0.0), (20, 0.01), (15, 0.04), (0, 0.25), (-10, 0.25)):
        q[torch.arange(4), knees] = sign * math.radians(angle)
        torch.testing.assert_close(extra(), torch.full((4,), cost))
    q[:, knees] = 0
    torch.testing.assert_close(extra(), torch.ones(4))
    term.stop.fill_(True)
    term.controller.state[:] = torch.tensor([1, 2, 2, 3])
    term.full_hold.active[2] = True
    assert extra().eq(0).all()
    assert new.func(env, **new.params)[2] == 0


@pytest.mark.parametrize("delay", [0, 1, 5])
def test_pd_after_gain_event_and_partial_reset(monkeypatch, delay):
    leg, zero, tick = v27._leg_writes(monkeypatch, delay, make=fixture)
    motor = leg.motor
    assert isinstance(motor.reversals, WalkReversals)
    env = leg._env
    robot = env.scene["robot"]
    robot.device = "cpu"
    robot.data.joint_stiffness = SimpleNamespace(torch=torch.zeros(4, 16))
    robot.data.joint_damping = SimpleNamespace(torch=torch.zeros(4, 16))
    wheel = robot.actuators["wheel"]
    wheel_kd = wheel.random_damping.clone()
    params = dict(
        asset_cfg=SceneEntityCfg("robot", joint_ids=motor.joint_indices),
        stiffness_distribution_params=(0.85, 0.85),
        damping_distribution_params=(1.15, 1.15),
        operation="scale",
    )
    event = SynchronizedActuatorGains(EventTermCfg(func=SynchronizedActuatorGains, mode="reset", params=params), env)
    motor.reset(None)
    leg.reset()
    assert motor.random_damping.eq(1.5).all()
    before = motor.random_stiffness.clone()
    ids = torch.tensor([1, 3])
    motor.reset(ids)
    kp = motor.random_stiffness.clone()
    kd = motor.random_damping.clone()
    event(env, ids, **params)
    torch.testing.assert_close(motor.random_damping[ids], kd[ids] * 1.15)
    expected = kp.clone()
    expected[ids] *= 0.85
    unchanged = {k: getattr(motor, k).clone() for k in ("pos_bias", "motor_strength", "t_n_vel")}
    leg.reset(ids)
    assert motor.random_damping.eq(1.5).all()
    assert motor.positions_delay_buffer.time_lags.eq(delay).all()
    assert all(torch.equal(getattr(motor, k), v) for k, v in unchanged.items())
    torch.testing.assert_close(motor.random_stiffness, expected)
    torch.testing.assert_close(motor.random_stiffness[[0, 2]], before[[0, 2]])
    # Simulate an external gain write after reset, before the first policy boundary.
    motor.random_damping.fill_(1.8)
    leg.process_actions(zero)
    tick(0.0)
    assert motor.random_damping.eq(1.5).all() and torch.equal(wheel.random_damping, wheel_kd)
    torch.testing.assert_close(motor.random_stiffness, expected)
    # Cancel the bias and isolate the actual D contribution before strength and saturation.
    for _ in range(4):
        action = ArticulationActions(joint_positions=zero, joint_velocities=zero, joint_efforts=zero)
        motor.compute(action, -motor.pos_bias, torch.full_like(zero, 2.0))
        torch.testing.assert_close(motor.computed_effort, torch.full_like(zero, -3.0))
    # The frozen-checkpoint stress comparison can restore both original draws.
    leg.fixed_leg_kd = None
    motor.reset(ids)
    event(env, ids, **params)
    randomized = motor.random_damping.clone()
    leg.reset(ids)
    leg.process_actions(zero)
    assert not randomized[ids].eq(1.5).all()
    torch.testing.assert_close(motor.random_damping, randomized)


def test_move_diagnostics_follow_posture_mask(monkeypatch):
    env, t, leg, _, _ = fixture(monkeypatch)
    t.coverage.start(500)
    t.stop[:] = torch.tensor([False, False, True, False])
    t.controller.state[:] = torch.tensor([0, 0, 2, 0])
    t.vel_command_b[0, 0] = 0.8
    t.vel_command_b[1, 1] = 0.2
    knees = t.leg_ids[2::3]
    t.robot.data.joint_pos.torch[:, knees] = torch.tensor([[0.0, 1, -1, -1], [1, 1, 0, -1], [0] * 4, [0] * 4])
    leg.process_actions(torch.zeros(4, 12))
    t.coverage.sample(t, sample_snapshot(t), torch.tensor([True, True, True, False]))
    events = t.coverage.iteration_events()
    assert events["knee_move_frames"] == 2
    assert [events["knee_below_" + name] for name in ("fl", "fr", "hl", "hr")] == [1, 0, 1, 0]
    assert events["knee_extra_sum"] == pytest.approx(0.5)
    assert t.coverage.iteration_events()["knee_extra_sum"] == 0
    t.coverage.start(500)
    assert t.coverage.iteration_events()["knee_move_frames"] == 0


def test_synthetic_mask_symmetry_and_resume(monkeypatch, tmp_path):
    monkeypatch.setattr(v25, "config", config)
    v25.test_ppo(monkeypatch, "Walk", tmp_path)


def test_extension_stats_are_pooled_and_flushed():
    metrics = SensorMetrics(torch.zeros(1, 4))
    metrics.revision, metrics.full_detail = 28, True
    wrapped = RecordingLogger()
    logger = SensorMetricsLogger(wrapped, metrics)
    counts = dict(knee_move_frames=4, knee_below_hl=1, knee_extra_sum=0.25)
    logger.coverage = SimpleNamespace(enabled=True, iteration_events=counts.copy)
    for it in range(26):
        logger.log(it=it)
    logger.flush_diagnostics()
    for name, value in counts.items():
        rows = [(it, v) for k, v, it in wrapped.rows if k == "V28/Events/" + name]
        assert rows == [(24, 25 * value), (25, value)]
