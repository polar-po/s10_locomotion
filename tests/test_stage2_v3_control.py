"""Joint control, stop semantics and mode changes with real managers and synthetic CPU sensors."""

import pytest
import test_stage1_v26 as v26
import torch
from test_stage1_v21 import motor_step
from test_stage2_transitions import advance

from isaaclab.managers import ObservationManager

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.tasks.locomotion.config.s10.stage1.full_holding import holding_mapping
from s10_locomotion.tasks.locomotion.config.s10.stage2.metrics import ModeReversals
from s10_locomotion.tasks.locomotion.config.s10.stage2.stable_holding import StableHolding
from s10_locomotion.training import v19_training_args

pytestmark = pytest.mark.unit
TASK = "Research-S10-Stage2V3-Unified"


def config(kind="Walk"):
    return resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=tuple(v19_training_args(["--task", TASK])[2:]))


@pytest.fixture
def batch(monkeypatch):
    monkeypatch.setattr(v26, "config", config)
    env, t, leg, wheel, agent = v26.fixture(monkeypatch)
    assert isinstance(t.full_hold, StableHolding)
    assert isinstance(leg.motor.reversals, ModeReversals)
    assert agent.experiment_name == "s10_stage2_v3_unified"
    t.mode.reset(slice(None))
    t.gait.reset(slice(None))
    t.route.zero_()
    t.requested.zero_()
    t.preparing.zero_()
    t.scenario.zero_()
    t.switches_left.zero_()
    t.disturbance_kind.zero_()
    return env, t, leg, wheel


def test_mode_changes_while_accelerating_and_stopping(batch):
    _, t, _, _ = batch
    t.set_command([1.5, 0, 0])
    advance(t)
    torch.testing.assert_close(t.command[:, 0], torch.full((4,), 1.5 / 21))
    advance(t, 20)
    assert (t.command[:, 0] == 1.5).all()
    t.set_command([[-1.5, 0, 0], [0.3, 0, 0], [0, 0, 0.1], [0, 0, 0]])
    advance(t)
    torch.testing.assert_close(t.command[:, 0], torch.tensor([-1.5 / 21, 0.3, 0, 0]))
    assert t.stop.tolist() == [False, False, False, True]
    assert 0 < t.command[2, 2] < 0.10
    advance(t, 20)
    t.set_walk_mode(True)
    advance(t)
    assert t.mode.entered.tolist() == [True, True, True, False]
    assert -1.5 < t.command[0, 0] < -1.0
    t.set_command([0.01, 0.01, 0.01])
    advance(t)
    assert not t.command.any() and t.stop.all()
    assert not t.transition_active.any()
    assert not t.v3_command_filter.value.any()


def test_lateral_retirement_and_partial_reset(batch):
    _, t, _, _ = batch
    t.set_walk_mode([True, False, True, False])
    t.set_command([[0, 0.25, 0], [0, 0.25, 0], [0.8, 0, 0], [1.5, 0, 0]])
    advance(t, 28)
    assert t.stop.tolist() == [False, True, False, False]
    t.set_walk_mode(False)
    advance(t)
    assert 0 < t.command[0, 1] < 0.25
    advance(t, 40)
    assert t.stop.tolist() == [True, True, False, False]
    assert not t.gait_amplitude.any()
    ids = torch.tensor([1, 2])
    t.next_scenario[ids] = 0
    t.reset(ids)
    assert not t.v3_command_filter.value[ids].any()
    assert (t.command[ids, 0].abs() <= 1.5 / 21).all()
    assert t.v3_command_filter.value[3, 0] == 1.5
    assert t.command[3, 0] == 1.5


def settle(t, leg):
    t.controller.state.fill_(t.controller.HOLDING)
    t.controller.hold.zero_()
    for _ in range(70):
        leg.process_actions(torch.zeros(4, 12))
        motor_step(leg.motor, leg.processed_actions.flip(1))
        advance(t)
    assert t.full_hold.active.all() and t.full_hold.first_stable_valid.all()


def test_stable_legs_actor_feedback_and_mode_queue(batch):
    env, t, leg, wheel = batch
    obs = ObservationManager(env.cfg.observations, env)
    settle(t, leg)
    t.set_walk_mode(True)
    advance(t)
    assert not t.walk_requested.any() and t.walk_target.all()
    before = leg.applied_target.clone()
    leg.process_actions(torch.full((4, 12), 0.25))
    wheel.process_actions(torch.ones(4, 4))
    motor_step(leg.motor, leg.processed_actions.flip(1))
    assert (leg.applied_target != before).all()
    assert not leg.held.any() and not leg.motor.frozen.any() and wheel.held.all()
    assert not wheel.raw_actions.any()
    torch.testing.assert_close(env.cfg.observations.policy.actions.func(env)[:, :12], leg.raw_actions)
    t.requested[0, 0] = 0.8
    d = t.robot.data.joint_pos.torch
    d[2, t.wheel_joint_ids] += 0.8
    d[3, t.leg_ids[0]] += 0.07
    advance(t, 6)
    assert t.controller.state.tolist() == [0, 2, 3, 2]
    assert t.full_hold.active.tolist() == [False, True, False, False]
    assert t.walk_requested.tolist() == [True, False, False, False]
    expected = torch.tensor([[1.0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]])
    torch.testing.assert_close(holding_mapping(env), expected)
    samples = obs.compute(update_history=True)
    torch.testing.assert_close(samples["policy"].view(4, 5, 71)[:, -1, 57:60], expected)
    index = obs.active_terms["critic"].index("wheel_mapping")
    start = sum(dim[0] for dim in obs.group_obs_term_dim["critic"][:index])
    torch.testing.assert_close(samples["critic"][:, start : start + 3], expected)
    assert t.full_hold.first_stable_valid.tolist() == [False, True, False, True]


def test_anchor_survives_readjustment_but_not_restart_or_reset(batch):
    env, t, leg, _ = batch
    settle(t, leg)
    h = t.full_hold
    anchor = h.first_stable_pose.clone()
    cost = env.cfg.rewards.hold_leg_motion
    q = t.robot.data.joint_pos.torch
    q[1, t.leg_ids[0]] += 0.02
    q[2, t.leg_ids[0]] += 0.06
    values = cost.func(env, **cost.params)
    assert values[0] == values[1] == 0 and 0 < values[2] <= 0.5
    advance(t, 6)
    assert h.released[2] or not h.active[2]
    advance(t, 70)
    assert h.active[2]
    torch.testing.assert_close(h.first_stable_pose, anchor)
    assert h.pose[2, 0] != h.first_stable_pose[2, 0]
    assert cost.func(env, **cost.params)[2] > 0
    t.requested[2, 0] = 0.3
    advance(t)
    assert not h.first_stable_valid[2] and cost.func(env, **cost.params)[2] == 0
    t.reset(torch.tensor([1]))
    assert h.first_stable_valid.tolist() == [True, False, False, True]


@pytest.mark.parametrize("key, value", [("pose_weight", -1), ("pose_scale_rad", 0), ("pose_deadband_rad", 1.0)])
def test_bad_pose_parameters(key, value):
    cfg, _ = config()
    cfg.rewards.hold_leg_motion.params[key] = value
    with pytest.raises(ValueError):
        cfg.validate()


def test_mode_projection_cannot_release_a_hidden_acceleration(batch):
    _, t, *_ = batch
    t.set_walk_mode([False, True, True, True])
    t.set_command([[1.5, 0, 0], [1.0, 0, 0], [0.3, 0, 0], [0, 0, 0]])
    advance(t, 30)
    t.set_walk_mode([True, False, False, False])
    t.set_command([[-1.0, 0, 0], [1.5, 0, 0], [1.5, 0, 0], [0, 0, 0]])
    history = []
    for _ in range(60):
        advance(t)
        history.append(t.command[:, 0].clone())
    x = torch.stack(history)
    negative = x[:, 0][x[:, 0] < 0]
    assert negative[0].item() == pytest.approx(-1 / 21)
    assert x[:, 1:3].diff(dim=0).amax() <= 1.5 / 21 + 1e-6
    torch.testing.assert_close(x[-1], torch.tensor([-1.0, 1.5, 1.5, 0.0]))


def test_stable_summary_separates_motor_and_posture_samples(batch):
    from s10_locomotion.experiment_reports import _v19_progress
    from s10_locomotion.sensor_measurements import sample_snapshot
    from s10_locomotion.stage2_report import progress

    env, t, leg, _ = batch
    settle(t, leg)
    snapshot = sample_snapshot(t)
    snapshot["joint_velocity"].fill_(0.2)
    snapshot["torque"].fill_(5.0)
    snapshot["leg_position_rad"][0, 0] += 0.08
    t.full_hold.active[0] = False
    t.mode_stats.sample(t, snapshot, torch.tensor([True, True, True, False]))
    counters = t.mode_stats.stable
    assert counters[0] == 2 and counters[5] == 3 and counters[7] == 1
    values = {k.removeprefix("unified/"): v.item() for k, v in t.coverage.live.items() if "unified/Stable" in k}
    values.update(
        {
            "Events/recovery": 0,
            "PPO/Drive/actor_rows": 12,
            "PPO/Drive/critic_rows": 12,
            "PPO/Drive/stable_actor_rows": 8,
            "PPO/Gradient/surrogate_norm": 1.5,
            "PPO/Gradient/smooth_norm": 0.1,
            "PPO/Gradient/cosine": -0.2,
        }
    )
    lines = progress({"Stage2/" + k: [(0, v, 0)] for k, v in values.items()}, 3)
    report = "\n".join(lines)
    assert "Stage2 V3" in report and "12 / 12 / 8" in report
    assert "2 / 3 | 0.200 | 5.000" in report and "| 1 / 1 | 1.5 | 0.1 | -0.2 |" in report
    shared = "\n".join(_v19_progress({"V28/Events/recovery": [(0, 0.0, 0)]}, stable=True))
    assert "다리까지 고정" not in shared and "Critic과 GAE에만" not in shared
