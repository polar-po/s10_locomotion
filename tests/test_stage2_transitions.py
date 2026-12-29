"""Manager order, control hand-off, partial resets and mixed-mode aggregation on CPU."""

from types import SimpleNamespace

import pytest
import test_stage1_v26 as v26
import torch
from test_sensor_metrics import RecordingLogger
from test_stage2_rewards import TASK, config

from isaaclab.managers import ObservationManager

from s10_locomotion.sensor_metrics import SensorMetricsLogger
from s10_locomotion.stage2_report import progress
from s10_locomotion.tasks.locomotion.config.s10.stage2 import curriculum
from s10_locomotion.tasks.locomotion.config.s10.stage2.commands import UnifiedCommand
from s10_locomotion.tasks.locomotion.config.s10.stage2.metrics import ModeReversals
from s10_locomotion.training import v19_training_args

pytestmark = pytest.mark.unit


@pytest.fixture
def batch(monkeypatch):
    monkeypatch.setattr(v26, "config", config)
    env, t, leg, wheel, _ = v26.fixture(monkeypatch)
    assert isinstance(t, UnifiedCommand)
    t.route.zero_()
    t.preparing.zero_()
    t.switches_left.zero_()
    t.scenario.zero_()
    t.mode.reset(slice(None))
    t.gait.reset(slice(None))
    t.disturbance_kind.zero_()
    return env, t, leg, wheel


def advance(t, n=1):
    for _ in range(n):
        t._update_command()


def test_train_args_and_route_allocations():
    assert v19_training_args(["--task", TASK])[2:] == [
        "env.balanced_training=true",
        "env.deceleration_noise_scale=0.05",
    ]
    for flag in (
        "env.stage1_revision=28",
        "env.stage2_revision=1",
        "env.balanced_training=false",
        "agent.initial_v19_checkpoint=x",
    ):
        with pytest.raises(ValueError):
            v19_training_args(["--task", TASK, flag])
    draw = (torch.arange(1000) + 0.5) / 1000
    for phase, expected in ((0, [500, 500, 0, 0, 0]), (1, [350, 350, 125, 125, 50])):
        route = curriculum.sample_routes(draw, (0.35, 0.35, 0.125, 0.125, 0.05), phase)
        assert route.bincount(minlength=5).tolist() == expected


def test_batched_directions_retire_swing_and_do_not_engage_wheel_lock(batch):
    env, t, *_ = batch
    t.set_walk_mode([False, True, False, True])
    t.set_command([0.6, 0, 0.4])
    advance(t, 20)
    assert t.gait_amplitude.tolist() == [0, 1, 0, 1]
    t.gait.phase[1] = 0.20  # one diagonal is in swing
    assert not t.dynamic_gait_reference()[0][1].all()
    t.set_walk_mode([True, False, False, True])
    advance(t)
    assert t.transition_active.tolist() == [True, True, False, False]
    assert 0 < t.gait_amplitude[0] < 0.1 and t.gait_amplitude[1] == 1
    assert t.phase[1] > 0.2
    for _ in range(32):
        advance(t)
        assert not t.stop.any() and (t.controller.state == t.controller.MOVING).all()
        torch.testing.assert_close(t.command, torch.tensor([[0.6, 0, 0.4]]).expand(4, 3))
    assert not t.transition_active.any()
    assert t.gait_amplitude.tolist() == [1, 0, 0, 1]
    assert (t.gait.feasible).all()


def test_speed_outside_overlap_and_sideways_exit(batch):
    _, t, *_ = batch
    t.set_walk_mode([False, True, False, True])
    t.set_command([[1.5, 0, 0], [0, 0.25, 0], [1.5, 0.2, 1.0], [0.6, 0.2, 0.2]])
    advance(t, 30)
    assert t.command[2].tolist() == [1.5, 0, 1.0]
    t.set_walk_mode([True, False, True, False])
    advance(t)
    assert 1 < t.command[0, 0] < 1.5 and not t.gait_amplitude[0]
    assert 0 < t.command[1, 1] < 0.25 and t.command[1, 0] == 0
    for _ in range(44):
        advance(t)
        assert t.command[1, 0] == 0
        if t.gait_amplitude[0] > 0:
            assert t.command[0, 0] <= 1.0
    assert t.stop.tolist() == [False, True, False, False]
    assert t.gait_amplitude.tolist() == [1, 0, 1, 0]
    assert not t.command[1].any()
    torch.testing.assert_close(t.command[3], torch.tensor([0.6, 0, 0.2]))
    torch.testing.assert_close(t.command[2], t.feasible_command(torch.tensor([[1.0, 0.2, 0.8]]))[0])


def test_priority_hold_recovery_and_reset_history(batch):
    env, t, leg, wheel = batch
    obs = ObservationManager(env.cfg.observations, env)
    t.set_command([0.6, 0, 0])
    advance(t)
    obs.compute(update_history=True)
    t.set_walk_mode(True)
    advance(t, 5)
    sample = obs.compute(update_history=True)["policy"].view(4, 5, 71)
    assert (sample[:, -2, 68] == 1).all() and (sample[:, -1, 69] == 1).all()
    t.set_command([0, 0, 0])
    advance(t)
    assert t.stop.all() and t.mode.aborted.all()
    assert (t.controller.state == t.controller.DECELERATION).all()
    advance(t, 45)
    assert not t.gait_amplitude.any() and t.controller.holding.all()
    t.full_hold.active.fill_(True)
    t.full_hold.target.fill_(0.2)
    t.full_hold.pose.copy_(t.robot.data.joint_pos.torch[:, t.leg_ids])
    t.full_hold.wheel_watch.copy_(t.robot.data.joint_pos.torch[:, t.wheel_joint_ids])
    leg.process_actions(torch.zeros(4, 12))
    wheel.process_actions(torch.zeros(4, 4))
    frozen = t.controller.hold.clone()
    t.set_walk_mode(False)
    advance(t)
    assert not t.walk_target.any() and t.walk_requested.all()
    assert t.full_hold.active.all() and t.controller.holding.all()
    torch.testing.assert_close(t.controller.hold, frozen)
    t.set_command([[0.5, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])
    t.robot.data.joint_pos.torch[2, t.wheel_joint_ids] += 0.8
    advance(t, 6)
    assert t.controller.state.tolist() == [0, 2, 3, 2]
    assert not t.walk_requested[0] and not t.full_hold.active[0]
    ids = torch.tensor([0, 2])
    t.route[ids] = 1
    t.next_scenario[ids] = 0
    obs.reset(ids)
    t.reset(ids)
    assert t.walk_target.tolist() == [True, False, True, False]
    assert t.full_hold.active.tolist() == [False, True, False, True]
    assert not t.transition_active.any()
    history = obs.compute(update_history=True)["policy"].view(4, 5, 71)
    assert (history[ids, :, 69] == 1).all()


def test_sampled_same_speed_and_early_stop(batch):
    env, t, *_ = batch
    env.walk_schedule = (env.common_step_counter, 1500, 24)
    t.route[:] = torch.tensor([0, 1, 2, 3])
    t.next_scenario[:] = torch.tensor([0, 0, 1, 0])
    t.reset()
    assert t.walk_requested.tolist() == [False, True, False, True]
    assert t.switches_left.tolist() == [0, 0, 1, 1]
    assert t.shared_speed.tolist() == [False, False, True, True]
    for _ in range(30):
        t._resample_command(torch.arange(4))
        assert (t.requested[[0, 2, 3], 1] == 0).all()
        assert (t.requested[2:, 0].abs() <= 1).all()
    t.set_command([0.6, 0, 0])
    t.switch_in.fill_(1.0)
    advance(t, 48)
    assert t.walk_target.tolist() == [False, True, False, True]
    advance(t, 6)
    assert t.walk_target.tolist() == [False, True, True, False]
    assert t.transition_active.tolist() == [False, False, True, True]
    t.command_counter.fill_(1)
    t._resample_command(torch.arange(4))
    advance(t)
    assert t.stop.tolist() == [False, False, True, False]
    assert t.mode.aborted[2] and t.transition_active[3]


def test_terrain_tracks_each_policy_and_next_spawn(monkeypatch, batch):
    env, t, *_ = batch
    terr = env.scene.terrain
    terr.terrain_levels[:] = torch.tensor([2, 4, 1, 5])
    terr.terrain_origins[:, :, 0] = torch.arange(10)[:, None]

    def update(ids, up, down):
        terr.terrain_levels[ids] += up.long() - down.long()

    terr.update_env_origins = update
    t.route[:] = torch.tensor([0, 1, 2, 0])
    t.mode_levels[:] = torch.tensor([[2, 1], [2, 4], [1, 7], [5, 3]])
    t.distance_along_command.fill_(12)
    t.commanded_distance.fill_(12)
    env.termination_manager.terminated[1] = True
    monkeypatch.setattr(curriculum, "sample_routes", lambda *_: torch.tensor([2, 0, 1]))
    curriculum.mode_terrain_levels(env, torch.tensor([0, 1, 2]))
    assert t.mode_levels.tolist() == [[3, 1], [2, 3], [1, 7], [5, 3]]
    assert terr.terrain_levels.tolist() == [1, 2, 7, 5]
    assert terr.env_origins[:3, 0].tolist() == [1, 2, 7]
    env.episode_length_buf.zero_()
    t.mode_levels[:, 0].fill_(6)
    curriculum.mode_terrain_levels(env, torch.tensor([0, 1, 2]))
    assert t.mode_levels[:, 0].tolist() == [6, 6, 6, 6]


def test_counters_and_report_do_not_mix_transitions_and_pure_modes(batch):
    env, t, leg, wheel = batch
    assert isinstance(leg.motor.reversals, ModeReversals)
    t.coverage.start(400)
    t.set_command([0.6, 0, 0])
    t.set_walk_mode([False, True, False, True])
    advance(t, 25)
    t.set_walk_mode([True, False, False, True])
    t._update_command()
    assert t.mode_stats.pending.tolist() == [True, True, False, False]
    leg.process_actions(torch.zeros(4, 12))
    wheel.process_actions(torch.zeros(4, 4))
    rev = leg.motor.reversals
    rev.pending[:, 0] = torch.tensor([1, 2, 3, 4])
    rev.samples.fill_(4)
    env.episode_length_buf[:] = 20
    t._update_metrics()
    t._update_command()
    t.mode_stats.reset(torch.tensor([1]), torch.tensor([0, 1, 0, 0], dtype=torch.bool), env.episode_length_buf > 0)
    advance(t, 30)
    t._update_metrics()
    assert t.mode_stats.transitions[0, 1] == 1 and t.mode_stats.transitions[1, 4] == 1
    wrapped = RecordingLogger()
    logger = SensorMetricsLogger(wrapped, t.diagnostics)
    logger.ppo = SimpleNamespace(update_stats={"Stage2/PPO/Walk/actor_rows": 3.0})
    logger.coverage = t.coverage
    logger.log(it=499)
    logger.flush_diagnostics()
    rows = {key: [(it, float(value), 0.0)] for key, value, it in wrapped.rows}
    assert rows["Stage2/PPO/Walk/actor_rows"][0][1] == 3
    assert rows["Stage2/DriveToWalk/flips"][0][1] == 1
    assert rows["Stage2/WalkToDrive/flips"][0][1] == 2
    assert rows["Stage2/Drive/flips"][0][1] == 3
    assert rows["Stage2/Walk/flips"][0][1] == 4
    assert not any(k.startswith("V28/") for k in rows)
    assert "DriveToWalk" in "\n".join(progress(rows))


def test_drive_rejects_only_sideways_without_ghost_transition_or_stale_origin(batch):
    _, t, *_ = batch
    t.scenario.fill_(1)
    t.coverage.start(1000)
    t.set_walk_mode(True)
    t.set_command([0, 0.05, 0])
    advance(t, 20)
    t.set_walk_mode(False)
    advance(t)
    assert t.stop.all() and t.mode.aborted.all() and not t.mode_stats.pending.any()
    assert t.mode_stats.transitions[1, 3] == 4
    assert (t.mode_stats.origin == 4).all()
    t.switches_left.fill_(1)
    t.switch_in.fill_(1.0)
    advance(t, 4)
    assert (t.switch_in == 1).all()
    t.set_command([0.6, 0, 0])
    advance(t, 2)
    t.set_command([0, 0, 0])
    advance(t)
    assert (t.mode_stats.origin == 0).all()


def test_zero_crossing_in_shaped_evaluation_is_not_a_stop(batch):
    _, t, *_ = batch
    t.set_walk_mode([False, True, False, True])
    t.set_command([0.5, 0, 0])
    advance(t, 20)
    t.vel_command_b.zero_()
    t.stop.zero_()
    t._advance_sensor_control()
    assert not t.stop.any()
    assert t.gait_amplitude.tolist() == [0, 1, 0, 1]
    assert (t.controller.state == t.controller.MOVING).all()


def test_slope_stop_preempts_only_unscheduled_handoff(batch):
    env, t, *_ = batch
    env.walk_schedule = (env.common_step_counter, 3100, 24)
    assert curriculum.schedule(env) == (1.0, True)
    t.scenario.fill_(1)
    t.command_counter.fill_(1)
    t.set_command([0.7, 0, 0])
    advance(t, 2)
    t.stop_during_switch[:] = torch.tensor([True, False, True, False])
    t.switches_left.fill_(1)
    t.switch_in.fill_(2)
    t.time_left.fill_(5)
    reached = torch.tensor([True, True, False, False])
    t._surface_stop(reached)
    assert t.time_left.tolist() == pytest.approx([0.16, 0, 5, 5])
    t.time_left.sub_(env.step_dt)
    t._resample_command(torch.tensor([1]))
    advance(t)
    assert t.transition_active.tolist() == [True, False, False, False]
    assert t.stop.tolist() == [False, True, False, False]
    t._surface_stop(reached)
    assert t.time_left[0].item() == pytest.approx(0.14)
    advance(t, 6)
    t._resample_command(torch.tensor([0]))
    advance(t)
    assert t.mode.aborted[0] and t.stop[0]


def test_moving_walk_to_drive_never_draws_pure_lateral_command(batch):
    _, t, *_ = batch
    t.scenario.zero_()
    t.walk_target.fill_(True)
    t.shared_speed.zero_()
    t.switches_left[:] = torch.tensor([1, 0, 1, 0])
    t.switch_at_rest[:] = torch.tensor([False, False, True, False])
    t.walk_cdf[:] = torch.tensor([0.0, 1.0, 1.0, 1.0])
    t._resample_command(torch.arange(4))
    assert (t.requested[:, 1].abs() > 0).all()
    assert (t.requested[:, 0] != 0).tolist() == [True, False, False, False]


def test_condensed_training_report_separates_legacy_and_unified_events():
    from s10_locomotion.experiment_reports import _summary

    data = {
        f"Stage2/{tag}": [(0, v, 0.0), (500, v, 0.0)]
        for tag, v in (
            ("Events/recovery", 1),
            ("PPO/Walk/actor_rows", 1),
            ("PPO/Walk/critic_rows", 2),
            ("PPO/Walk/full_rows", 1),
            ("DriveToWalk/starts", 1),
            ("Walk/frames", 45),
        )
    }
    metadata = dict(
        experiment="s10_stage2_v1_unified",
        task=TASK,
        run="fixture",
        stage2_revision=1,
        seed=42,
        status="test",
        status_evidence="synthetic",
    )
    coverage = ["## V28 지지면별 학습 경험", "주행 전용"]
    text = _summary(metadata, dict(final_iteration=500, metrics={}), [], data, coverage)
    assert "## Stage2 지지면별 학습 경험" in text and "이동 전용" in text
    assert "500–500 | DriveToWalk" in text and "Walk | 1 / 2 / 1" in text


def test_short_validation_schedule_override():
    from isaaclab_tasks.utils import resolve_task_config

    args = v19_training_args(["--task", TASK, "env.mode_schedule=[0,1,2]"])
    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=tuple(args[2:]))
    cfg.validate()
    assert tuple(cfg.mode_schedule) == (0, 1, 2) and agent.max_iterations == 5000
