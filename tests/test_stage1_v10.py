"""v10 명령 전환·승급·체크포인트 계약 검사. 물리·학습 실행은 하지 않습니다."""

import argparse
import copy
import inspect
import math
from types import SimpleNamespace

import pytest
import torch
from test_stage1 import fake_env
from test_stage1_v8 import passing_summary

from isaaclab.app import add_launcher_args
from isaaclab.app.sim_launcher import validate_launch

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.evaluation import configure_evaluation
from s10_locomotion.stage1_gate import assess_capability_gate, gate_cases, validate_gate_report
from s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum import (
    ProgressiveVelocityCommand,
    progressive_curriculum,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v9 import (
    S10Stage1DriveV9TeacherEnvCfg,
    S10Stage1WalkV9TeacherEnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v10 import (
    S10Stage1DriveV10TeacherEnvCfg,
    S10Stage1WalkV10TeacherEnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import adaptive_support_state
from s10_locomotion.training import curriculum_state, restore_progress, validate_curriculum_state


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture(walking=False, count=32):
    env, _ = fake_env(walking, count=count, advanced=True, improved=True)
    env.cfg = S10Stage1WalkV10TeacherEnvCfg() if walking else S10Stage1DriveV10TeacherEnvCfg()
    terrain = env.scene.terrain
    terrain.cfg = env.cfg.scene.terrain
    terrain.terrain_types = torch.zeros(count, dtype=torch.long)
    terrain.terrain_origins = torch.zeros(10, 4, 3)
    terrain.env_origins = env.scene.env_origins
    term = ProgressiveVelocityCommand(env.cfg.commands.base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: term, get_command=lambda _: term.command)
    env.episode_length_buf.zero_()
    progressive_curriculum(env, None)
    term.reset()
    return env, term


def task_id(term, group="forward", terrain=0, level=0, linear_bin=2):
    return next(
        i
        for i, task in enumerate(term.sampler.tasks)
        if task.group == group and task.terrain == terrain and task.level == level and task.linear_bin == linear_bin
    )


def set_profile(term, stage, speed=None, terrain=0, level=0):
    term.sampler.speed_stage.fill_(stage if speed is None else speed)
    term.sampler.transition_stage.fill_(stage)
    chosen = task_id(term, terrain=terrain, level=level)
    term.task_ids.fill_(chosen)
    group = term.sampler.group_ids[chosen]
    term.assigned_stages[:, 0] = term.sampler.speed_stage[group]
    term.assigned_stages[:, 1] = term.sampler.terrain_stage[group]
    term._resample_command(slice(None))
    return chosen


@pytest.mark.parametrize("walking", (False, True))
@pytest.mark.parametrize("student", (False, True))
def test_v10_registered_and_launcher_valid_without_simulation(walking, student):
    old = S10Stage1DriveV9TeacherEnvCfg().to_dict()
    name = f"Research-S10-Stage1V10-{'Walk' if walking else 'Drive'}-{'Student' if student else 'Teacher'}"
    cfg, runner = resolve_task_config(name, "rsl_rl_cfg_entry_point", overrides=())
    cfg.validate()
    assert cfg.stage1_revision == 10
    assert cfg.episode_length_s == 20
    assert cfg.episode_length_s / (cfg.decimation * cfg.sim.dt) == 1000
    assert cfg.commands.base_velocity.class_type is ProgressiveVelocityCommand
    assert cfg.commands.base_velocity.motion_end_s == 18
    assert cfg.commands.base_velocity.first_hold_range == (6, 7)
    assert cfg.commands.base_velocity.changes_per_stage == (0, 1, 1, 2, 3)
    assert "v10" in runner.experiment_name
    assert runner.num_steps_per_env == 24
    assert cfg.observations.policy.history_length == (10 if student else None)
    assert cfg.scene.robot.actuators["wheel"].damping == 0.8
    previous_rewards = (S10Stage1WalkV9TeacherEnvCfg() if walking else S10Stage1DriveV9TeacherEnvCfg()).rewards
    for key, reward in vars(cfg.rewards).items():
        if reward is not None:
            assert reward.weight == getattr(previous_rewards, key).weight
            function = reward.func.__call__ if inspect.isclass(reward.func) else reward.func
            args = (None, None) if inspect.isclass(reward.func) else (None,)
            inspect.signature(function).bind(*args, **reward.params)
            if key in {"standing_quality", "stop_motion"}:
                assert reward.func is not getattr(previous_rewards, key).func
                assert not reward.params
            else:
                assert reward.func is getattr(previous_rewards, key).func
                assert reward.params == getattr(previous_rewards, key).params
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    scan, kit_sources = validate_launch(cfg, parser.parse_args(["--viz", "none"]))
    assert not kit_sources and not scan.has_ovphysx_physics and not scan.has_kit_physics
    assert old == S10Stage1DriveV9TeacherEnvCfg().to_dict()


@pytest.mark.parametrize("walking", (False, True))
def test_initial_sampling_keeps_curriculum_ranges_and_terrain_probabilities(walking):
    _, term = fixture(walking, count=512)
    assert term.assigned_transition_stage.eq(0).all()
    probabilities = term.sampler.probabilities()
    assert probabilities.sum() == pytest.approx(1)
    for terrain, expected in enumerate(term.cfg.capability["initial_terrain_weights"]):
        assert probabilities[term.table_terrain == terrain].sum() == pytest.approx(expected)
    assert (term.sequence_targets.abs() <= term.initial[:, 1].abs() + 1e-6).all()
    assert term.sequence_planned.sum(1).min() > 400


@pytest.mark.parametrize("stage,changes", ((0, 0), (1, 1), (2, 1), (3, 2), (4, 3)))
def test_stage_specific_command_changes_and_minimum_hold(stage, changes):
    env, term = fixture(count=64)
    set_profile(term, stage)
    active = term.sequence_planned > 0
    assert active.sum(1).eq(2 if stage == 0 else changes + 1).all()
    assert (term.sequence_ends - term.sequence_starts)[active].min() > 3
    assert term.sequence_ends.amax(1).eq(18).all()
    if stage == 0:
        torch.testing.assert_close(term.sequence_targets[:, 0], term.sequence_targets[:, 1])
        assert (term.sequence_starts[:, 1] - term.sequence_ends[:, 0]).min() >= 1
    else:
        delta = (term.sequence_targets[:, 1:] - term.sequence_targets[:, :-1]).abs().amax(2)
        assert delta[active[:, 1:]].gt(0).all()
        if stage == 1:
            assert term.sequence_targets[:, :, 1:].eq(0).all()
            assert term.sequence_crossed.eq(False).all()
        else:
            assert term.sequence_crossed.all()
    for seconds in (0, 19):
        env.episode_length_buf.fill_(int(seconds / env.step_dt))
        for _ in range(20):
            term._update_command()
        assert term.command.eq(0).all()


def test_unmastered_turn_is_not_unlocked_by_forward_mastery():
    _, term = fixture(count=128)
    forward = task_id(term)
    group = term.sampler.group_ids[forward]
    term.sampler.speed_stage[group] = 4
    term.sampler.transition_stage[group] = 4
    term.task_ids.fill_(forward)
    term._resample_command(None)
    assert not term.sequence_crossed.any()
    assert term.sequence_targets[:, :, 1:].eq(0).all()


def test_cross_command_respects_the_other_groups_current_terrain_limit():
    _, term = fixture(count=64)
    term.sampler.speed_stage.fill_(4)
    term.sampler.transition_stage.fill_(4)
    forward = task_id(term, terrain=2, level=2)
    group = term.sampler.group_ids[forward]
    term.sampler.terrain_stage[group] = 1
    term.task_ids.fill_(forward)
    term._resample_command(None)
    assert not term.sequence_crossed.any()
    assert term.table_terrain[term.sequence_tasks].eq(2).all()
    assert term.table_level[term.sequence_tasks].eq(2).all()


def test_stop_task_stays_a_stop_task_even_after_speed_mastery():
    _, term = fixture(count=16)
    term.sampler.speed_stage.fill_(4)
    term.sampler.transition_stage.fill_(4)
    term.task_ids.fill_(task_id(term, group="stop", linear_bin=0))
    term._resample_command(None)
    assert term.sequence_targets.eq(0).all()
    assert term.assigned_transition_stage.eq(0).all()
    assert (term.sequence_planned > 0).sum(1).eq(1).all()


def update_transitions(term, assigned, tracking=1.0, survived=True, crossed=False):
    task = task_id(term)
    group = term.sampler.group_ids[task]
    count = term.cfg.transitions["minimum_episodes"]
    stages = torch.stack((term.sampler.speed_stage[group], term.sampler.terrain_stage[group])).repeat(count, 1)
    term.sampler.update_transitions(
        torch.full((count,), task),
        torch.full((count,), tracking),
        torch.full((count,), survived),
        torch.ones(count),
        stages,
        torch.full((count,), assigned),
        torch.full((count,), crossed),
    )
    return group


def test_transition_progress_requires_own_performance_and_speed_cap_and_regresses():
    _, term = fixture()
    group = update_transitions(term, 0)
    assert term.sampler.transition_stage[group] == 0
    term.sampler.speed_stage[group] = 4
    update_transitions(term, 0)
    assert term.sampler.transition_stage[group] == 1
    update_transitions(term, 1, tracking=0)
    assert term.sampler.transition_stage[group] == 1
    update_transitions(term, 1)
    assert term.sampler.transition_stage[group] == 2
    update_transitions(term, 2)
    assert term.sampler.transition_stage[group] == 2  # 상대 부재로 전환하지 않은 표본
    assert term.sampler.transition_windows[group].eq(0).all()
    update_transitions(term, 2, crossed=True)
    assert term.sampler.transition_stage[group] == 3
    update_transitions(term, 3, tracking=0, survived=False)
    update_transitions(term, 3, tracking=0, survived=False)
    assert term.sampler.transition_stage[group] == 2
    update_transitions(term, 1, crossed=True)  # 이전 전환 단계에서 출발한 에피소드
    assert term.sampler.transition_stage[group] == 2


def test_transition_state_roundtrip_and_incompatible_versions_are_rejected():
    env, term = fixture()
    set_profile(term, 3)
    state = curriculum_state(env)
    validate_curriculum_state(env, state)
    term.sampler.validate_state_dict(state["task_sampler"])
    term.sampler.transition_stage.zero_()
    term.sampler.load_state_dict(state["task_sampler"])
    assert term.sampler.transition_stage.eq(3).all()
    restore_progress(env, state)
    wrong = copy.deepcopy(state)
    wrong["revision"] = 9
    with pytest.raises(ValueError):
        validate_curriculum_state(env, wrong)
    wrong = copy.deepcopy(state)
    wrong["task_sampler"]["transition_stage"][0] = 5
    with pytest.raises(ValueError):
        restore_progress(env, wrong)


def test_later_easy_segment_cannot_hide_bad_primary_or_bad_transition_segment():
    env, term = fixture(count=1)
    set_profile(term, 2)
    env.episode_length_buf.fill_(1000)
    term.cfg.curriculum_enabled = False
    term.sequence_scores["task_tracking_steps"][:] = term.sequence_planned
    term.sequence_scores["task_tracking_steps"][:, 0] = 0
    report = progressive_curriculum(env, None)
    assert report["forward/tracking_fraction"] == 0
    assert report["forward/transition_tracking_fraction"] == 0


def test_early_falls_are_scored_against_the_entire_planned_sequence():
    env, term = fixture(count=8)
    set_profile(term, 1)
    env.episode_length_buf.fill_(10)
    env.termination_manager.terminated.fill_(True)
    report = progressive_curriculum(env, None)
    assert report["forward/tracking_fraction"] == 0
    assert report["forward/survival"] == 0
    assert term.sampler.score.eq(0).all()


def test_partner_stage_changes_invalidate_old_transition_samples():
    env, term = fixture(count=8)
    set_profile(term, 2)
    groups = term.sampler.group_ids[term.sequence_tasks]
    primary_group = term.sampler.group_ids[term.task_ids[0]]
    partner_groups = groups[groups != primary_group].unique()
    term.sampler.speed_stage[partner_groups] = 1
    term.sampler.transition_stage[partner_groups] = 1
    env.episode_length_buf.fill_(1000)
    for name in ("task_tracking_steps", "task_gait_sum"):
        term.sequence_scores[name][:] = term.sequence_planned
    progressive_curriculum(env, None)
    assert term.sampler.transition_windows.sum() == 0


def test_metrics_credit_current_segment_and_reject_a_different_terrain_tile():
    env, term = fixture(count=2)
    set_profile(term, 1)
    env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, :, 2] = 10
    term.active_segment.fill_(1)
    term.command[:] = term.sequence_targets[:, 1]
    age = term.sequence_starts[:, 1] + 1.0
    env.episode_length_buf[:] = (age / env.step_dt).long()
    env.scene["robot"].data.root_lin_vel_w.torch[:, :2] = term.command[:, :2]
    env.scene["robot"].data.root_pos_w.torch[1, 0] = 33
    term.segment_age.fill_(1)
    term._update_metrics()
    scores = term.sequence_scores["task_tracking_steps"]
    assert scores[0, 1] == 1
    assert scores[0, 0] == 0
    assert scores[1].sum() == 0
    assert term.metrics["outside_task_tile"][1] == 1
    term.reset(slice(None))
    assert all(values.eq(0).all() for values in term.sequence_scores.values())


def test_long_episode_tile_fits_commanded_path_bound():
    cfg = S10Stage1DriveV10TeacherEnvCfg()
    size = cfg.scene.terrain.terrain_generator.size[0]
    start = cfg.scene.terrain.terrain_generator.spawn_half_extent
    command = cfg.commands.base_velocity
    distance = command.ranges.lin_vel_x[1] * (command.motion_end_s - command.start_time_range[0])
    assert start + distance + 1.0 < size / 2 - command.tile_margin


def test_evaluation_and_teacher_gate_are_v10_specific():
    cfg = S10Stage1DriveV10TeacherEnvCfg()
    configure_evaluation(cfg, gate_cases(False), stage1_gate=True)
    assert cfg.scene.terrain.terrain_generator.size == (40, 40)
    assert cfg.events.randomize_reset_base.params["fixed_xy"] == (-2.0, 0.0)
    summary = passing_summary()
    for row in summary:
        for phase in ("motion", "braking"):
            row[phase]["support_fraction"] = row[phase]["terrain_exposure_fraction"] = 1
    report = assess_capability_gate(summary, "digest", False, "teacher", revision=10)
    assert report["passed"]
    assert report["schema"] == "s10_stage1_v10_gate_2"
    validate_gate_report(report, False, "teacher", revision=10)
    with pytest.raises(ValueError):
        validate_gate_report(report, False, "teacher", revision=9)
    old = copy.deepcopy(report)
    old["schema"] = "s10_stage1_v10_gate_1"
    with pytest.raises(ValueError):
        validate_gate_report(old, False, "teacher", revision=10)


def supported_fixture(walking=False, count=4):
    env, term = fixture(walking, count)
    term.command.zero_()
    env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, :, 2] = 10
    return env, term


@pytest.mark.parametrize("walking", (False, True))
def test_stationary_contact_alone_cannot_hide_deformed_pose_or_drift(walking):
    env, term = supported_fixture(walking)
    data = env.scene["robot"].data
    data.joint_pos.torch[1, term.leg_ids[1]] += 0.8
    data.root_lin_vel_w.torch[2, 1] = 0.1
    data.root_ang_vel_w.torch[3, 2] = 0.15
    support = adaptive_support_state(env)
    assert support["supported"].tolist() == [True, False, False, False]
    assert support["quality"][0] == pytest.approx(1)
    assert support["quality"][1] < 0.85
    quality = env.cfg.rewards.standing_quality.func(env)
    torch.testing.assert_close(quality, support["quality"])
    motion = env.cfg.rewards.stop_motion.func(env)
    assert motion[0] == 0 and motion[2:].gt(0.4).all()


def test_uneven_support_allows_adaptation_without_requiring_the_initial_pose():
    env, term = supported_fixture(count=3)
    data = env.scene["robot"].data
    data.joint_pos.torch[:, term.leg_ids] += 0.3
    angle = math.radians(15)
    data.projected_gravity_b.torch[:] = torch.tensor([math.sin(angle), 0, -math.cos(angle)])
    data.root_lin_vel_w.torch[:, 0] = 0.08
    data.joint_vel.torch[:, term.wheel_joint_ids] = 0.08 / 0.081
    env.scene.terrain.terrain_types[:] = torch.tensor([0, 1, 2])
    ground = torch.tensor([0.075, 0.075, -0.075, -0.075]).repeat(3, 1)
    support = adaptive_support_state(env, ground=ground)
    assert support["supported"].tolist() == [False, False, True]
    assert not support["quiet"].any()
    assert support["quality"][2] > 0.5


def test_stop_rejects_missing_contact_invalid_rays_and_large_tilt():
    env, _ = supported_fixture(count=3)
    env.scene["contact_forces"].data.net_forces_w_history.torch[0, :, 0] = 0
    env.scene["height_scanner"].data.ray_hits_w.torch[1] = torch.inf
    angle = math.radians(15)
    env.scene["robot"].data.projected_gravity_b.torch[2] = torch.tensor([math.sin(angle), 0, -math.cos(angle)])
    support = adaptive_support_state(env)
    assert not support["supported"].any()
    assert support["quality"][0] < 0.4
    assert support["quality"][1] == 0
    assert torch.isfinite(support["quality"]).all()


def test_stop_rewards_are_disabled_during_turning_and_do_not_add_reward_terms():
    env, term = supported_fixture()
    term.command[:, 2] = 0.3
    for name in ("standing_quality", "stop_motion"):
        assert getattr(env.cfg.rewards, name).func(env).eq(0).all()
    old = S10Stage1DriveV9TeacherEnvCfg()
    assert sum(v is not None for v in vars(old.rewards).values()) == sum(
        v is not None for v in vars(env.cfg.rewards).values()
    )


def test_stop_log_and_capability_score_share_the_same_support_criteria():
    env, term = supported_fixture(count=2)
    env.scene["robot"].data.joint_pos.torch[1, term.leg_ids[1]] += 0.8
    term.task_ids.fill_(task_id(term, group="stop", linear_bin=0))
    term.active_segment.zero_()
    env.episode_length_buf.fill_(100)
    term.segment_age.fill_(1)
    support = adaptive_support_state(env)
    term._update_metrics()
    torch.testing.assert_close(term.standing_good_steps, support["supported"].float())
    term.sequence_scores["task_tracking_steps"].zero_()
    term._accumulate_capability_metrics(torch.ones(2, dtype=torch.bool))
    torch.testing.assert_close(term.sequence_scores["task_tracking_steps"][:, 0], support["supported"].float())


def test_v10_gate_rejects_bad_standing_pose_even_with_quiet_velocities():
    summary = passing_summary()
    for row in summary:
        for phase in ("motion", "braking"):
            row[phase]["support_fraction"] = row[phase]["terrain_exposure_fraction"] = 1
        if row["name"] == "stop" and row["terrain"] == "flat":
            row["motion"]["support_fraction"] = 0
    report = assess_capability_gate(summary, "digest", False, "teacher", revision=10)
    failed = [r for r in report["cases"] if r["name"] == "stop" and r["terrain"] == "flat"]
    assert failed and not report["passed"]
    assert "motion_support_fraction" in failed[0]["failed"]
