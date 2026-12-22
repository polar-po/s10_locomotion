"""v12 CPU 검사. 물리 환경·정책 추론·학습은 실행하지 않습니다."""

import copy
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_stage1 import fake_env, tensor_view
from test_stage1_v8 import passing_summary

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.assets.stage1_model import nominal_wheel_xy
from s10_locomotion.evaluation import configure_evaluation
from s10_locomotion.evaluation_compare import comparison_conditions
from s10_locomotion.stage1_gate import assess_capability_gate, gate_cases, validate_gate_report
from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import gait_observation
from s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum import (
    AdaptiveTerrainVelocityCommand,
    adaptive_terrain_curriculum,
    posture_episode_timeout,
    settled_gait_observation,
    terrain_tracking_tolerances,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v11 import (
    S10Stage1DriveV11TeacherEnvCfg,
    S10Stage1WalkV11TeacherEnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v12 import (
    S10Stage1DriveV12TeacherEnvCfg,
    S10Stage1WalkV12TeacherEnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v9 import compliant_posture
from s10_locomotion.training import (
    create_training_runner,
    curriculum_state,
    restore_progress,
    validate_curriculum_state,
)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture(walking=False, count=8):
    env, _ = fake_env(walking, count=count, advanced=True, improved=True)
    env.cfg = S10Stage1WalkV12TeacherEnvCfg() if walking else S10Stage1DriveV12TeacherEnvCfg()
    terrain = env.scene.terrain
    terrain.cfg = env.cfg.scene.terrain
    terrain.terrain_types = torch.zeros(count, dtype=torch.long)
    terrain.terrain_origins = torch.zeros(10, 4, 3)
    terrain.env_origins = env.scene.env_origins
    data = env.scene["robot"].data
    data.root_link_pos_w, data.root_link_quat_w = data.root_pos_w, data.root_quat_w
    data.body_link_pos_w = data.body_pos_w
    data.body_link_quat_w = tensor_view(data.root_quat_w.torch[:, None].repeat(1, 4, 1))
    data.body_link_lin_vel_w = data.body_lin_vel_w
    data.body_ang_vel_w = tensor_view(torch.zeros(count, 4, 3))
    data.body_pos_w.torch[..., :2] = torch.tensor(nominal_wheel_xy())
    env.scene["height_scanner"].data.ray_hits_w.torch[..., :2] = data.body_pos_w.torch[..., :2]
    env.scene["contact_forces"].data.net_forces_w_history.torch[..., 2] = 10
    term = AdaptiveTerrainVelocityCommand(env.cfg.commands.base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: term, get_command=lambda _: term.command)
    env.episode_length_buf.zero_()
    adaptive_terrain_curriculum(env, None)
    term.reset()
    term.command.zero_()
    term.segment_age.fill_(2)
    return env, term


def task_id(sampler, group="forward", terrain=0, level=0, frontier=True):
    return next(
        i
        for i, t in enumerate(sampler.tasks)
        if t.group == group and t.terrain == terrain and t.level == level and (not frontier or sampler.frontier[i])
    )


def mastery(sampler, task, *, instant=1.0, cycle=1.0, survived=True, exposure=1.0, gait=1.0, progress=1.0, stages=None):
    count = sampler.capability_cfg["minimum_episodes"]
    ids = torch.full((count,), task)
    group = sampler.group_ids[task]
    if stages is None:
        stages = torch.stack((sampler.speed_stage[group], sampler.terrain_stage_for(torch.tensor(task)))).repeat(
            count, 1
        )
    sampler.update_mastery(
        ids,
        torch.full((count,), instant),
        torch.full((count,), cycle),
        torch.full((count,), survived),
        torch.full((count,), exposure),
        torch.full((count,), gait),
        torch.full((count,), progress),
        stages,
    )


@pytest.mark.parametrize("walking", (False, True))
@pytest.mark.parametrize("role", ("Teacher", "Student"))
def test_registered_configs_keep_physics_actions_tracking_and_old_version(walking, role):
    mode = "Walk" if walking else "Drive"
    original = S10Stage1WalkV11TeacherEnvCfg() if walking else S10Stage1DriveV11TeacherEnvCfg()
    snapshot = original.to_dict()
    cfg, agent = resolve_task_config(f"Research-S10-Stage1V12-{mode}-{role}", "rsl_rl_cfg_entry_point", overrides=())
    cfg.validate()
    assert cfg.stage1_revision == 12
    assert cfg.episode_length_s == 20.0
    assert cfg.commands.base_velocity.ordinary_episode_s == 20.0
    assert cfg.commands.base_velocity.long_stop_episode_s == 20.0
    assert cfg.commands.base_velocity.long_stop_probability == 0.0
    assert cfg.commands.base_velocity.class_type is AdaptiveTerrainVelocityCommand
    assert cfg.scene.to_dict() == original.scene.to_dict()
    assert cfg.actions.to_dict() == original.actions.to_dict()
    for name in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp", "swing_clearance", "trot_contact"):
        actual, old = getattr(cfg.rewards, name), getattr(original.rewards, name)
        assert (actual.to_dict() if actual else None) == (old.to_dict() if old else None)
    assert cfg.commands.base_velocity.initial_ranges == original.commands.base_velocity.initial_ranges
    assert cfg.commands.base_velocity.capability["stages"] == 5
    assert cfg.commands.base_velocity.gait_frequency == 2 and cfg.commands.base_velocity.foot_clearance == 0.05
    assert agent.max_iterations == 5000
    if role == "Teacher":
        assert agent.algorithm.learning_rate == 0.001 and not agent.resume and agent.finetune_checkpoint is None
    assert snapshot == (S10Stage1WalkV11TeacherEnvCfg() if walking else S10Stage1DriveV11TeacherEnvCfg()).to_dict()


@pytest.mark.parametrize("walking", (False, True))
def test_stop_posture_recovers_without_restricting_existing_moving_reward(walking):
    env, term = fixture(walking)
    data = env.scene["robot"].data
    data.joint_pos.torch[:, term.leg_ids] += 0.3
    reward = env.cfg.rewards.posture
    full = reward.func(env, **reward.params)
    term.segment_age.zero_()
    env.common_step_counter += 1
    entering = reward.func(env, **reward.params)
    assert (full > entering).all()
    term.command[:, 0] = 0.3
    env.common_step_counter += 1
    actual = reward.func(env, **reward.params)
    previous = {
        k: v
        for k, v in reward.params.items()
        if k in ("moving_hip", "moving_leg", "stopped_hip", "stopped_leg", "deadband")
    }
    torch.testing.assert_close(actual, compliant_posture(env, **previous), rtol=0, atol=0)


def test_geometry_cost_quadratic_worst_leg_contact_independent_and_ground_adaptive():
    env, term = fixture()
    reward = env.cfg.rewards.support_width
    data = env.scene["robot"].data
    data.body_pos_w.torch[:, 0, 1] += 0.08
    first = reward.func(env, **reward.params)
    data.body_pos_w.torch[:, 0, 1] += 0.05
    env.common_step_counter += 1
    second = reward.func(env, **reward.params)
    torch.testing.assert_close(second, 4 * first)
    env.scene["contact_forces"].data.net_forces_w_history.torch.zero_()
    env.common_step_counter += 1
    torch.testing.assert_close(reward.func(env, **reward.params), second)
    env.scene["height_scanner"].data.ray_hits_w.torch[:, 0, 2] = 0.16
    env.common_step_counter += 1
    assert (reward.func(env, **reward.params) < second).all()


def test_clock_is_canonical_only_at_rest_and_old_clock_unchanged():
    env, term = fixture(True)
    term.phase.fill_(0.25)
    term.gait_amplitude.zero_()
    torch.testing.assert_close(settled_gait_observation(env), torch.tensor([[0.0, 1.0]]).repeat(8, 1))
    assert gait_observation(env)[:, 0].eq(1).all()
    term.gait_amplitude.fill_(1)
    torch.testing.assert_close(settled_gait_observation(env), gait_observation(env))


@pytest.mark.parametrize("walking", (False, True))
def test_wheel_stop_penalty_matches_support_scale_and_moving_cost_is_preserved(walking):
    from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v9 import wheel_motion_cost

    env, term = fixture(walking)
    env.scene["robot"].data.joint_vel.torch[:, term.wheel_joint_ids[0]] = 0.04 / 0.081
    reward = env.cfg.rewards.wheel_rotation
    original_params = {k: v for k, v in reward.params.items() if k != "settle_s"}
    assert (reward.func(env, **reward.params) > wheel_motion_cost(env, **original_params)).all()
    term.command[:, 0] = 0.3
    env.common_step_counter += 1
    torch.testing.assert_close(
        reward.func(env, **reward.params), wheel_motion_cost(env, **original_params), rtol=0, atol=0
    )


def test_full_metrics_and_curriculum_emit_independent_terrain_diagnostics():
    env, term = fixture(True, count=4)
    term.task_ids[:] = torch.tensor([task_id(term.sampler, terrain=t) for t in range(4)])
    term.command[:, 0] = 0.3
    term.gait_amplitude.fill_(1)
    env.episode_length_buf.fill_(150)
    term._update_metrics()
    term.cfg.curriculum_enabled = False
    result = adaptive_terrain_curriculum(env, None)
    for kind in ("flat", "rough", "slope", "slope_inv"):
        assert f"forward/{kind}/instant_pass" in result
        assert f"forward/{kind}/gait_pass" in result
        if kind != "flat":
            assert result[f"forward/{kind}_terrain_stage"] == 0


def test_v12_replay_config_uses_canonical_clock_and_actual_position_telemetry():
    from test_control_diagnostics import telemetry_fixture

    from s10_locomotion.playback import configure_keyboard

    cfg = S10Stage1WalkV12TeacherEnvCfg()
    configure_keyboard(cfg)
    assert cfg.terminations.time_out is None
    assert cfg.observations.policy.gait_phase.func is settled_gait_observation
    env, _, _, obs, policy, recorder = telemetry_fixture()
    env.cfg.stage1_revision = 12
    env.scene["robot"].data.root_link_pos_w = env.scene["robot"].data.root_pos_w
    recorder.begin(obs, torch.zeros(1, 16), policy)
    recorder.end(torch.tensor([False]))
    assert recorder.values["base_position_world_z"] == pytest.approx(0.4)
    assert recorder.values["base_heading_rad"] == 0


def test_stop_and_moving_episodes_both_timeout_at_1000_steps_and_partial_reset():
    env, term = fixture(count=4)
    term.task_ids[:2] = task_id(term.sampler, "stop", frontier=False)
    term.task_ids[2:] = task_id(term.sampler)
    term._resample_command(None)
    torch.testing.assert_close(term.episode_duration, torch.full((4,), 20.0))
    env.episode_length_buf.fill_(999)
    assert not posture_episode_timeout(env).any()
    env.episode_length_buf.fill_(1000)
    assert posture_episode_timeout(env).all()
    torch.testing.assert_close(term.sequence_planned[:2, 0], torch.full((2,), (20 - 0.8) / 0.02))
    term.mastery_history.fill_(1)
    term.mastery_count.fill_(20)
    term.reset(torch.tensor([1, 3]))
    assert term.mastery_history[[0, 2]].eq(1).all() and term.mastery_history[[1, 3]].eq(0).all()
    assert term.mastery_count.tolist() == [20, 0, 20, 0]


def test_probability_mass_and_terrain_frontiers_are_independent_of_speed():
    _, term = fixture(True)
    s = term.sampler
    slope = task_id(s, terrain=2)
    group = s.group_ids[slope]
    for _ in range(2):
        mastery(s, slope)
    assert s.speed_stage[group] == 0
    assert s.terrain_stages[group].tolist() == [0, 0, 1, 0]
    assert s.terrain_stage[group] == 1
    probabilities = s.probabilities()
    assert probabilities.sum() == pytest.approx(1)
    for group_id in range(len(s.groups)):
        assert probabilities[s.group_ids == group_id].sum() == pytest.approx(1 / len(s.groups))
    assert probabilities[(s.group_ids == group) & (s.table_terrain == 2) & (s.table_level == 2)].sum() > 0
    assert probabilities[(s.group_ids == group) & (s.table_terrain == 1) & (s.table_level > 0)].sum() == 0


@pytest.mark.parametrize("failure", ("instant", "cycle", "survived", "exposure", "gait", "progress"))
def test_terrain_needs_all_separate_conditions_and_two_complete_windows(failure):
    _, term = fixture(True)
    s = term.sampler
    task = task_id(s, terrain=2)
    group = s.group_ids[task]
    for _ in range(2):
        mastery(s, task, **{failure: False if failure == "survived" else 0.0})
    assert s.terrain_stages[group, 2] == 0
    mastery(s, task)
    assert s.terrain_stages[group, 2] == 0
    mastery(s, task)
    assert s.terrain_stages[group, 2] == 1


def test_speed_requires_frontier_and_rejects_stale_episodes_and_retires_after_failures():
    _, term = fixture(True)
    s = term.sampler
    task = task_id(s)
    group = s.group_ids[task]
    easy = task_id(s, frontier=False)
    mastery(s, easy)
    mastery(s, easy)
    assert s.speed_stage[group] == 0
    mastery(s, task)
    mastery(s, task)
    assert s.speed_stage[group] == 1
    mastery(s, task, stages=torch.zeros(128, 2, dtype=torch.long))
    assert s.mastery_windows[group].eq(0).all()
    mastery(s, task, survived=False)
    mastery(s, task, survived=False)
    assert s.speed_stage[group] == 0


def test_rough_allows_more_error_but_zero_motion_cannot_pass_turn_or_forward():
    env, term = fixture(True, count=4)
    term.task_ids[:] = torch.tensor([task_id(term.sampler, terrain=t) for t in range(4)])
    term.command[:] = torch.tensor([0.3, 0, 0.3])
    lin, yaw = terrain_tracking_tolerances(term)
    assert lin.tolist() == pytest.approx([0.06, 0.09, 0.105, 0.105])
    assert yaw.tolist() == pytest.approx([0.06, 0.09, 0.105, 0.105])
    term.command[:] = torch.tensor([0, 0, 0.1])
    assert (terrain_tracking_tolerances(term)[1] < 0.1).all()
    term.segment_age.fill_(2)
    env.episode_length_buf.fill_(100)
    term._accumulate_capability_metrics(torch.ones(4, dtype=torch.bool))
    assert term.task_instant_sum.eq(0).all() and term.task_progress_sum.eq(0).all()


def test_rolling_mean_discards_command_changes_gaps_and_gait_is_separate():
    env, term = fixture(True, count=4)
    task = task_id(term.sampler)
    term.task_ids.fill_(task)
    term.command[:] = torch.tensor([0.3, 0, 0])
    term.gait_amplitude.fill_(1)
    term.phase.fill_(0.1)
    env.scene["robot"].data.root_lin_vel_b.torch[:, 0] = 0.3
    env.scene["robot"].data.root_lin_vel_w.torch[:, 0] = 0.3
    valid = torch.ones(4, dtype=torch.bool)
    for _ in range(term.mastery_period):
        term._accumulate_capability_metrics(valid)
    assert term.task_instant_sum.eq(term.mastery_period).all()
    assert term.task_cycle_sum.eq(1).all()
    assert term.task_gait_separate.eq(0).all()  # 속도만 맞추고 네 발을 붙인 채 가면 보행 통과가 아닙니다.
    term.command[:, 0] = -0.3
    term._accumulate_capability_metrics(valid)
    assert term.mastery_count.eq(1).all()
    term._accumulate_capability_metrics(torch.zeros_like(valid))
    assert term.mastery_count.eq(0).all()


def test_final_speed_stage_keeps_transition_index_valid_and_samples_full_ranges():
    _, term = fixture(True, count=512)
    term.sampler.speed_stage.fill_(5)
    term.sampler.transition_stage.fill_(4)
    term.sampler.terrain_stages[:, 1:] = torch.tensor([4, 3, 2])
    term.sampler.terrain_stage.fill_(4)
    term.assign_tasks(torch.arange(term.num_envs))
    term._resample_command(None)
    assert term.assigned_transition_stage.eq(4).logical_or(term.motion_target.abs().sum(1).eq(0)).all()
    assert term.sequence_targets[:, :, 0].abs().max() > 0.7
    assert (term.sequence_targets.abs() <= term.final[:, 1] + 1e-6).all()
    term.sampler.validate_state_dict(term.sampler.state_dict())


def test_reverse_motion_cancels_directed_progress_instead_of_being_ignored():
    env, term = fixture(count=4)
    term.task_ids.fill_(task_id(term.sampler))
    term.command[:, 0] = 0.3
    velocity = env.scene["robot"].data.root_lin_vel_w.torch
    velocity[:, 0] = 0.3
    term._accumulate_capability_metrics(torch.ones(4, dtype=torch.bool))
    velocity[:, 0] = -0.3
    term._accumulate_capability_metrics(torch.ones(4, dtype=torch.bool))
    torch.testing.assert_close(term.task_progress_sum, torch.zeros(4))


def test_failed_episode_scores_use_planned_time_and_state_round_trip():
    env, term = fixture(True, count=4)
    env.episode_length_buf.fill_(10)
    env.termination_manager.terminated.fill_(True)
    adaptive_terrain_curriculum(env, None)
    assert term.sampler.speed_stage.eq(0).all() and term.sampler.terrain_stage.eq(0).all()
    term.sampler.terrain_stages[:, 2] = 1
    term.sampler.terrain_stage.fill_(1)
    saved = curriculum_state(env)
    validate_curriculum_state(env, saved)
    restore_progress(env, saved)
    source = copy.deepcopy(saved["task_sampler"])
    term.sampler.load_state_dict(source)
    for name, value in source.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(term.sampler.state_dict()[name], value)
    source["terrain_stages"][0, 2] = 9
    with pytest.raises(ValueError):
        term.sampler.load_state_dict(source)
    saved["revision"] = 11
    with pytest.raises(ValueError):
        validate_curriculum_state(env, saved)


def test_fixed_evaluation_stays_strict_and_has_a_distinct_gate_contract():
    env, term = fixture()
    configure_evaluation(env.cfg, gate_cases(False), stage1_gate=True)
    summary = passing_summary()
    for row in summary:
        for phase in ("motion", "braking"):
            row[phase]["support_fraction"] = row[phase]["terrain_exposure_fraction"] = 1
    report = assess_capability_gate(summary, "digest", False, "teacher", revision=12)
    validate_gate_report(report, False, "teacher", revision=12)
    with pytest.raises(ValueError):
        validate_gate_report(report, False, "teacher", revision=11)
    assert comparison_conditions("v12 gate: same") == comparison_conditions("v11 gate: same")


def test_scratch_runner_does_not_initialize_old_weights(monkeypatch):
    import s10_locomotion.training as training
    import s10_locomotion.training_logging as logging

    env, term = fixture()
    _, agent = resolve_task_config("Research-S10-Stage1V12-Drive-Teacher", "rsl_rl_cfg_entry_point", overrides=())
    calls = []
    monkeypatch.setattr(
        training, "V8TrainingRunner", lambda wrapped, cfg, **kwargs: calls.append(cfg) or SimpleNamespace(logger=None)
    )
    monkeypatch.setattr(logging, "configure_training_console", lambda *args, **kwargs: None)
    create_training_runner(SimpleNamespace(unwrapped=env), agent)
    assert len(calls) == 1 and calls[0]["algorithm"]["learning_rate"] == 0.001
    assert term.sampler.speed_stage.eq(0).all()
    agent.finetune_checkpoint = "/old.pt"
    with pytest.raises(ValueError):
        create_training_runner(SimpleNamespace(unwrapped=env), agent)


def test_batch_command_is_5000_each_fresh_and_stops_after_error(tmp_path):
    root = Path(__file__).resolve().parents[1]
    recorded = tmp_path / "commands.jsonl"
    fake = tmp_path / "uv"
    fake.write_text(
        "#!/usr/bin/env python3\nimport json,os,sys\n"
        'with open(os.environ["S10_TEST_COMMANDS"],"a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
        'sys.exit(int(os.environ.get("S10_TEST_EXIT","0")))\n'
    )
    fake.chmod(0o755)
    environment = os.environ | {
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "S10_TEST_COMMANDS": str(recorded),
    }
    command = ["bash", str(root / "scripts/legacy/train_stage1_v12.sh"), "both", "teacher"]
    subprocess.run(command, env=environment, check=True)
    rows = [json.loads(s) for s in recorded.read_text().splitlines()]
    for row, mode in zip(rows, ("Drive", "Walk"), strict=True):
        assert row[row.index("--task") + 1] == f"Research-S10-Stage1V12-{mode}-Teacher"
        assert row[row.index("--max_iterations") + 1] == "5000"
        assert not any("checkpoint" in s or "resume" in s for s in row)
    recorded.unlink()
    result = subprocess.run(command, env=environment | {"S10_TEST_EXIT": "7"}, check=False)
    assert result.returncode == 7 and len(recorded.read_text().splitlines()) == 1
