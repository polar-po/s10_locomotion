"""v9 설정·스케줄·승급·리셋 기하·정지 계약의 CPU 검사. simulator/learn 금지."""

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_stage1 import fake_env
from test_stage1_v8 import passing_summary

from s10_locomotion.evaluation import configure_evaluation, summarize
from s10_locomotion.stage1_gate import assess_capability_gate, gate_cases, validate_gate_report
from s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum import (
    CapabilityVelocityCommand,
    capability_curriculum,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v8 import S10Stage1DriveV8TeacherEnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v9 import (
    S10Stage1DriveV9StudentEnvCfg,
    S10Stage1DriveV9TeacherEnvCfg,
    S10Stage1DriveV9TeacherPPORunnerCfg,
    S10Stage1WalkV9StudentEnvCfg,
    S10Stage1WalkV9TeacherEnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.events import (
    PyramidSupportReset,
    ScheduledActuatorRandomization,
    capability_push,
    pyramid_height_offset,
    pyramid_support_height,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v9 import (
    bounded_stop_motion,
    standing_support,
    support_recovery,
)
from s10_locomotion.training import curriculum_state, validate_curriculum_state


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture(walking=False, count=32):
    env, _ = fake_env(walking, count=count, advanced=True, improved=True)
    env.cfg = S10Stage1WalkV9TeacherEnvCfg() if walking else S10Stage1DriveV9TeacherEnvCfg()
    terrain = env.scene.terrain
    terrain.cfg = env.cfg.scene.terrain
    terrain.terrain_types = torch.zeros(count, dtype=torch.long)
    terrain.terrain_origins = torch.zeros(10, 4, 3)
    terrain.env_origins = env.scene.env_origins
    term = CapabilityVelocityCommand(env.cfg.commands.base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: term, get_command=lambda _: term.command)
    env.episode_length_buf.zero_()
    capability_curriculum(env, None)
    term.reset()
    return env, term


@pytest.mark.parametrize(
    "cls",
    (
        S10Stage1DriveV9TeacherEnvCfg,
        S10Stage1WalkV9TeacherEnvCfg,
        S10Stage1DriveV9StudentEnvCfg,
        S10Stage1WalkV9StudentEnvCfg,
    ),
)
def test_resolved_config_isolated_and_versioned(cls):
    old = S10Stage1DriveV8TeacherEnvCfg().to_dict()
    cfg = cls()
    cfg.validate()
    assert cfg.stage1_revision == 9
    assert cfg.commands.base_velocity.class_type is CapabilityVelocityCommand
    assert cfg.scene.robot.actuators["joint"].stiffness == 80
    assert cfg.scene.robot.actuators["wheel"].damping == 0.8
    assert cfg.events.randomize_reset_base.func is PyramidSupportReset
    assert cfg.events.randomize_actuator_gains.func is ScheduledActuatorRandomization
    assert cfg.observations.teacher.enable_corruption is False
    assert cfg.observations.policy.height_scan is None
    assert cfg.observations.policy.base_lin_vel is None
    assert cfg.observations.policy.history_length == (10 if cfg.learning_role == "student" else None)
    assert cfg.events.randomize_push_robot.interval_range_s[1] < cfg.episode_length_s
    assert old == S10Stage1DriveV8TeacherEnvCfg().to_dict()
    assert S10Stage1DriveV9TeacherPPORunnerCfg().actor.distribution_cfg.init_std == 0.5


@pytest.mark.parametrize("walking", (False, True))
def test_sampling_guarantees_terrain_groups_and_does_not_anneal_on_failure(walking):
    _, term = fixture(walking)
    sampler = term.sampler
    initial = sampler.probabilities()
    assert initial.sum() == pytest.approx(1)
    for i, expected in enumerate(term.cfg.capability["initial_terrain_weights"]):
        assert initial[sampler.table_terrain == i].sum() == pytest.approx(expected)
    for group in range(len(sampler.groups)):
        assert initial[sampler.group_ids == group].sum() == pytest.approx(1 / len(sampler.groups))
    assert initial[sampler.table_level > 0].sum() == 0
    sampler.count.fill_(1e8)
    torch.testing.assert_close(sampler.probabilities(), initial)
    assert sampler.speed_stage.eq(0).all()


@pytest.mark.parametrize("walking", (False, True))
def test_initial_and_final_command_ranges_and_lateral_bin(walking):
    _, term = fixture(walking, 4096)
    assert (term.motion_target.abs() <= term.initial[:, 1].abs() + 1e-6).all()
    assert term.schedule[:, 0].std() > 0.1
    assert (term.planned_steps > 100).all()
    term.sampler.speed_stage.fill_(term.cfg.capability["stages"])
    term.assign_tasks(torch.arange(term.num_envs))
    term._resample_command(None)
    assert (term.motion_target.abs() <= term.final[:, 1].abs() + 1e-6).all()
    assert term.motion_target[:, 0].abs().max() > term.initial[0, 1]
    if walking:
        selected = torch.tensor(
            [i for i, t in enumerate(term.sampler.tasks) if t.group == "left_side" and t.linear_bin == 0]
        )
        targets = term._sample_targets(selected.repeat(20))[:, 1]
        assert targets.min() >= 0.05
        assert targets.std() > 0.001


def test_command_has_stop_restart_and_later_nonzero_transitions():
    env, term = fixture(count=16)
    term.schedule[:] = torch.tensor([1.0, 4.0, 5.5])
    term.motion_target[:] = torch.tensor([0.3, 0, 0])
    for seconds, expected in ((0, 0), (2, 0.3), (5, 0), (6.5, 0.3), (9, 0)):
        env.episode_length_buf.fill_(int(seconds / env.step_dt))
        for _ in range(20):
            term._update_command()
        torch.testing.assert_close(term.command[:, 0], torch.full((16,), float(expected)))
    term.sampler.speed_stage.fill_(4)
    term.assign_tasks(torch.arange(16))
    term.cfg.transition_probability = 1.0
    term._resample_command(None)
    assert term.transition_target.abs().sum() > 0


def capability_update(sampler, task, tracking=1.0, survived=True, exposed=1.0, gait=1.0, count=128, stages=None):
    group = sampler.group_ids[task]
    if stages is None:
        stages = torch.stack((sampler.speed_stage[group], sampler.terrain_stage[group])).repeat(count, 1)
    sampler.update_capabilities(
        torch.full((count,), task),
        torch.full((count,), tracking),
        torch.full((count,), survived),
        torch.full((count,), exposed),
        torch.full((count,), gait),
        stages,
    )


def test_mastery_requires_frontier_tracking_survival_and_exposure_and_retreats():
    _, term = fixture()
    sampler = term.sampler
    frontier = next(
        i for i, t in enumerate(sampler.tasks) if t.group == "forward" and t.terrain == 0 and t.linear_bin == 2
    )
    easy = next(i for i, t in enumerate(sampler.tasks) if t.group == "forward" and t.terrain == 0 and t.linear_bin == 0)
    group = sampler.group_ids[frontier]
    capability_update(sampler, easy)
    assert sampler.speed_stage[group] == 0
    capability_update(sampler, frontier, survived=False)
    assert sampler.speed_stage[group] == 0
    capability_update(sampler, frontier)
    assert sampler.speed_stage[group] == 1
    slope = next(i for i, t in enumerate(sampler.tasks) if t.group == "forward" and t.terrain == 2 and t.level == 0)
    capability_update(sampler, slope, exposed=0)
    assert sampler.terrain_stage[group] == 0
    capability_update(sampler, slope)
    assert sampler.terrain_stage[group] == 0
    for terrain in (1, 3):
        task = next(
            i for i, t in enumerate(sampler.tasks) if t.group == "forward" and t.terrain == terrain and t.level == 0
        )
        capability_update(sampler, task)
    assert sampler.terrain_stage[group] == 1
    for _ in range(2):
        capability_update(sampler, frontier, tracking=0, survived=False)
    assert sampler.speed_stage[group] == sampler.terrain_stage[group] == 0


def test_old_inflight_episodes_cannot_promote_new_capability():
    _, term = fixture()
    sampler = term.sampler
    task = next(i for i, t in enumerate(sampler.tasks) if t.group == "forward" and t.terrain == 0 and t.linear_bin == 2)
    group = sampler.group_ids[task]
    sampler.speed_stage[group] = 1
    capability_update(sampler, task, stages=torch.zeros(128, 2, dtype=torch.long))
    assert sampler.capability_windows[group].sum() == 0


def test_early_termination_scores_use_entire_scheduled_duration():
    env, term = fixture(count=4)
    env.episode_length_buf.fill_(10)  # 첫 명령보다 이른 실패
    env.termination_manager.terminated.fill_(True)
    capability_curriculum(env, None)
    assert term.sampler.score.eq(0).all()
    assert term.sampler.speed_stage.eq(0).all()


def test_stationary_turn_has_continuous_score_but_cannot_pass_tracking():
    env, term = fixture(count=4)
    task = next(i for i, t in enumerate(term.sampler.tasks) if t.group == "left_turn" and t.terrain == 0)
    term.task_ids.fill_(task)
    term.command[:] = torch.tensor([0, 0, 0.3])
    term.schedule[:] = torch.tensor([1, 4, 5])
    term.segment_age.fill_(2)
    env.episode_length_buf.fill_(100)
    env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, :, 2] = 10
    term._update_metrics()
    assert term.task_score_sum.gt(0).all()
    assert term.task_tracking_steps.eq(0).all()


@pytest.mark.parametrize("inverted", (False, True))
def test_reset_height_matches_actual_pyramid_mesh(inverted):
    cfg = S10Stage1DriveV9TeacherEnvCfg().scene.terrain.terrain_generator
    terrain = copy.deepcopy(cfg.sub_terrains["slope_inv" if inverted else "slope"])
    terrain.size, terrain.horizontal_scale, terrain.vertical_scale = cfg.size, cfg.horizontal_scale, cfg.vertical_scale
    meshes, origin = terrain.function(0.83, terrain)
    vertices = meshes[0].vertices
    selected = (np.abs(vertices[:, 0] - origin[0]) < 9) & (np.abs(vertices[:, 1] - origin[1]) < 9)
    xy = torch.tensor(vertices[selected, :2] - origin[:2])
    predicted = pyramid_height_offset(xy, torch.tensor(origin[2]), terrain) + origin[2]
    np.testing.assert_allclose(predicted.numpy(), vertices[selected, 2], atol=0.002)
    centers = torch.tensor([[-6.0, 0.0], [-6.0, 0.23], [-6.0, -0.18]], dtype=torch.float64)
    maximum = pyramid_support_height(centers, torch.full((3,), float(origin[2])), terrain, 0.5)
    for index, center in enumerate(centers):
        inside = np.abs(vertices[:, :2] - origin[:2] - center.numpy()).max(axis=1) <= 0.5
        assert maximum[index] + origin[2] + 0.002 >= vertices[inside, 2].max()


def test_contact_recovery_rewards_four_supports_without_forcing_nominal_pose():
    env, term = fixture(count=2)
    env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, :, 2] = 10
    env.scene["contact_forces"].data.net_forces_w_history.torch[1, :, 0, 2] = 0
    q = env.scene["robot"].data.joint_pos.torch
    q += 0.2
    support = standing_support(env, joint_speed_scale=1.0)
    assert support[0] > support[1]
    penalty = support_recovery(env, clearance_scale=0.05)
    assert penalty[0] == 0 and penalty[1] > 0
    env.scene["robot"].data.root_lin_vel_w.torch[:] = torch.tensor([10.0, 0, 0])
    assert bounded_stop_motion(env, 0.1, 0.15).le(1).all()


@pytest.mark.parametrize("env_ids", (None, slice(None), slice(1, 64, 2), torch.tensor([7, 2]), [3, 5]))
def test_push_strength_actually_follows_capability(env_ids):
    env, term = fixture(count=64)
    robot = env.scene["robot"]
    robot.data.root_vel_w = SimpleNamespace(torch=torch.zeros(64, 6))
    recorded = {}
    robot.write_root_velocity_to_sim_index = lambda root_velocity, env_ids: recorded.update(
        velocity=root_velocity, ids=env_ids
    )
    expected_ids = torch.arange(64) if env_ids is None else torch.arange(64)[env_ids]
    capability_push(env, env_ids, initial_delta=0.02, final_delta=0.2)
    torch.testing.assert_close(recorded["ids"], expected_ids)
    assert recorded["velocity"].shape == (len(expected_ids), 6)
    assert recorded["velocity"][:, :2].abs().max() <= 0.02
    assert recorded["velocity"][:, 2:].eq(0).all()
    term.disturbance_progress = 1
    capability_push(env, env_ids, initial_delta=0.02, final_delta=0.2)
    assert recorded["velocity"][:, :2].abs().max() <= 0.2
    # 고정된 시드로 표본이 작은 부분 리셋에서도 외란 범위 확대를 확인합니다.
    torch.manual_seed(0)
    capability_push(env, env_ids, initial_delta=0.02, final_delta=0.2)
    assert recorded["velocity"][:, :2].abs().max() > 0.02


def test_pyramid_reset_callback_supports_default_asset_and_does_not_reuse_old_target():
    env, term = fixture(count=4)
    asset = env.scene["robot"]
    asset.device = "cpu"
    asset.data.default_root_pose = SimpleNamespace(torch=torch.tensor([0, 0, 0.43, 0, 0, 0, 1.0]).repeat(4, 1))
    asset.data.default_root_vel = SimpleNamespace(torch=torch.zeros(4, 6))
    env.scene.terrain.terrain_types[:] = torch.arange(4)
    env.scene.env_origins[:, 2] = torch.tensor([0, 0, 2.5, -2.5])
    for sub in env.cfg.scene.terrain.terrain_generator.sub_terrains.values():
        sub.size = (24, 24)

    def write(root_pose, env_ids):
        asset.data.root_pos_w.torch[env_ids] = root_pose[:, :3]
        asset.data.root_quat_w.torch[env_ids] = root_pose[:, 3:7]

    asset.write_root_pose_to_sim_index = write
    asset.write_root_velocity_to_sim_index = lambda **_: None
    forward = next(i for i, t in enumerate(term.sampler.tasks) if t.group == "forward")
    term.task_ids.fill_(forward)
    term.motion_target[:, 0] = -10  # 이전 에피소드의 반대 방향 값은 사용하면 안 됩니다.
    reset = PyramidSupportReset(env.cfg.events.randomize_reset_base, env)
    reset(env, torch.arange(4), {}, {}, slope_start_probability=1)
    assert asset.data.root_pos_w.torch[:2, 0].eq(0).all()
    assert asset.data.root_pos_w.torch[2:, 0].eq(-6).all()
    assert asset.data.root_pos_w.torch[2, 2] < 2.5 + 0.43
    assert asset.data.root_pos_w.torch[3, 2] > -2.5 + 0.43


@pytest.mark.parametrize("env_ids", (None, slice(None), slice(1, 8, 2), torch.tensor([7, 2]), [3, 5]))
@pytest.mark.parametrize("actuator_name", ("joint", "wheel"))
def test_single_actuator_randomization_is_bounded_and_never_compounds(env_ids, actuator_name):
    from isaaclab.utils.buffers import DelayBuffer

    env, term = fixture(count=8)
    shape = (8, 2)
    actuator = SimpleNamespace(
        num_joints=2,
        stiffness=torch.full(shape, 80.0),
        damping=torch.full(shape, 2.0),
        random_stiffness=torch.zeros(shape),
        random_damping=torch.zeros(shape),
        motor_strength=torch.ones(shape),
        pos_bias=torch.zeros(shape),
        t_n_vel=torch.zeros(8, 1),
        actuator_effort_limit=torch.full(shape, 50.0),
        _saturation_effort=torch.zeros(shape),
        _delay_buffers=(DelayBuffer(5, 8, device="cpu"),),
    )
    env.scene["robot"].actuators = {actuator_name: actuator}
    expected_ids = torch.arange(8) if env_ids is None else torch.arange(8)[env_ids]
    untouched = torch.ones(8, dtype=torch.bool)
    untouched[expected_ids] = False
    delay = actuator._delay_buffers[0]
    delay.compute(torch.ones(shape))
    params = env.cfg.events.randomize_actuator_gains.params
    event = ScheduledActuatorRandomization(env.cfg.events.randomize_actuator_gains, env)
    for _ in range(5):
        event(env, env_ids, **params)
        assert actuator.random_stiffness[expected_ids].min() >= 76
        assert actuator.random_stiffness[expected_ids].max() <= 84
        assert actuator.random_damping[expected_ids].min() >= 1.9
        assert actuator.random_damping[expected_ids].max() <= 2.1
        assert actuator.random_stiffness[untouched].eq(0).all()
        assert actuator.random_damping[untouched].eq(0).all()
        assert delay.num_pushes[expected_ids].eq(0).all()
        assert delay.num_pushes[untouched].eq(1).all()
        assert delay.time_lags[expected_ids].le(1).all()
        assert delay.time_lags[untouched].eq(0).all()
        assert actuator.pos_bias.abs().max() <= 0.01
    term.disturbance_progress = 1
    event(env, env_ids, **params)
    assert actuator.random_stiffness[expected_ids].min() >= 68
    assert actuator.random_stiffness[expected_ids].max() <= 92
    assert actuator.random_stiffness[untouched].eq(0).all()
    assert delay.time_lags[expected_ids].le(params["final_delay"][actuator_name]).all()
    assert actuator.pos_bias.abs().max() <= 0.04


@pytest.mark.parametrize("walking", (False, True))
@pytest.mark.parametrize("student", (False, True))
def test_native_launcher_validation_never_starts_simulation(walking, student):
    import argparse

    from isaaclab.app import add_launcher_args
    from isaaclab.app.sim_launcher import validate_launch

    from isaaclab_tasks.utils import resolve_task_config

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    task = f"Research-S10-Stage1V9-{'Walk' if walking else 'Drive'}-{'Student' if student else 'Teacher'}"
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=())
    scan, kit_sources = validate_launch(cfg, parser.parse_args(["--viz", "none"]))
    assert not kit_sources and not scan.has_ovphysx_physics and not scan.has_kit_physics


def test_keyboard_restores_separate_sampling_caps_for_turning_and_forward():
    from s10_locomotion.playback import capability_keyboard_limits
    from s10_locomotion.training import restore_progress

    env, term = fixture()
    term.sampler.speed_stage[term.sampler.groups.index("forward")] = 4
    state = curriculum_state(env)
    restore_progress(env, state)
    forward = capability_keyboard_limits(term, (1, 0, 0))
    turn = capability_keyboard_limits(term, (0, 0, 1))
    assert forward[0][1] == 1.5
    assert turn[2][1] == pytest.approx(0.4)


def test_teacher_group_exploration_instantiates_and_keeps_student_teacher_weights_compatible():
    from rsl_rl.utils import resolve_callable

    from isaaclab.utils import to_dict

    from s10_locomotion.teacher_student import JointGroupGaussianDistribution

    cfg = to_dict(S10Stage1DriveV9TeacherPPORunnerCfg().actor.distribution_cfg)
    cls = resolve_callable(cfg.pop("class_name"))
    assert cls is JointGroupGaussianDistribution
    distribution = cls(output_dim=16, **cfg)
    values = distribution.log_std_param.exp()
    torch.testing.assert_close(values[:12], torch.full((12,), 0.5))
    torch.testing.assert_close(values[12:], torch.ones(4))
    from rsl_rl.modules.distribution import GaussianDistribution

    target = GaussianDistribution(16, std_type="log")
    target.load_state_dict(distribution.state_dict(), strict=True)


def test_capability_checkpoint_rejects_old_or_corrupt_state():
    env, term = fixture()
    state = curriculum_state(env)
    validate_curriculum_state(env, state)
    term.sampler.validate_state_dict(state["task_sampler"])
    term.sampler.speed_stage[1] = 2
    term.sampler.load_state_dict(state["task_sampler"])
    assert term.sampler.speed_stage.eq(0).all()
    changed = copy.deepcopy(state)
    changed["revision"] = 8
    with pytest.raises(ValueError):
        validate_curriculum_state(env, changed)
    changed = copy.deepcopy(state["task_sampler"])
    changed["terrain_stage"][0] = 1
    with pytest.raises(ValueError):
        term.sampler.validate_state_dict(changed)


def test_gate_requires_support_and_does_not_require_slope_braking():
    summary = passing_summary()
    for row in summary:
        row["braking"]["support_fraction"] = row["motion"]["support_fraction"] = 1
        row["braking"]["terrain_exposure_fraction"] = row["motion"]["terrain_exposure_fraction"] = 1
        if row["terrain"] == "slope":
            row["braking"]["quiet_fraction"] = row["motion"]["quiet_fraction"] = 0
            if row["name"] == "stop":
                row["motion"]["tracking_fraction"] = 0
    report = assess_capability_gate(summary, "digest", False, "teacher")
    assert report["passed"]
    validate_gate_report(report, False, "teacher", revision=9)
    with pytest.raises(ValueError):
        validate_gate_report(report, False, "teacher", revision=8)
    summary[0]["braking"]["support_fraction"] = 0
    summary[1]["braking"]["support_fraction"] = 0
    summary[2]["braking"]["support_fraction"] = 0
    assert not assess_capability_gate(summary, "digest", False, "teacher")["passed"]


def test_evaluation_uses_pyramid_starts_without_legacy_changes():
    cfg = S10Stage1DriveV9TeacherEnvCfg()
    configure_evaluation(cfg, gate_cases(False), stage1_gate=True)
    assert cfg.events.randomize_reset_base.params["slope_start_probability"] == 1
    assert cfg.scene.terrain.terrain_generator.size == (40, 40)
    slopes = [t for t in cfg.scene.terrain.terrain_generator.sub_terrains.values() if hasattr(t, "slope_range")]
    assert len(slopes) == 6
    assert cfg.events.randomize_actuator_gains is None
    old = S10Stage1DriveV8TeacherEnvCfg()
    configure_evaluation(old, gate_cases(False), stage1_gate=True)
    assert all(not hasattr(t, "slope_range") for t in old.scene.terrain.terrain_generator.sub_terrains.values())


def test_support_fraction_uses_planned_denominator_including_failures():
    times = np.arange(4, 16, 0.02)
    n = len(times)
    arrays = dict(
        time=times,
        done=np.zeros((n, 1), dtype=bool),
        velocity=np.zeros((n, 1, 3)),
        command=np.zeros((n, 1, 3)),
        wheel_speed=np.zeros((n, 1, 4)),
        contact=np.ones((n, 1, 4), dtype=bool),
        expected_contact=np.ones((n, 1, 4), dtype=bool),
        width=np.zeros((n, 1, 2)),
        q=np.zeros((n, 1, 16)),
        qd=np.zeros((n, 1, 16)),
        angles=np.zeros((n, 1, 2)),
        contact_slip=np.zeros((n, 1, 4)),
        torque=np.zeros((n, 1, 16)),
    )
    case = [dict(name="stop", command=(0, 0, 0), terrain="flat", angle=0, amplitude=0, repeat=0)]
    assert summarize(case, arrays, support_metrics=True)[0]["braking"]["support_fraction"] == 1
    arrays["done"][times >= 14] = True
    assert summarize(case, arrays, support_metrics=True)[0]["braking"]["support_fraction"] < 0.5
