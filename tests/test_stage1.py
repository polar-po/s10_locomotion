"""1단계의 명령·접촉 일정·승급·보상을 CPU에서 검사합니다. 물리 환경은 생성하지 않습니다."""

import copy
import inspect
import re
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

from isaaclab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg

from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import (
    Stage1VelocityCommand,
    stage1_curriculum,
    stopped,
    trot_reference,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg import S10Stage1DriveEnvCfg, S10Stage1WalkEnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards import (
    ActionSmoothness,
    knee_direction,
    nearest_ground,
    posture,
    stop_motion,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import LowRoughTerrainCfg


def tensor_view(value):
    return SimpleNamespace(torch=value)


def fake_env(walking=False, count=256, advanced=False, improved=False):
    cfg = S10Stage1WalkEnvCfg() if walking else S10Stage1DriveEnvCfg()
    cfg.commands.base_velocity.advanced_curriculum = advanced
    cfg.commands.base_velocity.improved_control = improved
    if not improved:
        # v2/v3/v4 회귀 검사는 당시 보상 계수로 유지합니다.
        cfg.rewards.track_ang_vel_z_exp.weight = 3.0
        cfg.rewards.wheel_rotation.weight = -0.5
        if walking:
            cfg.rewards.trot_contact.weight = 2.0
            cfg.rewards.swing_clearance.weight = -0.5
    if not advanced:
        cfg.rewards.mirror_posture.params["turning_weight"] = 0.0
    # 실제 Newton importer 순서: 다리 하나의 3관절 뒤에 그 다리의 바퀴가 옵니다.
    joint_names = [
        f"{leg}_{joint}_joint" for leg in ("fl", "fr", "hl", "hr") for joint in ("hipx", "hipy", "knee", "wheel")
    ]
    body_names = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]

    def lookup(patterns, names):
        patterns = [patterns] if isinstance(patterns, str) else patterns
        ids = [i for pattern in patterns for i, name in enumerate(names) if re.fullmatch(pattern, name)]
        return ids, [names[i] for i in ids]

    q = torch.tensor([cfg.scene.robot.init_state.joint_pos[name] for name in joint_names]).repeat(count, 1)
    wheel_positions = torch.tensor(
        [[0.23, 0.18, 0.081], [0.23, -0.18, 0.081], [-0.23, 0.18, 0.081], [-0.23, -0.18, 0.081]]
    ).repeat(count, 1, 1)
    data = SimpleNamespace(
        joint_pos=tensor_view(q.clone()),
        default_joint_pos=tensor_view(q.clone()),
        joint_vel=tensor_view(torch.zeros_like(q)),
        root_lin_vel_b=tensor_view(torch.zeros(count, 3)),
        root_ang_vel_b=tensor_view(torch.zeros(count, 3)),
        root_pos_w=tensor_view(torch.tensor([0.0, 0.0, 0.40]).repeat(count, 1)),
        body_pos_w=tensor_view(wheel_positions),
        root_quat_w=tensor_view(torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(count, 1)),
        root_lin_vel_w=tensor_view(torch.zeros(count, 3)),
        root_ang_vel_w=tensor_view(torch.zeros(count, 3)),
        projected_gravity_b=tensor_view(torch.tensor([0.0, 0.0, -1.0]).repeat(count, 1)),
        joint_acc=tensor_view(torch.zeros_like(q)),
        applied_torque=tensor_view(torch.zeros_like(q)),
        soft_joint_pos_limits=tensor_view(torch.tensor([-2.7, 2.7]).repeat(count, 16, 1)),
        body_lin_vel_w=tensor_view(torch.zeros(count, 4, 3)),
    )
    robot = SimpleNamespace(
        data=data,
        actuators=SimpleNamespace(applied_effort=data.applied_torque),
        find_joints=lambda p, **_: lookup(p, joint_names),
        find_bodies=lambda p, **_: lookup(p, body_names),
    )
    contact = SimpleNamespace(
        find_bodies=lambda p, **_: lookup(p, body_names),
        data=SimpleNamespace(net_forces_w_history=tensor_view(torch.zeros(count, 3, 4, 3))),
    )

    class Scene(dict):
        pass

    scene = Scene(
        robot=robot,
        contact_forces=contact,
        height_scanner=SimpleNamespace(data=SimpleNamespace(ray_hits_w=tensor_view(torch.zeros(count, 4, 3)))),
    )
    scene.env_origins = torch.zeros(count, 3)
    scene.sensors = {"contact_forces": contact}
    scene.terrain = SimpleNamespace(
        cfg=cfg.scene.terrain,
        update_env_origins=lambda *args: None,
        terrain_levels=torch.zeros(count, dtype=torch.long),
    )
    env = SimpleNamespace(
        cfg=cfg,
        scene=scene,
        num_envs=count,
        device="cpu",
        step_dt=0.02,
        common_step_counter=0,
        episode_length_buf=torch.ones(count, dtype=torch.long),
        sim=SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda _: None)),
        termination_manager=SimpleNamespace(terminated=torch.zeros(count, dtype=torch.bool)),
        action_manager=SimpleNamespace(action=torch.zeros(count, 16), prev_action=torch.zeros(count, 16)),
    )
    command = Stage1VelocityCommand(cfg.commands.base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: command, get_command=lambda _: command.command)
    return env, command


@pytest.mark.parametrize("cls,mode", [(S10Stage1DriveEnvCfg, "Drive"), (S10Stage1WalkEnvCfg, "Walk")])
def test_task_config_and_manager_signatures_without_simulation(cls, mode):
    cfg = cls()
    cfg.validate()
    assert gym.spec(f"Research-S10-Stage1-{mode}")
    term_types = (CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg)
    for group in (
        cfg.curriculum,
        cfg.events,
        cfg.rewards,
        cfg.terminations,
        cfg.observations.policy,
        cfg.observations.critic,
    ):
        for term in vars(group).values():
            if not isinstance(term, term_types):
                continue
            is_class = inspect.isclass(term.func)
            function = term.func.__call__ if is_class else term.func
            args = ([None] if is_class else []) + [None]
            if isinstance(term, (CurriculumTermCfg, EventTermCfg)):
                args.append(None)
            inspect.signature(function).bind(*args, **term.params)


@pytest.mark.parametrize("cls", [S10Stage1DriveEnvCfg, S10Stage1WalkEnvCfg])
def test_stage1_height_sensors_query_only_global_terrain(cls):
    cfg = cls()
    assert cfg.scene.height_scanner.global_world_only is True
    assert cfg.scene.height_scanner_base.global_world_only is True


@pytest.mark.parametrize("walking", [False, True])
def test_initial_commands_never_bypass_speed_curriculum(walking):
    env, command = fake_env(walking)
    command.reset()
    bounds = torch.tensor(command.cfg.initial_ranges)
    assert (command.target >= bounds[:, 0]).all()
    assert (command.target <= bounds[:, 1]).all()
    command.reset(slice(0, 3))
    command.compute(0.02)
    assert torch.isfinite(command.command).all()
    assert command.command[:, :2].norm(dim=1).max() <= bounds[0, 1] + 1e-6
    if not walking:
        assert torch.count_nonzero(command.command[:, 1]) == 0
    assert env.cfg.observations.policy.height_scan is None


def test_stationary_yaw_is_not_standing_and_small_walking_command_survives():
    actual = stopped(torch.tensor([[0.0, 0.0, 0.5], [0.08, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    assert actual.tolist() == [False, False, True]


def test_trot_has_diagonal_pairing_double_support_and_standing_contacts():
    phase = torch.tensor([0.0, 0.3, 0.5, 0.8, 0.3])
    amplitude = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0])
    contact, height = trot_reference(phase, amplitude)
    assert torch.equal(contact[:, 0], contact[:, 3])
    assert torch.equal(contact[:, 1], contact[:, 2])
    assert contact[0].all() and contact[2].all() and contact[-1].all()
    assert contact[1].tolist() == [True, False, False, True]
    assert contact[3].tolist() == [False, True, True, False]
    assert height.max() == pytest.approx(0.05)
    assert torch.count_nonzero(height[-1]) == 0


def test_partial_reset_does_not_reset_other_robots_gait_or_command():
    _, term = fake_env(True, 4)
    term.phase.fill_(0.3)
    term.gait_amplitude.fill_(1)
    term.vel_command_b.fill_(0.2)
    term.reset(torch.tensor([1, 3]))
    assert term.phase.tolist() == pytest.approx([0.3, 0, 0.3, 0])
    assert (term.command[[0, 2]] == 0.2).all()
    assert torch.count_nonzero(term.command[[1, 3]]) == 0


def test_curriculum_rejects_standing_and_poor_upper_speed_tracking():
    env, term = fake_env(count=256)
    stage1_curriculum(env, slice(None))
    assert term.progress == 0
    term.moving_steps.fill_(100)
    term.near_limit_steps.fill_(20)
    stage1_curriculum(env, slice(None))
    assert term.progress == 0  # 넘어지지 않는 것만으로 승급하면 안 됩니다.
    term.near_limit_good.fill_(20)
    env.termination_manager.terminated[:40] = True
    stage1_curriculum(env, slice(None))
    assert term.progress == 0  # 90% 생존 기준 미달.
    env.termination_manager.terminated.zero_()
    stage1_curriculum(env, slice(None))
    assert term.progress == 0  # 이동만 잘하고 정지를 못하면 속도를 올리지 않습니다.
    term.stopped_steps.fill_(100)
    term.standing_good_steps.fill_(100)
    stage1_curriculum(env, slice(None))
    assert term.limits[0, 1] == pytest.approx(0.6)


def test_good_rest_pose_and_knee_flip_penalty_are_distinct():
    env, term = fake_env(count=4)
    assert torch.count_nonzero(posture(env)) == 0
    assert torch.count_nonzero(knee_direction(env)) == 0
    env.scene["robot"].data.joint_pos.torch[:, term.knee_ids] *= -1
    env.common_step_counter += 1
    assert (knee_direction(env) > 0).all()
    term.vel_command_b[:, 2] = 0.5
    env.scene["robot"].data.root_ang_vel_b.torch[:, 2] = 0.5
    env.common_step_counter += 1
    assert torch.count_nonzero(stop_motion(env)) == 0


def test_ground_query_ignores_invalid_rays_and_falls_back_finitely():
    hits = torch.tensor(
        [[[float("inf"), 0, float("inf")], [1.0, 0, 0.2]], [[float("nan"), 0, 0], [float("inf"), 0, 0]]]
    )
    ground = nearest_ground(hits, torch.zeros(2, 4, 3), torch.tensor([0.0, 0.4]))
    torch.testing.assert_close(ground, torch.tensor([[0.2] * 4, [0.4] * 4]))


def test_second_action_difference_resets_per_environment():
    env = SimpleNamespace(
        num_envs=2,
        device="cpu",
        action_manager=SimpleNamespace(action=torch.ones(2, 16), prev_action=torch.ones(2, 16)),
    )
    term = ActionSmoothness(SimpleNamespace(), env)
    term(env)
    term(env)
    term.reset(torch.tensor([0]))
    env.action_manager.action.fill_(2)
    cost = term(env)
    assert cost[0] == 0 and cost[1] > 0


def test_rough_height_actually_depends_on_difficulty_without_simulation():
    cfg = LowRoughTerrainCfg(
        size=(2.0, 2.0),
        horizontal_scale=0.1,
        vertical_scale=0.001,
        noise_range=(-0.005, 0.005),
        noise_step=0.001,
        downsampled_scale=0.2,
        border_width=0.25,
    )
    low, _ = cfg.function(0.0, cfg)
    high, _ = cfg.function(1.0, cfg)
    assert abs(low[0].vertices[:, 2]).max() <= 0.0051
    assert abs(high[0].vertices[:, 2]).max() <= 0.0301
    assert high[0].vertices[:, 2].std() > low[0].vertices[:, 2].std()


@pytest.mark.parametrize(
    "mode,fast_forward,fast_backward,sideways",
    [
        ("Drive", 1.5, -1.5, 0.0),
        ("Walk", 0.8, -0.8, 0.25),
    ],
)
def test_stage1_keyboard_resolves_task_and_preserves_walking_phase(mode, fast_forward, fast_backward, sideways):
    from s10_locomotion.playback import (
        Stage1KeyboardVelocityCommand,
        parse_args,
        prepare_configs,
        stage1_keyboard_velocity,
    )

    args, overrides = parse_args(["--checkpoint", "/unused/model.pt", "--task", f"Research-S10-Stage1-{mode}"])
    cfg, agent = prepare_configs(args, overrides)
    cfg.validate()
    assert cfg.commands.base_velocity.class_type is Stage1KeyboardVelocityCommand
    assert cfg.curriculum.forward_speed is None
    assert not cfg.commands.base_velocity.curriculum_enabled
    assert agent.max_iterations == 5000
    assert stage1_keyboard_velocity({"i", "shift"}.__contains__, cfg.commands.base_velocity)[0] == fast_forward
    assert stage1_keyboard_velocity({"k", "shift"}.__contains__, cfg.commands.base_velocity)[0] == fast_backward
    assert stage1_keyboard_velocity({"j", "shift"}.__contains__, cfg.commands.base_velocity)[1] == sideways
    if mode == "Walk":
        assert cfg.observations.policy.gait_phase is not None


@pytest.mark.parametrize("cls", (S10Stage1DriveEnvCfg, S10Stage1WalkEnvCfg))
def test_forward_reverse_commands_stay_symmetric_throughout_speed_curriculum(cls):
    cfg = cls().commands.base_velocity
    initial = torch.tensor(cfg.initial_ranges)
    final = torch.tensor([cfg.ranges.lin_vel_x, cfg.ranges.lin_vel_y, cfg.ranges.ang_vel_z])
    for progress in (0.0, 0.4, 1.0):
        bounds = initial + progress * (final - initial)
        assert bounds[0, 0] == pytest.approx(-float(bounds[0, 1]))


@pytest.mark.parametrize("walking", [False, True])
def test_every_active_reward_accepts_proxy_data_and_is_finite(walking):
    from isaaclab.managers import SceneEntityCfg

    env, _ = fake_env(walking, count=4)
    for name, term in vars(env.cfg.rewards).items():
        if not isinstance(term, RewardTermCfg):
            continue
        params = copy.deepcopy(term.params)
        for value in params.values():
            if not isinstance(value, SceneEntityCfg):
                continue
            if value.joint_names is not None:
                value.joint_ids = env.scene[value.name].find_joints(value.joint_names)[0]
            if value.body_names is not None:
                value.body_ids = env.scene[value.name].find_bodies(value.body_names)[0]
        function = term.func(term, env) if inspect.isclass(term.func) else term.func
        value = function(env, **params)
        assert value.shape == (4,), name
        assert torch.isfinite(value).all(), name


def test_regularization_is_active_even_at_initial_terrain_level(monkeypatch):
    from s10_locomotion.tasks.locomotion.mdp import rewards as original_rewards

    monkeypatch.setattr(original_rewards, "gait_level", 0.0)
    env, term = fake_env(count=2)
    env.scene["robot"].actuators.applied_effort.torch.fill_(1.0)
    env.action_manager.action.fill_(1.0)
    torque_term = env.cfg.rewards.joint_torques_l2
    asset_cfg = copy.deepcopy(torque_term.params["asset_cfg"])
    asset_cfg.joint_ids = term.leg_ids
    assert (torque_term.func(env, asset_cfg=asset_cfg) > 0).all()
    assert (env.cfg.rewards.action_rate_l2.func(env) > 0).all()


def test_observation_keeps_every_leg_joint_when_native_order_differs():
    from isaaclab.managers import SceneEntityCfg

    from s10_locomotion.tasks.locomotion.config.s10.events import joint_pos_without_wheel

    env, term = fake_env(count=2)
    data = env.scene["robot"].data
    data.joint_pos.torch += torch.arange(1, 17)
    requested = term.leg_ids + term.wheel_joint_ids
    result = joint_pos_without_wheel(
        env,
        SceneEntityCfg("robot", joint_ids=requested),
        SceneEntityCfg("robot", joint_ids=term.wheel_joint_ids),
    )
    expected = torch.tensor([1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 0, 0, 0, 0]).float()
    torch.testing.assert_close(result, expected.repeat(2, 1))


def test_reset_clears_wheel_positions_and_velocities_only_in_selected_envs():
    from isaaclab.managers import SceneEntityCfg

    from s10_locomotion.tasks.locomotion.config.s10.events import reset_stage1_joints

    env, term = fake_env(count=3)
    robot = env.scene["robot"]
    data = robot.data
    data.default_joint_vel = tensor_view(torch.zeros(3, 16))
    data.soft_joint_vel_limits = tensor_view(torch.full((3, 16), 100.0))
    data.joint_pos.torch[:, term.wheel_joint_ids] = 99
    data.joint_vel.torch.fill_(13)

    def write(tensor, values, joints, envs):
        tensor[envs[:, None], joints] = values

    robot.write_joint_position_to_sim_index = lambda position, joint_ids, env_ids: write(
        data.joint_pos.torch, position, joint_ids, env_ids
    )
    robot.write_joint_velocity_to_sim_index = lambda velocity, joint_ids, env_ids: write(
        data.joint_vel.torch, velocity, joint_ids, env_ids
    )
    reset_stage1_joints(
        env,
        torch.tensor([1]),
        (0.02, 0.02),
        (0, 0),
        SceneEntityCfg("robot", joint_ids=term.leg_ids),
        SceneEntityCfg("robot", joint_ids=term.wheel_joint_ids),
    )
    assert torch.count_nonzero(data.joint_vel.torch[1]) == 0
    assert (data.joint_vel.torch[[0, 2]] == 13).all()
    assert torch.count_nonzero(data.joint_pos.torch[1, term.wheel_joint_ids]) == 0
    assert (data.joint_pos.torch[[0, 2]][:, term.wheel_joint_ids] == 99).all()
    torch.testing.assert_close(
        data.joint_pos.torch[1, term.leg_ids], data.default_joint_pos.torch[1, term.leg_ids] + 0.02
    )


def test_large_posture_errors_keep_growing_and_hipx_is_stronger():
    from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards import unit_error

    env, term = fake_env(count=1)
    q = env.scene["robot"].data.joint_pos.torch
    q[:, term.leg_ids[0]] += 0.3
    first = posture(env).clone()
    q[:, term.leg_ids[0]] += 0.3
    env.common_step_counter += 1
    torch.testing.assert_close(posture(env), first * 4)
    q.copy_(env.scene["robot"].data.default_joint_pos.torch)
    q[:, term.leg_ids[1]] += 0.3
    env.common_step_counter += 1
    torch.testing.assert_close(posture(env), first / 4)
    values = unit_error(torch.tensor([0.5, 1.0, 10.0]), 1.0)
    assert values[2] > values[1] > values[0] > 0


def test_rewards_and_tracking_metrics_use_same_yaw_aligned_velocity():
    from isaaclab.utils.math import quat_from_euler_xyz

    env, term = fake_env(count=2)
    data = env.scene["robot"].data
    data.root_quat_w.torch[:] = quat_from_euler_xyz(
        torch.zeros(2), torch.full((2,), 0.5), torch.full((2,), 1.57079632679)
    )
    data.root_lin_vel_w.torch[:, 1] = 0.5
    data.root_lin_vel_b.torch[:, 0] = 0.5 * torch.cos(torch.tensor(0.5))
    data.root_ang_vel_w.torch[:, 2] = 0.4
    data.root_ang_vel_b.torch[:, 2] = 0.4 * torch.cos(torch.tensor(0.5))
    term.vel_command_b[:] = torch.tensor([0.5, 0, 0.4])
    term.segment_age.fill_(1)
    term._update_metrics()
    assert term.metrics["error_vel_xy"].max() < 1e-6
    assert term.metrics["error_vel_yaw"].max() < 1e-6
    for name in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp"):
        cfg = getattr(env.cfg.rewards, name)
        torch.testing.assert_close(cfg.func(env, **cfg.params), torch.ones(2))


def test_oscillation_does_not_accumulate_forward_progress_or_terrain_promotion():
    env, term = fake_env(count=2)
    term.vel_command_b[:, 0] = 0.2
    term.segment_age.fill_(1)
    velocity = env.scene["robot"].data.root_lin_vel_w.torch
    velocity[:, 0] = 0.4
    term._update_metrics()
    velocity[:, 0] = -0.4
    term._update_metrics()
    torch.testing.assert_close(term.distance, torch.zeros(2))
    changes = []
    env.scene.terrain.update_env_origins = lambda ids, up, down: changes.append((up.clone(), down.clone()))
    term.target_distance.fill_(1)
    term.distance.fill_(1)
    stage1_curriculum(env, slice(None))
    assert not changes[-1][0].any()  # 충분히 움직였어도 타일을 통과하지 않았습니다.
    term.traversed.fill_(True)
    stage1_curriculum(env, slice(None))
    assert changes[-1][0].all()


def test_standing_success_requires_pose_contacts_and_no_drift():
    env, term = fake_env(count=2)
    term.segment_age.fill_(1)
    env.scene["contact_forces"].data.net_forces_w_history.torch[..., 2] = 20
    term._update_metrics()
    torch.testing.assert_close(term.standing_good_steps, torch.ones(2))
    env.scene["robot"].data.joint_pos.torch[1, term.leg_ids[0]] += 0.5
    env.scene["contact_forces"].data.net_forces_w_history.torch[0, :, 0] = 0
    term._update_metrics()
    torch.testing.assert_close(term.standing_good_steps, torch.ones(2))


def test_checkpoint_revision_mismatch_is_rejected(tmp_path):
    from s10_locomotion.playback import validate_checkpoint_revision

    params = tmp_path / "params"
    params.mkdir()
    (params / "env.yaml").write_text("scene: {}\n")
    with pytest.raises(ValueError, match="v2/v3"):
        validate_checkpoint_revision(tmp_path / "model.pt", S10Stage1DriveEnvCfg())
    (params / "env.yaml").write_text("stage1_revision: 2\n")
    validate_checkpoint_revision(tmp_path / "model.pt", S10Stage1DriveEnvCfg())


def test_standing_metrics_exclude_episodes_without_standing_samples():
    _, term = fake_env(count=2)
    term.stopped_steps[:] = torch.tensor([10.0, 0.0])
    term.metrics["stop_drift"][:] = torch.tensor([1.0, 0.0])
    values = term.reset()
    assert values["stop_drift"] == pytest.approx(0.1)


def test_standing_failures_are_not_excluded_from_curriculum_survival():
    env, term = fake_env(count=256)
    env.termination_manager.terminated.fill_(True)
    # 명령이 0이고 0.8초 유지 전에 쓰러져도 실패 에피소드로 집계해야 합니다.
    stage1_curriculum(env, slice(None))
    assert term.last_window[0] == 0
    assert term.progress == 0


def test_missing_ground_data_cannot_count_as_standing_success():
    env, term = fake_env(count=1)
    term.segment_age.fill_(1)
    env.scene["contact_forces"].data.net_forces_w_history.torch[..., 2] = 20
    env.scene["height_scanner"].data.ray_hits_w.torch.fill_(float("inf"))
    term._update_metrics()
    assert term.standing_good_steps[0] == 0
    assert term.metrics["invalid_height_rays"][0] == 1


def test_zero_action_check_configuration_is_separate_from_training():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts/check_stage1.py"
    spec = importlib.util.spec_from_file_location("s10_stage1_physics_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = module.configure_check(S10Stage1DriveEnvCfg())
    assert cfg.scene.num_envs == 1
    assert cfg.scene.height_scanner.global_world_only is True
    assert cfg.scene.height_scanner_base.global_world_only is True
    assert list(cfg.scene.terrain.terrain_generator.sub_terrains) == ["flat"]
    assert cfg.events.randomize_actuator_gains is None
    assert cfg.commands.base_velocity.initial_ranges == ((0, 0),) * 3
    assert cfg.scene.robot.actuators["joint"].pos_bias_range == (0, 0)
    original = S10Stage1DriveEnvCfg()
    assert original.scene.num_envs == 4096
    assert original.scene.robot.actuators["joint"].pos_bias_range == (-0.1, 0.1)
    assert original.commands.base_velocity.initial_ranges[0] == (-0.5, 0.5)


def test_check_floor_mesh_compiles_in_mujoco_without_simulation():
    import importlib.util
    from pathlib import Path

    import mujoco

    from isaaclab.terrains import TerrainGenerator

    path = Path(__file__).resolve().parents[1] / "scripts/check_stage1.py"
    spec = importlib.util.spec_from_file_location("s10_stage1_floor_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = module.configure_check(S10Stage1DriveEnvCfg())
    terrain = TerrainGenerator(cfg.scene.terrain.terrain_generator, device="cpu")
    mesh = terrain.terrain_mesh
    assert mesh.vertices[:, 2].max() == pytest.approx(0)
    assert mesh.volume > 0
    model = mujoco.MjSpec()
    model.add_mesh(name="floor", uservert=mesh.vertices.flatten().tolist(), userface=mesh.faces.flatten().tolist())
    model.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="floor")
    assert model.compile().nmesh == 1


@pytest.mark.parametrize("task", ["Research-S10-Stage1-Drive", "Research-S10-Stage1-Walk"])
def test_zero_action_check_consumes_visualizer_args_before_hydra(monkeypatch, task):
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts/check_stage1.py"
    spec = importlib.util.spec_from_file_location("s10_stage1_cli_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class SimulationNotStarted(Exception):
        pass

    def stop_before_simulation(cfg, args):
        assert args.visualizer == ["newton_gl"]
        assert args.task == task
        assert cfg.scene.num_envs == 1
        assert cfg.scene.height_scanner.global_world_only is True
        assert cfg.scene.height_scanner_base.global_world_only is True
        assert cfg.commands.base_velocity.initial_ranges == ((0, 0),) * 3
        raise SimulationNotStarted

    monkeypatch.setattr(sys, "argv", [str(path), "--task", task, "--viz", "newton_gl"])
    monkeypatch.setattr(module, "launch_simulation", stop_before_simulation)
    with pytest.raises(SimulationNotStarted):
        module.main()


def walking_case(kind="trot", speed=0.3, improved=False):
    """운동을 시뮬레이션하지 않고 한 주기의 가상 상태들을 구성합니다."""
    env, term = fake_env(walking=True, count=200, advanced=improved, improved=improved)
    term.phase[:] = (torch.arange(env.num_envs) + 0.5) / env.num_envs
    term.gait_amplitude.fill_(1)
    term.segment_age.fill_(1)
    term.vel_command_b[:, 0] = speed
    data = env.scene["robot"].data
    data.root_lin_vel_w.torch[:, 0] = speed
    expected, target_height = trot_reference(term.phase, term.gait_amplitude)
    contact = expected.clone()
    clearance = target_height.clone()
    if kind in {"rolling", "stationary"}:
        contact.fill_(True)
        clearance.zero_()
        if kind == "rolling":
            data.joint_vel.torch[:, term.wheel_joint_ids] = speed / 0.081
            data.body_lin_vel_w.torch[..., 0] = speed
        else:
            data.root_lin_vel_w.torch.zero_()
    elif kind == "opposite":
        contact = ~expected
    elif kind == "flight":
        contact.fill_(False)
    elif kind == "dragging":
        clearance = torch.where(expected, 0.0, 0.001)
    data.body_pos_w.torch[..., 2] = clearance + 0.081
    env.scene["contact_forces"].data.net_forces_w_history.torch[..., 2] = contact[:, None] * 20.0
    return env, term


def walking_reward_components(env):
    """이번에 바뀐 보행 항목의 계수 적용 값을 반환합니다. dt는 공통이라 생략합니다."""
    names = (
        "track_lin_vel_xy_exp",
        "track_ang_vel_z_exp",
        "trot_contact",
        "swing_clearance",
        "wheel_rotation",
        "walking_contact_motion",
    )
    return {
        name: cfg.weight * cfg.func(env, **cfg.params) for name in names for cfg in [getattr(env.cfg.rewards, name)]
    }


@pytest.mark.parametrize("kind", ["rolling", "stationary", "opposite", "flight", "dragging"])
def test_walking_objectives_prefer_trot_to_known_alternatives(kind):
    ideal, _ = walking_case()
    alternative, _ = walking_case(kind)
    ideal_score = sum(walking_reward_components(ideal).values()).mean()
    alternative_score = sum(walking_reward_components(alternative).values()).mean()
    assert ideal_score > alternative_score + 1.0


def test_all_grounded_rolling_gets_no_trot_bonus_or_full_tracking_reward():
    from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards import walking_tracking_gate

    env, _ = walking_case("rolling")
    components = walking_reward_components(env)
    assert torch.count_nonzero(components["trot_contact"]) == 0
    # 이중 지지 20%는 1, 나머지 80%는 학습 신호를 위한 하한 0.25입니다.
    assert walking_tracking_gate(env).mean() == pytest.approx(0.4)
    assert components["wheel_rotation"].mean() < -5


def test_walking_rewards_leave_tracking_signal_and_do_not_reward_flight():
    from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards import walking_tracking_gate

    env, _ = walking_case("flight")
    assert (walking_tracking_gate(env) >= 0.25).all()
    assert (walking_reward_components(env)["trot_contact"] <= 0).all()


def test_walking_stop_rewards_do_not_ask_for_steps():
    from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards import walking_tracking_gate

    env, term = walking_case("stationary", speed=0)
    # 정지 전환 중 위상 진폭이 남아 있어도 정지 명령이 우선합니다.
    assert (term.gait_amplitude == 1).all()
    components = walking_reward_components(env)
    assert torch.count_nonzero(components["trot_contact"]) == 0
    assert torch.count_nonzero(components["swing_clearance"]) == 0
    assert (walking_tracking_gate(env) == 1).all()
    assert (components["track_lin_vel_xy_exp"] == 5).all()
    assert (components["track_ang_vel_z_exp"] == 3).all()


def test_walking_wheel_rotation_counts_stance_but_not_airborne_wheels():
    env, term = walking_case()
    expected, _ = trot_reference(term.phase, term.gait_amplitude)
    data = env.scene["robot"].data
    data.joint_vel.torch[:, term.wheel_joint_ids] = (~expected) * 10.0
    assert torch.count_nonzero(walking_reward_components(env)["wheel_rotation"]) == 0
    data.joint_vel.torch[:, term.wheel_joint_ids] = expected * 10.0
    env.common_step_counter += 1
    first = walking_reward_components(env)["wheel_rotation"].clone()
    data.joint_vel.torch[:, term.wheel_joint_ids] *= 2
    env.common_step_counter += 1
    second = walking_reward_components(env)["wheel_rotation"]
    assert (second < first).all()  # 큰 회전도 포화하지 않습니다.


@pytest.mark.parametrize("kind", ["rolling", "flight", "opposite", "dragging"])
def test_walking_metrics_reject_false_trot_even_with_perfect_tracking(kind):
    env, term = walking_case(kind)
    term._update_metrics()
    assert term.walking_good_steps.sum() / term.walking_steps.sum() < 0.8
    if kind == "rolling":
        assert term.metrics["swing_lift"].sum() == 0
        assert term.near_limit_good.sum() < term.near_limit_steps.sum() * 0.8


def test_walking_curriculum_requires_gait_for_speed_and_terrain_promotion():
    env, term = walking_case("rolling")
    term._update_metrics()
    # 속도·정지·생존은 모두 통과했어도 보행 품질이 없으면 승급하면 안 됩니다.
    term.near_limit_steps.fill_(20)
    term.near_limit_good.fill_(20)
    term.stopped_steps.fill_(100)
    term.standing_good_steps.fill_(100)
    term.walking_steps.fill_(100)
    term.walking_good_steps.zero_()
    term.traversed.fill_(True)
    term.target_distance.fill_(1)
    term.distance.fill_(1)
    updates = []
    env.scene.terrain.update_env_origins = lambda ids, up, down: updates.append(up.clone())
    stage1_curriculum(env, slice(None))
    assert term.progress == 0
    assert not updates[-1].any()
    term.walking_good_steps.fill_(100)
    stage1_curriculum(env, slice(None))
    assert term.progress > 0
    assert updates[-1].all()


def test_walking_metrics_use_swing_opportunities_and_reset_per_environment():
    env, term = walking_case()
    term._update_metrics()
    term._update_metrics()
    values = term.reset(torch.arange(100))
    assert values["walking_pass"] == pytest.approx(1)
    assert values["swing_lift"] == pytest.approx(1)
    assert values["stance_contact"] == pytest.approx(1)
    assert (term.walking_steps[:100] == 0).all()
    assert (term.walking_steps[100:] == 2).all()


@pytest.mark.parametrize("command", [(0.3, 0, 0), (-0.2, 0, 0), (0, 0.1, 0), (0, 0, 0.3)])
def test_walking_tracking_gate_also_covers_lateral_reverse_and_turning(command):
    for kind in ("trot", "rolling"):
        env, term = walking_case(kind)
        term.vel_command_b[:] = torch.tensor(command)
        data = env.scene["robot"].data
        data.root_lin_vel_w.torch[:, :2] = torch.tensor(command[:2])
        data.root_ang_vel_w.torch[:, 2] = command[2]
        values = walking_reward_components(env)
        factor = 1.0 if kind == "trot" else 0.4
        assert values["track_lin_vel_xy_exp"].mean() == pytest.approx(5 * factor)
        assert values["track_ang_vel_z_exp"].mean() == pytest.approx(3 * factor)


def test_trot_preference_survives_a_synthetic_leg_effort_budget():
    from isaaclab.managers import SceneEntityCfg

    # 운동학·동역학 해가 아니라 정규화 비용이 가점을 뒤집는지 보는 수치 검사입니다.
    scores = {}
    for kind in ("trot", "rolling", "stationary"):
        env, term = walking_case(kind)
        if kind == "trot":
            data = env.scene["robot"].data
            data.joint_pos.torch[:, term.leg_ids] += 0.25
            data.applied_torque.torch[:, term.leg_ids] = 30
            data.joint_acc.torch[:, term.leg_ids] = 100
            data.root_lin_vel_b.torch[:, 2] = 0.2
            data.root_ang_vel_b.torch[:, :2] = 0.4
            env.action_manager.action[:, :12] = 1
        total = torch.zeros(env.num_envs)
        for cfg in vars(env.cfg.rewards).values():
            if not isinstance(cfg, RewardTermCfg):
                continue
            params = copy.deepcopy(cfg.params)
            for entity in params.values():
                if not isinstance(entity, SceneEntityCfg):
                    continue
                if entity.joint_names is not None:
                    entity.joint_ids = env.scene[entity.name].find_joints(entity.joint_names)[0]
                if entity.body_names is not None:
                    entity.body_ids = env.scene[entity.name].find_bodies(entity.body_names)[0]
            function = cfg.func(cfg, env) if inspect.isclass(cfg.func) else cfg.func
            if isinstance(function, ActionSmoothness):
                function.age.fill_(2)
            total += cfg.weight * function(env, **params)
        scores[kind] = total.mean().item()
    assert scores["trot"] > max(scores["rolling"], scores["stationary"]) + 1.0
