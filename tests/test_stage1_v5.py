"""v5 보상 선호·반전·명령·체크포인트의 CPU 검사. 물리 환경/학습 루프는 실행하지 않습니다."""

import math
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from test_stage1 import fake_env, walking_case, walking_reward_components

from isaaclab.managers import ObservationTermCfg

from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

from s10_locomotion.playback import (
    Stage1KeyboardVelocityCommand,
    parse_args,
    prepare_configs,
    validate_checkpoint_revision,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import stage1_curriculum
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg import (
    S10Stage1DriveEnvCfg,
    S10Stage1DrivePPORunnerCfg,
    S10Stage1WalkEnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards import (
    standing_level,
    standing_posture,
    standing_quality,
    swing_clearance,
    swing_height_shortfall,
    track_linear_velocity,
    track_yaw_velocity,
    walk_track_yaw_velocity,
    yaw_drift,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.symmetry import augment, joint_reflection, observation_reflection
from s10_locomotion.training import S10OnPolicyRunner, create_training_runner, curriculum_state, restore_progress


def v5_env(walking=False, count=256):
    return fake_env(walking=walking, count=count, advanced=True, improved=True)


def observation_fixture(env):
    sizes = dict(
        base_lin_vel=3,
        base_ang_vel=3,
        projected_gravity=3,
        velocity_commands=3,
        joint_pos=16,
        joint_vel=16,
        actions=16,
        height_scan=187,
        gait_phase=2,
    )
    terms = {
        group: [
            name
            for name, value in vars(getattr(env.cfg.observations, group)).items()
            if isinstance(value, ObservationTermCfg)
        ]
        for group in ("policy", "critic")
    }
    env.observation_manager = SimpleNamespace(
        active_terms=terms,
        group_obs_term_dim={group: [(sizes[name],) for name in names] for group, names in terms.items()},
    )
    return TensorDict(
        {group: torch.randn(env.num_envs, sum(sizes[name] for name in names)) for group, names in terms.items()},
        batch_size=[env.num_envs],
    )


def wrapped_fixture(walking=False):
    env, term = v5_env(walking=walking, count=4)
    obs = observation_fixture(env)
    terrain = env.scene.terrain
    terrain.terrain_types = torch.arange(4)
    terrain.terrain_origins = torch.randn(10, 20, 3)
    terrain.env_origins = env.scene.env_origins
    calls = []

    def reset():
        calls.append("reset")
        term.reset()
        return obs, {}

    wrapped = SimpleNamespace(
        unwrapped=env,
        num_envs=4,
        num_actions=16,
        device="cpu",
        cfg=env.cfg,
        get_observations=lambda: obs,
        reset=reset,
    )
    wrapped.step = lambda _: pytest.fail("검사 중 물리 step을 실행하면 안 됩니다.")
    return env, term, wrapped, obs, calls


def test_standing_keeps_dense_signal_and_penalizes_symmetric_inward_pose():
    env, term = v5_env(count=2)
    data = env.scene["robot"].data
    env.scene["contact_forces"].data.net_forces_w_history.torch[..., 2] = 20
    assert standing_quality(env).eq(1).all()
    data.root_lin_vel_w.torch[:, 0] = 0.02
    data.joint_vel.torch[:, term.wheel_joint_ids] = 0.02 / 0.081
    env.common_step_counter += 1
    imperfect = standing_quality(env).clone()
    assert imperfect.gt(0.5).all() and imperfect.lt(1).all()
    data.root_lin_vel_w.torch[:, 0] = 0.01
    env.common_step_counter += 1
    assert standing_quality(env).gt(imperfect).all()
    # 좌우가 대칭이어도 안으로 모은 hipx는 정지 중립 오차입니다.
    data.joint_pos.torch[:, term.leg_ids[0]] += 0.12
    data.joint_pos.torch[:, term.leg_ids[3]] -= 0.12
    data.projected_gravity_b.torch[:, 1] = math.sin(math.radians(1))
    env.common_step_counter += 1
    assert standing_posture(env).gt(0).all()
    assert standing_level(env).gt(0).all()  # 3도 이하에도 연속 오차가 있습니다.
    term.vel_command_b[:, 2] = 0.3
    env.common_step_counter += 1
    assert standing_quality(env).eq(0).all()
    assert standing_posture(env).eq(0).all()


def test_full_episode_rest_and_turns_both_directions_are_sampled_with_abrupt_changes():
    torch.manual_seed(12)
    env, term = v5_env(count=4096)
    term.reset()
    assert 0.08 < term.rest_episode.float().mean() < 0.12
    for _ in range(8):
        term._resample_command(torch.arange(env.num_envs))
        assert term.target[term.rest_episode].eq(0).all()
        moving = ~term.rest_episode
        turns = term.target[:, :2].norm(dim=1).eq(0) & term.target[:, 2].abs().ge(0.1) & moving
        assert turns.sum() > 250
        assert (turns & term.target[:, 2].gt(0)).sum() > 100
        assert (turns & term.target[:, 2].lt(0)).sum() > 100
        assert (term.ramp_duration == 0).sum() > 250
        assert term.target[:, 0].abs().max() <= term.limits[0, 1]


@pytest.mark.parametrize("kind", ("rolling", "stationary", "opposite", "flight", "dragging"))
def test_v5_trot_beats_known_rolling_and_contact_hacks(kind):
    correct, _ = walking_case(improved=True)
    other, _ = walking_case(kind, improved=True)

    def score(env):
        return sum(walking_reward_components(env).values()) - 0.75 * swing_height_shortfall(env)

    assert score(correct).mean() > score(other).mean() + 1


def test_one_rear_swing_foot_shortfall_cannot_hide_in_average():
    env, term = walking_case(improved=True)
    clean = swing_clearance(env).clone()
    assert clean.max() < 1e-10
    data = env.scene["robot"].data
    data.body_pos_w.torch[:, 2, 2] = 0.082  # HL 뒷발 하나를 낮게 끕니다.
    env.common_step_counter += 1
    assert swing_clearance(env).mean() > 0.1
    assert swing_height_shortfall(env).mean() > 0.1
    term._update_metrics()
    metrics = term.reset()
    assert metrics["hl_swing_height_error"] > metrics["fl_swing_height_error"] + 0.02


def test_walking_yaw_learning_is_not_gated_by_incomplete_gait_and_tracks_both_axes():
    env, _ = walking_case("rolling", improved=True)
    assert walk_track_yaw_velocity(env, "base_velocity", 0.5).eq(1).all()
    data = env.scene["robot"].data
    nominal = track_linear_velocity(env, "base_velocity", 0.25)
    data.root_lin_vel_w.torch[:, 1] = 0.15
    assert track_linear_velocity(env, "base_velocity", 0.25).lt(nominal).all()
    assert yaw_drift(env).eq(0).all()
    data.root_ang_vel_w.torch[:, 2] = 0.2
    assert yaw_drift(env).gt(0).all()


@pytest.mark.parametrize("direction", (-1, 1))
def test_yaw_reward_has_learning_signal_when_turning_is_initially_poor(direction):
    env, term = v5_env(count=1)
    term.vel_command_b[:, 2] = direction * 0.4
    rates = torch.zeros(1, 3, requires_grad=True)
    env.scene["robot"].data.root_ang_vel_w.torch = rates
    reward = track_yaw_velocity(env, "base_velocity", 0.5)
    reward.sum().backward()
    assert rates.grad[0, 2] * direction > 0.1


def test_terrain_cannot_advance_by_distance_while_ignoring_turn_commands():
    env, term = v5_env()
    captured = []
    env.scene.terrain.update_env_origins = lambda ids, up, down: captured.append(up.clone())
    term.moving_steps.fill_(200)
    term.target_distance.fill_(1)
    term.distance.fill_(1)
    term.advanced_counts["exposure_steps"].fill_(150)
    term.metrics["tracking_pass"].fill_(150)
    term.advanced_counts["combined_steps"].fill_(100)
    stage1_curriculum(env, torch.arange(env.num_envs))
    assert not captured[-1].any()
    term.metrics["combined_yaw_pass"].fill_(80)
    stage1_curriculum(env, torch.arange(env.num_envs))
    assert captured[-1].all()


@pytest.mark.parametrize("walking", (False, True))
def test_mirror_is_involution_in_both_native_critic_and_canonical_actor_order(walking):
    env, _, wrapped, obs, _ = wrapped_fixture(walking)
    actions = torch.randn(4, 16)
    augmented, act = augment(wrapped, obs, actions)
    assert augmented.batch_size == torch.Size([8])
    torch.testing.assert_close(augmented[:4], obs)
    twice, twice_act = augment(wrapped, augmented[4:], act[4:])
    torch.testing.assert_close(twice[4:], obs)
    torch.testing.assert_close(twice_act[4:], actions)
    # 각속도는 축벡터: x/z 반전, 선속도는 y 반전.
    torch.testing.assert_close(augmented["policy"][4:, :3], obs["policy"][:, :3] * torch.tensor([-1, 1, -1]))
    torch.testing.assert_close(augmented["critic"][4:, :3], obs["critic"][:, :3] * torch.tensor([1, -1, 1]))
    order, sign = observation_reflection(env, "critic", "cpu")
    assert len(order) == (249 if walking else 247)
    height = obs["critic"][:, 60:247].reshape(4, 11, 17)
    torch.testing.assert_close(augmented["critic"][4:, 60:247].reshape(4, 11, 17), height.flip(1))
    # joint_pos: actor 순서에서는 FL hipy가 FR hipy로, critic에서는 바퀴 포함 native 순서.
    assert order[13] == 17 and sign[12] == -1
    if walking:
        torch.testing.assert_close(augmented["policy"][4:, -2:], -obs["policy"][:, -2:])
    jorder, jsign = joint_reflection(env.cfg.leg_joint_names + env.cfg.wheel_joint_names, "cpu")
    assert jorder[-4:].tolist() == [13, 12, 15, 14]
    assert jsign[-4:].eq(1).all()


def test_v5_runner_saves_restores_curriculum_and_rejects_incompatible_resume(tmp_path):
    env, term, wrapped, obs, calls = wrapped_fixture()
    cfg = handle_deprecated_rsl_rl_cfg(S10Stage1DrivePPORunnerCfg(), "5.5.1")
    cfg.device = "cpu"
    runner = create_training_runner(wrapped, cfg)
    assert isinstance(runner, S10OnPolicyRunner)
    assert runner.alg.symmetry.use_data_augmentation
    runner.alg.symmetry.data_augmentation_func(env=wrapped, obs=obs, actions=torch.ones(4, 16))
    term.progress, term.yaw_progress, term.transition_progress = 0.4, 0.6, 0.5
    term.disturbance_progress = 0.2
    term.window[0] = 12
    env.scene.terrain.terrain_levels[:] = torch.tensor([1, 2, 3, 4])
    checkpoint = tmp_path / "model.pt"
    runner.save(str(checkpoint), {"extra": 1})
    term.progress = term.yaw_progress = term.disturbance_progress = term.transition_progress = 0
    term.window.zero_()
    env.scene.terrain.terrain_levels.zero_()
    infos = runner.load(str(checkpoint), map_location="cpu")
    assert infos["extra"] == 1
    assert (term.progress, term.yaw_progress, term.disturbance_progress, term.transition_progress) == (
        0.4,
        0.6,
        0.2,
        0.5,
    )
    assert term.window[0] == 12 and calls == ["reset"]
    assert env.scene.terrain.terrain_levels.tolist() == [1, 2, 3, 4]
    torch.testing.assert_close(
        env.scene.env_origins, env.scene.terrain.terrain_origins[torch.tensor([1, 2, 3, 4]), torch.arange(4)]
    )
    saved = torch.load(checkpoint, weights_only=False)
    saved["infos"]["s10_curriculum"]["walking"] = True
    torch.save(saved, tmp_path / "wrong.pt")
    with pytest.raises(ValueError, match="주행/보행"):
        runner.load(str(tmp_path / "wrong.pt"))
    assert calls == ["reset"]


def test_keyboard_uses_learned_shift_limit_and_optional_raw_transition():
    env, term = v5_env(count=1)
    keys = {"shift", "i"}
    env.sim.visualizers = [
        SimpleNamespace(cfg=SimpleNamespace(visualizer_type="newton_gl"), is_key_down=keys.__contains__)
    ]
    command = Stage1KeyboardVelocityCommand(term.cfg, env)
    command._update_command()
    assert command.target[0, 0] == 0.5
    assert 0 < command.command[0, 0] < 0.5
    command.progress = 0.5
    command.cfg.keyboard_raw = True
    command._update_command()
    assert command.command[0, 0] == 1.0
    keys.clear()
    command._update_command()
    assert command.command.eq(0).all()


def test_play_pushes_are_explicit_and_old_v4_phase_remains_supported(tmp_path):
    args, overrides = parse_args(["--checkpoint", "/unused.pt", "--training_disturbances", "--raw_commands"])
    cfg, _ = prepare_configs(args, overrides)
    assert cfg.events.randomize_push_robot is not None
    assert cfg.commands.base_velocity.keyboard_raw
    params = tmp_path / "params"
    params.mkdir()
    (params / "env.yaml").write_text("stage1_revision: 4\n")
    cfg = S10Stage1WalkEnvCfg()
    validate_checkpoint_revision(tmp_path / "model.pt", cfg)
    assert cfg.stage1_revision == 4
    assert cfg.commands.base_velocity.advanced_curriculum
    assert not cfg.commands.base_velocity.improved_control


def test_progress_validation_refuses_nan_and_wrong_limits():
    env, _, _, _, _ = wrapped_fixture()
    state = curriculum_state(env)
    state["progress"]["progress"] = float("nan")
    with pytest.raises(ValueError, match="진행도"):
        restore_progress(env, state)
    state = curriculum_state(env)
    state["final_ranges"][0, 1] = 10
    with pytest.raises(ValueError, match="속도 범위"):
        restore_progress(env, state)


def test_default_input_action_and_ppo_contract_is_preserved():
    drive, walk = S10Stage1DriveEnvCfg(), S10Stage1WalkEnvCfg()
    cfg = S10Stage1DrivePPORunnerCfg()
    assert drive.stage1_revision == walk.stage1_revision == 5
    assert cfg.max_iterations == 5000 and cfg.num_steps_per_env == 24
    assert cfg.algorithm.num_learning_epochs == 5 and cfg.algorithm.num_mini_batches == 4
    assert cfg.algorithm.symmetry_cfg.use_data_augmentation
    assert not cfg.algorithm.symmetry_cfg.use_mirror_loss
    assert drive.scene.robot.to_dict() == walk.scene.robot.to_dict()
    assert drive.rewards.drive_contact is not None and drive.rewards.trot_contact is None
    assert walk.rewards.drive_contact is None and walk.rewards.swing_height_shortfall is not None
