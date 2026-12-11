"""v4 설계의 행동 선호·위상·승급을 CPU 합성 상태로 검사합니다. 물리 검증은 아닙니다."""

import math
from types import SimpleNamespace

import pytest
import torch
from test_stage1 import fake_env, walking_case, walking_reward_components

from s10_locomotion.playback import validate_checkpoint_revision
from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import curriculum_push, stage1_curriculum
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg import S10Stage1DriveEnvCfg, S10Stage1WalkEnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards import (
    mirror_posture,
    posture_excess,
    standing_quality,
    track_linear_velocity,
    track_yaw_velocity,
)


def test_turning_symmetry_is_soft_and_extreme_leg_bending_costs_more():
    env, term = fake_env(advanced=True)
    term.vel_command_b[:] = torch.tensor([0.3, 0, 0.3])
    q = env.scene["robot"].data.joint_pos.torch
    q[:, term.leg_ids[0]] += 0.10
    gentle = posture_excess(env).clone()
    assert mirror_posture(env, turning_weight=0.5).gt(0).all()
    assert mirror_posture(env, turning_weight=0.5).lt(mirror_posture(env, turning_weight=1.0)).all()
    q[:, term.leg_ids[0]] += 0.70
    env.common_step_counter += 1
    assert posture_excess(env).gt(gentle).all()
    assert env.cfg.rewards.posture_excess.weight < 0
    assert S10Stage1WalkEnvCfg().rewards.posture_excess is None


def test_standing_bonus_prefers_no_drift_and_is_absent_while_commanded_to_move():
    env, term = fake_env(advanced=True)
    term.vel_command_b.zero_()
    env.scene["contact_forces"].data.net_forces_w_history.torch[..., 2] = 20
    perfect = standing_quality(env)
    assert perfect.eq(1).all()
    data = env.scene["robot"].data
    data.root_lin_vel_w.torch[:, 0] = 0.02
    data.joint_vel.torch[:, term.wheel_joint_ids] = 0.02 / 0.081
    env.common_step_counter += 1
    assert standing_quality(env).lt(perfect * 0.01).all()
    term.vel_command_b[:, 0] = 0.3
    env.common_step_counter += 1
    assert standing_quality(env).eq(0).all()


def test_aligned_reward_distinguishes_error_beyond_success_tolerance():
    env, term = fake_env(advanced=True)
    term.vel_command_b[:, 0] = 0.2
    data = env.scene["robot"].data
    data.root_lin_vel_w.torch[:, 0] = 0.26
    value = track_linear_velocity(env, "base_velocity", 0.25)
    assert value.lt(0.6).all()  # 기존 넓은 항만 쓰면 약 0.944입니다.
    data.root_lin_vel_w.torch[:, 0] = 0.2
    assert track_linear_velocity(env, "base_velocity", 0.25).eq(1).all()
    data.root_ang_vel_w.torch[:, 2] = 0.12
    assert track_yaw_velocity(env, "base_velocity", 0.5).lt(0.6).all()


def test_both_diagonals_start_and_fast_zero_move_toggles_do_not_reseed_phase():
    torch.manual_seed(7)
    env, term = fake_env(walking=True, advanced=True)
    term.reset()
    count = int(term.phase.eq(0.5).sum())
    assert env.num_envs * 0.3 < count < env.num_envs * 0.7
    for step in range(50):
        term.vel_command_b[:, 0] = 0.3 if step % 2 == 0 else 0.0
        previous = term.phase.clone()
        term._advance_gait()
        delta = (term.phase - previous) % 1
        assert delta.le(env.step_dt * term.cfg.gait_frequency + 1e-6).all()
        assert not term.start_ready.any()
    term.vel_command_b.zero_()
    for _ in range(30):
        term._advance_gait()
    assert term.start_ready.all()
    term.vel_command_b[:, 0] = 0.3
    term._advance_gait()
    assert not term.start_ready.any()


def test_new_command_distribution_includes_both_directions_and_combined_corners():
    _, term = fake_env(count=2048, advanced=True)
    term._resample_command(torch.arange(term.num_envs))
    command = term.target
    combined = command[:, 0].abs().ge(0.05) & command[:, 2].abs().ge(0.1)
    assert combined.sum() > 300
    assert (combined & command[:, 0].gt(0)).any() and (combined & command[:, 0].lt(0)).any()
    assert command[:, 0].abs().le(term.limits[0, 1]).all()
    assert command[:, 2].abs().le(term.limits[2, 1]).all()
    assert (term.ramp_duration == 0).any()


def test_linear_yaw_and_disturbance_curricula_do_not_share_one_progress_value():
    env, term = fake_env(advanced=True)
    term.yaw_progress = 0.5
    term.moving_steps.fill_(100)
    term.advanced_counts["linear_steps"].fill_(100)
    term.advanced_counts["linear_good"].fill_(100)
    term.advanced_counts["yaw_steps"].fill_(100)
    term.advanced_counts["yaw_good"].zero_()
    ids = torch.arange(env.num_envs)
    stage1_curriculum(env, ids)
    assert term.progress > 0 and term.yaw_progress == 0.5
    assert term.disturbance_progress == 0
    stage1_curriculum(env, ids)
    assert term.yaw_progress < 0.5  # 두 연속 악화 창 뒤에 하락합니다.


def test_weak_push_is_available_before_speed_curriculum_advances():
    env, term = fake_env(count=4, advanced=True)
    robot = env.scene["robot"]
    robot.data.root_vel_w = SimpleNamespace(torch=torch.zeros(4, 6))
    received = {}
    robot.write_root_velocity_to_sim_index = lambda **kwargs: received.update(kwargs)
    curriculum_push(env, torch.arange(4))
    velocity = received["root_velocity"]
    assert velocity[:, :2].abs().max() <= 0.020001
    assert velocity[:, :2].abs().sum() > 0
    assert term.progress == term.disturbance_progress == 0


def test_terrain_promotion_requires_exposure_but_not_an_eight_metre_boundary():
    env, term = fake_env(advanced=True)
    captured = []
    env.scene.terrain.update_env_origins = lambda ids, up, down: captured.append((up.clone(), down.clone()))
    term.moving_steps.fill_(200)
    term.target_distance.fill_(0.8)
    term.distance.fill_(0.8)
    ids = torch.arange(env.num_envs)
    stage1_curriculum(env, ids)
    assert not captured[-1][0].any()
    term.advanced_counts["exposure_steps"].fill_(100)
    stage1_curriculum(env, ids)
    assert captured[-1][0].all()
    assert not term.traversed.any()


def test_flat_centre_of_sloped_tile_is_not_counted_as_terrain_exposure():
    env, term = fake_env(count=4, advanced=True)
    env.scene.terrain.terrain_types = torch.tensor([0, 8, 14, 17])
    term.vel_command_b[:, 0] = 0.2
    term.segment_age.fill_(1)
    term._update_metrics()
    assert term.advanced_counts["exposure_steps"].tolist() == [1, 0, 0, 0]
    env.scene["robot"].data.root_pos_w.torch[2, 0] = 1.2
    term._update_metrics()
    assert term.advanced_counts["exposure_steps"].tolist() == [2, 0, 1, 0]


def test_disturbance_curriculum_can_advance_without_upper_limit_samples():
    env, term = fake_env(advanced=True)
    term.moving_steps.fill_(100)
    term.metrics["tracking_pass"].fill_(100)
    term.stopped_steps.fill_(100)
    term.standing_good_steps.fill_(100)
    stage1_curriculum(env, torch.arange(env.num_envs))
    assert term.disturbance_progress > 0
    assert term.progress == term.yaw_progress == 0


def test_separate_direction_and_stationary_wheel_metrics_have_correct_denominators():
    env, term = fake_env(count=4, advanced=True)
    term.segment_age.fill_(1)
    term.vel_command_b[:] = torch.tensor([[0.2, 0, 0], [-0.2, 0, 0], [0, 0, 0.3], [0.2, 0, 0.3]])
    env.scene["robot"].data.root_lin_vel_w.torch[:, :2] = term.command[:, :2]
    env.scene["robot"].data.root_ang_vel_w.torch[:, 2] = term.command[:, 2]
    term._update_metrics()
    result = term.reset()
    for group in ("forward", "backward", "turn", "combined"):
        assert result[f"{group}_tracking_pass"] == pytest.approx(1)
    assert result["stop_wheel_speed"] == 0


@pytest.mark.parametrize("kind", ("rolling", "stationary", "opposite", "flight", "dragging"))
def test_v4_walk_still_prefers_trot_over_reward_hacks(kind):
    correct, term = walking_case()
    term.cfg.advanced_curriculum = True
    other, other_term = walking_case(kind)
    other_term.cfg.advanced_curriculum = True
    assert (
        sum(walking_reward_components(correct).values()).mean() > sum(walking_reward_components(other).values()).mean()
    )


@pytest.mark.parametrize("cls,previous", ((S10Stage1DriveEnvCfg, 2), (S10Stage1WalkEnvCfg, 3)))
def test_successful_previous_policy_replay_keeps_original_phase_and_training_map(cls, previous, tmp_path):
    params = tmp_path / "params"
    params.mkdir()
    (params / "env.yaml").write_text(
        f"stage1_revision: {previous}\nscene:\n  terrain:\n    terrain_generator:\n      size: [8, 8]\n"
    )
    cfg = cls()
    validate_checkpoint_revision(tmp_path / "model.pt", cfg)
    assert not cfg.commands.base_velocity.advanced_curriculum
    assert cfg.scene.terrain.terrain_generator.size == (8.0, 8.0)
    assert cfg.stage1_revision == previous


def test_latest_preserves_blind_actor_native_critic_order_and_physical_contract():
    drive, walk = S10Stage1DriveEnvCfg(), S10Stage1WalkEnvCfg()
    assert drive.stage1_revision == walk.stage1_revision == 5
    assert drive.observations.policy.base_lin_vel is None
    assert drive.observations.policy.height_scan is None
    assert drive.observations.critic.joint_pos.params["asset_cfg"].joint_names == ".*"
    assert drive.observations.policy.joint_pos.params["asset_cfg"].joint_names == drive.joint_names
    assert drive.actions.joint_vel.scale == 5
    assert drive.scene.robot.to_dict() == walk.scene.robot.to_dict()
    assert drive.scene.terrain.terrain_generator.size == (4.0, 4.0)
    assert drive.scene.terrain.terrain_generator.sub_terrains["low_rough"].amplitude_range == (0.005, 0.03)
    assert drive.scene.terrain.terrain_generator.sub_terrains["slope"].slope_range[1] == math.tan(math.radians(15))
