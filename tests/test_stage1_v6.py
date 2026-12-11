"""v6 행동 의미·보상 수치·legacy 분리·Actor 초기화의 CPU 회귀 검사."""

import math
import xml.etree.ElementTree as ET

import pytest
import torch
import warp as wp
from test_stage1 import fake_env
from test_stage1_v5 import wrapped_fixture

from isaaclab.utils.warp import ProxyArray

from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

from s10_locomotion.assets.paths import URDF_PATH
from s10_locomotion.playback import validate_checkpoint_revision
from s10_locomotion.tasks.locomotion.config.s10.stage1.actions import (
    NOMINAL_WHEEL_Y,
    WHEEL_NAMES,
    WHEEL_RADIUS,
    KinematicWheelVelocityAction,
    KinematicWheelVelocityActionCfg,
    wheel_velocity_reference,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg import S10Stage1DriveEnvCfg, S10Stage1WalkEnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v6 import (
    S10Stage1DriveV6EnvCfg,
    S10Stage1WalkV6EnvCfg,
    S10Stage1WalkV6PPORunnerCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards import track_yaw_velocity as legacy_yaw
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v6 import (
    split_posture,
    stop_motion,
    support_width,
    track_linear_velocity,
    track_yaw_velocity,
)
from s10_locomotion.training import create_training_runner, initialize_walking_actor


def test_wheel_reference_geometry_matches_original_urdf():
    root = ET.parse(URDF_PATH).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    for index, leg in enumerate(("fl", "fr", "hl", "hr")):
        y = 0.0
        for name in ("hipx", "hipy", "knee", "wheel"):
            joint = joints[f"{leg}_{name}_joint"]
            assert joint.find("origin").get("rpy") == "0 0 0"
            y += float(joint.find("origin").get("xyz").split()[1])
            if name != "hipx":
                assert joint.find("axis").get("xyz") == "0 -1 0"
        assert y == pytest.approx(NOMINAL_WHEEL_Y[index])
        link = root.find(f"link[@name='{leg}_wheel']")
        assert float(link.find("collision/geometry/cylinder").get("radius")) == WHEEL_RADIUS


def test_real_action_term_adds_signed_reference_and_residual_once_and_resets_partially():
    env, term = fake_env(count=4, advanced=True, improved=True)
    robot = env.scene["robot"]
    original_lookup = robot.find_joints
    robot.find_joints = lambda names, **kwargs: (
        ProxyArray(wp.from_torch(torch.tensor(original_lookup(names)[0], dtype=torch.int32))),
        original_lookup(names)[1],
    )
    robot.num_joints = 16
    received = []
    robot.set_joint_velocity_target_index = lambda **kwargs: received.append(kwargs["target"].clone())
    cfg = KinematicWheelVelocityActionCfg(
        asset_name="robot",
        joint_names=list(WHEEL_NAMES),
        preserve_order=True,
        scale=5.0,
        clip={".*": (-100.0, 100.0)},
    )
    action = KinematicWheelVelocityAction(cfg, env)
    term.vel_command_b[:] = torch.tensor([[0.5, 0, 0], [0, 0, 0.4], [0.5, 0, 0.4], [0, 0, 0]])
    residual = torch.tensor([[0.2, -0.2, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0.1, -0.1, 0.1, -0.1]])
    action.process_actions(residual)
    assert action.processed_actions[0, 0] == pytest.approx(-0.5 / 0.081 + 1)
    assert action.processed_actions[1, 0] == pytest.approx(0.4 * 0.181191 / 0.081)
    assert action.processed_actions[1, 1] == pytest.approx(-0.4 * 0.181191 / 0.081)
    assert action.processed_actions[2, 1] < action.processed_actions[2, 0] < 0
    torch.testing.assert_close(action.processed_actions[3], residual[3] * 5)
    action.apply_actions()
    action.apply_actions()
    torch.testing.assert_close(received[0], received[1])
    action.reset(torch.tensor([1]))
    assert action.raw_actions[1].eq(0).all() and action.processed_actions[1].eq(0).all()
    torch.testing.assert_close(action.processed_actions[0], received[0][0])
    action.process_actions(torch.full((4, 4), 1000.0))
    assert action.processed_actions.eq(100).all()


def test_reference_is_equivariant_under_left_right_command_reflection():
    command = torch.tensor([[0.3, 0, 0.4], [-0.2, 0, -0.3]])
    mirror = command * command.new_tensor([1, -1, -1])
    torch.testing.assert_close(
        wheel_velocity_reference(command, NOMINAL_WHEEL_Y)[:, [1, 0, 3, 2]],
        wheel_velocity_reference(mirror, NOMINAL_WHEEL_Y),
    )


def test_yaw_wide_component_is_exactly_half_and_legacy_keeps_quarter():
    env, term = fake_env(count=1, advanced=True, improved=True)
    term.vel_command_b[:, 2] = 0.4
    broad, precise = math.exp(-(0.4**2) / 0.5**2), 2**-16
    assert track_yaw_velocity(env, "base_velocity", 0.5).item() == pytest.approx(0.5 * broad + 0.5 * precise)
    assert legacy_yaw(env, "base_velocity", 0.5).item() == pytest.approx(0.25 * broad + 0.75 * precise)


def test_linear_precision_uses_the_same_vector_boundary_in_both_directions():
    env, term = fake_env(count=2, advanced=True, improved=True)
    term.vel_command_b[:, 0] = 0.3
    errors = torch.tensor([[0.06, 0], [0.036, 0.048]])
    env.scene["robot"].data.root_lin_vel_w.torch[:, :2] = term.command[:, :2] + errors
    score = track_linear_velocity(env, "base_velocity", 0.25)
    broad = 0.5 * (0.6 * torch.exp(-(errors[:, 0] ** 2) / 0.25**2) + 0.4 * torch.exp(-(errors[:, 1] ** 2) / 0.15**2))
    torch.testing.assert_close(score - broad, torch.full((2,), 0.25))


def test_lifting_freedom_does_not_relax_hipx_and_support_cost_ignores_swing():
    env, term = fake_env(count=1, advanced=True, improved=True)
    term.vel_command_b[:, 0] = 0.3
    env.scene["robot"].data.joint_pos.torch[:, term.leg_ids[0]] += 0.2
    a = split_posture(env, moving_hipx_weight=2, moving_leg_weight=0.20)
    b = split_posture(env, moving_hipx_weight=2, moving_leg_weight=0.03)
    torch.testing.assert_close(a, b)
    assert a.item() == pytest.approx(2 * 0.2**2)
    forces = env.scene["contact_forces"].data.net_forces_w_history.torch
    forces[..., 2] = 20
    env.scene["robot"].data.body_pos_w.torch[:, 0, 1] += 0.15
    env.common_step_counter += 1
    assert support_width(env).item() > 0
    forces[:, :, 0] = 0
    env.common_step_counter += 1
    assert support_width(env).item() == 0


def test_zero_command_does_not_clamp_actions_and_stop_cost_matches_quiet_scales():
    env, _ = fake_env(count=1, advanced=True, improved=True)
    env.scene["robot"].data.root_lin_vel_w.torch[:, 0] = 0.02
    env.action_manager.action.fill_(0.3)
    before = env.action_manager.action.clone()
    assert stop_motion(env).item() == pytest.approx(math.sqrt(2) - 1)
    torch.testing.assert_close(env.action_manager.action, before)


@pytest.mark.parametrize(
    "old,new", [(S10Stage1DriveEnvCfg, S10Stage1DriveV6EnvCfg), (S10Stage1WalkEnvCfg, S10Stage1WalkV6EnvCfg)]
)
def test_v6_preserves_sensors_motor_terrain_commands_and_leg_actions(old, new):
    original, updated = old(), new()
    updated.validate()
    assert original.stage1_revision == 5 and updated.stage1_revision == 6
    for name in ("scene", "observations", "commands", "events", "curriculum"):
        assert getattr(original, name).to_dict() == getattr(updated, name).to_dict()
    assert original.actions.joint_pos.to_dict() == updated.actions.joint_pos.to_dict()
    if updated.commands.base_velocity.walking:
        assert original.actions.to_dict() == updated.actions.to_dict()
        assert original.rewards.trot_contact.to_dict() == updated.rewards.trot_contact.to_dict()
        assert original.rewards.swing_clearance.to_dict() == updated.rewards.swing_clearance.to_dict()


def test_actor_initialization_preserves_new_critic_optimizer_iteration_and_progress(tmp_path):
    env, term, wrapped, _, _ = wrapped_fixture(walking=True)
    cfg = handle_deprecated_rsl_rl_cfg(S10Stage1WalkV6PPORunnerCfg(), "5.5.1")
    cfg.device = "cpu"
    source = create_training_runner(wrapped, cfg)
    with torch.no_grad():
        for parameter in source.alg.get_policy().parameters():
            parameter.fill_(0.123)
    term.progress = 0.4
    checkpoint = tmp_path / "source.pt"
    source.save(str(checkpoint))
    env.cfg = S10Stage1WalkV6EnvCfg()
    term.progress = 0
    torch.manual_seed(27)
    cold = create_training_runner(wrapped, cfg)
    torch.manual_seed(27)
    cfg.actor_initial_checkpoint = str(checkpoint)
    warm = create_training_runner(wrapped, cfg)
    for key, value in source.alg.get_policy().state_dict().items():
        torch.testing.assert_close(warm.alg.get_policy().state_dict()[key], value)
    for key, value in cold.alg.critic.state_dict().items():
        torch.testing.assert_close(warm.alg.critic.state_dict()[key], value)
    assert not warm.alg.optimizer.state and warm.current_learning_iteration == 0 and term.progress == 0
    with pytest.raises(ValueError, match="동시에"):
        warm.load(str(checkpoint))
    env.cfg = S10Stage1DriveV6EnvCfg()
    with pytest.raises(ValueError, match="v5 Walk"):
        initialize_walking_actor(warm, checkpoint)


def test_v6_play_refuses_old_action_semantics_and_missing_metadata(tmp_path):
    cfg = S10Stage1DriveV6EnvCfg()
    with pytest.raises(ValueError, match="params"):
        validate_checkpoint_revision(tmp_path / "model.pt", cfg)
    (tmp_path / "params").mkdir()
    (tmp_path / "params/env.yaml").write_text("stage1_revision: 5\n")
    with pytest.raises(ValueError, match="Stage1V6"):
        validate_checkpoint_revision(tmp_path / "model.pt", cfg)
