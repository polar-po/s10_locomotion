"""1단계 보상. 지형 레벨에 따른 전역 gait_level 배율을 사용하지 않습니다."""

from __future__ import annotations

import math

import torch

from isaaclab.envs.mdp import action_rate_l2, joint_torques_l2
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

import s10_locomotion.tasks.locomotion.mdp as mdp

from .commands import stopped, trot_reference
from .signals import gait_scores, nearest_ground, planar_velocity, roll_pitch, tracking_tolerances, yaw_velocity


def unit_error(error, scale):
    """작은 오차는 제곱, 큰 오차는 선형으로 증가하며 상한에 포화되지 않습니다."""
    value = error / scale
    # sqrt(1+x²)-1을 작은 x에서도 안정적으로 계산합니다.
    return 2 * value.square() / (torch.sqrt(1 + value.square()) + 1)


def state(env):
    """한 제어 step에서만 공유하는 보상 계산 결과입니다. reset 상태는 보존하지 않습니다."""
    cached = getattr(env, "_s10_stage1_reward_state", None)
    if cached is not None and cached[0] == env.common_step_counter:
        return cached[1]
    term = env.command_manager.get_term("base_velocity")
    robot = env.scene["robot"]
    data = robot.data
    q = data.joint_pos.torch[:, term.leg_ids]
    q0 = data.default_joint_pos.torch[:, term.leg_ids]
    wheels = data.body_pos_w.torch[:, term.wheel_ids]
    ground = nearest_ground(env.scene["height_scanner"].data.ray_hits_w.torch, wheels, env.scene.env_origins[:, 2])
    forces = env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, term.contact_ids]
    contacts = forces.norm(dim=-1).amax(dim=1) > 3.0
    expected, swing_height = trot_reference(
        term.phase, term.gait_amplitude, term.cfg.duty_factor, term.cfg.foot_clearance
    )
    result = {
        "term": term,
        "data": data,
        "q": q,
        "q0": q0,
        "ground": ground,
        "stop": stopped(term.command),
        "contact": contacts,
        "expected": expected,
        "clearance": wheels[:, :, 2] - ground - 0.081,
        "swing_height": swing_height,
    }
    if term.cfg.walking:
        result["gait_scores"] = gait_scores(contacts, expected, result["clearance"], swing_height)
    env._s10_stage1_reward_state = (env.common_step_counter, result)
    return result


def posture(env, moving_weight=0.5, stopped_weight=1.5, hipx_weight=4.0):
    s = state(env)
    # 단위는 rad²입니다. 12관절별 오차를 합산하며 큰 자세 이탈도 구분합니다.
    weights = s["q"].new_tensor([hipx_weight, 1.0, 1.0] * 4)
    error = ((s["q"] - s["q0"]).square() * weights).sum(dim=1)
    return error * torch.where(s["stop"], stopped_weight, moving_weight)


def knee_direction(env):
    s = state(env)
    knees = s["data"].joint_pos.torch[:, s["term"].knee_ids]
    signed = knees * knees.new_tensor([1.0, 1.0, -1.0, -1.0])
    return unit_error((0.25 - signed).clamp_min(0), 0.25).mean(dim=1)


def height_band(env):
    s = state(env)
    height = s["data"].root_pos_w.torch[:, 2] - s["ground"].mean(dim=1)
    return unit_error(((height - 0.40).abs() - 0.03).clamp_min(0), 0.03)


def orientation_band(env):
    s = state(env)
    angles = roll_pitch(s["data"]).abs()
    # 정지는 좁은 중립 범위, 이동은 경사·가감속에 필요한 자세 조절을 허용합니다.
    moving = angles.new_tensor([math.radians(5), math.radians(15)])
    tolerance = torch.where(s["stop"][:, None], math.radians(3), moving)
    return unit_error((angles - tolerance).clamp_min(0), math.radians(10)).mean(dim=1)


def stop_motion(env):
    s = state(env)
    speed = planar_velocity(s["data"]).norm(dim=1)
    yaw = yaw_velocity(s["data"])
    cost = (unit_error(speed, 0.05) + unit_error(yaw, 0.10)) * 0.5
    return cost * s["stop"]


def wheel_rotation(env, only_stopped=False, contact_only=False, velocity_scale=1.0, stopped_velocity_scale=None):
    s = state(env)
    velocity = s["data"].joint_vel.torch[:, s["term"].wheel_joint_ids]
    scale = velocity_scale
    if stopped_velocity_scale is not None:
        scale = torch.where(s["stop"], stopped_velocity_scale, velocity_scale)[:, None]
    errors = unit_error(velocity, scale)
    if contact_only:
        cost = (errors * s["contact"]).sum(dim=1) / s["contact"].sum(dim=1).clamp_min(1)
    else:
        cost = errors.mean(dim=1)
    return cost * s["stop"] if only_stopped else cost


def drive_contact(env):
    s = state(env)
    return s["contact"].float().mean(dim=1) * ~s["stop"]


def standing_contact(env):
    s = state(env)
    return (~s["contact"]).float().mean(dim=1) * s["stop"]


def quiet_legs(env):
    s = state(env)
    return unit_error(s["data"].joint_vel.torch[:, s["term"].leg_ids], 2.0).mean(dim=1)


def mirror_posture(env, only_stopped=False, turning_weight=0.0):
    s = state(env)
    q = s["q"].reshape(-1, 4, 3)
    signs = q.new_tensor([-1.0, 1.0, 1.0])
    weights = q.new_tensor([4.0, 1.0, 1.0])
    error = ((q[:, [0, 2]] * signs - q[:, [1, 3]]).square() * weights).sum(dim=(1, 2))
    command = s["term"].command
    flat = s["ground"].amax(dim=1) - s["ground"].amin(dim=1) < 0.01
    straight = (command[:, 2].abs() < 0.10) & (command[:, 1].abs() < 0.05)
    if turning_weight > 0 and not only_stopped:
        terrain_weight = (1 - (s["ground"].amax(1) - s["ground"].amin(1)) / 0.06).clamp(0.25, 1.0)
        moving_weight = torch.where(straight, 1.0, turning_weight) * terrain_weight
        return error * torch.where(s["stop"], 1.0, moving_weight)
    gate = s["stop"] if only_stopped else (s["stop"] | (flat & straight))
    return error * gate


def aligned_tracking(error, tolerance, std, broad_weight=0.25):
    # 성공 경계에서 정밀 보상은 0.5입니다. 넓은 신호 비중은 v4 25%, v5 50%입니다.
    return broad_weight * torch.exp(-error.square() / std**2) + (1 - broad_weight) * torch.exp(
        -math.log(2) * (error / tolerance).square()
    )


def track_linear_velocity(env, command_name, std):
    term = env.command_manager.get_term(command_name)
    if not term.cfg.advanced_curriculum:
        return mdp.track_lin_vel_xy_yaw_frame_exp(env, command_name=command_name, std=std)
    if term.cfg.improved_control:
        error = planar_velocity(env.scene["robot"].data) - term.command[:, :2]
        tolerance = (0.20 * term.command[:, :2].abs()).clamp_min(0.05)
        score = aligned_tracking(error, tolerance, error.new_tensor([std, 0.15]), broad_weight=0.50)
        # 주행의 vy 목표는 항상 0입니다. 횡미끄러짐 억제에도 이 항이 필요합니다.
        return 0.60 * score[:, 0] + 0.40 * score[:, 1]
    error = (planar_velocity(env.scene["robot"].data) - term.command[:, :2]).norm(dim=1)
    tolerance, _ = tracking_tolerances(term.command)
    return aligned_tracking(error, tolerance, std, broad_weight=0.50 if term.cfg.improved_control else 0.25)


def track_yaw_velocity(env, command_name, std):
    term = env.command_manager.get_term(command_name)
    error = term.command[:, 2] - yaw_velocity(env.scene["robot"].data)
    if not term.cfg.advanced_curriculum:
        return torch.exp(-error.square() / std**2)
    _, tolerance = tracking_tolerances(term.command)
    return aligned_tracking(error, tolerance, std)


def posture_excess(env):
    s = state(env)
    if not s["term"].cfg.advanced_curriculum:
        return s["q"].new_zeros(env.num_envs)
    tolerance = s["q"].new_tensor([0.20, 0.35, 0.35] * 4)
    scale = s["q"].new_tensor([0.10, 0.20, 0.20] * 4)
    return unit_error(((s["q"] - s["q0"]).abs() - tolerance).clamp_min(0), scale).sum(1) / 4


def standing_quality(env):
    s = state(env)
    if not s["term"].cfg.advanced_curriculum:
        return s["q"].new_zeros(env.num_envs)
    speed = planar_velocity(s["data"]).norm(dim=1)
    yaw = yaw_velocity(s["data"])
    wheel_speed = s["data"].joint_vel.torch[:, s["term"].wheel_joint_ids] * 0.081
    if s["term"].cfg.improved_control:
        # 개별 항의 합이므로 한 가지가 나빠져도 나머지 개선 신호가 사라지지 않습니다.
        def quality(error):
            return 1 / (1 + error.square())
        height = s["data"].root_pos_w.torch[:, 2] - s["ground"].mean(1)
        return s["stop"] * (
            0.25 * quality(speed / 0.02)
            + 0.15 * quality(yaw / 0.05)
            + 0.15 * quality(wheel_speed / 0.02).mean(1)
            + 0.15 * quality((s["q"] - s["q0"]) / 0.15).mean(1)
            + 0.15 * quality(roll_pitch(s["data"]) / math.radians(2)).mean(1)
            + 0.05 * quality(((height - 0.40).abs() - 0.03).clamp_min(0) / 0.03)
            + 0.10 * s["contact"].float().mean(1)
        )
    error = (speed / 0.01).square() + (yaw / 0.03).square() + (wheel_speed / 0.01).square().mean(1)
    pose = ((s["q"] - s["q0"]) / 0.15).square().mean(1)
    height = s["data"].root_pos_w.torch[:, 2] - s["ground"].mean(1)
    error += unit_error(((height - 0.40).abs() - 0.03).clamp_min(0), 0.03)
    return torch.exp(-error - pose) * s["contact"].float().mean(1).pow(4) * s["stop"]


def standing_level(env):
    s = state(env)
    return unit_error(roll_pitch(s["data"]), math.radians(3)).mean(1) * s["stop"]


def standing_posture(env):
    s = state(env)
    scale = s["q"].new_tensor([0.08, 0.20, 0.25] * 4)
    return unit_error(s["q"] - s["q0"], scale).mean(1) * s["stop"]


def yaw_drift(env):
    s = state(env)
    straight = ~s["stop"] & (s["term"].command[:, 2].abs() < 0.10)
    return unit_error(yaw_velocity(s["data"]), 0.15) * straight


def walking_quality(env):
    s = state(env)
    return s["gait_scores"][1]


def walking_tracking_gate(env, floor=0.25):
    """미숙한 보행에도 추종 신호는 남기되, 굴러서 최대 추종 점수를 받지 못하게 합니다."""
    s = state(env)
    amplitude = s["term"].gait_amplitude * ~s["stop"]
    return 1 - amplitude * (1 - floor) * (1 - walking_quality(env))


def walk_track_linear_velocity(env, command_name, std):
    tracking = track_linear_velocity(env, command_name=command_name, std=std)
    improved = env.command_manager.get_term(command_name).cfg.improved_control
    return tracking * walking_tracking_gate(env, floor=0.60 if improved else 0.25)


def walk_track_yaw_velocity(env, command_name, std):
    tracking = track_yaw_velocity(env, command_name, std)
    if env.command_manager.get_term(command_name).cfg.improved_control:
        return tracking
    return tracking * walking_tracking_gate(env)


def trot_contact(env):
    s = state(env)
    score = s["gait_scores"][0]
    return score * s["term"].gait_amplitude * ~s["stop"]


def swing_clearance(env):
    s = state(env)
    # 목표·측정값 모두 바퀴 중심이 아닌 바퀴 하단 기준입니다.
    swing = ~s["expected"]
    cost = unit_error(s["clearance"] - s["swing_height"], 0.025) * swing
    mean = cost.sum(dim=1) / swing.sum(dim=1).clamp_min(1)
    if s["term"].cfg.improved_control:
        mean = 0.50 * mean + 0.50 * cost.amax(dim=1)
    return mean * s["term"].gait_amplitude * ~s["stop"]


def swing_height_shortfall(env):
    s = state(env)
    swing = ~s["expected"]
    error = (s["swing_height"] - s["clearance"] - 0.005).clamp_min(0)
    cost = unit_error(error, 0.015) * swing
    mean = cost.sum(1) / swing.sum(1).clamp_min(1)
    return (0.5 * mean + 0.5 * cost.amax(1)) * s["term"].gait_amplitude * ~s["stop"]


def walking_contact_motion(env):
    s = state(env)
    # 바퀴 회전을 억제하는 보행 전용입니다. 주행에는 이 중심 속도 벌점을 적용하지 않습니다.
    velocity = s["data"].body_lin_vel_w.torch[:, s["term"].wheel_ids, :2].norm(dim=-1)
    return (unit_error(velocity, 0.10) * s["contact"]).sum(dim=1) / s["contact"].sum(dim=1).clamp_min(1)


class ActionSmoothness(ManagerTermBase):
    """환경별 reset을 처리하는 2차 행동 변화량입니다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous = torch.zeros_like(env.action_manager.action)
        self.age = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.previous[ids] = 0
        self.age[ids] = 0

    def __call__(self, env):
        actions = env.action_manager
        cost = (actions.action - 2 * actions.prev_action + self.previous).square().sum(dim=1)
        cost *= self.age >= 2
        self.previous.copy_(actions.prev_action)
        self.age += 1
        return cost


@configclass
class Stage1RewardsCfg:
    track_lin_vel_xy_exp = RewTerm(
        func=track_linear_velocity, weight=5.0, params={"command_name": "base_velocity", "std": 0.25}
    )
    track_ang_vel_z_exp = RewTerm(
        func=track_yaw_velocity, weight=3.0, params={"command_name": "base_velocity", "std": 0.50}
    )
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    joint_torques_l2 = RewTerm(
        func=joint_torques_l2,
        weight=-2e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*(hipx|hipy|knee)_joint")},
    )
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*(hipx|hipy|knee)_joint")},
    )
    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=-1e-7, params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*wheel_joint")}
    )
    action_rate_l2 = RewTerm(func=action_rate_l2, weight=-0.025)
    action_smooth_l2 = RewTerm(func=ActionSmoothness, weight=-0.02)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="^(?!.*wheel).*$"), "threshold": 1.0},
    )
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*(hipx|hipy|knee)_joint")},
    )
    posture = RewTerm(func=posture, weight=-1.0, params={"moving_weight": 0.5, "stopped_weight": 1.5})
    knee_direction = RewTerm(func=knee_direction, weight=-2.0)
    height_band = RewTerm(func=height_band, weight=-0.5)
    orientation_band = RewTerm(func=orientation_band, weight=-0.5)
    stop_motion = RewTerm(func=stop_motion, weight=-2.0)
    wheel_rotation = RewTerm(func=wheel_rotation, weight=-0.5, params={"only_stopped": True})
    drive_contact = RewTerm(func=drive_contact, weight=0.5)
    standing_contact = RewTerm(func=standing_contact, weight=-1.0)
    quiet_legs = RewTerm(func=quiet_legs, weight=-0.2)
    mirror_posture = RewTerm(func=mirror_posture, weight=-0.2)
    posture_excess = RewTerm(func=posture_excess, weight=-1.0)
    standing_quality = RewTerm(func=standing_quality, weight=1.0)
    standing_level = RewTerm(func=standing_level, weight=-1.0)
    standing_posture = RewTerm(func=standing_posture, weight=-0.6)
    yaw_drift = RewTerm(func=yaw_drift, weight=-0.5)
    trot_contact = None
    swing_clearance = None
    swing_height_shortfall = None
    walking_contact_motion = None
