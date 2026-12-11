"""v9 보상 계산식. 연결·스케일·허용 범위는 env_cfg_v9.py에서 관리합니다."""

import torch

from .rewards import state, unit_error
from .rewards_v8 import track_linear_velocity, track_yaw_velocity  # noqa: F401
from .signals import planar_velocity, roll_pitch, yaw_velocity


def alive(env):
    return (~env.termination_manager.terminated).float()


def compliant_posture(env, moving_hip, moving_leg, stopped_hip, stopped_leg, deadband):
    s = state(env)
    error = ((s["q"] - s["q0"]).abs() - deadband).clamp_min(0).square().reshape(-1, 4, 3)
    hip = error[:, :, 0].sum(1)
    leg = error[:, :, 1:].sum((1, 2))
    return hip * torch.where(s["stop"], stopped_hip, moving_hip) + leg * torch.where(s["stop"], stopped_leg, moving_leg)


def support_recovery(env, clearance_scale):
    s = state(env)
    missing = (~s["contact"]).float()
    # 떠 있는 바퀴의 높이도 평가해 접촉 회복을 유도합니다.
    distance = (s["clearance"].clamp_min(0) / clearance_scale).clamp(max=1)
    return s["stop"] * (missing * (1 + distance)).mean(1)


def standing_support(env, joint_speed_scale):
    s = state(env)
    support = 0.5 * s["contact"].float().mean(1) + 0.5 * s["contact"].all(1).float()
    speed = s["data"].joint_vel.torch[:, s["term"].leg_ids]
    quiet = 1 / (1 + (speed / joint_speed_scale).square().mean(1))
    return s["stop"] * support * (0.75 + 0.25 * quiet)


def compliant_orientation(env, tolerance_rad, scale_rad):
    s = state(env)
    return unit_error((roll_pitch(s["data"]).abs() - tolerance_rad).clamp_min(0), scale_rad).mean(1)


def bounded_stop_motion(env, linear_scale, yaw_scale):
    s = state(env)
    linear = planar_velocity(s["data"]).norm(dim=1)
    yaw = yaw_velocity(s["data"])
    cost = 0.5 * (1 - torch.exp(-(linear / linear_scale).square()) + 1 - torch.exp(-(yaw / yaw_scale).square()))
    return cost * s["stop"]


def height_comfort(env, target, tolerance, scale):
    s = state(env)
    height = s["data"].root_pos_w.torch[:, 2] - s["ground"].mean(1)
    return unit_error(((height - target).abs() - tolerance).clamp_min(0), scale)


def wheel_motion_cost(env, only_stopped, contact_only, moving_scale, stopped_scale):
    s = state(env)
    speed = s["data"].joint_vel.torch[:, s["term"].wheel_joint_ids] * 0.081
    scale = torch.where(s["stop"], stopped_scale, moving_scale)[:, None]
    error = 1 - torch.exp(-(speed / scale).square())
    contacts = s["contact"].float() if contact_only else torch.ones_like(error)
    cost = (error * contacts).sum(1) / contacts.sum(1).clamp_min(1)
    return cost * s["stop"] if only_stopped else cost
