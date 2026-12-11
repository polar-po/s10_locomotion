"""v6 보상 계산식. 함수 연결·가중치·파라미터는 env_cfg_v6.py에서 설정합니다."""

import math

import torch

from isaaclab.utils.math import quat_apply_inverse

from .actions import NOMINAL_WHEEL_Y
from .rewards import aligned_tracking, state, unit_error, walking_tracking_gate
from .signals import planar_velocity, tracking_tolerances, yaw_velocity


def track_linear_velocity(env, command_name, std):
    term = env.command_manager.get_term(command_name)
    error = planar_velocity(env.scene["robot"].data) - term.command[:, :2]
    broad = torch.exp(-error.square() / error.new_tensor([std, 0.15]).square())
    tolerance, _ = tracking_tolerances(term.command)
    precise = torch.exp(-math.log(2) * error.square().sum(1) / tolerance.square())
    score = 0.5 * (0.6 * broad[:, 0] + 0.4 * broad[:, 1]) + 0.5 * precise
    return score * walking_tracking_gate(env, floor=0.60) if term.cfg.walking else score


def track_yaw_velocity(env, command_name, std):
    term = env.command_manager.get_term(command_name)
    error = term.command[:, 2] - yaw_velocity(env.scene["robot"].data)
    _, tolerance = tracking_tolerances(term.command)
    return aligned_tracking(error, tolerance, std, broad_weight=0.50)


def split_posture(env, moving_hipx_weight, moving_leg_weight, stopped_hipx_weight=12.0, stopped_leg_weight=2.0):
    # 기본 인자는 예전 저장 설정 호환용입니다. 현재 Task는 모든 계수를 env_cfg_v6에서 명시합니다.
    s = state(env)
    error = (s["q"] - s["q0"]).reshape(-1, 4, 3).square()
    hipx = error[:, :, 0].sum(1)
    legs = error[:, :, 1:].sum((1, 2))
    return hipx * torch.where(s["stop"], stopped_hipx_weight, moving_hipx_weight) + legs * torch.where(
        s["stop"], stopped_leg_weight, moving_leg_weight
    )


def support_width(env, tolerance=0.05, scale=0.05):
    """접촉한 각 바퀴의 몸통 기준 좌우 위치를 평가합니다. 스윙은 자유입니다."""
    s = state(env)
    data = s["data"]
    positions = data.body_pos_w.torch[:, s["term"].wheel_ids] - data.root_pos_w.torch[:, None]
    quat = data.root_quat_w.torch[:, None].expand(-1, 4, -1)
    local = quat_apply_inverse(quat.reshape(-1, 4), positions.reshape(-1, 3)).reshape(-1, 4, 3)
    error = ((local[:, :, 1] - local.new_tensor(NOMINAL_WHEEL_Y)).abs() - tolerance).clamp_min(0)
    contacts = s["contact"]
    return (unit_error(error, scale) * contacts).sum(1) / contacts.sum(1).clamp_min(1)


def stop_motion(env, linear_scale=0.02, yaw_scale=0.05):
    s = state(env)
    speed = planar_velocity(s["data"]).norm(dim=1)
    yaw = yaw_velocity(s["data"])
    return 0.5 * (unit_error(speed, linear_scale) + unit_error(yaw, yaw_scale)) * s["stop"]
