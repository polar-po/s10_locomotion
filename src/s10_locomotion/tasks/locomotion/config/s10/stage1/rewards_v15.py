"""축별 추종·비활성축 비용·비포화 정지 바퀴 비용의 계산식만 정의합니다."""

import math

import torch

from .rewards import state
from .rewards_v12 import stop_blend
from .rewards_v14 import wheel_motion_cost as previous_wheel_cost
from .signals import adaptive_support_state, axis_tracking, planar_velocity, pseudo_huber, yaw_velocity


def active_tracking(env, command_name, broad_scale, broad_weight, weakest_weight):
    term = env.command_manager.get_term(command_name)
    data = env.scene["robot"].data
    velocity = torch.cat((planar_velocity(data), yaw_velocity(data)[:, None]), 1)
    tracking = axis_tracking(term.command, velocity, term.cfg.tracking_profile)
    error, blend = tracking["error"], tracking["blend"]
    precise = torch.exp(-math.log(2) * (error / tracking["tolerance"]).square())
    broad = torch.exp(-(error / error.new_tensor(broad_scale)).square())
    quality = torch.lerp(precise, broad, broad_weight)
    mean = (quality * blend).sum(1) / blend.sum(1).clamp_min(1)
    # smooth blend를 반영해 활성축 전환 경계에서 min 선택이 튀지 않게 합니다.
    weakest = (1 - blend * (1 - quality)).amin(1) * blend.amax(1)
    return (1 - weakest_weight) * mean + weakest_weight * weakest


def inactive_motion(env, command_name, scales):
    term = env.command_manager.get_term(command_name)
    data = env.scene["robot"].data
    velocity = torch.cat((planar_velocity(data), yaw_velocity(data)[:, None]), 1)
    tracking = axis_tracking(term.command, velocity, term.cfg.tracking_profile)
    inactive = 1 - tracking["blend"]
    # 잔여 ramp 명령에 대해서도 velocity-command 오차를 사용합니다.
    cost = pseudo_huber(tracking["error"] / velocity.new_tensor(scales))
    return (cost * inactive).sum(1) / inactive.sum(1).clamp_min(1)


def wheel_motion_cost(
    env, only_stopped, contact_only, moving_scale, stopped_scale, settle_s, stop_cost_scale, stop_gain, stop_tail_gain
):
    if not 0 < stop_tail_gain <= 1:
        raise ValueError("정지 바퀴 비용의 tail gain은 0보다 크고 1 이하여야 합니다.")
    old = previous_wheel_cost(env, only_stopped, contact_only, moving_scale, stopped_scale, settle_s)
    s = state(env)
    speed = s["data"].joint_vel.torch[:, s["term"].wheel_joint_ids] * 0.081
    support = adaptive_support_state(env, s["contact"], s["ground"])
    maximum = speed.abs().amax(1)
    # 기존 지면 적응 wheel tolerance를 다리별 속도에 복원합니다. 경사의 작은 보정을 유지합니다.
    ratio = speed / maximum[:, None].clamp_min(1e-12) * support["ratios"][:, 2:3]
    ratio *= s["term"].cfg.support_profile["wheel_speed_mps"][0] / stop_cost_scale
    costs = pseudo_huber(ratio)
    # 허용오차 안쪽은 보존하고 바깥쪽 증가량만 완화합니다. 연속·단조·비포화를 유지합니다.
    knee = pseudo_huber(costs.new_tensor(1.0))
    costs = costs.clamp_max(knee) + stop_tail_gain * (costs - knee).clamp_min(0)
    if contact_only:
        costs = costs * s["contact"]
        mean = costs.sum(1) / s["contact"].sum(1).clamp_min(1)
    else:
        mean = costs.mean(1)
    stop = stop_gain * (0.5 * mean + 0.5 * costs.amax(1))
    # 이동 중 기존 비용을 그대로 보존하며 착지/정착 뒤 새 비용으로 연결합니다.
    return torch.lerp(old, stop, stop_blend(s["term"], settle_s))
