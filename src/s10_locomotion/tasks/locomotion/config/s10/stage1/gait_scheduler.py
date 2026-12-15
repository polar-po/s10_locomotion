"""센서로 재현 가능한 기구학 기반 clock. 발 목표 위치/IK 제어기는 생성하지 않습니다."""

import math

import torch


def foot_command_velocity(command, nominal):
    vx, vy, yaw = command.unbind(-1)
    return torch.stack(
        (vx[..., None] - yaw[..., None] * nominal[:, 1], vy[..., None] + yaw[..., None] * nominal[:, 0]), -1
    )


def stance_rate(command, nominal, half_travel):
    """작업 타원체 안에서 지지 구간 전체를 통과하는 데 필요한 f/beta [1/s].

    half_travel은 기본 바퀴 중심 위치에 대한 수평 반경입니다. 지지 상대 속도가
    일정하고 바퀴가 구르지 않는 근사이며 회전 중 접촉 궤적의 정확한 해는 아닙니다.
    """
    local = foot_command_velocity(command, nominal)
    return (local / local.new_tensor(half_travel)).norm(dim=-1).amax(-1) / 2


def constrained_gait(command, nominal, profile):
    """Duty 후보마다 허용 f 구간에 선호값을 투영하고 가장 가까운 조합을 선택합니다.

    불가능한 명령을 바꾸지 않습니다. feasible=False와 최소 위반 후보를 반환합니다.
    """
    speed = foot_command_velocity(command, nominal).norm(dim=-1).amax(-1)
    fraction = ((speed - profile["speed_range"][0]) / (profile["speed_range"][1] - profile["speed_range"][0])).clamp(
        0, 1
    )
    f0, f1 = profile["frequency_range"]
    d0, d1 = profile["duty_range"]
    preferred = profile.get("preferred_frequency", (f0, f1))
    desired_f = preferred[0] + fraction * (preferred[1] - preferred[0])
    desired_d = profile["preferred_duty"][0] + fraction * (profile["preferred_duty"][1] - profile["preferred_duty"][0])
    duty = torch.linspace(d0, d1, profile["duty_candidates"], device=command.device, dtype=command.dtype)
    rate = stance_rate(command, nominal, profile["half_travel_m"])
    lower = torch.maximum(rate[..., None] * duty, command.new_tensor(f0))
    upper = torch.minimum((1 - duty) / profile["minimum_swing_s"], command.new_tensor(f1))
    feasible = lower <= upper
    frequency = torch.minimum(torch.maximum(desired_f[..., None], lower), upper)
    cost = ((frequency - desired_f[..., None]) / (f1 - f0)).square()
    cost = cost + ((duty - desired_d[..., None]) / (d1 - d0)).square()
    any_feasible = feasible.any(-1)
    # 구간이 없으면 위반량을 최소화하되 진단에서 반드시 실패로 표시합니다.
    cost = torch.where(feasible, cost, 1e6 + (lower - upper).clamp_min(0) * 1e4 + cost)
    choice = cost.argmin(-1)
    selected_f = frequency.gather(-1, choice[..., None]).squeeze(-1)
    return selected_f, duty[choice], any_feasible


def smooth_reference(phase, amplitude, duty, clearance):
    offsets = phase.new_tensor([0, 0.5, 0.5, 0])
    leg_phase = (phase[..., None] + offsets).remainder(1)
    contact = (leg_phase < duty[..., None]) | (amplitude[..., None] <= 0)
    swing = ((leg_phase - duty[..., None]) / (1 - duty[..., None])).clamp(0, 1)
    height = clearance * amplitude[..., None] * torch.sin(math.pi * swing).square()
    return contact, height


def phase_window(history, increments, velocity, increment, valid):
    """실제 위상 한 주기를 부분 경계까지 시간 적분합니다. 환경별 고정 길이 이력입니다."""
    history = torch.roll(history, -1, 1)
    increments = torch.roll(increments, -1, 1)
    history[:, -1] = velocity
    increments[:, -1] = increment * valid
    history[~valid] = 0
    increments[~valid] = 0
    after = increments.flip(1).cumsum(1).flip(1) - increments
    fraction = ((1 - after) / increments.clamp_min(1e-8)).clamp(0, 1)
    # 시간 평균입니다. 위상 속도가 바뀌어도 각 제어 스텝의 시간은 같습니다.
    weight = fraction * (increments > 0)
    count = weight.sum(1).clamp_min(1)
    mean = (history * weight[..., None]).sum(1) / count[:, None]
    variance = ((history - mean[:, None]).square() * weight[..., None]).sum(1) / count[:, None]
    return history, increments, mean, variance, increments.sum(1) >= 1 - 1e-5
