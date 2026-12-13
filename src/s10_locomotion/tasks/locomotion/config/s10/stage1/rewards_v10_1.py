"""v10_1: 지지 형상만 교체합니다. 실제 접촉 여부로 위치 벌점을 회피하지 않습니다."""

import torch

from .commands import gait_stance_time, stopped
from .rewards import state, unit_error
from .signals import nominal_wheel_xy_tensor, wheel_centers_body_xy


def geometry_tolerances(
    command, nominal, ground_span, walking, stance_time,
    stop_xy, drive_xy, turn_extra, walk_xy, terrain_extra, terrain_span,
):
    """바퀴별 X/Y deadband [m]. 보행 중 예상 지지 이동의 절반만 추가합니다."""
    rest = stopped(command)
    if walking:
        vx, vy, wz = command.unbind(1)
        local_x = vx[:, None] - wz[:, None] * nominal[None, :, 1]
        local_y = vy[:, None] + wz[:, None] * nominal[None, :, 0]
        if isinstance(stance_time, torch.Tensor):
            stance_time = stance_time[:, None, None]
        motion = command.new_tensor(walk_xy) + 0.5 * stance_time * torch.stack(
            (local_x.abs(), local_y.abs()), dim=-1
        )
    else:
        turn = (command[:, 2].abs() / 0.4).clamp(0, 1)
        motion = command.new_tensor(drive_xy) + turn[:, None, None] * command.new_tensor(turn_extra)
        motion = motion.expand(-1, 4, -1)
    low, high = terrain_span
    adapt = ((ground_span - low) / (high - low)).clamp(0, 1)
    return (
        torch.where(rest[:, None, None], command.new_tensor(stop_xy), motion)
        + adapt[:, None, None] * command.new_tensor(terrain_extra)
    )


def geometry_cost(local, nominal, tolerance, selected, scale):
    error = ((local - nominal).abs() - tolerance).clamp_min(0)
    cost = unit_error(error, scale).sum(-1)
    return (cost * selected).sum(1) / selected.sum(1).clamp_min(1)


def support_geometry(env, stop_xy, drive_xy, turn_extra, walk_xy, terrain_extra, terrain_span, scale):
    s = state(env)
    term, data = s["term"], s["data"]
    local = wheel_centers_body_xy(data, term.wheel_ids)
    nominal = nominal_wheel_xy_tensor(term, local)
    span = s["ground"].amax(1) - s["ground"].amin(1)
    tolerance = geometry_tolerances(
        term.command, nominal, span, term.cfg.walking, gait_stance_time(term),
        stop_xy, drive_xy, turn_extra, walk_xy, terrain_extra, terrain_span,
    )
    # Walk 이동에서는 실제 접촉이 아니라 목표 stance를 사용합니다.
    # 정지 및 Drive는 네 바퀴 모두 평가합니다.
    selected = (s["expected"] | s["stop"][:, None]) if term.cfg.walking else torch.ones_like(s["contact"])
    return geometry_cost(local, nominal, tolerance, selected, scale)
