"""v11: 기존 지지 형상 비용을 유지하고 정지 구간의 크기만 분리합니다."""

import torch

from .commands import stopped
from .rewards_v10_1 import support_geometry as previous_support_geometry


def support_geometry(
    env, stop_xy, drive_xy, turn_extra, walk_xy, terrain_extra, terrain_span, scale, stopped_multiplier
):
    cost = previous_support_geometry(env, stop_xy, drive_xy, turn_extra, walk_xy, terrain_extra, terrain_span, scale)
    command = env.command_manager.get_term("base_velocity").command
    return cost * torch.where(stopped(command), stopped_multiplier, 1.0)
