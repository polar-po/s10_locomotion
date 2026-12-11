"""v10 정지 품질은 지면 적응 지지 상태를 사용합니다. 이동 보상은 v9를 유지합니다."""

import torch

from .rewards import state
from .rewards_v9 import (
    alive,
    compliant_orientation,
    compliant_posture,
    height_comfort,
    support_recovery,
    track_linear_velocity,
    track_yaw_velocity,
    wheel_motion_cost,
)
from .signals import adaptive_support_state


def standing_support(env):
    s = state(env)
    support = adaptive_support_state(env, s["contact"], s["ground"])
    return s["stop"] * support["quality"]


def bounded_stop_motion(env):
    s = state(env)
    support = adaptive_support_state(env, s["contact"], s["ground"])
    return s["stop"] * (1 - torch.exp(-support["ratios"][:, :2].square())).mean(1)


__all__ = [
    "alive",
    "bounded_stop_motion",
    "compliant_orientation",
    "compliant_posture",
    "height_comfort",
    "standing_support",
    "support_recovery",
    "track_linear_velocity",
    "track_yaw_velocity",
    "wheel_motion_cost",
]
