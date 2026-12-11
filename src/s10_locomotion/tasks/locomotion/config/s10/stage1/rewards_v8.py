"""v8 보상식. 기존 v6 형식을 유지하고 v8의 yaw 허용 오차에 맞춥니다.

함수 연결·모든 계수는 env_cfg_v8.py에서 지정합니다.
"""

import math

import torch

from .curriculum import tracking_tolerances
from .rewards import aligned_tracking, walking_tracking_gate
from .rewards_v6 import split_posture, stop_motion, support_width  # noqa: F401
from .signals import planar_velocity, yaw_velocity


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
