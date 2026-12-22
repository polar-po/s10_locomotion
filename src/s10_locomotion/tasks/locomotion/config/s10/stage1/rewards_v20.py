"""Soft, turn-only bounds on wheel center positions in the trunk frame."""

import torch

from isaaclab.utils.math import quat_apply_inverse

from s10_locomotion.sensor_measurements import wheel_longitudinal_geometry

from .sensor_control import tensor


def turn_geometry(env, min_span_m, max_skew_m, error_scale_m):
    term = env.command_manager.get_term("base_velocity")
    data = term.robot.data
    relative = tensor(data.body_pos_w)[:, term.wheel_ids] - tensor(data.root_pos_w)[:, None, :]
    quat = tensor(data.root_quat_w)[:, None, :].expand(-1, 4, -1)
    centers = quat_apply_inverse(quat.reshape(-1, 4), relative.reshape(-1, 3)).reshape(-1, 4, 3)
    left, right, front, rear = wheel_longitudinal_geometry(centers)
    violation = torch.stack((min_span_m - left, min_span_m - right, front - max_skew_m, rear - max_skew_m), 1)
    scaled_sq = (violation.clamp_min(0) / error_scale_m).square()
    cost = (scaled_sq / (1.0 + scaled_sq)).mean(1)
    # Share the support ramp. No preference inside the bounds or outside a turn.
    p = env.cfg.rewards.turning_support.params
    yaw = term.command[:, 2].abs()
    ramp = ((yaw - p["yaw_start_radps"]) / (p["yaw_full_radps"] - p["yaw_start_radps"])).clamp(0, 1)
    return cost * ramp * ~term.stop
