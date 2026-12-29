"""Drive turn shaping. Keep the V22 stop, severe collapse and Recovery rules."""

import torch

from .full_holding import wheel_x
from .sensor_control import tensor


def geometry(
    env,
    min_span_m,
    max_skew_m,
    error_scale_m,
    collapse_scale_m,
    skew_weight,
    turn_skew_weight,
    turn_skew_scale_m,
    turn_collapse_weight,
    moving_margin_m,
    moving_span_scale_m,
):
    term = env.command_manager.get_term("base_velocity")
    x = wheel_x(tensor(term.robot.data.joint_pos)[:, term.leg_ids])
    span = (x[:, :2] - x[:, 2:]).amin(1)
    skew = (x[:, ::2] - x[:, 1::2]).abs().amax(1)

    def cost(error, scale):
        squared = (error.relu() / scale).square()
        return squared / (1 + squared)

    soft = cost(min_span_m - span, error_scale_m)
    severe = cost(term.full_hold.p["min_span_m"] - span, collapse_scale_m)
    stopped = soft + severe + skew_weight * cost(skew - max_skew_m, error_scale_m)
    # Keep the diagnostic bounds unchanged. The small buffer gives rolling
    # turns a gradient before crossing either bound, in either direction.
    rolling = (term.command[:, 0].abs() >= 0.05).float()
    margin = rolling * moving_margin_m
    scale = error_scale_m + rolling * (moving_span_scale_m - error_scale_m)
    turn = cost(min_span_m + margin - span, scale) + turn_collapse_weight * severe
    turn += turn_skew_weight * cost(skew - max_skew_m + margin, turn_skew_scale_m)
    p = env.cfg.rewards.turning_support.params
    ramp = ((term.command[:, 2].abs() - p["yaw_start_radps"]) / (p["yaw_full_radps"] - p["yaw_start_radps"])).clamp(
        0, 1
    )
    return torch.where(term.stop, stopped * (term.controller.state != term.controller.RECOVERY), turn * ramp)
