"""V25 geometry in body coordinates. Stop thresholds stay independent of driving."""

import torch

from isaaclab.utils.math import quat_apply_inverse

from . import rewards_v17
from .full_holding import wheel_x
from .rewards import state, unit_error
from .sensor_control import tensor


def bounded(error, scale):
    squared = (error.relu() / scale).square()
    return squared / (1 + squared)


def width_cost(widths, low, high, scale):
    # Signed widths also penalize crossed wheels. A common lateral offset is free.
    return bounded(torch.maximum(low - widths, widths - high), scale).amax(1)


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
    span_buffer_m,
    width_bounds_m,
    width_scale_m,
    width_weight,
    forward_relief_m=0.0,
):
    term = env.command_manager.get_term("base_velocity")
    return stance_geometry(
        env,
        term.cfg.walking,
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
        span_buffer_m,
        width_bounds_m,
        width_scale_m,
        width_weight,
        forward_relief_m,
    )


def stance_geometry(
    env,
    walking,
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
    span_buffer_m,
    width_bounds_m,
    width_scale_m,
    width_weight,
    forward_relief_m=0.0,
):
    """Score a requested stance without changing the command's gait configuration."""
    term = env.command_manager.get_term("base_velocity")
    data = term.robot.data
    x = wheel_x(tensor(data.joint_pos)[:, term.leg_ids])
    span = (x[:, :2] - x[:, 2:]).amin(1)
    skew = (x[:, ::2] - x[:, 1::2]).abs().amax(1)
    severe = bounded(term.full_hold.p["min_span_m"] - span, collapse_scale_m)
    stopped = bounded(min_span_m - span, error_scale_m) + severe
    stopped += skew_weight * bounded(skew - max_skew_m, error_scale_m)
    stopped *= term.controller.state != term.controller.RECOVERY
    if walking:
        # No driving geometry while trotting or completing the last swing.
        return stopped * (term.stop & (term.gait_amplitude <= 0))

    rolling = (term.command[:, 0].abs() >= 0.05).float()
    margin = rolling * moving_margin_m
    scale = error_scale_m + rolling * (moving_span_scale_m - error_scale_m)
    span_start = min_span_m + margin + span_buffer_m
    if forward_relief_m:
        # Only the optional V26 Drive comparison passes a nonzero value.
        span_start = span_start - forward_relief_m * (term.command[:, 0] >= 0.05)
    turn = bounded(span_start - span, scale) + turn_collapse_weight * severe
    turn += turn_skew_weight * bounded(skew - max_skew_m + margin, turn_skew_scale_m)
    if width_weight:
        centers = tensor(data.body_pos_w)[:, term.wheel_ids]
        diff = centers[:, ::2] - centers[:, 1::2]
        quat = tensor(data.root_quat_w)[:, None].expand(-1, 2, -1)
        width = quat_apply_inverse(quat.reshape(-1, 4), diff.reshape(-1, 3)).reshape(-1, 2, 3)[:, :, 1]
        turn += width_weight * width_cost(width, *width_bounds_m, width_scale_m)
    p = env.cfg.rewards.turning_support.params
    ramp = ((term.command[:, 2].abs() - p["yaw_start_radps"]) / (p["yaw_full_radps"] - p["yaw_start_radps"])).clamp(
        0, 1
    )
    return torch.where(term.stop, stopped, turn * ramp)


def passive_wheel(env, scale, flight_weight):
    s = state(env)
    speed = tensor(s["data"].joint_vel)[:, s["term"].wheel_joint_ids] * 0.081
    flight = ~s["contact"]
    spin = (unit_error(speed, scale) * flight).sum(1) / flight.sum(1).clamp_min(1)
    return rewards_v17.passive_wheel(env, scale) + flight_weight * spin * s["term"].gait_amplitude
