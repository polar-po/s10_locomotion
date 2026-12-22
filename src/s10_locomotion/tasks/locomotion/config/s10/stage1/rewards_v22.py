"""Drive V22. All shaping uses the same 12 leg joints as the baseline cost."""

import torch

from .full_holding import wheel_x
from .rewards_v21 import hold_ramp
from .sensor_control import tensor


def joint_torques(env, asset_cfg, mean_extra, peak_extra, grace_s, ramp_s):
    term = env.command_manager.get_term("base_velocity")
    robot = env.scene[asset_cfg.name]
    squared = tensor(robot.actuators.applied_effort)[:, asset_cfg.joint_ids].square()
    # Same units/weight as Isaac Lab joint_torques_l2. No invented thermal rating.
    total = squared.sum(1)
    peak = squared.amax(1)
    return total + hold_ramp(term, grace_s, ramp_s) * (mean_extra * total + peak_extra * peak)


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
):
    term = env.command_manager.get_term("base_velocity")
    x = wheel_x(tensor(term.robot.data.joint_pos)[:, term.leg_ids])
    span = (x[:, :2] - x[:, 2:]).amin(1)
    excess = ((x[:, ::2] - x[:, 1::2]).abs().amax(1) - max_skew_m).relu()

    def bounded(error, scale):
        sq = (error / scale).square()
        return sq / (1 + sq)

    soft = bounded((min_span_m - span).relu(), error_scale_m)
    severe = bounded((term.full_hold.p["min_span_m"] - span).relu(), collapse_scale_m)
    # While braking or holding, keep V21's geometry. Recovery retains free leg motion.
    stopped = soft + severe + skew_weight * bounded(excess, error_scale_m)
    turning = soft + turn_collapse_weight * severe + turn_skew_weight * bounded(excess, turn_skew_scale_m)
    p = env.cfg.rewards.turning_support.params
    ramp = ((term.command[:, 2].abs() - p["yaw_start_radps"]) / (p["yaw_full_radps"] - p["yaw_start_radps"])).clamp(
        0, 1
    )
    return torch.where(term.stop, stopped * (term.controller.state != term.controller.RECOVERY), turning * ramp)
