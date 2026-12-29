"""Blend V26 Drive and V28 Walk by the applied gait, independently per robot."""

import torch

from ..stage1 import rewards_v17, rewards_v25, rewards_v26, rewards_v28
from ..stage1.rewards import state
from ..stage1.sensor_control import tensor


def _drive_weight(term):
    # A stopped robot finishes its last swing and uses V28's settling rewards.
    # A zero-amplitude stop must not receive a Drive contact bonus.
    return (1.0 - term.gait_amplitude) * ~term.stop


def track_linear(env, std, command_name, broad_std, broad_weight, lateral_error_scale):
    term = env.command_manager.get_term(command_name)
    error = term.command[:, :2] - tensor(term.robot.data.root_lin_vel_b)[:, :2]
    drive = torch.exp(-error.square().sum(1) / std**2)
    walk = rewards_v26.track_linear(env, std, command_name, broad_std, broad_weight, lateral_error_scale)
    return torch.lerp(walk, drive, _drive_weight(term))


def orientation(env, tolerance, scale, flat_pitch):
    term = env.command_manager.get_term("base_velocity")
    drive = rewards_v17.orientation(env, tolerance, scale)
    walk = rewards_v26.orientation(env, tolerance, scale, flat_pitch)
    return torch.lerp(walk, drive, _drive_weight(term))


def posture(
    env,
    moving_weight,
    stopped_weight,
    hipx_weight,
    settle_s,
    holding_weight,
    knee_onset_rad,
    knee_cost_per_leg,
    drive_moving_weight,
):
    s = state(env)
    weights = s["q"].new_tensor([hipx_weight, 1.0, 1.0] * 4)
    drive = drive_moving_weight * ((s["q"] - s["q0"]).square() * weights).sum(1)
    walk = rewards_v28.posture(
        env, moving_weight, stopped_weight, hipx_weight, settle_s, holding_weight, knee_onset_rad, knee_cost_per_leg
    )
    return torch.lerp(walk, drive, _drive_weight(s["term"]))


def drive_contact(env):
    return rewards_v17.contact(env) * _drive_weight(state(env)["term"])


def turning_support(env, min_load_n, yaw_start_radps, yaw_full_radps, fourth_weight):
    term = env.command_manager.get_term("base_velocity")
    cost = rewards_v26.turning_support(env, min_load_n, yaw_start_radps, yaw_full_radps, fourth_weight)
    return cost * _drive_weight(term)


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
    margin_m,
    terrain_margin_m,
    workspace_scale_m,
    ramp,
    forward_relief_m,
):
    term = env.command_manager.get_term("base_velocity")
    drive_or_stop = rewards_v25.stance_geometry(
        env,
        False,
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
    # Workspace, trot contact, clearance, contact motion and passive wheel
    # costs already contain gait_amplitude. Do not multiply by it a second time.
    walk = rewards_v26.walking_workspace(env, margin_m, terrain_margin_m, workspace_scale_m, ramp)
    moving = drive_or_stop * (1.0 - term.gait_amplitude) + walk
    return torch.where(term.stop, drive_or_stop * (term.gait_amplitude <= 0), moving)
