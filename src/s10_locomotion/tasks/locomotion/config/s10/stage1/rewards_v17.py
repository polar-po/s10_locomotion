"""Baseline reward calculations only; weights/thresholds live in env_cfg_v17."""

import torch

from .rewards import state, unit_error
from .sensor_control import tensor
from .signals import roll_pitch


def posture(env, moving_weight, stopped_weight, hipx_weight, settle_s):
    term = env.command_manager.get_term("base_velocity")
    data = term.robot.data
    q = tensor(data.joint_pos)[:, term.leg_ids]
    q0 = tensor(data.default_joint_pos)[:, term.leg_ids]
    weights = q.new_tensor([hipx_weight, 1.0, 1.0] * 4)
    error = ((q - q0).square() * weights).sum(1)
    # A single posture term. Walk completes swing before restoring stop posture.
    blend = torch.where(term.stop, (term._settle_age / settle_s).clamp(0, 1), 0.0)
    return error * torch.lerp(
        error.new_full(error.shape, moving_weight), error.new_full(error.shape, stopped_weight), blend
    )


def height(env, target, tolerance, scale):
    s = state(env)
    value = tensor(s["data"].root_pos_w)[:, 2] - s["ground"].mean(1)
    return unit_error(((value - target).abs() - tolerance).clamp_min(0), scale)


def orientation(env, tolerance, scale):
    data = env.scene["robot"].data
    angles = roll_pitch(data).abs()
    return unit_error((angles - angles.new_tensor(tolerance)).clamp_min(0), scale).mean(1)


def contact(env):
    return state(env)["contact"].float().mean(1)


def trot_contact(env):
    s = state(env)
    return s["gait_scores"][0] * s["term"].gait_amplitude


def swing_clearance(env, scale):
    s = state(env)
    swing = ~s["expected"]
    cost = unit_error(s["clearance"] - s["swing_height"], scale) * swing
    return (0.5 * cost.sum(1) / swing.sum(1).clamp_min(1) + 0.5 * cost.amax(1)) * s["term"].gait_amplitude


def swing_shortfall(env, tolerance, scale):
    s = state(env)
    cost = unit_error((s["swing_height"] - s["clearance"] - tolerance).clamp_min(0), scale) * ~s["expected"]
    mean = cost.sum(1) / (~s["expected"]).sum(1).clamp_min(1)
    return (0.5 * mean + 0.5 * cost.amax(1)) * s["term"].gait_amplitude


def contact_motion(env, scale):
    s = state(env)
    speed = tensor(s["data"].body_lin_vel_w)[:, s["term"].wheel_ids, :2].norm(dim=-1)
    cost = (unit_error(speed, scale) * s["contact"]).sum(1) / s["contact"].sum(1).clamp_min(1)
    return cost * s["term"].gait_amplitude


def passive_wheel(env, scale):
    s = state(env)
    speed = tensor(s["data"].joint_vel)[:, s["term"].wheel_joint_ids] * 0.081
    cost = (unit_error(speed, scale) * s["contact"]).sum(1) / s["contact"].sum(1).clamp_min(1)
    return cost * s["term"].gait_amplitude
