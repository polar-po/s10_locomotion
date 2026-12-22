"""V21 costs use simulation truth only for scoring, never for the latch."""

import torch

from . import rewards_v17
from .full_holding import wheel_x
from .sensor_control import tensor


def action_rate(env):
    manager = env.action_manager
    delta = manager.action - manager.prev_action
    start = 0
    for name, dim in zip(manager.active_terms, manager.action_term_dim, strict=True):
        a = manager.get_term(name)
        if name == "joint_pos":
            delta[:, start : start + dim] = a.raw_actions - a.previous_raw
        delta[:, start : start + dim].masked_fill_((a.held | a.previously_held)[:, None], 0.0)
        start += dim
    return delta.square().sum(1)


def posture(env, moving_weight, stopped_weight, hipx_weight, settle_s, holding_weight):
    term = env.command_manager.get_term("base_velocity")
    # Allow a loaded stance during adjustment. Do not pull a latched robot
    # toward the reset pose or demand nominal stance during a recovery.
    base = rewards_v17.posture(env, moving_weight, stopped_weight, hipx_weight, settle_s)
    q = tensor(term.robot.data.joint_pos)[:, term.leg_ids]
    q0 = tensor(term.robot.data.default_joint_pos)[:, term.leg_ids]
    error = ((q - q0).square() * q.new_tensor([hipx_weight, 1.0, 1.0] * 4)).sum(1)
    c = term.controller
    weight = torch.where(term.full_hold.active, 0.0, holding_weight)
    return torch.where(c.holding, weight * error, torch.where(c.state == c.RECOVERY, moving_weight * error, base))


def geometry(env, min_span_m, max_skew_m, error_scale_m, collapse_scale_m, skew_weight):
    term = env.command_manager.get_term("base_velocity")
    x = wheel_x(tensor(term.robot.data.joint_pos)[:, term.leg_ids])
    span = (x[:, :2] - x[:, 2:]).amin(1)
    skew = (x[:, ::2] - x[:, 1::2]).abs().amax(1)
    soft = ((min_span_m - span).relu() / error_scale_m).square()
    severe = ((term.full_hold.p["min_span_m"] - span).relu() / collapse_scale_m).square()
    offset = ((skew - max_skew_m).relu() / error_scale_m).square()
    cost = soft / (1 + soft) + severe / (1 + severe) + skew_weight * offset / (1 + offset)
    p = env.cfg.rewards.turning_support.params
    ramp = ((term.command[:, 2].abs() - p["yaw_start_radps"]) / (p["yaw_full_radps"] - p["yaw_start_radps"])).clamp(
        0, 1
    )
    # Continue through braking and both holds, leave recovery free to rebalance.
    return cost * torch.where(term.stop, (term.controller.state != term.controller.RECOVERY).float(), ramp)


def hold_ramp(term, grace_s, ramp_s):
    ramp = ((term.full_hold.seconds - grace_s) / ramp_s).clamp(0, 1)
    return torch.where(term.full_hold.active, 1.0, ramp) * term.controller.holding


def drift(env, speed_mps, grace_s, ramp_s):
    term = env.command_manager.get_term("base_velocity")
    v2 = tensor(term.robot.data.root_lin_vel_w)[:, :2].square().sum(1)
    return hold_ramp(term, grace_s, ramp_s) * v2 / (v2 + speed_mps**2)


def leg_motion(env, speed_radps, grace_s, ramp_s):
    term = env.command_manager.get_term("base_velocity")
    qd2 = tensor(term.robot.data.joint_vel)[:, term.leg_ids].square().mean(1)
    return hold_ramp(term, grace_s, ramp_s) * qd2 / (qd2 + speed_radps**2)
