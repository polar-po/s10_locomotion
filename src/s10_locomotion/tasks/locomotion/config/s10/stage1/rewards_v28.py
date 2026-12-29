"""V28 Walk posture scoring, using joint angles only on the reward side."""

import torch

from . import rewards_v21
from .sensor_control import tensor


def knee_extension(term, knee, knee_onset_rad, knee_cost_per_leg):
    """Share the exact movement mask and signed flexion with the 50 Hz statistics."""
    # In the S10 joint convention zero is straight and rear flexion is negative.
    # A knee that crosses zero stays at the maximum cost for that leg.
    flexion = torch.cat((knee[:, :2], -knee[:, 2:]), dim=1)
    deficit = (1.0 - flexion / knee_onset_rad).clamp(0.0, 1.0)
    moving = ~term.stop & (term.controller.state == term.controller.MOVING)
    cost = torch.where(moving, knee_cost_per_leg * deficit.square().sum(1), 0.0)
    return moving, deficit, cost


def posture(
    env, moving_weight, stopped_weight, hipx_weight, settle_s, holding_weight, knee_onset_rad, knee_cost_per_leg
):
    base = rewards_v21.posture(env, moving_weight, stopped_weight, hipx_weight, settle_s, holding_weight)
    term = env.command_manager.get_term("base_velocity")
    knee = tensor(term.robot.data.joint_pos)[:, term.leg_ids[2::3]]
    _, _, cost = knee_extension(term, knee, knee_onset_rad, knee_cost_per_leg)
    return base + cost
