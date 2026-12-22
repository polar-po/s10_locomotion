"""Drive rewards for V19."""

import torch

from s10_locomotion.sensor_measurements import wheel_contact_forces


def applied_action_rate_l2(env):
    """Compare wheel commands only when the actor owned both adjacent intervals."""
    from .sensor_control import wheel_action_slice

    manager = env.action_manager
    wheel = manager.get_term("wheel")
    delta = manager.action - manager.prev_action
    delta[:, wheel_action_slice(manager)].masked_fill_((wheel.held | wheel.previously_held)[:, None], 0.0)
    return delta.square().sum(dim=1)


def turning_support(env, min_load_n, yaw_start_radps, yaw_full_radps):
    term = env.command_manager.get_term("base_velocity")
    yaw = term.command[:, 2].abs()
    turning = ((yaw - yaw_start_radps) / (yaw_full_radps - yaw_start_radps)).clamp(0.0, 1.0)
    # Upward load is a support proxy across slopes. Cap the target so the reward
    # does not encourage stamping, equal wheel loads, or resisting lateral scrub.
    loads = wheel_contact_forces(term)[:, :, 2]
    weakest = torch.where(torch.isfinite(loads), loads, 0.0).amin(1)
    support = (weakest / min_load_n).clamp(0.0, 1.0)
    return (1.0 - support) * turning * ~term.stop
