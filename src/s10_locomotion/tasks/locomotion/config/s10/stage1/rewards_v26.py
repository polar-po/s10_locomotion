"""V26 Drive and Walk scoring. Ground truth stays on the reward side of the environment."""

import torch

from s10_locomotion.sensor_measurements import ground_measurements, wheel_contact_forces

from . import rewards_v25
from .commands import pure_lateral
from .gait_scheduler import foot_command_velocity
from .rewards import state, unit_error
from .sensor_control import tensor
from .signals import roll_pitch


def turning_support(env, min_load_n, yaw_start_radps, yaw_full_radps, fourth_weight):
    """Grade the two least loaded wheels continuously, independent of their order."""
    term = env.command_manager.get_term("base_velocity")
    yaw = term.command[:, 2].abs()
    ramp = ((yaw - yaw_start_radps) / (yaw_full_radps - yaw_start_radps)).clamp(0.0, 1.0)
    vertical = wheel_contact_forces(term)[..., 2]
    loads = torch.where(torch.isfinite(vertical), vertical, 0.0)
    # The fourth wheel is optional. Losing a third support costs a full unit.
    weak, next_weak = loads.topk(2, dim=1, largest=False, sorted=True).values.unbind(1)
    fourth_gap = 1.0 - (weak / min_load_n).clamp(0.0, 1.0)
    third_gap = 1.0 - (next_weak / min_load_n).clamp(0.0, 1.0)
    return (third_gap + fourth_weight * fourth_gap) * ramp * ~term.stop


def start_schedule(env, iteration, rollout_steps):
    """The runner has already restored the next iteration before entering learn()."""
    env.walk_schedule = (env.common_step_counter, iteration, rollout_steps)


def schedule_scale(env, ramp):
    first, last, initial = ramp
    if not hasattr(env, "walk_schedule"):
        return 1.0  # Evaluation has no PPO iterations.
    origin, offset, steps = env.walk_schedule
    # Isaac Lab increments common_step_counter before computing the step reward.
    iteration = offset + max(0, env.common_step_counter - origin - 1) // steps
    t = max(0.0, min(1.0, (iteration - first) / (last - first)))
    return initial + (1 - initial) * t


def track_linear(env, std, command_name, broad_std, broad_weight, lateral_error_scale=1.0):
    term = env.command_manager.get_term(command_name)
    error = term.command[:, :2] - tensor(term.robot.data.root_lin_vel_b)[:, :2]
    error_sq = error.square().sum(1)
    precise_sq = error_sq
    if lateral_error_scale != 1.0:
        # Keep the broad kernel for large errors and all other commands unchanged.
        lateral = pure_lateral(term.command) & ~term.stop
        extra = error[:, 1].square() * (lateral_error_scale**2 - 1.0)
        precise_sq = torch.where(lateral, error_sq + extra, error_sq)
    precise = torch.exp(-precise_sq / std**2)
    blended = torch.lerp(precise, torch.exp(-error_sq / broad_std**2), broad_weight)
    return torch.where(term.stop, precise, blended)


def _support(env):
    # Shared with the diagnostic slip calculation. Reject unreliable plane fits.
    s = state(env)
    if "walk_support" not in s:
        term = s["term"]
        wheels = tensor(s["data"].body_pos_w)[:, term.wheel_ids]
        s["walk_support"] = ground_measurements(term, wheels)
        s["walk_contact"] = wheel_contact_forces(term).norm(dim=-1) > 3.0
    return s, s["walk_support"]


def orientation(env, tolerance, scale, flat_pitch):
    s, surface = _support(env)
    angles = roll_pitch(s["data"]).abs()
    slope = surface["ground_slope_approx_deg"].deg2rad()
    valid = (surface["ground_plane_valid_fraction"] > 0) & torch.isfinite(slope)
    pitch = torch.where(valid & ~s["term"].stop, (flat_pitch + slope).clamp_max(tolerance[1]), tolerance[1])
    tol = torch.stack((torch.full_like(pitch, tolerance[0]), pitch), 1)
    return unit_error((angles - tol).relu(), scale).mean(1)


def workspace_excess(local, nominal, command, duty, frequency, margin):
    # A half-stance travel allowance, not a desired swing trajectory.
    sweep = foot_command_velocity(command, nominal).abs() * (0.5 * duty / frequency)[:, None, None]
    return ((local - nominal).abs() - sweep - margin[:, None]).relu()


def walking_workspace(env, margin_m, terrain_margin_m, workspace_scale_m, ramp):
    from isaaclab.utils.math import quat_apply_inverse

    s = state(env)
    t, d = s["term"], s["data"]
    relative = tensor(d.body_pos_w)[:, t.wheel_ids] - tensor(d.root_pos_w)[:, None]
    quat = tensor(d.root_quat_w)[:, None].expand(-1, 4, -1)
    xy = quat_apply_inverse(quat.reshape(-1, 4), relative.reshape(-1, 3)).reshape(-1, 4, 3)[..., :2]
    relief = s["ground"].amax(1) - s["ground"].amin(1)
    margin = xy.new_tensor(margin_m) + relief.clamp_max(terrain_margin_m)[:, None]
    excess = workspace_excess(xy, t.gait.nominal, t.command, t.gait_duty, t.gait_frequency, margin)
    cost = rewards_v25.bounded(excess, workspace_scale_m).amax(2)
    penalty = (cost.mean(1) + cost.amax(1)) * 0.5
    return penalty * t.gait_amplitude * schedule_scale(env, ramp)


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
):
    t = state(env)["term"]
    # Preserve V25 last-swing, settled stop, and Recovery masks exactly.
    return torch.where(
        t.stop,
        rewards_v25.geometry(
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
        ),
        walking_workspace(env, margin_m, terrain_margin_m, workspace_scale_m, ramp),
    )


def _loaded_mean(value, contact):
    return torch.where(contact, value, 0.0).sum(1) / contact.sum(1).clamp_min(1)


def contact_motion(env, scale, ramp):
    s, _ = _support(env)
    t = s["term"]
    # Penalize rolling through stance even if the contact point has zero slip.
    v = tensor(s["data"].body_link_lin_vel_w)[:, t.wheel_ids, :2].norm(dim=-1)
    return _loaded_mean(unit_error(v, scale), s["walk_contact"]) * t.gait_amplitude * schedule_scale(env, ramp)


def passive_wheel(env, scale, flight_weight, ramp):
    s, surface = _support(env)
    term, contact = s["term"], s["walk_contact"]
    # Joint speed relative to the calf is not ground slip. Keep only a light
    # bearing-speed cost in flight, where a contact-point velocity has no meaning.
    slip = surface["slip_approx"]
    valid = contact & torch.isfinite(slip)
    cost = _loaded_mean(unit_error(torch.where(valid, slip, 0.0), scale), valid)
    speed = tensor(s["data"].joint_vel)[:, term.wheel_joint_ids] * 0.081
    spin = _loaded_mean(unit_error(speed, scale), ~contact)
    return (cost * schedule_scale(env, ramp) + flight_weight * spin) * term.gait_amplitude
