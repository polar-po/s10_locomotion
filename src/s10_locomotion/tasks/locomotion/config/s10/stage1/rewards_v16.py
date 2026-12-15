"""v16 calculation only: coherent stop and command-conditioned recovery/turning."""

import torch

from .commands import gait_stance_time, stopped
from .rewards import drive_contact as previous_drive_contact
from .rewards import quiet_legs as previous_quiet_legs
from .rewards import state, unit_error
from .rewards_v12 import stop_blend
from .rewards_v13 import OutwardRate, geometry_error, mixed_cost, posture_error
from .rewards_v14 import rest_weight
from .rewards_v15 import inactive_motion as previous_inactive_motion
from .signals import nominal_wheel_xy_tensor, wheel_centers_body_velocity_xy, wheel_centers_body_xy


def pure_turn(term):
    return (term.command[:, :2].norm(dim=1) < 0.05) & (term.command[:, 2].abs() >= 0.10)


def inactive_motion(env, command_name, scales):
    term = env.command_manager.get_term(command_name)
    # Dedicated stop costs already penalize body motion; do not count the same zero target twice.
    return previous_inactive_motion(env, command_name, scales) * ~stopped(term.command)


def drive_contact(env, pure_turn_factor):
    term = env.command_manager.get_term("base_velocity")
    return previous_drive_contact(env) * torch.where(pure_turn(term), pure_turn_factor, 1.0)


def quiet_legs(env, pure_turn_factor):
    term = env.command_manager.get_term("base_velocity")
    return previous_quiet_legs(env) * torch.where(pure_turn(term), pure_turn_factor, 1.0)


class PostureRecoveryCost(OutwardRate):
    def __call__(
        self,
        env,
        moving_hip,
        moving_leg,
        stopped_hip,
        stopped_leg,
        deadband,
        stop_scales,
        ground_span,
        terrain_relaxation,
        settle_s,
        growth_gain,
        filter_s,
        rate_deadband,
        moving_growth_gain,
        pure_turn_posture_factor,
        turn_growth_deadband,
    ):
        s = state(env)
        term = s["term"]
        rest = rest_weight(term)
        errors = ((s["q"] - s["q0"]).abs() - deadband).clamp_min(0).square().reshape(-1, 4, 3)
        original = errors[:, :, 0].sum(1) * (moving_hip + (stopped_hip - moving_hip) * rest)
        original += errors[:, :, 1:].sum((1, 2)) * (moving_leg + (stopped_leg - moving_leg) * rest)
        error, scale = posture_error(s, stop_scales, ground_span, terrain_relaxation)
        velocity = s["data"].joint_vel.torch[:, term.leg_ids].reshape_as(error)
        growth = self.outward(env, error, scale, velocity, filter_s, rate_deadband)
        target = mixed_cost((error / scale).square()) + growth_gain * growth
        blend = stop_blend(term, settle_s)
        if term.cfg.walking:
            return torch.lerp(original, target, blend)
        turn = pure_turn(term)
        original = original * torch.where(turn, pure_turn_posture_factor, 1.0)
        # Outside a terrain-adapted joint deadband only; for turns retain outer safety.
        limit = torch.where(turn[:, None, None], error.new_tensor(turn_growth_deadband)[None, None],
                            error.new_tensor(deadband)) * (scale / error.new_tensor(stop_scales))
        outward_error = error.sign() * (error.abs() - limit).clamp_min(0)
        moving_growth = self.outward(env, outward_error, scale, velocity, filter_s, rate_deadband)
        return torch.lerp(original, target, blend) + (~s["stop"]) * moving_growth_gain * moving_growth


class SupportGeometryCost(OutwardRate):
    def __call__(
        self,
        env,
        stop_xy,
        drive_xy,
        turn_extra,
        walk_xy,
        terrain_extra,
        terrain_span,
        scale,
        stop_gain,
        turn_gain,
        settle_s,
        inner_deadband,
        inner_stop_gain,
        inner_turn_gain,
        terrain_relaxation,
        growth_gain,
        filter_s,
        rate_deadband,
        moving_growth_gain,
    ):
        s = state(env)
        term, data = s["term"], s["data"]
        local = wheel_centers_body_xy(data, term.wheel_ids)
        nominal = nominal_wheel_xy_tensor(term, local)
        rest = rest_weight(term)
        span = s["ground"].amax(1) - s["ground"].amin(1)
        adapt = ((span - terrain_span[0]) / (terrain_span[1] - terrain_span[0])).clamp(0, 1)
        if term.cfg.walking:
            vx, vy, yaw = term.command.unbind(1)
            velocity = torch.stack(
                (vx[:, None] - yaw[:, None] * nominal[:, 1], vy[:, None] + yaw[:, None] * nominal[:, 0]), -1
            )
            motion = local.new_tensor(walk_xy) + 0.5 * gait_stance_time(term)[:, None, None] * velocity.abs()
        else:
            turning = (term.command[:, 2].abs() / 0.4).clamp(0, 1)
            motion = local.new_tensor(drive_xy) + turning[:, None, None] * local.new_tensor(turn_extra)
            motion = motion.expand(-1, 4, -1)
        tolerance = torch.lerp(motion, local.new_tensor(stop_xy).expand_as(motion), rest[:, None, None])
        tolerance += adapt[:, None, None] * local.new_tensor(terrain_extra)
        excess = ((local - nominal).abs() - tolerance).clamp_min(0) / scale
        selected = s["expected"] if term.cfg.walking else torch.ones_like(s["contact"])
        ordinary = (unit_error(excess, 1.0).sum(-1) * selected).sum(1) / selected.sum(1).clamp_min(1)
        outer = mixed_cost(excess.square())
        blend = stop_blend(term, settle_s)
        turning = (~s["stop"]) & (term.command[:, 2].abs() >= 0.10) & (not term.cfg.walking)
        error, inner_scale = geometry_error(env, inner_deadband, terrain_relaxation)
        inner = mixed_cost((error / inner_scale).square())
        velocity = wheel_centers_body_velocity_xy(data, term.wheel_ids)
        growth = self.outward(env, error, inner_scale, velocity, filter_s, rate_deadband)
        cost = (
            torch.lerp(ordinary, stop_gain * outer, blend)
            + turning * turn_gain * outer
            + blend * (inner_stop_gain * inner + growth_gain * growth)
            + turning * inner_turn_gain * inner
        )
        if term.cfg.walking:
            return cost
        delta = local - nominal
        outer_error = delta.sign() * (delta.abs() - tolerance).clamp_min(0)
        # Straight: discourage outward drift even within the old outer band.
        # Pure or combined turning: permit reconfiguration within its existing outer allowance.
        moving_error = torch.where(turning[:, None, None], outer_error, error)
        moving_scale = torch.where(turning[:, None, None], torch.full_like(inner_scale, scale), inner_scale)
        moving_growth = self.outward(env, moving_error, moving_scale, velocity, filter_s, rate_deadband)
        return cost + (~s["stop"]) * moving_growth_gain * moving_growth


