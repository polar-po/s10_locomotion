"""가변 주기 보행과 착지 후 정지 복원. 계수는 env_cfg_v14에서 지정합니다."""

import torch

from .commands import gait_stance_time, stopped
from .rewards import state, unit_error
from .rewards_v9 import support_recovery
from .rewards_v12 import stop_blend
from .rewards_v13 import OutwardRate, geometry_error, mixed_cost, posture_error
from .rewards_v13 import standing_quality as previous_standing_quality
from .rewards_v13 import stop_motion as previous_stop_motion
from .signals import (
    adaptive_support_state,
    nominal_wheel_xy_tensor,
    wheel_centers_body_velocity_xy,
    wheel_centers_body_xy,
)


def rest_weight(term):
    """정지 명령만으로 스윙 보상을 끊지 않고, 착지 후 진폭 감소에 맞춰 전환합니다."""
    if term.cfg.walking:
        return 1 - term.gait_amplitude
    return stopped(term.command).float()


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
        return torch.lerp(original, target, stop_blend(term, settle_s))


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
        return (
            torch.lerp(ordinary, stop_gain * outer, blend)
            + turning * turn_gain * outer
            + blend * (inner_stop_gain * inner + growth_gain * growth)
            + turning * inner_turn_gain * inner
        )


def trot_contact(env):
    s = state(env)
    return s["gait_scores"][0] * s["term"].gait_amplitude


def swing_clearance(env):
    s = state(env)
    swing = ~s["expected"]
    cost = unit_error(s["clearance"] - s["swing_height"], 0.025) * swing
    mean = cost.sum(1) / swing.sum(1).clamp_min(1)
    return (0.5 * mean + 0.5 * cost.amax(1)) * s["term"].gait_amplitude


def swing_height_shortfall(env):
    s = state(env)
    error = (s["swing_height"] - s["clearance"] - 0.005).clamp_min(0)
    cost = unit_error(error, 0.015) * ~s["expected"]
    mean = cost.sum(1) / (~s["expected"]).sum(1).clamp_min(1)
    return (0.5 * mean + 0.5 * cost.amax(1)) * s["term"].gait_amplitude


def standing_contact(env, clearance_scale):
    return support_recovery(env, clearance_scale) * rest_weight(state(env)["term"])


def stop_motion(env, linear_scale, yaw_scale, settle_s):
    return previous_stop_motion(env, linear_scale, yaw_scale, settle_s) * rest_weight(state(env)["term"])


def standing_quality(env, inner_deadband, terrain_relaxation, floor, settle_s):
    return previous_standing_quality(env, inner_deadband, terrain_relaxation, floor, settle_s) * rest_weight(
        state(env)["term"]
    )


def wheel_motion_cost(env, only_stopped, contact_only, moving_scale, stopped_scale, settle_s):
    s = state(env)
    term = s["term"]
    rest = rest_weight(term)
    speed = s["data"].joint_vel.torch[:, term.wheel_joint_ids] * 0.081
    scale = moving_scale + rest * (stopped_scale - moving_scale)
    error = 1 - torch.exp(-(speed / scale[:, None]).square())
    contacts = s["contact"].float() if contact_only else torch.ones_like(error)
    ordinary = (error * contacts).sum(1) / contacts.sum(1).clamp_min(1)
    if only_stopped:
        ordinary *= rest
    ratio = adaptive_support_state(env, s["contact"], s["ground"])["ratios"][:, 2]
    return torch.lerp(ordinary, 1 - torch.exp(-ratio.square()), stop_blend(term, settle_s))
