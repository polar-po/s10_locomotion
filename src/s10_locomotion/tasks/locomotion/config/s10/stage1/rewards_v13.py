"""v13 정지 악화 억제·저속 드리프트·회전 형상 복원 계산식."""

import math

import torch

from isaaclab.managers import ManagerTermBase

from .rewards import state, unit_error
from .rewards_v12 import (
    posture_recovery,
    stop_blend,
    wheel_motion_cost,  # noqa: F401
)
from .rewards_v12 import support_geometry as previous_geometry
from .signals import (
    adaptive_support_state,
    nominal_wheel_xy_tensor,
    wheel_centers_body_velocity_xy,
    wheel_centers_body_xy,
)


def mixed_cost(values):
    """평균과 가장 나쁜 성분을 같은 비중으로 평가합니다."""
    values = values.flatten(1)
    return 0.5 * values.mean(1) + 0.5 * values.amax(1)


def posture_error(s, scales, ground_span, terrain_relaxation):
    span = s["ground"].amax(1) - s["ground"].amin(1)
    adapt = ((span - ground_span[0]) / (ground_span[1] - ground_span[0])).clamp(0, 1)
    error = (s["q"] - s["q0"]).reshape(-1, 4, 3)
    scale = error.new_tensor(scales)[None, None] * (1 + terrain_relaxation * adapt[:, None, None])
    return error, scale


def geometry_error(env, inner_deadband, terrain_relaxation):
    s = state(env)
    params = env.cfg.rewards.support_width.params
    local = wheel_centers_body_xy(s["data"], s["term"].wheel_ids)
    delta = local - nominal_wheel_xy_tensor(s["term"], local)
    low, high = params["terrain_span"]
    span = s["ground"].amax(1) - s["ground"].amin(1)
    adapt = ((span - low) / (high - low)).clamp(0, 1)
    deadband = inner_deadband + adapt[:, None, None] * delta.new_tensor(params["terrain_extra"])
    error = delta.sign() * (delta.abs() - deadband).clamp_min(0)
    scale = params["scale"] * (1 + terrain_relaxation * adapt[:, None, None])
    return error, scale


class OutwardRate(ManagerTermBase):
    """속도를 EMA로 평활화하고 실제 오차가 증가하는 성분만 평가합니다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.filtered = None
        self.last_step = -1

    def reset(self, env_ids=None):
        if self.filtered is not None:
            self.filtered[slice(None) if env_ids is None else env_ids] = 0

    def outward(self, env, error, scale, velocity, filter_s, rate_deadband):
        if self.filtered is None:
            self.filtered = torch.zeros_like(velocity)
        if self.last_step != env.common_step_counter:
            alpha = 1 - math.exp(-env.step_dt / filter_s)
            self.filtered.lerp_(velocity, alpha)
            self.last_step = env.common_step_counter
        # 제곱 오차의 시간 미분. 복원 중에는 과거 EMA 때문에 벌점을 받지 않습니다.
        raw = 2 * error * velocity / scale.square()
        filtered = 2 * error * self.filtered / scale.square()
        increase = torch.minimum(raw, filtered).sub(rate_deadband).clamp_min(0)
        return mixed_cost(increase)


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
        previous = posture_recovery(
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
        )
        error, scale = posture_error(s, stop_scales, ground_span, terrain_relaxation)
        velocity = s["data"].joint_vel.torch[:, s["term"].leg_ids].reshape_as(error)
        growth = self.outward(env, error, scale, velocity, filter_s, rate_deadband)
        return previous + stop_blend(s["term"], settle_s) * growth_gain * growth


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
        previous = previous_geometry(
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
        )
        error, inner_scale = geometry_error(env, inner_deadband, terrain_relaxation)
        inner = mixed_cost((error / inner_scale).square())
        velocity = wheel_centers_body_velocity_xy(s["data"], s["term"].wheel_ids)
        growth = self.outward(env, error, inner_scale, velocity, filter_s, rate_deadband)
        blend = stop_blend(s["term"], settle_s)
        turning = (~s["stop"]) & (s["term"].command[:, 2].abs() >= 0.10) & (not s["term"].cfg.walking)
        return previous + blend * (inner_stop_gain * inner + growth_gain * growth) + turning * inner_turn_gain * inner


def stop_motion(env, linear_scale, yaw_scale, settle_s):
    s = state(env)
    support = adaptive_support_state(env, s["contact"], s["ground"])
    ratios = support["ratios"][:, :2]
    profile = s["term"].cfg.support_profile
    # 승급 기준은 보존합니다. 실제 경사에서의 기존 속도 여유 비율도 유지합니다.
    factors = ratios.new_tensor(
        [profile["linear_speed_mps"][0] / linear_scale, profile["yaw_speed_radps"][0] / yaw_scale]
    )
    original = (1 - torch.exp(-ratios.square())).mean(1)
    sensitive = unit_error(ratios * factors, 1.0).mean(1)
    return s["stop"] * torch.lerp(original, sensitive, stop_blend(s["term"], settle_s))


def standing_quality(env, inner_deadband, terrain_relaxation, floor, settle_s):
    s = state(env)
    support = adaptive_support_state(env, s["contact"], s["ground"])
    params = env.cfg.rewards.posture.params
    error, scale = posture_error(s, params["stop_scales"], params["ground_span"], params["terrain_relaxation"])
    posture = mixed_cost((error / scale).square())
    error, scale = geometry_error(env, inner_deadband, terrain_relaxation)
    geometry = mixed_cost((error / scale).square())
    factor = floor + (1 - floor) / torch.sqrt((1 + posture) * (1 + geometry))
    return s["stop"] * support["quality"] * torch.lerp(torch.ones_like(factor), factor, stop_blend(s["term"], settle_s))
