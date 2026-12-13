"""v12 자세 복원. 계수·범위·전환 시간은 env_cfg_v12에서 지정합니다."""

import torch

from .commands import gait_stance_time, stopped
from .rewards import state
from .rewards_v9 import compliant_posture as previous_posture
from .rewards_v9 import wheel_motion_cost as previous_wheel_motion
from .rewards_v10_1 import geometry_tolerances
from .rewards_v10_1 import support_geometry as previous_geometry
from .signals import adaptive_support_state, nominal_wheel_xy_tensor, wheel_centers_body_xy


def stop_blend(term, settle_s):
    # 실제로 멈추지 않아도 정지 명령이 유지되면 복원 규제가 적용됩니다.
    if hasattr(term, "posture_blend"):
        return term.posture_blend
    age = getattr(term, "posture_settle_age", term.segment_age)
    return stopped(term.command) * (age / settle_s).clamp(0, 1)


def posture_recovery(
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
):
    s = state(env)
    original = previous_posture(env, moving_hip, moving_leg, stopped_hip, stopped_leg, deadband)
    span = s["ground"].amax(1) - s["ground"].amin(1)
    adapt = ((span - ground_span[0]) / (ground_span[1] - ground_span[0])).clamp(0, 1)
    error = (s["q"] - s["q0"]).reshape(-1, 4, 3)
    scale = error.new_tensor(stop_scales)[None, None] * (1 + terrain_relaxation * adapt[:, None, None])
    # hip/thigh/knee를 무차원 오차로 평가하고 가장 나쁜 관절도 반영합니다.
    normalized = (error / scale).square()
    recovery = 0.5 * normalized.mean((1, 2)) + 0.5 * normalized.amax((1, 2))
    return torch.lerp(original, recovery, stop_blend(s["term"], settle_s))


def support_geometry(
    env, stop_xy, drive_xy, turn_extra, walk_xy, terrain_extra, terrain_span, scale, stop_gain, turn_gain, settle_s
):
    s = state(env)
    original = previous_geometry(env, stop_xy, drive_xy, turn_extra, walk_xy, terrain_extra, terrain_span, scale)
    term = s["term"]
    local = wheel_centers_body_xy(s["data"], term.wheel_ids)
    nominal = nominal_wheel_xy_tensor(term, local)
    span = s["ground"].amax(1) - s["ground"].amin(1)
    tolerance = geometry_tolerances(
        term.command,
        nominal,
        span,
        term.cfg.walking,
        gait_stance_time(term),
        stop_xy,
        drive_xy,
        turn_extra,
        walk_xy,
        terrain_extra,
        terrain_span,
    )
    excess = (((local - nominal).abs() - tolerance).clamp_min(0) / scale).square()
    stop_cost = 0.5 * excess.mean((1, 2)) + 0.5 * excess.amax((1, 2))
    blend = stop_blend(term, settle_s)
    # Drive 회전은 넓은 허용 영역 바깥만 강화합니다. 접촉·발 들기를 강제하지 않습니다.
    turning = (~s["stop"]) & (term.command[:, 2].abs() >= 0.10) & (not term.cfg.walking)
    turn_cost = turning * (0.5 * excess.mean((1, 2)) + 0.5 * excess.amax((1, 2)))
    return torch.lerp(original, stop_gain * stop_cost, blend) + turn_gain * turn_cost


def wheel_motion_cost(env, only_stopped, contact_only, moving_scale, stopped_scale, settle_s):
    s = state(env)
    original = previous_wheel_motion(env, only_stopped, contact_only, moving_scale, stopped_scale)
    # 정지 성공 판정과 같은 지면 적응 속도 스케일을 씁니다. 평지 0.02m/s,
    # 실제 경사 높이 차가 커지면 기존 support_profile에 따라 여유를 줍니다.
    ratio = adaptive_support_state(env, s["contact"], s["ground"])["ratios"][:, 2]
    cost = 1 - torch.exp(-ratio.square())
    return torch.lerp(original, cost, stop_blend(s["term"], settle_s))
