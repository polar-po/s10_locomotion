"""보상·지표·승급 판정에서 공유하는 수평 좌표계와 지면 계산입니다."""

import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat


def tracking_tolerances(command):
    """보상·지표·승급이 같은 허용 오차를 참조합니다."""
    return (0.20 * command[:, :2].norm(dim=1)).clamp_min(0.05), (0.20 * command[:, 2].abs()).clamp_min(0.10)


def planar_velocity(data):
    return quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch)[:, :2]


def yaw_velocity(data):
    return data.root_ang_vel_w.torch[:, 2]


def axis_tracking(command, velocity, profile):
    """명령 축별 오차. 평가 스케일은 보상 폭과 독립이며 모든 단위는 m/s, rad/s입니다.

    profile: relative, active_floor, inactive, deadband, blend_start, active_cap.
    명령은 yaw-aligned XY와 world-Z yaw rate, velocity도 같은 좌표계입니다.
    """
    magnitude = command.abs()

    def parameter(name):
        return torch.as_tensor(profile[name], dtype=command.dtype, device=command.device)

    threshold = parameter("deadband")
    start = parameter("blend_start")
    active = magnitude >= threshold
    blend = ((magnitude - start) / (threshold - start)).clamp(0, 1)
    blend = blend.square() * (3 - 2 * blend)
    tolerance = torch.maximum(profile["relative"] * magnitude, parameter("active_floor"))
    # 작은 활성 명령에서도 완전 정지가 성공할 수 없게 합니다.
    tolerance = tolerance.minimum(profile["active_cap"] * torch.maximum(magnitude, threshold))
    tolerance = torch.lerp(parameter("inactive").expand_as(command), tolerance, blend)
    error = velocity - command
    ratio = error.abs() / tolerance.clamp_min(1e-6)
    qualities = 1 / (1 + ratio.square())
    return {
        "error": error,
        "active": active,
        "blend": blend,
        "tolerance": tolerance,
        "quality": qualities,
        "passed": (ratio <= 1).all(-1),
    }


def pseudo_huber(ratio):
    """작은 오차는 제곱, 큰 오차는 선형. 포화 또는 물리 엔진 미분을 사용하지 않습니다."""
    # sqrt(1+x*x)-1의 작은 x에서의 cancellation을 피합니다.
    return 2 * ratio.square() / (torch.sqrt(1 + ratio.square()) + 1)


def balanced_phase_rates(stance_expected, stance_good, swing_expected, swing_good):
    """마지막 차원은 다리입니다. 스윙 없는 다리는 좋은 스윙 표본으로 채우지 않습니다."""
    stance = stance_good / stance_expected.clamp_min(1)
    swing = torch.where(swing_expected > 0, swing_good / swing_expected.clamp_min(1), 0.0)
    return torch.minimum(stance.mean(-1), swing.mean(-1))


def roll_pitch(data):
    gravity = data.projected_gravity_b.torch
    return torch.stack((torch.atan2(-gravity[:, 1], -gravity[:, 2]), torch.asin(gravity[:, 0].clamp(-1, 1))), dim=1)


def nearest_ground(hits, positions, fallback):
    valid = torch.isfinite(hits).all(dim=-1) & (hits.abs().amax(dim=-1) < 1e6)
    safe_hits = torch.where(valid[..., None], hits, torch.zeros_like(hits))
    distance = (positions[:, :, None, :2] - safe_hits[:, None, :, :2]).square().sum(dim=-1)
    nearest = distance.masked_fill(~valid[:, None, :], torch.inf).argmin(dim=-1)
    heights = safe_hits[:, :, 2].gather(1, nearest)
    return torch.where(valid.any(dim=1)[:, None], heights, fallback[:, None])


def wheel_ground(env, wheel_ids):
    return nearest_ground(
        env.scene["height_scanner"].data.ray_hits_w.torch,
        env.scene["robot"].data.body_pos_w.torch[:, wheel_ids],
        env.scene.env_origins[:, 2],
    )


def gait_scores(contact, expected, clearance, target_height, height_scale=0.025):
    """지지·스윙을 따로 정규화해 네 발 접촉에 보행 가점을 주지 않습니다."""
    stance_count = expected.sum(dim=1).clamp_min(1)
    swing = ~expected
    swing_count = swing.sum(dim=1)
    stance = (contact & expected).sum(dim=1) / stance_count
    lifted = (~contact & swing).sum(dim=1) / swing_count.clamp_min(1)
    height_match = torch.exp(-((clearance - target_height) / height_scale).square())
    swing_quality = (height_match * (~contact & swing)).sum(dim=1) / swing_count.clamp_min(1)
    # 이중 지지에서는 제대로 서 있어도 가점 0, 지지 누락은 감점입니다.
    contact_score = stance - 1 + torch.where(swing_count > 0, lifted, 0.0)
    quality = stance * torch.where(swing_count > 0, swing_quality, 1.0)
    return contact_score, quality, stance, swing_quality


def contact_wheel_speed(data, joint_ids, contact, radius=0.081):
    """접촉 중인 바퀴의 원주 속력 평균입니다. 순수 구름에서만 주행 속력과 같습니다."""
    speed = data.joint_vel.torch[:, joint_ids].abs() * radius
    return (speed * contact).sum(dim=1) / contact.sum(dim=1).clamp_min(1)


def adaptive_support_state(env, contacts=None, ground=None):
    """v10 정지 보상·로그·승급·평가가 공유하는 지면 적응 지지 상태.

    설정은 command.support_profile에 둡니다. 지면 높이 차이는 자세 여유를
    늘리되, 제한적인 드리프트는 실제 경사 지형에서만 허용합니다.
    """
    term = env.command_manager.get_term("base_velocity")
    profile = term.cfg.support_profile
    data = env.scene["robot"].data
    if ground is None:
        ground = wheel_ground(env, term.wheel_ids)
    if contacts is None:
        forces = env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, term.contact_ids]
        contacts = forces.norm(dim=-1).amax(1) > 3.0
    span = ground.amax(1) - ground.amin(1)
    low, high = profile["ground_span_m"]
    adaptation = ((span - low) / (high - low)).clamp(0, 1)
    terrain = env.scene.terrain
    configs = terrain.cfg.terrain_generator.sub_terrains.values()
    slopes = span.new_tensor(
        [
            hasattr(cfg, "slope_range")
            or abs(getattr(cfg, "angle_degrees", 0.0)) > 0
            or abs(getattr(cfg, "maximum_angle_degrees", 0.0)) > 0
            for cfg in configs
        ]
    )
    motion_adaptation = adaptation * slopes[terrain.terrain_types]

    def scale(name, amount=adaptation):
        first, last = profile[name]
        return first + (last - first) * amount

    error = (data.joint_pos.torch[:, term.leg_ids] - data.default_joint_pos.torch[:, term.leg_ids]).reshape(-1, 4, 3)
    first, last = (error.new_tensor(values) for values in profile["posture_scale_rad"])
    normalized = error / (first + (last - first) * adaptation[:, None])[:, None]
    posture_ratio = (0.5 * normalized.square().mean((1, 2)) + 0.5 * normalized.square().amax((1, 2))).sqrt()
    linear_speed = planar_velocity(data).norm(dim=1)
    yaw_speed = yaw_velocity(data).abs()
    wheel_speed = data.joint_vel.torch[:, term.wheel_joint_ids].abs().amax(1) * 0.081
    height = data.root_pos_w.torch[:, 2] - ground.mean(1)
    ratios = torch.stack(
        (
            linear_speed / scale("linear_speed_mps", motion_adaptation),
            yaw_speed / scale("yaw_speed_radps", motion_adaptation),
            wheel_speed / scale("wheel_speed_mps", motion_adaptation),
            data.joint_vel.torch[:, term.leg_ids].abs().amax(1) / scale("joint_speed_radps"),
            posture_ratio,
            roll_pitch(data).abs().amax(1) / scale("tilt_rad"),
            (height - profile["height_target_m"]).abs() / scale("height_error_m"),
        ),
        dim=1,
    )
    hits = env.scene["height_scanner"].data.ray_hits_w.torch
    rays_valid = (torch.isfinite(hits).all(-1) & (hits.abs().amax(-1) < 1e6)).float().mean(1)
    valid = rays_valid >= profile["valid_ray_fraction"]
    components = 1 / (1 + ratios.square())
    contact_quality = 0.5 * contacts.float().mean(1) + 0.5 * contacts.all(1).float()
    quality = contact_quality * (components * components.new_tensor(profile["quality_weights"])).sum(1)
    return {
        "ratios": ratios,
        "quality": quality * valid,
        "supported": contacts.all(1) & ratios.le(1).all(1) & valid,
        "quiet": (linear_speed <= profile["linear_speed_mps"][0])
        & (yaw_speed <= profile["yaw_speed_radps"][0])
        & (wheel_speed <= profile["wheel_speed_mps"][0]),
    }


def stop_recovery_state(env, support, ground):
    """복원 평가용 관절 오차와 정지 형상 비율. 보상·승급 기준은 변경하지 않습니다."""
    term = env.command_manager.get_term("base_velocity")
    data = env.scene["robot"].data
    error = data.joint_pos.torch[:, term.leg_ids] - data.default_joint_pos.torch[:, term.leg_ids]
    local = wheel_centers_body_xy(data, term.wheel_ids)
    params = env.cfg.rewards.support_width.params
    low, high = params["terrain_span"]
    adaptation = ((ground.amax(1) - ground.amin(1) - low) / (high - low)).clamp(0, 1)
    tolerance = local.new_tensor(params["stop_xy"])[None, None]
    tolerance = tolerance + adaptation[:, None, None] * local.new_tensor(params["terrain_extra"])
    geometry = (local - nominal_wheel_xy_tensor(term, local)).abs() / tolerance
    hits = env.scene["height_scanner"].data.ray_hits_w.torch
    valid = (torch.isfinite(hits).all(-1) & (hits.abs().amax(-1) < 1e6)).float().mean(1)
    return {
        "posture_error_rad": error,
        "recovery_posture_ratio": support["ratios"][:, 4],
        "recovery_geometry_ratio": geometry.amax((1, 2)),
        "recovery_valid": valid >= term.cfg.support_profile["valid_ray_fraction"],
    }


def wheel_centers_body_xy(data, wheel_ids):
    """URDF FK와 동일한 root/link frame의 바퀴 링크 원점. 실제 접촉점은 아닙니다."""
    positions = data.body_link_pos_w.torch[:, wheel_ids] - data.root_link_pos_w.torch[:, None]
    quat = data.root_link_quat_w.torch[:, None].expand(-1, 4, -1)
    local = quat_apply_inverse(quat.reshape(-1, 4), positions.reshape(-1, 3)).reshape(-1, 4, 3)
    return local[..., :2]


def wheel_centers_body_velocity_xy(data, wheel_ids):
    """바퀴 링크의 몸통 좌표 변화율. 몸통 병진·회전에 의한 속도는 제거합니다."""
    positions = data.body_link_pos_w.torch[:, wheel_ids] - data.root_link_pos_w.torch[:, None]
    relative = data.body_link_lin_vel_w.torch[:, wheel_ids] - data.root_link_lin_vel_w.torch[:, None]
    omega = data.root_link_ang_vel_w.torch[:, None].expand_as(positions)
    relative = relative - torch.cross(omega, positions, dim=-1)
    quat = data.root_link_quat_w.torch[:, None].expand(-1, len(wheel_ids), -1)
    local = quat_apply_inverse(quat.reshape(-1, 4), relative.reshape(-1, 3)).reshape_as(relative)
    return local[..., :2]


def nominal_wheel_xy_tensor(term, reference):
    from s10_locomotion.assets.stage1_model import nominal_wheel_xy

    result = getattr(term, "_nominal_wheel_xy_tensor", None)
    if result is None or result.device != reference.device or result.dtype != reference.dtype:
        result = reference.new_tensor(nominal_wheel_xy())
        term._nominal_wheel_xy_tensor = result
    return result


def wheel_motion_diagnostics(data, wheel_ids, joint_ids):
    """상대 관절 회전, world 절대 축방향 회전, 링크 원점 XY 속도 [SI]."""
    quat = data.body_link_quat_w.torch[:, wheel_ids]
    # 기존 evaluation.py의 URDF 바퀴 축 방향 계약과 동일합니다.
    axis = quat_apply(quat.reshape(-1, 4), quat.new_tensor([0, -1, 0]).expand(quat.shape[0] * 4, 3))
    axis = axis.reshape(-1, 4, 3)
    absolute = (data.body_ang_vel_w.torch[:, wheel_ids] * axis).sum(-1)
    center = data.body_link_lin_vel_w.torch[:, wheel_ids, :2].norm(dim=-1)
    return data.joint_vel.torch[:, joint_ids], absolute, center
