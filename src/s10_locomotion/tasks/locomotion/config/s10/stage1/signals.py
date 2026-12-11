"""보상·지표·승급 판정에서 공유하는 수평 좌표계와 지면 계산입니다."""

import torch

from isaaclab.utils.math import quat_apply_inverse, yaw_quat


def tracking_tolerances(command):
    """보상·지표·승급이 같은 허용 오차를 참조합니다."""
    return (0.20 * command[:, :2].norm(dim=1)).clamp_min(0.05), (0.20 * command[:, 2].abs()).clamp_min(0.10)


def planar_velocity(data):
    return quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch)[:, :2]


def yaw_velocity(data):
    return data.root_ang_vel_w.torch[:, 2]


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
