"""Read-only simulation measurements for sensor-history diagnostics."""

import torch

from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, quat_apply_inverse

WHEEL_RADIUS_M = 0.081


def tensor(value):
    return value.torch if hasattr(value, "torch") else value


def wheel_longitudinal_geometry(centers):
    """Signed left/right wheelbase and absolute front/rear x offsets, in body axes."""
    fl, fr, hl, hr = centers[:, :, 0].unbind(1)
    return fl - hl, fr - hr, (fl - fr).abs(), (hl - hr).abs()


def boundary_snapshot(term):
    d = term.robot.data
    qd = tensor(d.joint_vel)
    return {
        "stop": term.stop,
        "mode": term.controller.state,
        "position": tensor(d.root_pos_w),
        "yaw": euler_xyz_from_quat(tensor(d.root_quat_w))[2],
        "velocity": torch.cat((tensor(d.root_lin_vel_b)[:, :2], tensor(d.root_ang_vel_b)[:, 2:3]), 1),
        "joint_velocity": qd[:, term.leg_ids + term.wheel_joint_ids],
        "roll_pitch": torch.stack(
            (
                torch.atan2(-tensor(d.projected_gravity_b)[:, 1], -tensor(d.projected_gravity_b)[:, 2]),
                torch.asin(tensor(d.projected_gravity_b)[:, 0].clamp(-1, 1)),
            ),
            1,
        ),
    }


def terrain_labels(env):
    """Match Lab's deterministic curriculum column assignment, including +.001."""
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    names = tuple(generator.sub_terrains)
    proportions = [generator.sub_terrains[name].proportion for name in names]
    total = sum(proportions)
    if not generator.curriculum or total <= 0:
        return (), torch.empty(0, dtype=torch.long, device=env.device)
    cdf, cumulative = [], 0.0
    for proportion in proportions:
        cumulative += proportion / total
        cdf.append(cumulative)
    columns = torch.arange(generator.num_cols, device=env.device) / generator.num_cols + 0.001
    ids = torch.searchsorted(torch.tensor(cdf, device=env.device), columns, right=True).clamp_max(len(names) - 1)
    return names, ids


def ground_measurements(term, wheels, *, wheel_clearance=False):
    """Fit an approximate plane to four nearest valid scanner hits.

    Invalid/degenerate fits are NaN. Slip assumes circular radius .081 m and a
    contact point directly below the wheel center along this estimated normal.
    It is not a simulator contact-manifold measurement.
    """
    env, d = term._env, term.robot.data
    hits = tensor(env.scene["height_scanner"].data.ray_hits_w)
    valid = torch.isfinite(hits).all(-1) & (hits.abs().amax(-1) < 1e6)
    safe = torch.where(valid[:, :, None], hits, 0.0)
    distances = (wheels[:, :, None, :2] - safe[:, None, :, :2]).square().sum(-1)
    nearest = distances.masked_fill(~valid[:, None], torch.inf).argmin(-1)
    points = safe.gather(1, nearest[:, :, None].expand(-1, -1, 3))
    centered = points - points.mean(1, keepdim=True)
    x, y, z = centered.unbind(-1)
    xx, yy, xy = x.square().sum(1), y.square().sum(1), (x * y).sum(1)
    xz, yz = (x * z).sum(1), (y * z).sum(1)
    det = xx * yy - xy.square()
    a = (xz * yy - yz * xy) / det.clamp_min(1e-9)
    b = (yz * xx - xz * xy) / det.clamp_min(1e-9)
    normal = torch.stack((-a, -b, torch.ones_like(a)), 1)
    normal /= normal.norm(dim=1, keepdim=True).clamp_min(1e-9)
    fit_valid = valid.any(1) & (det > 1e-8)
    residual = (z - a[:, None] * x - b[:, None] * y).square().mean(1).sqrt()
    # Large residuals indicate rough/nonplanar support; do not publish slip as if planar.
    plane_valid = fit_valid & (residual <= 0.01)
    nan = torch.full_like(a, torch.nan)
    height = tensor(d.root_pos_w)[:, 2] - points[:, :, 2].mean(1)
    result = {
        "height": torch.where(valid.any(1), height, nan),
        "ground_plane_residual_m": torch.where(fit_valid, residual, nan),
        "ground_slope_approx_deg": torch.where(fit_valid, torch.acos(normal[:, 2].clamp(-1, 1)).rad2deg(), nan),
        "ground_downhill_xy": torch.where(plane_valid[:, None], normal[:, :2], nan[:, None]),
        "ground_plane_valid_fraction": plane_valid.float(),
    }
    quat = tensor(d.root_quat_w)
    up = torch.zeros_like(normal)
    up[:, 2] = 1
    up_world = quat_apply(quat, up)
    result["body_ground_normal_angle_approx_deg"] = torch.where(
        plane_valid, torch.acos((up_world * normal).sum(1).clamp(-1, 1)).rad2deg(), nan
    )
    slip = wheels.new_full(wheels.shape[:2], torch.nan)
    # body_lin_vel_w is COM velocity; use link-origin velocity to match body_pos_w.
    if hasattr(d, "body_link_lin_vel_w") and hasattr(d, "body_ang_vel_w"):
        v = tensor(d.body_link_lin_vel_w)[:, term.wheel_ids]
        omega = tensor(d.body_ang_vel_w)[:, term.wheel_ids]
        offset = -WHEEL_RADIUS_M * normal[:, None, :].expand_as(wheels)
        point_velocity = v + torch.cross(omega, offset, dim=-1)
        tangent = point_velocity - (point_velocity * normal[:, None]).sum(-1, keepdim=True) * normal[:, None]
        slip = torch.where(plane_valid[:, None], tangent.norm(dim=-1), slip)
    result["slip_approx"] = slip
    if wheel_clearance:
        # One 0.1 m scanner cell is enough to reject wheels far outside the hit grid.
        nearby_hit = distances.gather(2, nearest[:, :, None]).squeeze(2) <= 0.1**2
        gap = ((wheels - points.mean(1, keepdim=True)) * normal[:, None]).sum(-1) - WHEEL_RADIUS_M
        result["wheel_ground_clearance_approx_m"] = torch.where(plane_valid[:, None] & nearby_hit, gap, torch.nan)
    return result


def wheel_contact_forces(term):
    data = term._env.scene["contact_forces"].data
    forces = tensor(data.net_forces_w) if hasattr(data, "net_forces_w") else tensor(data.net_forces_w_history)[:, 0]
    return forces[:, term.contact_ids]


def sample_snapshot(term, local=None):
    env, d = term._env, term.robot.data
    result = boundary_snapshot(term)
    wheels = tensor(d.body_pos_w)[:, term.wheel_ids]
    if local is None:
        relative = wheels - result["position"][:, None]
        quat = tensor(d.root_quat_w)[:, None].expand(-1, 4, -1)
        local = quat_apply_inverse(quat.reshape(-1, 4), relative.reshape(-1, 3)).reshape(-1, 4, 3)
    q = tensor(d.joint_pos)
    leg_q = q[:, term.leg_ids]
    leg_error = leg_q - tensor(d.default_joint_pos)[:, term.leg_ids]
    mirrored = leg_q.reshape(-1, 4, 3)
    signs = q.new_tensor((-1, 1, 1))
    mirror_error = (mirrored[:, (0, 2)] * signs - mirrored[:, (1, 3)]).abs().mean((1, 2))
    forces = wheel_contact_forces(term)
    force_norm = forces.norm(dim=-1)
    contact = force_norm > 3.0
    loads = forces[:, :, 2].abs()
    total = loads.sum(1)
    imbalance = (loads.amax(1) - loads.amin(1)) / total.clamp_min(1e-9)
    imbalance = torch.where(total > 1e-6, imbalance, torch.nan)
    all_ids = term.leg_ids + term.wheel_joint_ids
    torque = tensor(d.applied_torque)[:, all_ids]
    clipped_full = torch.full_like(q, torch.nan)
    ratio_full = clipped_full.clone()
    for name, actuator in term.robot.actuators.items():
        indices = getattr(actuator, "joint_indices", term.wheel_joint_ids if name == "wheel" else term.leg_ids)
        request = tensor(actuator.computed_effort)
        applied = tensor(actuator.applied_effort)
        strength = getattr(actuator, "motor_strength", 1.0)
        strength = tensor(strength)
        unclipped_applied = applied / strength
        clipped_full[:, indices] = ((request - unclipped_applied).abs() > 1e-5).float()
        if hasattr(actuator, "actuator_effort_limit"):
            limit = tensor(actuator.actuator_effort_limit) * strength
            ratio_full[:, indices] = applied.abs() / limit.clamp_min(1e-9)
    action = env.action_manager.get_term("wheel")
    variant = term.cfg.controller_variant
    residual = action.raw_actions * action.cfg.position_scale
    if variant == "A":
        residual = torch.full_like(residual, torch.nan)
    terrain = env.scene.terrain
    terrain_group = (
        term._diagnostic_terrain_columns[terrain.terrain_types]
        if len(term._diagnostic_terrain_columns)
        else torch.full_like(terrain.terrain_types, -1)
    )
    result.update(
        {
            "command": term.command,
            "gyro": tensor(d.root_ang_vel_b),
            "width": torch.stack(((local[:, 0, 1] - local[:, 1, 1]).abs(), (local[:, 2, 1] - local[:, 3, 1]).abs()), 1),
            "leg_error": leg_error,
            "mirror_error": mirror_error,
            "terrain_group": terrain_group,
            "terrain_level": terrain.terrain_levels.float(),
            "entry_guards": term.controller.last_entry_flags
            if hasattr(term.controller, "last_entry_flags")
            else term.controller.entry_guard_flags(
                term.gait_amplitude <= 0,
                result["joint_velocity"][:, 12:],
                result["joint_velocity"][:, :12],
                tensor(d.root_ang_vel_b),
                result["roll_pitch"],
            ),
            "entry_progress": (term.controller.ready_age / term.cfg.stop_profile["entry_dwell_s"]).clamp(0, 1),
            "hold_error": term.controller.hold - q[:, term.wheel_joint_ids],
            "wheel_residual": residual,
            "torque": torque,
            "clipped": clipped_full[:, all_ids],
            "torque_fraction": ratio_full[:, all_ids],
            # Match the previous-action channel used by this checkpoint during deterministic playback too.
            "action": env.cfg.observations.policy.actions.func(env)
            if getattr(env.cfg, "stage1_revision", None) in (19, 20, 21, 22, 23, 24, 25, 26, 27, 28)
            else env.action_manager.action,
            "target_jump": action.target_jump,
            "torque_target_jump": action.torque_target_jump,
            "force_norm": force_norm,
            "contact": contact,
            "support_wheels": contact.sum(1).float(),
            "load_imbalance_fraction": imbalance,
        }
    )
    if hasattr(term, "full_hold"):
        h = term.full_hold
        if getattr(env.cfg, "stage1_revision", None) in (27, 28):
            c = term.controller
            result["entry_progress"] = torch.where(
                c.state == c.DECELERATION, (c.good_ticks / c.count).clamp_max(1), result["entry_progress"]
            )
            result["full_yaw_ok"] = h.yaw_ok
        if getattr(h, "active_legs", False):
            result["leg_position_rad"] = leg_q
        result["full_holding"] = h.active
        result["leg_release"] = h.released
        if h.smooth_enabled or h.trace_releases:
            result["leg_release_causes"] = h.release_causes
            result["leg_release_slow"] = h.slow_release
            result["leg_release_filtered"] = h.slow_release & (
                h.smooth_enabled and not getattr(h, "active_legs", False)
            )
        result["full_ready_motion"] = h.ready_motion
        result["full_checks"] = h.checks
        result["full_span_m"] = h.span
        result["wheel_since_full_rad"] = torch.where(h.active[:, None], q[:, term.wheel_joint_ids] - h.wheel_watch, 0.0)
        result["full_target_rad"] = h.target * h.active[:, None]
        result["leg_pd_applied_rad"] = env.action_manager.get_term("joint_pos").applied_target
    if getattr(term, "stop_training", False):
        result["min_vertical_load"] = forces[:, :, 2].clamp_min(0).amin(1)
        if getattr(env.cfg, "stage1_revision", None) == 26 and not term.cfg.walking:
            result["turn_vertical_n"] = forces[:, :, 2]
    posture_detail = term.diagnostics.posture_detail
    if posture_detail:
        nominal_y = term.gait.nominal[:, 1]
        result["wheel_center_body_m"] = local
        result["wheel_lateral_outward_offset_m"] = (local[:, :, 1] - nominal_y) * nominal_y.sign()
    result.update(ground_measurements(term, wheels, wheel_clearance=posture_detail))
    result["slip_approx"] = result["slip_approx"].masked_fill(~contact, torch.nan)
    return result
