# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""과거 경사판 리셋, 피라미드 경사 출발, 숙달도에 따른 모터·외란 랜덤화."""

import math

import torch

from isaaclab.envs.mdp import reset_root_state_uniform
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils import math as math_utils

from .commands import indices


def slope_clearance(angles, local_x, wheel_extent, margin):
    return angles.abs().tan() * (local_x.abs() + wheel_extent) + (angles != 0) * margin


class TerrainSafeRootReset(reset_root_state_uniform):
    def __call__(
        self,
        env,
        env_ids,
        pose_range,
        velocity_range,
        asset_cfg: SceneEntityCfg | None = None,
        wheel_extent=0.40,
        clearance_margin=0.02,
    ):
        asset = env.scene["robot" if asset_cfg is None else asset_cfg.name]
        default_pose = asset.data.default_root_pose.torch[env_ids]
        default_velocity = asset.data.default_root_vel.torch[env_ids]
        pose = math_utils.sample_uniform_from_ranges(
            pose_range, ("x", "y", "z", "roll", "pitch", "yaw"), len(default_pose), device=asset.device
        )
        positions = default_pose[:, :3] + env.scene.env_origins[env_ids] + pose[:, :3]
        terrain = env.scene.terrain
        generator = terrain.cfg.terrain_generator
        angle_bounds, per_level = [], []
        for sub_terrain in generator.sub_terrains.values():
            graded = hasattr(sub_terrain, "maximum_angle_degrees")
            angle_bounds.append(
                abs(getattr(sub_terrain, "maximum_angle_degrees", getattr(sub_terrain, "angle_degrees", 0.0)))
                * math.pi
                / 180
            )
            per_level.append(graded)
        columns = terrain.terrain_types[env_ids]
        angles = positions.new_tensor(angle_bounds)[columns]
        graded = torch.tensor(per_level, device=asset.device)[columns]
        # 생성 difficulty는 (row + U[0,1])/num_rows입니다. 행의 최대 경사로 여유를 잡습니다.
        factor = (terrain.terrain_levels[env_ids] + 1).float() / generator.num_rows
        angles *= torch.where(graded, factor, 1.0)
        positions[:, 2] += slope_clearance(angles, default_pose[:, 0] + pose[:, 0], wheel_extent, clearance_margin)
        rotation = math_utils.quat_from_euler_xyz(pose[:, 3], pose[:, 4], pose[:, 5])
        rotation = math_utils.quat_mul(default_pose[:, 3:7], rotation)
        velocity = default_velocity + math_utils.sample_uniform_from_ranges(
            velocity_range, ("x", "y", "z", "roll", "pitch", "yaw"), len(default_pose), device=asset.device
        )
        asset.write_root_pose_to_sim_index(root_pose=torch.cat((positions, rotation), dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)


def pyramid_height_offset(local_xy, center_height, terrain_cfg):
    """Lab 피라미드 높이를 origin 높이와 격자 규약으로 복원합니다.

    격자 반올림 오차는 reset 여유 높이로 보완합니다. 정/역피라미드 공통입니다.
    """
    scale = terrain_cfg.horizontal_scale
    pixels = [int(size / scale) + 1 - 2 * (int(terrain_cfg.border_width / scale) + 1) for size in terrain_cfg.size]
    half = local_xy.new_tensor([value // 2 * scale for value in pixels])
    shift = local_xy.new_tensor([(value - 1) / 2 * scale for value in pixels]) - half
    shape = (1 - (local_xy + shift).abs() / half).clamp(0, 1).prod(-1)
    plateau = int(terrain_cfg.platform_width / scale / 2) * scale
    fraction = ((half - plateau) / half).prod()
    height = center_height * (shape / fraction).clamp(max=1)
    return height - center_height


class PyramidSupportReset(reset_root_state_uniform):
    """중앙 출발과 경사 위 출발을 섞어 실제 경사 접촉 경험을 만듭니다."""

    def __call__(
        self,
        env,
        env_ids,
        pose_range,
        velocity_range,
        asset_cfg=None,
        slope_start_probability=0.5,
        slope_offset_fraction=0.25,
        support_extent=0.5,
        clearance_margin=0.02,
    ):
        asset_cfg = SceneEntityCfg("robot") if asset_cfg is None else asset_cfg
        asset = env.scene[asset_cfg.name]
        ids = indices(env, env_ids)
        terrain = env.scene.terrain
        default = asset.data.default_root_pose.torch[ids]
        random_pose = math_utils.sample_uniform_from_ranges(
            pose_range, ("x", "y", "z", "roll", "pitch", "yaw"), len(ids), device=env.device
        )
        position = default[:, :3] + terrain.env_origins[ids] + random_pose[:, :3]
        orientation = math_utils.quat_mul(
            default[:, 3:7], math_utils.quat_from_euler_xyz(random_pose[:, 3], random_pose[:, 4], random_pose[:, 5])
        )
        pose = torch.cat((position, orientation), 1)
        velocity = asset.data.default_root_vel.torch[ids] + math_utils.sample_uniform_from_ranges(
            velocity_range, ("x", "y", "z", "roll", "pitch", "yaw"), len(ids), device=env.device
        )
        types = terrain.terrain_types[ids]
        generator = terrain.cfg.terrain_generator
        sub_terrains = list(generator.sub_terrains.values())
        is_pyramid = torch.tensor([hasattr(cfg, "slope_range") for cfg in sub_terrains], device=env.device)
        selected = is_pyramid[types] & (torch.rand(len(ids), device=env.device) < slope_start_probability)
        if selected.any():
            chosen, columns = ids[selected], types[selected]
            origin = terrain.env_origins[chosen]
            slope_pose = pose[selected].clone()
            term = env.command_manager.get_term("base_velocity")
            # 명령 리셋 전이므로 이전 target이 아닌 이번 과제의 방향만 사용합니다.
            if hasattr(term, "task_ids"):
                direction = term.table_direction[term.task_ids[chosen], :2]
            elif hasattr(term.cfg, "evaluation_targets"):
                direction = pose.new_tensor(term.cfg.evaluation_targets)[chosen, :2]
            else:
                direction = pose.new_tensor([1.0, 0.0]).expand(len(chosen), 2)
            forward = torch.cat((direction, torch.zeros(len(chosen), 1, device=env.device)), 1)
            world = math_utils.quat_apply(slope_pose[:, 3:7], forward)
            sign = torch.where(world[:, 0] >= 0, -1.0, 1.0)
            local = slope_pose[:, :2] - origin[:, :2]
            local[:, 0] += sign * generator.size[0] * slope_offset_fraction
            heights = torch.zeros(len(chosen), device=env.device)
            for column in columns.unique().tolist():
                mask = columns == column
                heights[mask] = pyramid_support_height(
                    local[mask], origin[mask, 2], sub_terrains[column], support_extent
                )
            slope_pose[:, :2] = origin[:, :2] + local
            slope_pose[:, 2] += heights + clearance_margin
            pose[selected] = slope_pose
        # 쓰기 직후 backend 캐시가 갱신된다고 가정하지 않고 최종 상태를 한 번만 씁니다.
        asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)


def pyramid_support_height(local_xy, center_height, terrain_cfg, extent):
    """모서리뿐 아니라 영역 내부의 능선을 포함한 지면 최고 높이입니다."""
    corners = local_xy.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * extent
    ridge = torch.zeros_like(local_xy).clamp(min=local_xy - extent, max=local_xy + extent)
    probes = torch.cat((local_xy[:, None] + corners, ridge[:, None]), 1)
    return pyramid_height_offset(probes, center_height[:, None], terrain_cfg).amax(1)


class UniformSurfaceRootReset(reset_root_state_uniform):
    """명령과 무관한 연속 균일 XY와 새 지면의 지지 높이로 최종 상태를 한 번 씁니다."""

    def __call__(
        self,
        env,
        env_ids,
        pose_range,
        velocity_range,
        asset_cfg=None,
        clearance_margin=0.02,
        fixed_xy=None,
    ):
        ids = indices(env, env_ids)
        if not len(ids):
            return
        asset = env.scene["robot" if asset_cfg is None else asset_cfg.name]
        terrain = env.scene.terrain
        generator = terrain.cfg.terrain_generator
        samples = terrain.flat_patches["root_spawn"]
        step, half = generator.horizontal_scale, generator.spawn_half_extent
        if fixed_xy is None:
            chosen = torch.randint(samples.shape[2], (len(ids),), device=env.device)
            jitter = (torch.rand(len(ids), 2, device=env.device) - 0.5) * step
        else:
            # 고정 평가는 같은 지지 높이 표를 쓰되 위치·방향 랜덤화를 적용하지 않습니다.
            xy = torch.as_tensor(fixed_xy, device=env.device)
            if xy.shape != (2,) or (xy.abs() >= half).any():
                raise ValueError("고정 평가 위치는 스폰 영역 안에 있어야 합니다.")
            width = round(2 * half / step)
            cell = ((xy + half) / step).long()
            chosen = (cell[0] * width + cell[1]).expand(len(ids))
            jitter = (xy - (-half + (cell + 0.5) * step)).expand(len(ids), 2)
        support = samples[terrain.terrain_levels[ids], terrain.terrain_types[ids], chosen].clone()
        support[:, :2] += jitter
        default = asset.data.default_root_pose.torch[ids]
        random_pose = math_utils.sample_uniform_from_ranges(
            pose_range, ("x", "y", "z", "roll", "pitch", "yaw"), len(ids), device=env.device
        )
        if random_pose[:, :2].ne(0).any():
            raise ValueError("균일 XY는 지면 높이 표에서 뽑습니다. pose_range의 x/y는 0이어야 합니다.")
        position = support
        position[:, 2] += default[:, 2] + random_pose[:, 2] + clearance_margin
        orientation = math_utils.quat_mul(
            default[:, 3:7], math_utils.quat_from_euler_xyz(random_pose[:, 3], random_pose[:, 4], random_pose[:, 5])
        )
        velocity = asset.data.default_root_vel.torch[ids] + math_utils.sample_uniform_from_ranges(
            velocity_range, ("x", "y", "z", "roll", "pitch", "yaw"), len(ids), device=env.device
        )
        asset.write_root_pose_to_sim_index(root_pose=torch.cat((position, orientation), 1), env_ids=ids)
        asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)


class ScheduledActuatorRandomization(ManagerTermBase):
    """nominal PD를 기준으로 숙달도에 따른 단일 랜덤화를 적용합니다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.asset = env.scene["robot"]
        self.nominal = {
            name: (act.stiffness.clone(), act.damping.clone()) for name, act in self.asset.actuators.items()
        }

    def reset(self, env_ids=None):
        pass

    def __call__(
        self,
        env,
        env_ids,
        initial_pd,
        final_pd,
        initial_strength,
        final_strength,
        initial_bias,
        final_bias,
        initial_delay,
        final_delay,
        initial_t_n_vel,
        final_t_n_vel,
    ):
        term = env.command_manager.get_term("base_velocity")
        progress = term.disturbance_progress
        ids = indices(env, env_ids)

        def bounds(initial, final):
            return tuple(a + progress * (b - a) for a, b in zip(initial, final, strict=True))

        for name, act in self.asset.actuators.items():
            size = (len(ids), act.num_joints)
            pd = math_utils.sample_uniform(*bounds(initial_pd, final_pd), size, device=env.device)
            stiffness, damping = self.nominal[name]
            act.random_stiffness[ids] = stiffness[ids] * pd
            act.random_damping[ids] = damping[ids] * pd
            act.motor_strength[ids] = math_utils.sample_uniform(
                *bounds(initial_strength, final_strength), size, device=env.device
            )
            act.pos_bias[ids] = math_utils.sample_uniform(*bounds(initial_bias, final_bias), size, device=env.device)
            act.t_n_vel[ids] = math_utils.sample_uniform(
                *bounds(initial_t_n_vel, final_t_n_vel), (len(ids), 1), device=env.device
            )
            act._saturation_effort[ids] = act.actuator_effort_limit[ids] / (1 - act.t_n_vel[ids]).clamp_min(0.01)
            maximum = round(initial_delay[name] + progress * (final_delay[name] - initial_delay[name]))
            lag = torch.randint(0, maximum + 1, (len(ids),), device=env.device)
            for buffer in act._delay_buffers:
                buffer.set_time_lag(lag, ids)
                buffer.reset(ids)


def capability_push(env, env_ids, initial_delta, final_delta):
    term = env.command_manager.get_term("base_velocity")
    delta = initial_delta + term.disturbance_progress * (final_delta - initial_delta)
    env_ids = indices(env, env_ids)
    asset = env.scene["robot"]
    velocity = asset.data.root_vel_w.torch[env_ids].clone()
    velocity[:, :2] += (2 * torch.rand(len(env_ids), 2, device=env.device) - 1) * delta
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)


def recovery_joint_reset(env, env_ids, position_range, velocity_range, asset_cfg, wheel_cfg,
                         recovery_probability, recovery_hipx_range, rear_only_probability):
    """Existing reset first; perturb selected flat stop tasks in symmetric ab/adduction."""
    from ..events import reset_stage1_joints

    reset_stage1_joints(env, env_ids, position_range, velocity_range, asset_cfg, wheel_cfg)
    term = env.command_manager.get_term("base_velocity")
    if not term.cfg.curriculum_enabled or tuple(position_range) == (0.0, 0.0):
        return
    ids = indices(env, env_ids)
    tasks = term.task_ids[ids]
    eligible = (term.sampler.group_ids[tasks] == term.sampler.groups.index("stop")) & (term.table_terrain[tasks] == 0)
    ids = ids[eligible & (torch.rand(len(ids), device=env.device) < recovery_probability)]
    if not len(ids):
        return
    asset = env.scene[asset_cfg.name]
    joint_ids = [int(j) for j in term.leg_ids[::3]]
    default = asset.data.default_joint_pos.torch[ids[:, None], joint_ids].clone()
    magnitude = torch.empty(len(ids), 1, device=env.device).uniform_(*recovery_hipx_range)
    sign = torch.where(torch.rand(len(ids), 1, device=env.device) < 0.5, -1.0, 1.0)
    offsets = magnitude * sign * default.new_tensor([1.0, -1.0, 1.0, -1.0])
    offsets[:, :2] *= (torch.rand(len(ids), 1, device=env.device) >= rear_only_probability)
    limits = asset.data.soft_joint_pos_limits.torch[ids[:, None], joint_ids]
    position = (default + offsets).clamp(limits[..., 0], limits[..., 1])
    asset.write_joint_position_to_sim_index(position=position, joint_ids=joint_ids, env_ids=ids)


def recovery_push(env, env_ids, initial_delta, final_delta, stopped_delta_range):
    """Preserve moving disturbance curriculum; sample a bounded stop disturbance independently."""
    from .commands import stopped

    term = env.command_manager.get_term("base_velocity")
    ids = indices(env, env_ids)
    asset = env.scene["robot"]
    velocity = asset.data.root_vel_w.torch[ids].clone()
    ordinary = initial_delta + term.disturbance_progress * (final_delta - initial_delta)
    independent = torch.empty(len(ids), device=env.device).uniform_(*stopped_delta_range)
    delta = torch.where(stopped(term.command[ids]), independent, ordinary)
    velocity[:, :2] += (2 * torch.rand(len(ids), 2, device=env.device) - 1) * delta[:, None]
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
