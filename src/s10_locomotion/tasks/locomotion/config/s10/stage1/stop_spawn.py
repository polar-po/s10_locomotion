"""Mesh-based spawn candidates for the optional V19 training mix."""

import math

import numpy as np
import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul, sample_uniform_from_ranges

from .commands import indices
from .events import UniformSurfaceRootReset
from .terrains import SurfaceSpawnTerrainGenerator, SurfaceSpawnTerrainGeneratorCfg

SLOPE_KEYS = tuple(f"root_spawn_grade_{i}" for i in range(4))
SLOPE_MIN_DEG = 2.0


def grade_candidates(mesh, size, step, center_xy, wheel_xy):
    """Return uphill-relative yaw and validity per spawn cell, based on local mesh gradients."""
    vertices = np.asarray(mesh.vertices)
    shape = tuple(round(length / step) + 1 for length in size)
    grid = np.rint((vertices[:, :2] + np.array(size) / 2) / step).astype(int)
    height = np.full(shape, np.nan)
    height[grid[:, 0], grid[:, 1]] = vertices[:, 2]
    gx, gy = np.gradient(height, step)
    gradients = np.stack((gx, gy), axis=-1)

    def at(points):
        pixel = np.rint((points + np.array(size) / 2) / step).astype(int)
        pixel = np.clip(pixel, 0, np.array(shape) - 1)
        return gradients[pixel[..., 0], pixel[..., 1]]

    center = at(center_xy)
    uphill = np.arctan2(center[:, 1], center[:, 0])
    nominal = np.asarray(wheel_xy)
    # The nominal wheel centers and nearby mesh cells cover the XY jitter.
    neighbors = np.array([[0, 0], [step, 0], [-step, 0], [0, step], [0, -step]])
    result = []
    for offset in np.arange(4) * (np.pi / 2):
        yaw = uphill + offset
        valid = np.ones(len(yaw), dtype=bool)
        for delta in (-np.pi / 12, 0.0, np.pi / 12):
            c, s = np.cos(yaw + delta), np.sin(yaw + delta)
            x, y = nominal.T
            rotated = np.stack((c[:, None] * x - s[:, None] * y, s[:, None] * x + c[:, None] * y), axis=-1)
            nearby = at(center_xy[:, None, None, :] + rotated[:, :, None, :] + neighbors)
            grade = np.linalg.norm(nearby, axis=-1)
            agreement = np.einsum("nwpc,nc->nwp", nearby, center)
            reference = grade * np.linalg.norm(center, axis=1)[:, None, None]
            valid &= ((grade >= math.tan(math.radians(SLOPE_MIN_DEG))) & (agreement >= 0.8 * reference)).all((1, 2))
        result.append(np.column_stack((yaw, valid, np.zeros(len(valid)))).astype(np.float32))
    return result


class StopSurfaceTerrainGenerator(SurfaceSpawnTerrainGenerator):
    def _add_sub_terrain(self, mesh, origin, row, col, sub_terrain_cfg):
        step, half = self.cfg.horizontal_scale, self.cfg.spawn_half_extent
        count = round(2 * half / step)
        axis = -half + (np.arange(count) + 0.5) * step
        xx, yy = np.meshgrid(axis, axis, indexing="ij")
        centers = np.column_stack((xx.ravel(), yy.ravel()))
        grades = (
            grade_candidates(mesh, self.cfg.size, step, centers, self.cfg.spawn_wheel_xy)
            if hasattr(sub_terrain_cfg, "slope_range")
            else [np.zeros((len(centers), 3), dtype=np.float32)] * 4
        )
        for key, table in zip(SLOPE_KEYS, grades, strict=True):
            if key not in self.flat_patches:
                shape = (self.cfg.num_rows, self.cfg.num_cols, len(centers), 3)
                self.flat_patches[key] = torch.empty(shape, device=self.device)
            # Lab translates all flat-patch tensors by the tile origin on export.
            self.flat_patches[key][row, col] = torch.as_tensor(table - origin, device=self.device)
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)


@configclass
class StopSurfaceTerrainGeneratorCfg(SurfaceSpawnTerrainGeneratorCfg):
    class_type: type = StopSurfaceTerrainGenerator
    spawn_half_extent: float = 1.2
    spawn_wheel_xy: tuple = ()


class StopScenarioRootReset(UniformSurfaceRootReset):
    """Plan the new episode and place the robot on its requested support when available."""

    def __call__(self, env, env_ids, pose_range, velocity_range, asset_cfg=None, clearance_margin=0.02):
        from s10_locomotion.sensor_measurements import tensor

        ids = indices(env, env_ids)
        if not len(ids):
            return
        term = env.command_manager.get_term("base_velocity")
        scene = env.scene
        terrain = scene.terrain
        gen = terrain.cfg.terrain_generator
        rows, cols = terrain.terrain_levels[ids], terrain.terrain_types[ids]
        origin = terrain.env_origins[ids]
        terrain_kind = term._diagnostic_terrain_columns[cols]
        scenario = term.plan_episode(ids)
        slope_requested = (terrain_kind >= 2) & (scenario >= 2)
        bank = torch.randint(len(SLOPE_KEYS), (len(ids),), device=env.device)
        samples = terrain.flat_patches["root_spawn"][rows, cols]
        chosen = torch.randint(samples.shape[1], (len(ids),), device=env.device)
        grade_yaw = samples.new_zeros(len(ids))
        slope_spawn = torch.zeros_like(slope_requested)
        for i, key in enumerate(SLOPE_KEYS):
            targets = (slope_requested & (bank == i)).nonzero().flatten()
            if not len(targets):
                continue
            options = terrain.flat_patches[key][rows[targets], cols[targets]] - origin[targets, None]
            good = options[:, :, 1] > 0.5
            exists = good.any(dim=1)
            targets, options, good = targets[exists], options[exists], good[exists]
            if len(targets):
                pick = torch.multinomial(good.float(), 1).flatten()
                chosen[targets] = pick
                grade_yaw[targets] = options[torch.arange(len(targets), device=env.device), pick, 0]
                slope_spawn[targets] = True
        fallback = (slope_requested & ~slope_spawn).nonzero().flatten()
        if len(fallback):
            central = ((samples[fallback, :, :2] - origin[fallback, None, :2]).abs() <= 0.25).all(dim=2)
            chosen[fallback] = torch.multinomial(central.float(), 1).flatten()
        asset = scene["robot" if asset_cfg is None else asset_cfg.name]
        default = tensor(asset.data.default_root_pose)[ids]
        pose = sample_uniform_from_ranges(
            pose_range, ("x", "y", "z", "roll", "pitch", "yaw"), len(ids), device=env.device
        )
        relative = torch.arange(len(ids), device=env.device)
        position = samples[relative, chosen].clone()
        position[:, :2] += (torch.rand_like(position[:, :2]) - 0.5) * gen.horizontal_scale
        position[:, 2] += default[:, 2] + pose[:, 2] + clearance_margin
        pose[:, 5] = torch.where(slope_spawn, grade_yaw + pose[:, 5] / 12, pose[:, 5])
        orientation = quat_mul(default[:, 3:7], quat_from_euler_xyz(pose[:, 3], pose[:, 4], pose[:, 5]))
        velocity = tensor(asset.data.default_root_vel)[ids] + sample_uniform_from_ranges(
            velocity_range, ("x", "y", "z", "roll", "pitch", "yaw"), len(ids), device=env.device
        )
        term.record_spawn(ids, terrain_kind, bank, slope_requested, slope_spawn, position[:, :2] - origin[:, :2])
        asset.write_root_pose_to_sim_index(root_pose=torch.cat((position, orientation), dim=1), env_ids=ids)
        asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
