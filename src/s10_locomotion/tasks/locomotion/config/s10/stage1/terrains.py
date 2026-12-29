"""계단·박스를 제외한 평지, 낮은 요철, 경사 지형입니다."""

import math

import numpy as np
import torch
import trimesh
from scipy.ndimage import maximum_filter

import isaaclab.terrains as terrain
from isaaclab.terrains.height_field.hf_terrains import random_uniform_terrain
from isaaclab.terrains.height_field.utils import convert_height_field_to_mesh
from isaaclab.utils import configclass, replace


def curriculum_rough(difficulty, cfg):
    # Lab의 기본 random_uniform_terrain은 difficulty를 무시합니다.
    amplitude = cfg.amplitude_range[0] + difficulty * (cfg.amplitude_range[1] - cfg.amplitude_range[0])
    # Cubic overshoot can trigger Lab's vertical-wall XY shift before we clip Z.
    # Skip that shift only when even the largest possible clipped height step
    # cannot reach the threshold. The spawn lookup needs every XY grid point.
    threshold = cfg.slope_threshold
    if threshold is not None and 2 * amplitude <= threshold * cfg.horizontal_scale:
        threshold = None
    rough = replace(cfg, noise_range=(-amplitude, amplitude), slope_threshold=threshold)
    meshes, origin = random_uniform_terrain(difficulty, rough)
    # 기본 함수의 cubic 보간이 원래 높이 범위를 넘을 수 있어 최종 메시에서 제한합니다.
    for mesh in meshes:
        mesh.vertices[:, 2] = np.clip(mesh.vertices[:, 2], -amplitude, amplitude)
    origin[2] = np.clip(origin[2], -amplitude, amplitude)
    return meshes, origin


@configclass
class LowRoughTerrainCfg(terrain.HfRandomUniformTerrainCfg):
    function = curriculum_rough
    amplitude_range: tuple[float, float] = (0.005, 0.03)


STAGE1_TERRAINS = terrain.TerrainGeneratorCfg(
    size=(4.0, 4.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.001,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "flat": terrain.MeshPlaneTerrainCfg(proportion=0.40),
        "low_rough": LowRoughTerrainCfg(
            proportion=0.30,
            noise_range=(-0.005, 0.005),
            noise_step=0.001,
            downsampled_scale=0.20,
            border_width=0.25,
        ),
        "slope": terrain.HfPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.0, math.tan(math.radians(15))),
            platform_width=2.0,
            border_width=0.25,
        ),
        "slope_inv": terrain.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.15,
            slope_range=(0.0, math.tan(math.radians(15))),
            platform_width=2.0,
            border_width=0.25,
        ),
    },
)


def planar_slope(difficulty, cfg):
    angle = math.radians(cfg.maximum_angle_degrees * difficulty)
    sx, sy = cfg.size
    mesh = trimesh.creation.box(extents=(sx / math.cos(angle), sy, 0.2))
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-angle, (0, 1, 0)))
    mesh.apply_translation((sx / 2, sy / 2, -0.1 / math.cos(angle)))
    return [mesh], np.array((sx / 2, sy / 2, 0.0))


@configclass
class PlanarSlopeCfg(terrain.MeshPlaneTerrainCfg):
    function = planar_slope
    maximum_angle_degrees: float = 15.0


def repeated_pyramids(difficulty, cfg):
    """작은 사각 피라미드를 하나의 연속 높이장에 반복합니다. 셀 경계 높이는 0입니다."""
    step, period = cfg.horizontal_scale, cfg.cell_size
    if not 0 < cfg.platform_width < period:
        raise ValueError("피라미드 평탄부는 셀보다 작아야 합니다.")
    if any(not np.isclose(size / period, round(size / period)) for size in cfg.size):
        raise ValueError("반복 지형 크기는 cell_size의 정수 배여야 합니다.")
    if not np.isclose(period / step, round(period / step)):
        raise ValueError("cell_size는 horizontal_scale의 정수 배여야 합니다.")
    slope = cfg.slope_range[0] + difficulty * (cfg.slope_range[1] - cfg.slope_range[0])
    axes = [np.arange(round(size / step) + 1) * step for size in cfg.size]
    ramps = [period / 2 - np.abs(np.remainder(axis, period) - period / 2) for axis in axes]
    height = np.minimum(ramps[0][:, None], ramps[1][None, :])
    height = np.minimum(height, (period - cfg.platform_width) / 2) * slope
    if cfg.inverted:
        height = -height
    quantized = np.rint(height / cfg.vertical_scale)
    if np.abs(quantized).max() > np.iinfo(np.int16).max:
        raise ValueError("피라미드 높이가 int16 높이장 범위를 넘습니다.")
    vertices, faces = convert_height_field_to_mesh(quantized.astype(np.int16), step, cfg.vertical_scale)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return [mesh], np.array([cfg.size[0] / 2, cfg.size[1] / 2, 0.0])


@configclass
class RepeatedPyramidTerrainCfg(terrain.HfPyramidSlopedTerrainCfg):
    function = repeated_pyramids
    cell_size: float = 8.0


def surface_spawn_samples(mesh, size, step, half_extent, support_extent):
    """실제 메시에서 균일 스폰 셀과 발 지지영역 최고 높이를 계산합니다.

    반환 XY는 각 스폰 셀의 중심입니다. 리셋 때 ±step/2 jitter를 더하면 격자점이
    아닌 연속 균일 분포가 됩니다. Z는 jitter와 삼각형 보간까지 포함한 보수적 상한입니다.
    """
    if half_extent + support_extent + 2 * step >= min(size) / 2:
        raise ValueError("스폰 영역과 지지영역을 담을 만큼 지형이 커야 합니다.")
    count = round(2 * half_extent / step)
    if not np.isclose(count * step, 2 * half_extent):
        raise ValueError("스폰 폭은 높이장 해상도의 정수 배여야 합니다.")
    axis = -half_extent + (np.arange(count) + 0.5) * step
    xx, yy = np.meshgrid(axis, axis, indexing="ij")
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    vertices = np.asarray(mesh.vertices)
    if np.ptp(vertices[:, 2]) < 1e-8:
        support = np.full(len(xy), vertices[0, 2])
    else:
        shape = tuple(round(length / step) + 1 for length in size)
        grid_indices = np.rint((vertices[:, :2] + np.array(size) / 2) / step).astype(int)
        reconstructed = grid_indices * step - np.array(size) / 2
        if not np.allclose(vertices[:, :2], reconstructed, atol=1e-4):
            raise ValueError("스폰 높이 표는 수직면 보정 없는 규칙적인 높이장만 지원합니다.")
        heights = np.full(shape, np.nan)
        heights[grid_indices[:, 0], grid_indices[:, 1]] = vertices[:, 2]
        if not np.isfinite(heights).all():
            raise ValueError("스폰 높이 표에 누락된 메시 정점이 있습니다.")
        # 중심을 최근접 정점에 옮기는 오차 + 셀 안 jitter를 한 격자 여유로 포함합니다.
        radius = math.ceil(support_extent / step) + 1
        upper = maximum_filter(heights, size=2 * radius + 1, mode="nearest")
        chosen = np.rint((xy + np.array(size) / 2) / step).astype(int)
        support = upper[chosen[:, 0], chosen[:, 1]]
    return np.column_stack((xy, support)).astype(np.float32)


class SurfaceSpawnTerrainGenerator(terrain.TerrainGenerator):
    """메시 생성 때 스폰 지지 높이를 저장하고 공개 flat_patches 경로로 전달합니다.

    root_spawn은 평탄성 필터를 적용하지 않은 지지 높이 표입니다. 경사·능선·골도
    제외하지 않습니다. TerrainImporter가 전달하는 좌표는 최종 월드 좌표입니다.
    """

    def _add_sub_terrain(self, mesh, origin, row, col, sub_terrain_cfg):
        samples = surface_spawn_samples(
            mesh,
            self.cfg.size,
            self.cfg.horizontal_scale,
            self.cfg.spawn_half_extent,
            self.cfg.spawn_support_extent,
        )
        if "root_spawn" not in self.flat_patches:
            self.flat_patches["root_spawn"] = torch.zeros(
                (self.cfg.num_rows, self.cfg.num_cols, len(samples), 3), device=self.device
            )
        # 기본 Generator는 생성 종료 시 terrain origin을 더하므로 상대 좌표로 저장합니다.
        samples -= origin
        self.flat_patches["root_spawn"][row, col] = torch.as_tensor(samples, device=self.device)
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)


@configclass
class SurfaceSpawnTerrainGeneratorCfg(terrain.TerrainGeneratorCfg):
    class_type: type = SurfaceSpawnTerrainGenerator
    spawn_half_extent: float = 4.0
    spawn_support_extent: float = 0.5
