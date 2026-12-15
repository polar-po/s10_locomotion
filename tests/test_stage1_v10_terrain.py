"""메시·스폰·로깅의 CPU 검사. 시뮬레이터와 정책은 실행하지 않습니다."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_stage1 import fake_env
from test_stage1_v10 import fixture

from isaaclab.terrains import TerrainGenerator
from isaaclab.utils import replace

from s10_locomotion.evaluation import cases_for, configure_evaluation
from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v9 import S10Stage1DriveV9TeacherEnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v10 import S10Stage1DriveV10TeacherEnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.events import UniformSurfaceRootReset
from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import (
    RepeatedPyramidTerrainCfg,
    SurfaceSpawnTerrainGenerator,
    repeated_pyramids,
    surface_spawn_samples,
)


@pytest.fixture(scope="module")
def generated():
    cfg = S10Stage1DriveV10TeacherEnvCfg().scene.terrain.terrain_generator
    cfg = replace(cfg, size=(16.0, 16.0), num_rows=1, num_cols=4, border_width=0.0, seed=123)
    return SurfaceSpawnTerrainGenerator(cfg, device="cpu")


@pytest.mark.parametrize("inverted", (False, True))
def test_repeated_pyramids_are_periodic_continuous_and_have_fixed_height(inverted):
    values = []
    for size in (16.0, 64.0):
        cfg = RepeatedPyramidTerrainCfg(
            size=(size, size),
            cell_size=8.0,
            platform_width=2.0,
            slope_range=(0.2, 0.2),
            inverted=inverted,
            horizontal_scale=0.1,
            vertical_scale=0.001,
        )
        meshes, _ = repeated_pyramids(1.0, cfg)
        mesh = meshes[0]
        width = round(size / 0.1) + 1
        heights = mesh.vertices[:, 2].reshape(width, width)
        np.testing.assert_allclose(heights[:-80], heights[80:], atol=1e-7)
        np.testing.assert_allclose(heights[:, :-80], heights[:, 80:], atol=1e-7)
        np.testing.assert_allclose(heights[::80], 0)
        np.testing.assert_allclose(heights[:, ::80], 0)
        assert np.abs(np.diff(heights, axis=0)).max() <= 0.020001
        assert np.abs(np.diff(heights, axis=1)).max() <= 0.020001
        assert mesh.faces.shape == (2 * (width - 1) ** 2, 3)
        # XY 투영 면적이 전체 사각형을 빈틈 없이 덮습니다.
        triangle_xy = mesh.vertices[mesh.faces, :2]
        area = np.abs(np.linalg.det(triangle_xy[:, 1:] - triangle_xy[:, :1])).sum() / 2
        assert area == pytest.approx(size * size)
        values.append(np.abs(heights).max())
    assert values == pytest.approx([0.6, 0.6])


@pytest.mark.parametrize("name", ("flat", "low_rough", "slope", "slope_inv"))
def test_world_support_samples_match_the_generated_mesh_for_every_terrain(generated, name):
    column = list(generated.cfg.sub_terrains).index(name)
    world_samples = generated.flat_patches["root_spawn"][0, column].numpy()
    # terrain_mesh는 전체 지도 중심으로 평행이동된 최종 메시입니다.
    origin = generated.terrain_origins[0, column]
    mesh = generated.terrain_meshes[column].copy()
    # terrain_meshes 자체는 전역 중심화 전 좌표를 유지합니다.
    mesh.apply_translation((-8.0, -(column + 0.5) * 16.0, 0))
    local_samples = surface_spawn_samples(mesh, (16, 16), 0.1, 4.0, 0.5)
    np.testing.assert_allclose(world_samples[:, :2] - origin[:2], local_samples[:, :2], atol=2e-6)
    np.testing.assert_allclose(world_samples[:, 2], local_samples[:, 2], atol=1e-6)
    vertices = np.asarray(mesh.vertices)
    if name == "flat":
        np.testing.assert_allclose(local_samples[:, 2], 0)
        return
    rng = np.random.default_rng(190)
    for index in rng.choice(len(local_samples), 25, replace=False):
        sample = local_samples[index]
        for jitter in ((-0.05, -0.05), (0.049, 0.049), (-0.05, 0.049)):
            xy = sample[:2] + jitter
            # 지지영역을 덮는 삼각형의 정점까지 포함한 격자의 상한입니다.
            lower = np.floor((xy - 0.5 + 8 + 1e-5) / 0.1) * 0.1 - 8
            upper = np.ceil((xy + 0.5 + 8 - 1e-5) / 0.1) * 0.1 - 8
            nearby = ((vertices[:, :2] >= lower - 1e-6) & (vertices[:, :2] <= upper + 1e-6)).all(1)
            assert nearby.any()
            assert sample[2] >= vertices[nearby, 2].max() - 1e-6


def reset_environment(generated, count=8192):
    env, _ = fake_env(False, count=count, advanced=True, improved=True)
    env.cfg = S10Stage1DriveV10TeacherEnvCfg()
    env.scene.terrain.cfg = env.cfg.scene.terrain
    env.scene.terrain.flat_patches = generated.flat_patches
    env.scene.terrain.terrain_types = torch.arange(count) % 4
    env.scene.terrain.terrain_levels = torch.zeros(count, dtype=torch.long)
    env.scene.env_origins[:] = torch.from_numpy(generated.terrain_origins[0]).float()[env.scene.terrain.terrain_types]
    asset = env.scene["robot"]
    asset.data.default_root_pose = SimpleNamespace(torch=torch.tensor([0, 0, 0.43, 0, 0, 0, 1.0]).repeat(count, 1))
    asset.data.default_root_vel = SimpleNamespace(torch=torch.zeros(count, 6))
    recorded = {}

    def write(root_pose, env_ids):
        recorded["pose"] = root_pose
        recorded["ids"] = env_ids

    asset.write_root_pose_to_sim_index = write
    asset.write_root_velocity_to_sim_index = lambda root_velocity, env_ids: recorded.update(velocity=root_velocity)
    # 명령 또는 이전 위치의 레이 센서를 조회하면 테스트가 실패합니다.
    env.command_manager = None
    return env, recorded


def test_continuous_uniform_spawn_covers_each_terrain_without_command_bias(generated):
    env, recorded = reset_environment(generated)
    torch.manual_seed(812)
    reset = UniformSurfaceRootReset(env.cfg.events.randomize_reset_base, env)
    reset(env, None, **env.cfg.events.randomize_reset_base.params)
    xy = recorded["pose"][:, :2] - env.scene.env_origins[:, :2]
    assert xy.min() >= -4 and xy.max() < 4
    for column in range(4):
        points = xy[env.scene.terrain.terrain_types == column].numpy()
        counts, _, _ = np.histogram2d(points[:, 0], points[:, 1], bins=4, range=[[-4, 4], [-4, 4]])
        assert counts.min() > 85 and counts.max() < 175
        assert np.abs(points.mean(0)).max() < 0.15
    # 실제 XY는 0.1m 격자에 고정되어 있지 않습니다.
    assert ((xy / 0.1 - (xy / 0.1).round()).abs() > 1e-4).float().mean() > 0.99
    assert recorded["velocity"].eq(0).all()
    assert not torch.allclose(recorded["pose"][:, 3:], recorded["pose"][:1, 3:].expand(len(xy), -1))
    assert env.cfg.events.randomize_reset_joints.params["position_range"] == (-0.03, 0.03)


@pytest.mark.parametrize("ids", (slice(1, 8, 2), [7, 2], torch.tensor([], dtype=torch.long)))
def test_partial_and_empty_resets_use_world_surface_height(generated, ids):
    env, recorded = reset_environment(generated, count=8)
    reset = UniformSurfaceRootReset(env.cfg.events.randomize_reset_base, env)
    reset(env, ids, {}, {}, fixed_xy=(-2.0, 0.0))
    if isinstance(ids, torch.Tensor) and not len(ids):
        assert not recorded
        return
    chosen = recorded["ids"]
    xy = recorded["pose"][:, :2] - env.scene.env_origins[chosen, :2]
    torch.testing.assert_close(xy, torch.tensor([-2.0, 0.0]).expand(len(chosen), 2))
    width = 80
    sample_index = 20 * width + 40
    ground = generated.flat_patches["root_spawn"][0, env.scene.terrain.terrain_types[chosen], sample_index, 2]
    torch.testing.assert_close(recorded["pose"][:, 2], ground + 0.43 + 0.02)


def test_compact_map_shortens_repeat_period_without_changing_training():
    old = S10Stage1DriveV9TeacherEnvCfg()
    old_before = old.to_dict()
    cfg = S10Stage1DriveV10TeacherEnvCfg()
    original = cfg.to_dict()
    configure_compact_terrain(cfg)
    generator = cfg.scene.terrain.terrain_generator
    assert generator.size == (12, 8)
    assert (generator.num_rows, generator.num_cols) == (2, 4)
    assert list(generator.sub_terrains) == ["flat", "slope_inv", "low_rough", "slope"]
    assert generator.sub_terrains["slope"].cell_size == 4
    assert generator.sub_terrains["slope"].platform_width == 1.2
    assert generator.spawn_half_extent == 1.0
    assert cfg.events.randomize_reset_base.params["fixed_xy"] == (0.0, 0.0)
    generated = generator.class_type(generator, device="cpu")
    assert generated.terrain_origins.shape == (2, 4, 3)
    assert generated.flat_patches["root_spawn"].shape[:2] == (2, 4)
    assert S10Stage1DriveV10TeacherEnvCfg().to_dict() == original
    assert old.to_dict() == old_before


def test_separate_planar_evaluation_retains_a_compatible_generator_and_reset():
    cfg = S10Stage1DriveV10TeacherEnvCfg()
    configure_evaluation(cfg, cases_for(False))
    assert cfg.scene.terrain.terrain_generator.class_type is TerrainGenerator
    assert "fixed_xy" not in cfg.events.randomize_reset_base.params
    assert "Surface" not in cfg.events.randomize_reset_base.func.__name__


def test_absent_command_groups_are_missing_instead_of_zero_success():
    _, term = fixture(count=2)
    term.advanced_counts["forward_steps"][:] = 0
    term.advanced_counts["backward_steps"][:] = 10
    term.metrics["backward_tracking_pass"][:] = 7
    result = term.reset()
    assert "forward_tracking_pass" not in result
    assert result["backward_tracking_pass"] == pytest.approx(0.7)


def test_terrain_preview_shows_all_terrains_without_changing_global_rng():
    path = Path(__file__).resolve().parents[1] / "scripts/view_terrain.py"
    spec = importlib.util.spec_from_file_location("s10_terrain_preview", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    np.random.seed(21)
    expected = np.random.random(5)
    np.random.seed(21)
    figure = module.terrain_preview(S10Stage1DriveV10TeacherEnvCfg(), row=9)
    np.testing.assert_array_equal(np.random.random(5), expected)
    assert len(figure.data) == 8
    assert [trace.name for trace in figure.data[::2]] == ["flat", "low_rough", "slope", "slope_inv"]
    for trace in figure.data[1::2]:
        assert max(abs(trace.x)) < 4 and max(abs(trace.y)) < 4
