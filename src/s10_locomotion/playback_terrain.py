"""학습용 지형 설정을 변경하지 않고 만드는 키보드 재생 전용의 작은 지도입니다."""

from isaaclab.terrains import TerrainGenerator
from isaaclab.utils import replace


class EvenDifficultyPlaybackTerrainGenerator(TerrainGenerator):
    """Use equally spaced difficulty values, including both endpoints."""

    def _get_terrain_mesh(self, difficulty, cfg):
        num_rows = self.cfg.num_rows
        # With difficulty_range=(0, 1), each sampled interval identifies its row.
        row = min(num_rows - 1, int(difficulty * num_rows))
        return super()._get_terrain_mesh(row / (num_rows - 1), cfg)


def preview_difficulty(difficulty):
    """Four reproducible row levels, including the exact configured upper bound."""
    return min(3, max(0, int(difficulty * 4))) / 3


def preview_rough(difficulty, cfg):
    from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import curriculum_rough

    return curriculum_rough(preview_difficulty(difficulty), cfg)


def preview_pyramids(difficulty, cfg):
    from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import repeated_pyramids

    return repeated_pyramids(preview_difficulty(difficulty), cfg)


def preview_waves(difficulty, cfg):
    from isaaclab.terrains.height_field.hf_terrains import wave_terrain

    return wave_terrain(preview_difficulty(difficulty), cfg)


def configure_sensor_playback_terrain(env_cfg):
    """Keep the five terrain types and evenly spaced difficulty from V18."""
    from isaaclab.terrains import HfWaveTerrainCfg
    from isaaclab.terrains.height_field.hf_terrains import wave_terrain

    from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import (
        RepeatedPyramidTerrainCfg,
        curriculum_rough,
        repeated_pyramids,
    )

    original = env_cfg.scene.terrain.terrain_generator
    if original is None or not {"flat", "low_rough", "slope", "slope_inv"}.issubset(original.sub_terrains):
        raise ValueError("Sensor-history playback requires the Stage1 terrain family.")
    compact = env_cfg.stage1_revision in (18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28)
    # Only V18–20 used double-width flat and slope lanes.
    wide = env_cfg.stage1_revision in (18, 19, 20)
    wide_lane, narrow_lane = (2 / 8, 1 / 8) if wide else (0.2, 0.2)
    sub = {
        "flat": replace(original.sub_terrains["flat"], proportion=wide_lane),
        "low_rough": replace(
            original.sub_terrains["low_rough"],
            proportion=narrow_lane,
            function=curriculum_rough if compact else preview_rough,
        ),
        "waves": HfWaveTerrainCfg(
            function=wave_terrain if compact else preview_waves,
            proportion=narrow_lane,
            amplitude_range=(0.005, 0.03),
            num_waves=1 if compact else 2,
            border_width=0.25,
        ),
    }
    for name in ("slope", "slope_inv"):
        source = original.sub_terrains[name]
        sub[name] = RepeatedPyramidTerrainCfg(
            function=repeated_pyramids if compact else preview_pyramids,
            proportion=wide_lane,
            cell_size=4.0,
            platform_width=source.platform_width,
            border_width=source.border_width,
            slope_range=source.slope_range,
            inverted=source.inverted,
        )
    generator = replace(
        original,
        class_type=EvenDifficultyPlaybackTerrainGenerator if compact else original.class_type,
        size=(4.0, 4.0) if compact else (8.0, 8.0),
        num_rows=5 if compact else 4,
        num_cols=8 if wide else 5,
        border_width=2.0,
        curriculum=True,
        difficulty_range=(0.0, 1.0),
        use_cache=False,
        sub_terrains=sub,
    )
    env_cfg.scene.terrain = replace(env_cfg.scene.terrain, terrain_generator=generator, max_init_terrain_level=0)
    boundary = env_cfg.terminations.terrain_out_of_bounds
    if boundary is not None:
        env_cfg.terminations.terrain_out_of_bounds = replace(
            boundary, params={**boundary.params, "distance_buffer": 0.5}
        )


def configure_compact_terrain(env_cfg):
    """두 난도와 네 지형을 유지하고 v10+에서는 좁은 타일에 반복 경사를 배치합니다."""
    if getattr(env_cfg, "stage1_revision", 0) in (17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28):
        configure_sensor_playback_terrain(env_cfg)
        return
    original = env_cfg.scene.terrain.terrain_generator
    names = ("flat", "low_rough", "slope", "slope_inv")
    if original is None or set(original.sub_terrains) != set(names):
        raise ValueError("작은 재생 지도는 1단계의 평지·요철·양방향 경사 설정에만 적용합니다.")
    revision = getattr(env_cfg, "stage1_revision", 0)
    repeated = revision in (10, 101, 11, 12, 13, 14, 15, 16)
    # Keep the flat start in column 0; the descending/inverted slope is next.
    if repeated:
        names = ("flat", "slope_inv", "low_rough", "slope")
    sub_terrains = {name: replace(original.sub_terrains[name], proportion=0.25) for name in names}
    if repeated:
        # Both dimensions must be integral multiples of cell_size.
        # Six 4m pyramids per 12x8m tile, 1.2m plateau, original slope ranges.
        for name in ("slope", "slope_inv"):
            sub_terrains[name] = replace(sub_terrains[name], cell_size=4.0, platform_width=1.2)
    generator = replace(
        original,
        size=(12.0, 8.0) if repeated else (12.0, 12.0) if revision in (8, 9) else (4.0, 4.0),
        num_rows=2,
        num_cols=4,
        border_width=1.0 if repeated else 2.0,
        curriculum=True,
        use_cache=False,
        sub_terrains=sub_terrains,
        **({"spawn_half_extent": 1.0} if repeated else {}),
    )
    env_cfg.scene.terrain = replace(env_cfg.scene.terrain, terrain_generator=generator, max_init_terrain_level=0)
    if repeated:
        # The training spawn half-extent 4m does not leave a support margin in an 8m-wide tile.
        # Start at the middle of the flat tile so distances are reproducible.
        reset = env_cfg.events.randomize_reset_base
        env_cfg.events.randomize_reset_base = replace(reset, params={**reset.params, "fixed_xy": (0.0, 0.0)})
    boundary = env_cfg.terminations.terrain_out_of_bounds
    if boundary is not None:
        env_cfg.terminations.terrain_out_of_bounds = replace(
            boundary, params={**boundary.params, "distance_buffer": 0.5}
        )
