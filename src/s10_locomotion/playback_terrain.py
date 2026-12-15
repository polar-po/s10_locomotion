"""학습용 지형 설정을 변경하지 않고 만드는 키보드 재생 전용의 작은 지도입니다."""

from isaaclab.utils import replace


def configure_compact_terrain(env_cfg):
    """두 난도와 네 지형을 유지하고 v10+에서는 좁은 타일에 반복 경사를 배치합니다."""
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
