"""학습용 지형 설정을 변경하지 않고 만드는 키보드 재생 전용의 작은 지도입니다."""

from isaaclab.utils import replace


def configure_compact_terrain(env_cfg):
    """같은 생성 함수를 2행×4열로 배치합니다. v8은 긴 경사를 위해 12m 타일입니다."""
    original = env_cfg.scene.terrain.terrain_generator
    names = ("flat", "low_rough", "slope", "slope_inv")
    if original is None or set(original.sub_terrains) != set(names):
        raise ValueError("작은 재생 지도는 1단계의 평지·요철·양방향 경사 설정에만 적용합니다.")
    # curriculum=True는 여기서는 지도 배치용입니다. 재생의 승급은 이미 비활성입니다.
    # 각 종류에 한 열을 배정해 작은 지도에서도 네 종류를 빠짐없이 생성합니다.
    generator = replace(
        original,
        size=(
            (16.0, 16.0)
            if getattr(env_cfg, "stage1_revision", 0) in (10, 101, 11, 12, 13, 14, 15)
            else (12.0, 12.0)
            if getattr(env_cfg, "stage1_revision", 0) in (8, 9)
            else (4.0, 4.0)
        ),
        num_rows=2,
        num_cols=4,
        border_width=2.0,
        curriculum=True,
        use_cache=False,
        sub_terrains={name: replace(original.sub_terrains[name], proportion=0.25) for name in names},
    )
    env_cfg.scene.terrain = replace(env_cfg.scene.terrain, terrain_generator=generator, max_init_terrain_level=0)
    # 학습 지도용 3m 여유를 그대로 쓰면 작은 지도의 바깥 타일 일부가 종료 구간이 됩니다.
    boundary = env_cfg.terminations.terrain_out_of_bounds
    if boundary is not None:
        env_cfg.terminations.terrain_out_of_bounds = replace(
            boundary, params={**boundary.params, "distance_buffer": 0.5}
        )
