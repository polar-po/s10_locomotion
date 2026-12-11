"""Stage1 v10: 20초·0~3회 명령 전환과 지면 적응 정지. v9는 유지합니다."""

import math

from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils import configclass

from .curriculum import ProgressiveVelocityCommand, progressive_curriculum
from .env_cfg_v9 import (
    CapabilityVelocityCommandCfg,
    S10Stage1DriveV9StudentRunnerCfg,
    S10Stage1DriveV9TeacherEnvCfg,
    S10Stage1DriveV9TeacherPPORunnerCfg,
    S10Stage1WalkV9TeacherEnvCfg,
)
from .events import UniformSurfaceRootReset
from .rewards_v10 import (
    alive,
    bounded_stop_motion,
    compliant_orientation,
    compliant_posture,
    height_comfort,
    standing_support,
    support_recovery,
    track_linear_velocity,
    track_yaw_velocity,
    wheel_motion_cost,
)
from .terrains import RepeatedPyramidTerrainCfg, SurfaceSpawnTerrainGeneratorCfg


@configclass
class ProgressiveVelocityCommandCfg(CapabilityVelocityCommandCfg):
    class_type: type = ProgressiveVelocityCommand
    first_hold_range: tuple = (6.0, 7.0)
    middle_hold_range: tuple = (1.0, 1.5)
    motion_end_s: float = 18.0
    changes_per_stage: tuple = (0, 1, 1, 2, 3)
    boundary_jitter_s: float = 0.30
    cross_speed_stage: int = 2
    cross_probability: float = 0.50
    tile_margin: float = 0.50
    transitions: dict = {
        "minimum_episodes": 128,
        "tracking": 0.80,
        "survival": 0.95,
        "gait": 0.75,
        "retreat_tracking": 0.50,
        "retreat_survival": 0.80,
        "retreat_windows": 2,
    }
    # 양 끝은 평지/지면 높이 차가 큰 경우입니다. 선·회전·바퀴 속도 여유는
    # 경사에서만 늘립니다. 요철에서도 초기 관절각을 고정하지 않습니다.
    support_profile: dict = {
        "contract": "adaptive_stop_1",
        "ground_span_m": (0.01, 0.15),
        "linear_speed_mps": (0.02, 0.15),
        "yaw_speed_radps": (0.05, 0.10),
        "wheel_speed_mps": (0.02, 0.15),
        "joint_speed_radps": (0.5, 1.0),
        "posture_scale_rad": ((0.15, 0.25, 0.25), (0.30, 0.55, 0.55)),
        "tilt_rad": (math.radians(5), math.radians(20)),
        "height_target_m": 0.40,
        "height_error_m": (0.06, 0.10),
        "valid_ray_fraction": 0.90,
        # 선속도, yaw, 바퀴, 다리 속도, 자세, 기울기, 높이의 품질 비중.
        "quality_weights": (0.15, 0.15, 0.10, 0.10, 0.20, 0.20, 0.10),
    }


def configure_environment(cfg):
    previous = cfg.commands.base_velocity
    defaults = ProgressiveVelocityCommandCfg()
    values = dict(vars(previous))
    for name in (
        "class_type",
        "first_hold_range",
        "middle_hold_range",
        "motion_end_s",
        "changes_per_stage",
        "boundary_jitter_s",
        "cross_speed_stage",
        "cross_probability",
        "tile_margin",
        "transitions",
        "support_profile",
    ):
        values[name] = getattr(defaults, name)
    cfg.commands.base_velocity = ProgressiveVelocityCommandCfg(**values)
    cfg.curriculum.forward_speed = CurriculumTermCfg(func=progressive_curriculum)
    cfg.episode_length_s = 20.0
    # 64m 영역에 8m 피라미드 8×8개를 이어 이동 여유와 반복 경사 경험을 함께 확보합니다.
    old_generator = cfg.scene.terrain.terrain_generator
    cfg.scene.terrain.terrain_generator = SurfaceSpawnTerrainGeneratorCfg(
        **{**vars(old_generator), "class_type": SurfaceSpawnTerrainGeneratorCfg().class_type},
        spawn_half_extent=4.0,
        spawn_support_extent=0.5,
    )
    generator = cfg.scene.terrain.terrain_generator
    generator.size = (64.0, 64.0)
    for name in ("slope", "slope_inv"):
        previous_terrain = generator.sub_terrains[name]
        generator.sub_terrains[name] = RepeatedPyramidTerrainCfg(
            proportion=previous_terrain.proportion,
            slope_range=previous_terrain.slope_range,
            inverted=previous_terrain.inverted,
            platform_width=2.0,
            cell_size=8.0,
            border_width=0.0,
        )
    reset = cfg.events.randomize_reset_base
    reset.func = UniformSurfaceRootReset
    # XY 표의 모든 셀을 같은 확률로 뽑고 셀 안에서도 연속 랜덤화합니다.
    reset.params = {
        "pose_range": {**reset.params["pose_range"], "x": (0.0, 0.0), "y": (0.0, 0.0)},
        "velocity_range": reset.params["velocity_range"],
        "clearance_margin": 0.02,
    }
    # 이동 보상·가중치는 유지하고 정지의 두 계산식만 교체합니다.
    for name, function in (
        ("alive", alive),
        ("track_lin_vel_xy_exp", track_linear_velocity),
        ("track_ang_vel_z_exp", track_yaw_velocity),
        ("posture", compliant_posture),
        ("stop_motion", bounded_stop_motion),
        ("standing_quality", standing_support),
        ("standing_contact", support_recovery),
        ("orientation_band", compliant_orientation),
        ("height_band", height_comfort),
        ("wheel_rotation", wheel_motion_cost),
    ):
        getattr(cfg.rewards, name).func = function
    cfg.rewards.standing_quality.params = {}
    cfg.rewards.stop_motion.params = {}


@configclass
class S10Stage1DriveV10TeacherEnvCfg(S10Stage1DriveV9TeacherEnvCfg):
    stage1_revision: int = 10

    def __post_init__(self):
        super().__post_init__()
        configure_environment(self)


@configclass
class S10Stage1WalkV10TeacherEnvCfg(S10Stage1WalkV9TeacherEnvCfg):
    stage1_revision: int = 10

    def __post_init__(self):
        super().__post_init__()
        configure_environment(self)


@configclass
class S10Stage1DriveV10StudentEnvCfg(S10Stage1DriveV10TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1WalkV10StudentEnvCfg(S10Stage1WalkV10TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1DriveV10TeacherPPORunnerCfg(S10Stage1DriveV9TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_drive_v10_teacher"


@configclass
class S10Stage1WalkV10TeacherPPORunnerCfg(S10Stage1DriveV10TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_walk_v10_teacher"


@configclass
class S10Stage1DriveV10StudentRunnerCfg(S10Stage1DriveV9StudentRunnerCfg):
    experiment_name: str = "s10_stage1_drive_v10_student"


@configclass
class S10Stage1WalkV10StudentRunnerCfg(S10Stage1DriveV10StudentRunnerCfg):
    experiment_name: str = "s10_stage1_walk_v10_student"
