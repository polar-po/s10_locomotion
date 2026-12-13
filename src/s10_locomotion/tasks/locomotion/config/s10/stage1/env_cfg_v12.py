"""v12: 처음부터 배우는 자세 복원과 지형 종류별 독립 승급."""

from isaaclab.managers import CurriculumTermCfg, ObservationTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from .curriculum import (
    AdaptiveTerrainVelocityCommand,
    adaptive_terrain_curriculum,
    posture_episode_timeout,
    settled_gait_observation,
)
from .env_cfg_v11 import (
    PostureRecoveryVelocityCommandCfg,
    S10Stage1DriveV11StudentRunnerCfg,
    S10Stage1DriveV11TeacherEnvCfg,
    S10Stage1DriveV11TeacherPPORunnerCfg,
    S10Stage1WalkV11StudentRunnerCfg,
    S10Stage1WalkV11TeacherEnvCfg,
    S10Stage1WalkV11TeacherPPORunnerCfg,
)
from .rewards_v12 import posture_recovery, support_geometry, wheel_motion_cost


@configclass
class AdaptiveTerrainVelocityCommandCfg(PostureRecoveryVelocityCommandCfg):
    class_type: type = AdaptiveTerrainVelocityCommand
    ordinary_episode_s: float = 20.0
    long_stop_episode_s: float = 20.0
    long_stop_probability: float = 0.0  # 정지·이동 모두 20초(1,000 제어 스텝)로 통일합니다.
    terrain_tracking: tuple = ((0.20, 0.05, 0.05), (0.30, 0.07, 0.07), (0.35, 0.08, 0.08), (0.35, 0.08, 0.08))
    terrain_gait: tuple = ((0.50, 0.05, 0.025), (0.45, 0.07, 0.030), (0.40, 0.08, 0.035), (0.40, 0.08, 0.035))
    capability: dict = {
        "stages": 5,
        "terrain_levels": (0, 2, 4, 6, 9),
        "initial_terrain_weights": (0.60, 0.25, 0.075, 0.075),
        "final_terrain_weights": (0.40, 0.25, 0.175, 0.175),
        "minimum_episodes": 128,
        "promotion_windows": 2,
        # flat/rough/slope/slope_inv. 생존 기준은 유지하고 추종·보행에 지형별 여유를 줍니다.
        "tracking": (0.70, 0.65, 0.60, 0.60),
        "cycle": (0.90, 0.80, 0.75, 0.75),
        "gait": (0.70, 0.65, 0.60, 0.60),
        "survival": 0.95,
        "progress": (0.70, 0.60, 0.55, 0.55),
        "exposure": 0.50,
        "retreat_survival": 0.80,
        "retreat_tracking": 0.40,
        "retreat_windows": 2,
    }
    transitions: dict = {
        "stages": 4,
        "minimum_episodes": 128,
        "tracking": 0.70,
        "survival": 0.95,
        "gait": 0.70,
        "retreat_tracking": 0.40,
        "retreat_survival": 0.80,
        "retreat_windows": 2,
    }


def configure_posture_and_terrain(cfg):
    defaults = AdaptiveTerrainVelocityCommandCfg()
    values = dict(vars(cfg.commands.base_velocity))
    for name in vars(defaults):
        if name in {
            "class_type",
            "capability",
            "transitions",
            "ordinary_episode_s",
            "long_stop_episode_s",
            "long_stop_probability",
            "terrain_tracking",
            "terrain_gait",
        }:
            values[name] = getattr(defaults, name)
    cfg.commands.base_velocity = AdaptiveTerrainVelocityCommandCfg(**values)
    cfg.episode_length_s = defaults.ordinary_episode_s
    cfg.terminations.time_out = TerminationTermCfg(func=posture_episode_timeout, time_out=True)
    cfg.curriculum.forward_speed = CurriculumTermCfg(func=adaptive_terrain_curriculum)
    for group in ("policy", "critic", "teacher"):
        observations = getattr(cfg.observations, group, None)
        if observations is not None and getattr(observations, "gait_phase", None) is not None:
            observations.gait_phase = ObservationTermCfg(func=settled_gait_observation)
    cfg.rewards.posture.func = posture_recovery
    cfg.rewards.posture.params = {
        **cfg.rewards.posture.params,
        "stop_scales": (0.15, 0.25, 0.25),
        "ground_span": (0.01, 0.15),
        "terrain_relaxation": 1.0,
        "settle_s": 1.0,
    }
    cfg.rewards.support_width.func = support_geometry
    cfg.rewards.support_width.params = {
        "stop_xy": (0.03, 0.03),
        "drive_xy": (0.05, 0.04),
        "turn_extra": (0.03, 0.03),
        "walk_xy": (0.05, 0.04),
        "terrain_extra": (0.05, 0.05),
        "terrain_span": (0.01, 0.15),
        "scale": 0.05,
        "stop_gain": 2.0,
        "turn_gain": 0.5,
        "settle_s": 1.0,
    }
    cfg.rewards.wheel_rotation.func = wheel_motion_cost
    cfg.rewards.wheel_rotation.params = {**cfg.rewards.wheel_rotation.params, "settle_s": 1.0}


@configclass
class S10Stage1DriveV12TeacherEnvCfg(S10Stage1DriveV11TeacherEnvCfg):
    stage1_revision: int = 12

    def __post_init__(self):
        super().__post_init__()
        configure_posture_and_terrain(self)


@configclass
class S10Stage1WalkV12TeacherEnvCfg(S10Stage1WalkV11TeacherEnvCfg):
    stage1_revision: int = 12

    def __post_init__(self):
        super().__post_init__()
        configure_posture_and_terrain(self)


@configclass
class S10Stage1DriveV12StudentEnvCfg(S10Stage1DriveV12TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1WalkV12StudentEnvCfg(S10Stage1WalkV12TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1DriveV12TeacherPPORunnerCfg(S10Stage1DriveV11TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_drive_v12_teacher"


@configclass
class S10Stage1WalkV12TeacherPPORunnerCfg(S10Stage1WalkV11TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_walk_v12_teacher"


@configclass
class S10Stage1DriveV12StudentRunnerCfg(S10Stage1DriveV11StudentRunnerCfg):
    experiment_name: str = "s10_stage1_drive_v12_student"


@configclass
class S10Stage1WalkV12StudentRunnerCfg(S10Stage1WalkV11StudentRunnerCfg):
    experiment_name: str = "s10_stage1_walk_v12_student"
