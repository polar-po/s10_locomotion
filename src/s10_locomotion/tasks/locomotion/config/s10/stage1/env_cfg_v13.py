"""v13: 20초 에피소드에서 정지 복원·느린 드리프트·회전 형상 개선."""

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

from .curriculum import RecoveryVelocityCommand
from .env_cfg_v12 import (
    AdaptiveTerrainVelocityCommandCfg,
    S10Stage1DriveV12StudentRunnerCfg,
    S10Stage1DriveV12TeacherEnvCfg,
    S10Stage1DriveV12TeacherPPORunnerCfg,
    S10Stage1WalkV12StudentRunnerCfg,
    S10Stage1WalkV12TeacherEnvCfg,
    S10Stage1WalkV12TeacherPPORunnerCfg,
)
from .observations import amplitude_gait_observation
from .rewards_v13 import PostureRecoveryCost, SupportGeometryCost, standing_quality, stop_motion


@configclass
class RecoveryVelocityCommandCfg(AdaptiveTerrainVelocityCommandCfg):
    class_type: type = RecoveryVelocityCommand
    recovery_probability: float = 0.5
    recovery_hold_range: tuple = (4.0, 8.0)


def configure_recovery(cfg):
    cfg.commands.base_velocity = RecoveryVelocityCommandCfg(**vars(cfg.commands.base_velocity))
    cfg.commands.base_velocity.class_type = RecoveryVelocityCommand
    for group in ("policy", "critic", "teacher"):
        observations = getattr(cfg.observations, group, None)
        if observations is not None and getattr(observations, "gait_phase", None) is not None:
            observations.gait_phase = ObservationTermCfg(func=amplitude_gait_observation)
    cfg.rewards.posture.func = PostureRecoveryCost
    cfg.rewards.posture.params = {
        **cfg.rewards.posture.params,
        "growth_gain": 0.25,  # 제곱 오차 변화율에 곱하는 시간 [s]. 실험 후보입니다.
        "filter_s": 0.10,
        "rate_deadband": 0.002,  # 무차원 제곱 오차 변화율 [/s].
    }
    cfg.rewards.support_width.func = SupportGeometryCost
    cfg.rewards.support_width.params = {
        **cfg.rewards.support_width.params,
        "inner_deadband": 0.005,  # 평지 5mm. 실제 지형 높이 차에는 terrain_extra를 추가합니다.
        "inner_stop_gain": 0.25,
        "inner_turn_gain": 0.50,
        "terrain_relaxation": 1.0,
        "growth_gain": 0.25,
        "filter_s": 0.10,
        "rate_deadband": 0.002,
    }
    cfg.rewards.stop_motion.func = stop_motion
    cfg.rewards.stop_motion.params = {"linear_scale": 0.01, "yaw_scale": 0.02, "settle_s": 1.0}
    cfg.rewards.standing_quality.func = standing_quality
    cfg.rewards.standing_quality.params = {
        "inner_deadband": cfg.rewards.support_width.params["inner_deadband"],
        "terrain_relaxation": cfg.rewards.support_width.params["terrain_relaxation"],
        "floor": 0.25,
        "settle_s": 1.0,
    }


@configclass
class S10Stage1DriveV13TeacherEnvCfg(S10Stage1DriveV12TeacherEnvCfg):
    stage1_revision: int = 13

    def __post_init__(self):
        super().__post_init__()
        configure_recovery(self)


@configclass
class S10Stage1WalkV13TeacherEnvCfg(S10Stage1WalkV12TeacherEnvCfg):
    stage1_revision: int = 13

    def __post_init__(self):
        super().__post_init__()
        configure_recovery(self)


@configclass
class S10Stage1DriveV13StudentEnvCfg(S10Stage1DriveV13TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1WalkV13StudentEnvCfg(S10Stage1WalkV13TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1DriveV13TeacherPPORunnerCfg(S10Stage1DriveV12TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_drive_v13_teacher"


@configclass
class S10Stage1WalkV13TeacherPPORunnerCfg(S10Stage1WalkV12TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_walk_v13_teacher"


@configclass
class S10Stage1DriveV13StudentRunnerCfg(S10Stage1DriveV12StudentRunnerCfg):
    experiment_name: str = "s10_stage1_drive_v13_student"


@configclass
class S10Stage1WalkV13StudentRunnerCfg(S10Stage1WalkV12StudentRunnerCfg):
    experiment_name: str = "s10_stage1_walk_v13_student"
