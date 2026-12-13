"""Stage1 v14: 센서·추정기 직접 PPO, 속도 연동 보행 clock과 착지 후 정지."""

from isaaclab.managers import ObservationTermCfg
from isaaclab.utils import configclass

from .curriculum import SensorVelocityCommand
from .env_cfg_v7 import VelocityActorCfg, VelocityPPOCfg, configure_velocity_observations
from .env_cfg_v13 import (
    RecoveryVelocityCommandCfg,
    S10Stage1DriveV13TeacherEnvCfg,
    S10Stage1DriveV13TeacherPPORunnerCfg,
    S10Stage1WalkV13TeacherEnvCfg,
)
from .observations import gait_frequency_observation
from .rewards_v14 import (
    PostureRecoveryCost,
    SupportGeometryCost,
    standing_contact,
    standing_quality,
    stop_motion,
    swing_clearance,
    swing_height_shortfall,
    trot_contact,
    wheel_motion_cost,
)


@configclass
class SensorVelocityCommandCfg(RecoveryVelocityCommandCfg):
    class_type: type = SensorVelocityCommand
    gait_frequency_range: tuple = (2.0, 2.5)
    gait_speed_range: tuple = (0.3, 1.0)  # 각 발 위치의 명령 속력 [m/s].
    frequency_filter_s: float = 0.20
    smooth_swing: bool = True
    posture_settle_s: float = 1.0
    estimator_transition_s: float = 1.5
    estimator_speed_bins: tuple = (0.3, 0.7)


def configure_sensor_ppo(cfg):
    cfg.commands.base_velocity = SensorVelocityCommandCfg(**vars(cfg.commands.base_velocity))
    command = cfg.commands.base_velocity
    command.class_type = SensorVelocityCommand
    command.gait_frequency = 2.0
    command.duty_factor = 0.60
    command.foot_clearance = 0.05
    command.capability = {**command.capability, "frontier_fraction": 0.35}
    # 상한 경험은 강화하지만 추종·보행·생존의 승급 기준은 v13과 같습니다.
    if command.walking:
        command.ranges.lin_vel_x = (-1.0, 1.0)
        command.capability["stages"] = 7  # 0.3→1.0을 기존처럼 0.1m/s씩 확대합니다.
        for name in ("policy", "critic"):
            getattr(cfg.observations, name).gait_frequency = ObservationTermCfg(func=gait_frequency_observation)
    # 교사 관측 그룹은 학습·배포에 필요하지 않습니다. Critic의 특권 정보는 유지합니다.
    cfg.observations.teacher = None
    configure_velocity_observations(cfg)
    cfg.rewards.posture.func = PostureRecoveryCost
    cfg.rewards.support_width.func = SupportGeometryCost
    cfg.rewards.stop_motion.func = stop_motion
    cfg.rewards.standing_quality.func = standing_quality
    cfg.rewards.standing_contact.func = standing_contact
    cfg.rewards.wheel_rotation.func = wheel_motion_cost
    for name in ("posture", "support_width", "stop_motion", "standing_quality", "wheel_rotation"):
        getattr(cfg.rewards, name).params["settle_s"] = command.posture_settle_s
    # 수치·가중치는 v13 유지. 정지에서도 착지까지 위상 보상을 이어갑니다.
    if command.walking:
        cfg.rewards.trot_contact.func = trot_contact
        cfg.rewards.swing_clearance.func = swing_clearance
        cfg.rewards.swing_height_shortfall.func = swing_height_shortfall


@configclass
class S10Stage1DriveV14EnvCfg(S10Stage1DriveV13TeacherEnvCfg):
    stage1_revision: int = 14
    learning_role: str = "rl"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10

    def __post_init__(self):
        super().__post_init__()
        configure_sensor_ppo(self)


@configclass
class S10Stage1WalkV14EnvCfg(S10Stage1WalkV13TeacherEnvCfg):
    stage1_revision: int = 14
    learning_role: str = "rl"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10

    def __post_init__(self):
        super().__post_init__()
        configure_sensor_ppo(self)


@configclass
class SensorVelocityActorCfg(VelocityActorCfg):
    class_name: str = "s10_locomotion.velocity_learning:SensorVelocityActor"


@configclass
class ContextVelocityPPOCfg(VelocityPPOCfg):
    class_name: str = "s10_locomotion.velocity_learning:ContextVelocityPPO"


@configclass
class S10Stage1DriveV14PPORunnerCfg(S10Stage1DriveV13TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_drive_v14"

    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        self.actor = SensorVelocityActorCfg(
            **(self.actor.to_dict() | {"class_name": "s10_locomotion.velocity_learning:SensorVelocityActor"})
        )
        self.algorithm = ContextVelocityPPOCfg(
            **(self.algorithm.to_dict() | {"class_name": "s10_locomotion.velocity_learning:ContextVelocityPPO"})
        )
        self.actor_initial_checkpoint = None
        self.finetune_checkpoint = None


@configclass
class S10Stage1WalkV14PPORunnerCfg(S10Stage1DriveV14PPORunnerCfg):
    experiment_name: str = "s10_stage1_walk_v14"
