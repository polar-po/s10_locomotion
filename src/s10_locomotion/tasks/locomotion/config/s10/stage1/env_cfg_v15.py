"""Stage1 v15: 평가 오류·명령 축 보상·난도 문맥·기구학 Frequency/Duty를 함께 적용."""

from isaaclab.managers import CurriculumTermCfg, ObservationTermCfg, RewardTermCfg
from isaaclab.utils import configclass

from .curriculum import KinematicVelocityCommand, quality_terrain_curriculum
from .env_cfg_v14 import (
    S10Stage1DriveV14EnvCfg,
    S10Stage1DriveV14PPORunnerCfg,
    S10Stage1WalkV14EnvCfg,
    SensorVelocityActorCfg,
    SensorVelocityCommandCfg,
)
from .observations import gait_duty_observation
from .rewards_v15 import active_tracking, inactive_motion, wheel_motion_cost


@configclass
class KinematicVelocityCommandCfg(SensorVelocityCommandCfg):
    class_type: type = KinematicVelocityCommand
    tracking_profile: dict = {
        "relative": 0.20,
        "active_floor": (0.05, 0.05, 0.05),
        "inactive": (0.03, 0.03, 0.05),
        "deadband": (0.05, 0.05, 0.10),
        "blend_start": (0.02, 0.02, 0.04),
        "active_cap": 0.60,
    }
    inactive_terrain_scale: tuple = (1.0, 1.4, 1.6, 1.6)
    lp_tracking_weight: float = 0.8
    gait_scheduler_enabled: bool = True
    gait_scheduler: dict = {
        "frequency_range": (2.0, 3.0),
        "preferred_frequency": (2.0, 2.5),
        "duty_range": (0.55, 0.70),
        "preferred_duty": (0.65, 0.55),
        "speed_range": (0.3, 1.0),
        "half_travel_m": (0.12, 0.05),
        "minimum_swing_s": 0.14,
        "duty_candidates": 31,
    }


def configure_quality_ppo(cfg):
    command = KinematicVelocityCommandCfg(**vars(cfg.commands.base_velocity))
    command.class_type = KinematicVelocityCommand
    # 신규 실험값은 이 파일에서만 지정합니다. v14 품질/생존 승급 문턱은 유지합니다.
    command.capability = {
        **command.capability,
        "allocation": (0.20, 0.45, 0.20, 0.10, 0.05),
        "preview_minimum_episodes": 32,
        "preview_survival": 0.95,
        "preview_failure_episodes": 8,
        "failed_preview_fraction": 0.20,
        "preview_speed_fraction": 0.50,
    }
    cfg.commands.base_velocity = command
    cfg.curriculum.forward_speed = CurriculumTermCfg(func=quality_terrain_curriculum)
    if command.walking:
        for name in ("policy", "critic"):
            getattr(cfg.observations, name).gait_duty = ObservationTermCfg(func=gait_duty_observation)
    # 기존 linear=5 + yaw=4와 같은 최대 Task reward 규모를 사용합니다.
    cfg.rewards.track_lin_vel_xy_exp.func = active_tracking
    cfg.rewards.track_lin_vel_xy_exp.weight = 9.0
    cfg.rewards.track_lin_vel_xy_exp.params = {
        "command_name": "base_velocity",
        "broad_scale": (0.5, 0.25, 0.5),
        "broad_weight": 0.5,
        "weakest_weight": 0.3,
    }
    cfg.rewards.track_ang_vel_z_exp.weight = 0.0
    cfg.rewards.inactive_motion = RewardTermCfg(
        func=inactive_motion, weight=-0.5, params={"command_name": "base_velocity", "scales": (0.10, 0.10, 0.20)}
    )
    cfg.rewards.wheel_rotation.func = wheel_motion_cost
    cfg.rewards.wheel_rotation.params = {
        **cfg.rewards.wheel_rotation.params,
        "stop_cost_scale": 0.02,
        "stop_gain": 0.75,
        "stop_tail_gain": 0.20,
    }
    if not command.walking:
        # 기본은 기존 규제 유지. 별도 새 학습에서 이 값만 0으로 바꾸어 비교합니다.
        cfg.rewards.support_width.params = {**cfg.rewards.support_width.params, "inner_turn_gain": 0.50}


@configclass
class S10Stage1DriveV15EnvCfg(S10Stage1DriveV14EnvCfg):
    stage1_revision: int = 15

    def __post_init__(self):
        super().__post_init__()
        configure_quality_ppo(self)


@configclass
class S10Stage1WalkV15EnvCfg(S10Stage1WalkV14EnvCfg):
    stage1_revision: int = 15

    def __post_init__(self):
        super().__post_init__()
        configure_quality_ppo(self)


@configclass
class GaitVelocityActorCfg(SensorVelocityActorCfg):
    class_name: str = "s10_locomotion.velocity_learning:GaitVelocityActor"


@configclass
class S10Stage1DriveV15PPORunnerCfg(S10Stage1DriveV14PPORunnerCfg):
    experiment_name: str = "s10_stage1_drive_v15"

    def __post_init__(self):
        super().__post_init__()
        self.actor = GaitVelocityActorCfg(
            **(self.actor.to_dict() | {"class_name": "s10_locomotion.velocity_learning:GaitVelocityActor"})
        )


@configclass
class S10Stage1WalkV15PPORunnerCfg(S10Stage1DriveV15PPORunnerCfg):
    experiment_name: str = "s10_stage1_walk_v15"
