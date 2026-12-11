"""v6 환경 변경과 보상 함수 연결·스케일 설정을 한곳에서 관리합니다."""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from .actions import KinematicWheelVelocityActionCfg
from .env_cfg import (
    S10Stage1DriveEnvCfg,
    S10Stage1DrivePPORunnerCfg,
    S10Stage1WalkEnvCfg,
    S10Stage1WalkPPORunnerCfg,
)
from .rewards_v6 import split_posture, stop_motion, support_width, track_linear_velocity, track_yaw_velocity


@configclass
class S10Stage1DriveV6EnvCfg(S10Stage1DriveEnvCfg):
    stage1_revision: int = 6

    def __post_init__(self):
        super().__post_init__()
        previous = self.actions.joint_vel
        self.actions.joint_vel = KinematicWheelVelocityActionCfg(
            asset_name=previous.asset_name,
            joint_names=previous.joint_names,
            scale=5.0,
            clip=previous.clip,
            preserve_order=True,
        )
        # v5 주행 설정 위에 v6에서 바꾸는 보상만 명시합니다.
        self.rewards.track_lin_vel_xy_exp.func = track_linear_velocity
        self.rewards.track_ang_vel_z_exp.func = track_yaw_velocity
        self.rewards.posture = RewTerm(
            func=split_posture,
            weight=-1.0,
            params={
                "moving_hipx_weight": 2.0,
                "moving_leg_weight": 0.20,
                "stopped_hipx_weight": 12.0,
                "stopped_leg_weight": 2.0,
            },
        )
        self.rewards.stop_motion.func = stop_motion
        self.rewards.stop_motion.params.update(linear_scale=0.02, yaw_scale=0.05)
        self.rewards.support_width = RewTerm(func=support_width, weight=-0.5, params={"tolerance": 0.05, "scale": 0.05})


@configclass
class S10Stage1WalkV6EnvCfg(S10Stage1WalkEnvCfg):
    stage1_revision: int = 6

    def __post_init__(self):
        super().__post_init__()
        # v5 보행 설정 위에 v6에서 바꾸는 보상만 명시합니다.
        self.rewards.track_lin_vel_xy_exp.func = track_linear_velocity
        self.rewards.track_ang_vel_z_exp.func = track_yaw_velocity
        self.rewards.posture = RewTerm(
            func=split_posture,
            weight=-1.0,
            params={
                "moving_hipx_weight": 0.4,
                "moving_leg_weight": 0.03,
                "stopped_hipx_weight": 12.0,
                "stopped_leg_weight": 2.0,
            },
        )
        self.rewards.stop_motion.func = stop_motion
        self.rewards.stop_motion.params.update(linear_scale=0.02, yaw_scale=0.05)
        self.rewards.support_width = RewTerm(func=support_width, weight=-0.5, params={"tolerance": 0.05, "scale": 0.05})


@configclass
class S10Stage1DriveV6PPORunnerCfg(S10Stage1DrivePPORunnerCfg):
    experiment_name: str = "s10_stage1_drive_v6"
    actor_initial_checkpoint: str | None = None


@configclass
class S10Stage1WalkV6PPORunnerCfg(S10Stage1WalkPPORunnerCfg):
    experiment_name: str = "s10_stage1_walk_v6"
    actor_initial_checkpoint: str | None = None
