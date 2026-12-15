"""Stage1 v16: speed exposure, coherent stop, recovery and free turning."""

from isaaclab.utils import configclass

from .curriculum import UnifiedVelocityCommand
from .env_cfg_v15 import (
    KinematicVelocityCommandCfg,
    S10Stage1DriveV15EnvCfg,
    S10Stage1DriveV15PPORunnerCfg,
    S10Stage1WalkV15EnvCfg,
)
from .events import recovery_joint_reset, recovery_push
from .rewards_v16 import PostureRecoveryCost, SupportGeometryCost, drive_contact, inactive_motion, quiet_legs


@configclass
class UnifiedVelocityCommandCfg(KinematicVelocityCommandCfg):
    class_type: type = UnifiedVelocityCommand


def configure_v16(cfg):
    command = UnifiedVelocityCommandCfg(**vars(cfg.commands.base_velocity))
    command.class_type = UnifiedVelocityCommand
    command.capability = {
        **command.capability,
        "allocation": (0.15, 0.35, 0.20, 0.20, 0.10),
        "opening_relative": 0.30,
        "opening_cycle": 0.60,
        "opening_gait": 0.50,
    }
    command.support_profile = {
        **command.support_profile,
        "linear_speed_mps": (0.02, 0.06),
        "wheel_speed_mps": (0.02, 0.06),
    }
    cfg.commands.base_velocity = command
    cfg.rewards.inactive_motion.func = inactive_motion
    cfg.rewards.inactive_motion.weight = -0.15
    cfg.rewards.inactive_motion.params["scales"] = (0.03, 0.03, 0.05)
    # The same uncommanded yaw error is now handled by inactive_motion.
    cfg.rewards.yaw_drift.weight = 0.0
    cfg.rewards.posture.func = PostureRecoveryCost
    cfg.rewards.posture.params = {
        **cfg.rewards.posture.params,
        "moving_growth_gain": 0.0 if command.walking else 0.05,
        "pure_turn_posture_factor": 0.5,
        "turn_growth_deadband": (0.20, 0.35, 0.35),
    }
    cfg.rewards.support_width.func = SupportGeometryCost
    cfg.rewards.support_width.params = {
        **cfg.rewards.support_width.params,
        "inner_stop_gain": 0.50,
        "moving_growth_gain": 0.0 if command.walking else 0.05,
    }
    if not command.walking:
        cfg.rewards.support_width.params["inner_turn_gain"] = 0.0
        cfg.rewards.drive_contact.func = drive_contact
        cfg.rewards.drive_contact.params = {"pure_turn_factor": 0.5}
        cfg.rewards.quiet_legs.func = quiet_legs
        cfg.rewards.quiet_legs.params = {"pure_turn_factor": 0.5}
    cfg.events.randomize_reset_joints.func = recovery_joint_reset
    cfg.events.randomize_reset_joints.params.update(
        recovery_probability=0.50, recovery_hipx_range=(0.08, 0.18), rear_only_probability=0.50,
    )
    cfg.events.randomize_push_robot.func = recovery_push
    cfg.events.randomize_push_robot.params["stopped_delta_range"] = (0.05, 0.20)


@configclass
class S10Stage1DriveV16EnvCfg(S10Stage1DriveV15EnvCfg):
    stage1_revision: int = 16

    def __post_init__(self):
        super().__post_init__()
        configure_v16(self)


@configclass
class S10Stage1WalkV16EnvCfg(S10Stage1WalkV15EnvCfg):
    stage1_revision: int = 16

    def __post_init__(self):
        super().__post_init__()
        configure_v16(self)


@configclass
class S10Stage1DriveV16PPORunnerCfg(S10Stage1DriveV15PPORunnerCfg):
    experiment_name: str = "s10_stage1_drive_v16"


@configclass
class S10Stage1WalkV16PPORunnerCfg(S10Stage1DriveV16PPORunnerCfg):
    experiment_name: str = "s10_stage1_walk_v16"
