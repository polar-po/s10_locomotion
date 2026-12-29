"""V24 Drive. Regularize the actor near rest, preserve the V23 deployment controller."""

import math

from isaaclab.utils import configclass

from .env_cfg_v23 import S10Stage1DriveV23EnvCfg, S10Stage1DriveV23PPORunnerCfg


@configclass
class S10Stage1DriveV24EnvCfg(S10Stage1DriveV23EnvCfg):
    stage1_revision: int = 24
    turn_mirror_factor: float = 3.0
    # Training only. Speed and rate thresholds are loss weights, never latch guards.
    stop_smoothness: dict = dict(
        coefficient=0.05,
        noise_fraction=0.5,
        grace_s=0.30,
        ramp_s=0.40,
        quiet_speed=0.05,
        max_speed=0.20,
        quiet_gyro=0.10,
        max_gyro=0.30,
    )

    def __post_init__(self):
        super().__post_init__()
        # Give the actor time to find a loaded stance before capture. Keep
        # the individual peak cost, increase the total sustained load cost.
        self.rewards.joint_torques_l2.params.update(mean_extra=1.25, grace_s=0.15, ramp_s=0.60)
        self.rewards.posture.params.update(holding_weight=0.15)

    def validate_config(self):
        super().validate_config()
        p = self.stop_smoothness
        if not (
            all(math.isfinite(v) for v in p.values())
            and p["coefficient"] >= 0
            and 0 < p["noise_fraction"] <= 1
            and p["grace_s"] >= 0
            and p["ramp_s"] > 0
            and 0 <= p["quiet_speed"] < p["max_speed"]
            and 0 <= p["quiet_gyro"] < p["max_gyro"]
        ):
            raise ValueError("Invalid V24 settling regularization.")


@configclass
class S10Stage1DriveV24PPORunnerCfg(S10Stage1DriveV23PPORunnerCfg):
    experiment_name = "s10_stage1_drive_v24"
