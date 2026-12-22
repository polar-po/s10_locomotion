"""V20 Drive. Keep the V19 controller, stop scenarios and policy inputs."""

import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from . import rewards_v20
from .env_cfg_v19 import DriveTrainingRewardsCfg, S10Stage1DriveV19EnvCfg, S10Stage1DriveV19PPORunnerCfg


@configclass
class TurnRewardsCfg(DriveTrainingRewardsCfg):
    turn_geometry = RewTerm(
        func=rewards_v20.turn_geometry,
        weight=-0.20,
        params={"min_span_m": 0.36, "max_skew_m": 0.08, "error_scale_m": 0.10},
    )


@configclass
class S10Stage1DriveV20EnvCfg(S10Stage1DriveV19EnvCfg):
    stage1_revision: int = 20
    rewards: TurnRewardsCfg = TurnRewardsCfg()
    mirror_loss_coeff: float = 0.01

    def __post_init__(self):
        super().__post_init__()
        self.rewards.turning_support.weight = -0.35

    def validate_config(self):
        super().validate_config()
        if not 0.0 <= self.mirror_loss_coeff < math.inf:
            raise ValueError("V20 mirror loss requires a nonnegative finite coefficient.")
        p = self.rewards.turn_geometry.params
        if not all(0.0 < p[key] < math.inf for key in ("min_span_m", "max_skew_m", "error_scale_m")):
            raise ValueError("V20 turn geometry needs positive finite distances.")
        for reward in (self.rewards.turn_geometry, self.rewards.turning_support):
            if not -math.inf < reward.weight <= 0:
                raise ValueError("V20 turning costs require nonpositive finite weights.")


@configclass
class S10Stage1DriveV20PPORunnerCfg(S10Stage1DriveV19PPORunnerCfg):
    experiment_name = "s10_stage1_drive_v20"
