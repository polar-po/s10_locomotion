"""V28 Walk retains V27 stop control and limits the cost to near-straight knees in motion."""

import math

from isaaclab.utils import configclass

from . import rewards_v28
from .env_cfg_v23 import LEG_KD
from .env_cfg_v27 import S10Stage1WalkV27EnvCfg, S10Stage1WalkV27PPORunnerCfg


@configclass
class S10Stage1WalkV28EnvCfg(S10Stage1WalkV27EnvCfg):
    stage1_revision: int = 28
    fixed_leg_kd: float = LEG_KD

    def __post_init__(self):
        super().__post_init__()
        self.rewards.posture.func = rewards_v28.posture
        self.rewards.posture.params.update(knee_onset_rad=math.radians(25), knee_cost_per_leg=0.25)

    def validate_control_contract(self):
        super().validate_control_contract()
        if self.stage1_revision != 28 or self.fixed_leg_kd != LEG_KD or self.full_hold["nominal_kd"] != LEG_KD:
            raise ValueError("V28 Walk requires fixed leg Kd matching the nominal load estimate.")
        knees = tuple(self.leg_joint_names[2::3])
        if knees != ("fl_knee_joint", "fr_knee_joint", "hl_knee_joint", "hr_knee_joint"):
            raise ValueError("V28 Walk requires knees ordered FL, FR, HL, HR.")

    def validate_config(self):
        super().validate_config()
        r = self.rewards.posture
        if not (
            self._valid_posture_reward()
            and r.weight < 0
            and 0 < r.params["knee_onset_rad"] < math.pi / 2
            and 0 < r.params["knee_cost_per_leg"] < math.inf
        ):
            raise ValueError("Invalid V28 Walk knee extension cost.")

    def _valid_posture_reward(self):
        return self.rewards.posture.func is rewards_v28.posture


@configclass
class S10Stage1WalkV28PPORunnerCfg(S10Stage1WalkV27PPORunnerCfg):
    experiment_name = "s10_stage1_walk_v28"
