"""V27 Walk. V26 gait and PPO with the paired wheel and leg capture guards."""

from isaaclab.utils import configclass

from .env_cfg_v26 import S10Stage1WalkV26EnvCfg, S10Stage1WalkV26PPORunnerCfg


@configclass
class S10Stage1WalkV27EnvCfg(S10Stage1WalkV26EnvCfg):
    stage1_revision: int = 27
    walk_entry_window: bool = True

    def __post_init__(self):
        super().__post_init__()
        # gyro_z still bounds signed drift and the existing slow-release test.
        self.full_hold = dict(self.full_hold, gyro_z=0.030, gyro_z_rms=0.045)
        self.rewards.track_lin_vel_xy_exp.params["lateral_error_scale"] = 1.8

    def validate_control_contract(self):
        super().validate_control_contract()
        p = self.full_hold
        if not self.walk_entry_window or not self.commands.base_velocity.walking:
            raise ValueError("V27 Walk requires the first wheel-entry window.")
        if not 0 < p["gyro_z"] < p["gyro_z_rms"] < p["release_gyro"]:
            raise ValueError("Invalid V27 heading drift, RMS or peak bound.")


@configclass
class S10Stage1WalkV27PPORunnerCfg(S10Stage1WalkV26PPORunnerCfg):
    experiment_name = "s10_stage1_walk_v27"
