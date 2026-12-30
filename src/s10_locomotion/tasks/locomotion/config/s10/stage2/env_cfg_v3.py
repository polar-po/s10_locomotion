"""Stage2 V3 Unified. Wheel PD remains latched, leg targets always come from the Actor."""

import math

from isaaclab.utils import configclass

from ..stage1 import rewards_v21
from ..stage1.sensor_control import tensor
from .env_cfg_v1 import S10Stage2V1EnvCfg, S10Stage2V1PPORunnerCfg


def leg_motion(env, speed_radps, grace_s, ramp_s, pose_deadband_rad, pose_scale_rad, pose_weight):
    """Quiet joints and a bounded cost for slowly abandoning the first stable stance."""
    term = env.command_manager.get_term("base_velocity")
    h = term.full_hold
    motion = rewards_v21.leg_motion(env, speed_radps, grace_s, ramp_s)
    q = tensor(term.robot.data.joint_pos)[:, term.leg_ids]
    drift = (q - h.first_stable_pose).abs().amax(1)
    excess = ((drift - pose_deadband_rad).relu() / pose_scale_rad).square()
    anchored = term.controller.holding & h.first_stable_valid
    return motion + pose_weight * anchored * excess / (1 + excess)


@configclass
class S10Stage2V3EnvCfg(S10Stage2V1EnvCfg):
    stage2_revision: int = 3
    command_profile: str = "accel_ramp"

    def __post_init__(self):
        super().__post_init__()
        # Preserve the reward count and the adjustment-phase settling schedule.
        motion = self.rewards.hold_leg_motion
        motion.func = leg_motion
        motion.params.update(pose_deadband_rad=0.03, pose_scale_rad=0.05, pose_weight=0.5)

    def _expected_stage2_revision(self):
        return 3

    def validate_control_contract(self):
        super().validate_control_contract()
        if self.command_profile != "accel_ramp" or not math.isclose(self.sim.dt * self.decimation, 0.02):
            raise ValueError("Stage2V3 requires the 50 Hz acceleration ramp.")
        r = self.rewards.hold_leg_motion
        if r.func is not leg_motion or not 0 < r.params["pose_deadband_rad"] < self.full_hold["release_joint"]:
            raise ValueError("Stage2V3 needs a stable stance deadband below the adjustment threshold.")


@configclass
class S10Stage2V3PPORunnerCfg(S10Stage2V1PPORunnerCfg):
    experiment_name = "s10_stage2_v3_unified"
