"""V26 grades Drive turn support and gives Walk a separate reward schedule."""

import math

from isaaclab.utils import configclass

from . import rewards_v26
from .env_cfg_v25 import (
    S10Stage1DriveV25EnvCfg,
    S10Stage1DriveV25PPORunnerCfg,
    S10Stage1WalkV25EnvCfg,
    S10Stage1WalkV25PPORunnerCfg,
)


@configclass
class S10Stage1DriveV26EnvCfg(S10Stage1DriveV25EnvCfg):
    stage1_revision: int = 26

    def __post_init__(self):
        super().__post_init__()
        support = self.rewards.turning_support
        support.func = rewards_v26.turning_support
        support.params["fourth_weight"] = 0.20
        # A separate comparison may remove V25's extra centimetre in forward turns.
        self.rewards.turn_geometry.params["forward_relief_m"] = 0.0

    def validate_control_contract(self):
        super().validate_control_contract()
        geometry = self.rewards.turn_geometry.params
        if not 0.0 <= geometry["forward_relief_m"] <= geometry["span_buffer_m"]:
            raise ValueError("V26 forward relief must stay within the turn span buffer.")
        if not 0.0 < self.rewards.turning_support.params["fourth_weight"] < 1.0:
            raise ValueError("V26 requires a weaker, positive fourth-wheel preference.")


@configclass
class S10Stage1WalkV26EnvCfg(S10Stage1WalkV25EnvCfg):
    stage1_revision: int = 26
    walk_entry_window: bool = False

    def __post_init__(self):
        super().__post_init__()
        r = self.rewards
        r.track_lin_vel_xy_exp.func = rewards_v26.track_linear
        r.track_lin_vel_xy_exp.params.update(broad_std=0.70, broad_weight=0.30, lateral_error_scale=1.0)
        r.orientation.func = rewards_v26.orientation
        r.orientation.params.update(flat_pitch=math.radians(8))
        # Iterations relative to the original run, not the latest resume.
        ramp = (500, 1500, 0.5)
        r.turn_geometry.func = rewards_v26.geometry
        r.turn_geometry.params.update(margin_m=(0.10, 0.07), terrain_margin_m=0.06, workspace_scale_m=0.06, ramp=ramp)
        r.contact_motion.func = rewards_v26.contact_motion
        r.contact_motion.params.update(ramp=ramp)
        r.passive_wheel.func = rewards_v26.passive_wheel
        r.passive_wheel.params.update(ramp=ramp)

    def validate_control_contract(self):
        super().validate_control_contract()
        if not isinstance(self.walk_entry_window, bool):
            raise ValueError("V26 Walk walk_entry_window must be boolean.")
        if self.walk_entry_window and self.commands.base_velocity.transition_rule != "posture_no_wheel_exit":
            raise ValueError("V26 Walk window requires the original V26 recovery guards.")
        scale = self.rewards.track_lin_vel_xy_exp.params["lateral_error_scale"]
        if not 1.0 <= scale < math.inf:
            raise ValueError("V26 Walk lateral_error_scale must be finite and at least one.")

    def validate_config(self):
        super().validate_config()
        r = self.rewards
        p = r.track_lin_vel_xy_exp.params
        if not (0 < p["std"] < p["broad_std"] < math.inf and 0 <= p["broad_weight"] <= 1):
            raise ValueError("Invalid V26 Walk tracking mixture.")
        g = r.turn_geometry.params
        if (
            len(g["margin_m"]) != 2
            or not all(
                0 < x < math.inf
                for x in (
                    *g["margin_m"],
                    g["workspace_scale_m"],
                    r.contact_motion.params["scale"],
                    r.passive_wheel.params["scale"],
                )
            )
            or not (
                0 <= g["terrain_margin_m"] < math.inf
                and 0 < r.orientation.params["flat_pitch"] <= r.orientation.params["tolerance"][1]
            )
        ):
            raise ValueError("Invalid V26 Walk geometry or motion scales.")
        for reward in (r.turn_geometry, r.contact_motion, r.passive_wheel):
            start, end, initial = reward.params["ramp"]
            if not (0 <= start < end < math.inf and 0 < initial <= 1):
                raise ValueError("Invalid V26 Walk cost schedule.")


@configclass
class S10Stage1DriveV26PPORunnerCfg(S10Stage1DriveV25PPORunnerCfg):
    experiment_name = "s10_stage1_drive_v26"


@configclass
class S10Stage1WalkV26PPORunnerCfg(S10Stage1WalkV25PPORunnerCfg):
    experiment_name = "s10_stage1_walk_v26"
