"""Independent V25 policies. Neither consumes the ground estimator."""

import math

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass, replace

from . import rewards_v17, rewards_v25
from .env_cfg_v24 import S10Stage1DriveV24EnvCfg, S10Stage1DriveV24PPORunnerCfg
from .observations import amplitude_gait_observation, gait_duty_observation, gait_frequency_observation


@configclass
class S10Stage1DriveV25EnvCfg(S10Stage1DriveV24EnvCfg):
    stage1_revision: int = 25
    # Off until the matched noise/impulse comparison. Stored in the command contract.
    holding_rate_tau_s: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        self.rewards.turn_geometry.func = rewards_v25.geometry
        self.rewards.turn_geometry.params.update(
            span_buffer_m=0.01,
            width_bounds_m=(0.28, 0.45),
            width_scale_m=0.06,
            width_weight=0.15,
        )

    def validate_control_contract(self):
        super().validate_control_contract()
        if not 0 <= self.holding_rate_tau_s <= 0.10:
            raise ValueError("Invalid Wheel Holding actor rate filter.")
        if self.commands.base_velocity.walking != isinstance(self, S10Stage1WalkV25EnvCfg):
            raise ValueError("Select the matching V25 Drive or Walk task.")

    def validate_config(self):
        super().validate_config()
        p = self.rewards.turn_geometry.params
        lo, hi = p["width_bounds_m"]
        if not (
            0 < lo < hi < math.inf
            and 0 < p["width_scale_m"] < math.inf
            and 0 <= p["width_weight"] < math.inf
            and 0 <= p["span_buffer_m"] < math.inf
        ):
            raise ValueError("Invalid V25 turn geometry.")


@configclass
class S10Stage1WalkV25EnvCfg(S10Stage1DriveV25EnvCfg):
    # Reflect diagonal phase as well as left/right joints. No Drive-only yaw multiplier.
    turn_mirror_factor: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        c = self.commands.base_velocity
        c.walking = True
        c.keyboard_ranges = ((-1.0, 1.0), (-0.25, 0.25), (-0.8, 0.8))
        c.ranges = replace(c.ranges, lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.25, 0.25), ang_vel_z=(-0.8, 0.8))
        c.command_allocation = (0.20, 0.35, 0.15, 0.15, 0.15)
        for group in (self.observations.policy, self.observations.critic):
            group.gait_phase = ObsTerm(func=amplitude_gait_observation)
            group.gait_frequency = ObsTerm(func=gait_frequency_observation)
            group.gait_duty = ObsTerm(func=gait_duty_observation)
        r = self.rewards
        r.posture.params["moving_weight"] = 0.03
        r.drive_contact = None
        r.turning_support.weight = 0.0
        r.turn_geometry.params.update(width_weight=0.0, span_buffer_m=0.0)
        r.trot_contact = RewTerm(func=rewards_v17.trot_contact, weight=3.0)
        r.swing_clearance = RewTerm(func=rewards_v17.swing_clearance, weight=-1.0, params={"scale": 0.025})
        r.swing_shortfall = RewTerm(
            func=rewards_v17.swing_shortfall, weight=-0.75, params={"tolerance": 0.005, "scale": 0.015}
        )
        r.contact_motion = RewTerm(func=rewards_v17.contact_motion, weight=-0.5, params={"scale": 0.10})
        r.passive_wheel = RewTerm(
            func=rewards_v25.passive_wheel, weight=-0.5, params={"scale": 0.05, "flight_weight": 0.10}
        )

    def validate_config(self):
        super().validate_config()
        c = self.commands.base_velocity
        if not (
            min(c.command_allocation[1:]) > 0
            and c.ranges.lin_vel_y[0] < -0.05 < 0.05 < c.ranges.lin_vel_y[1]
            and self._valid_gait_support()
        ):
            raise ValueError("V25 Walk requires lateral commands and gait-specific support.")

    def _valid_gait_support(self):
        return self.rewards.turning_support.weight == 0 and self.rewards.drive_contact is None


@configclass
class S10Stage1DriveV25PPORunnerCfg(S10Stage1DriveV24PPORunnerCfg):
    experiment_name = "s10_stage1_drive_v25"


@configclass
class S10Stage1WalkV25PPORunnerCfg(S10Stage1DriveV24PPORunnerCfg):
    experiment_name = "s10_stage1_walk_v25"
