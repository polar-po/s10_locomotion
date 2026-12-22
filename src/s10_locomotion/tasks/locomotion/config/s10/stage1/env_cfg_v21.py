"""V21 Drive, retain the V20 wheel controller and learn the handover to leg PD."""

import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from . import rewards_v21
from .env_cfg_v20 import S10Stage1DriveV20EnvCfg, S10Stage1DriveV20PPORunnerCfg, TurnRewardsCfg
from .full_holding import HoldingLegAction, HoldingLegActuator, holding_mapping
from .sensor_control import HoldingWheelAction, applied_last_action


@configclass
class SettlingRewardsCfg(TurnRewardsCfg):
    turn_geometry = RewTerm(
        func=rewards_v21.geometry,
        weight=-0.60,
        params=dict(min_span_m=0.36, max_skew_m=0.08, error_scale_m=0.10, collapse_scale_m=0.05, skew_weight=0.35),
    )
    hold_drift = RewTerm(func=rewards_v21.drift, weight=-0.35, params=dict(speed_mps=0.03, grace_s=0.20, ramp_s=0.80))
    hold_leg_motion = RewTerm(
        func=rewards_v21.leg_motion, weight=-0.15, params=dict(speed_radps=0.10, grace_s=0.20, ramp_s=0.80)
    )


@configclass
class S10Stage1DriveV21EnvCfg(S10Stage1DriveV20EnvCfg):
    stage1_revision: int = 21
    rewards: SettlingRewardsCfg = SettlingRewardsCfg()
    full_hold: dict = dict(
        minimum_s=1.0,
        target_filter_s=0.10,
        quiet_s=0.50,
        joint_speed=0.10,
        gyro_xy=0.05,
        gyro_z=0.03,
        joint_range=0.010,
        target_range=0.010,
        wheel_range=0.040,
        min_span_m=0.30,
        max_tilt=math.radians(20),
        release_s=0.10,
        release_tilt=math.radians(3),
        release_joint=0.05,
        release_wheel=0.15,
        release_gyro=0.20,
        release_span_m=0.28,
    )
    # Training-only settings. Store separately from the deployable controller contract.
    settling_training: dict = dict(
        taper_start_s=0.15,
        taper_end_s=0.50,
        noise_floor=0.05,
        late_push_fraction=0.50,
        late_push_wait_s=0.40,
        late_push_timeout_s=3.50,
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot.actuators["joint"].class_type = HoldingLegActuator
        self.actions.joint_pos.class_type = HoldingLegAction
        for group in (self.observations.policy, self.observations.critic):
            group.wheel_mapping.func = holding_mapping
        self.rewards.posture.func = rewards_v21.posture
        self.rewards.posture.params.update(holding_weight=0.35)
        self.rewards.action_rate_l2.func = rewards_v21.action_rate
        # Prefer contact but don't trade a collapsed stance for a fourth contact.
        self.rewards.turning_support.weight = -0.15

    def validate_control_contract(self):
        super().validate_control_contract()
        p = self.full_hold
        c = self.commands.base_velocity
        if (
            c.transition_rule != "posture_no_wheel_exit"
            or self.scene.robot.actuators["joint"].class_type is not HoldingLegActuator
            or self.actions.joint_pos.class_type is not HoldingLegAction
            or self.actions.wheel.class_type is not HoldingWheelAction
            or list(self.actions.joint_pos.joint_names) != list(self.leg_joint_names)
            or any(
                group.wheel_mapping.func is not holding_mapping or group.actions.func is not applied_last_action
                for group in (self.observations.policy, self.observations.critic)
            )
            or not self.actions.joint_pos.use_default_offset
            or not self.actions.joint_pos.preserve_order
        ):
            raise ValueError("V21 requires the shared sensor guards and delayed leg PD handover.")
        if not (
            all(0 < v < math.inf for v in p.values())
            and self.actions.wheel.holding_blend_s <= p["minimum_s"]
            and p["target_filter_s"] <= p["quiet_s"]
            and self.sim.dt * self.decimation <= p["quiet_s"] <= p["minimum_s"]
            and p["minimum_s"] < c.stop_resampling_time_range[0]
            and p["release_span_m"] < p["min_span_m"] < self.rewards.turn_geometry.params["min_span_m"]
            and p["joint_range"] < p["release_joint"]
            and p["wheel_range"] < p["release_wheel"] < c.stop_profile["exit_displacement"]
            and p["max_tilt"] < c.stop_profile["exit_tilt"]
            and math.hypot(p["gyro_xy"], p["gyro_z"]) < p["release_gyro"] < c.stop_profile["exit_gyro"]
        ):
            raise ValueError("Invalid Full Holding thresholds or hysteresis.")

    def validate_config(self):
        super().validate_config()
        p = self.settling_training
        if not (
            0 < p["noise_floor"] <= self.leg_noise_scales[2]
            and 0 <= p["taper_start_s"] < p["taper_end_s"] <= self.full_hold["minimum_s"]
            and 0 < p["late_push_fraction"] < 1
            and 0 < p["late_push_wait_s"] < p["late_push_timeout_s"] - self.full_hold["minimum_s"]
            and p["late_push_timeout_s"] + self.commands.base_velocity.disturbance_observe_s
            < self.commands.base_velocity.stop_resampling_time_range[0]
        ):
            raise ValueError("Invalid settling noise or push schedule.")
        if not (
            0 < self.rewards.posture.params["holding_weight"] < math.inf
            and 0 < self.rewards.turn_geometry.params["collapse_scale_m"] < math.inf
            and 0 <= self.rewards.turn_geometry.params["skew_weight"] < math.inf
        ):
            raise ValueError("Invalid leg posture or geometry scales.")
        for r in (self.rewards.hold_drift, self.rewards.hold_leg_motion):
            if not -math.inf < r.weight <= 0 or not all(0 < v < math.inf for v in r.params.values()):
                raise ValueError("Invalid Holding reward scales.")


@configclass
class S10Stage1DriveV21PPORunnerCfg(S10Stage1DriveV20PPORunnerCfg):
    experiment_name = "s10_stage1_drive_v21"
