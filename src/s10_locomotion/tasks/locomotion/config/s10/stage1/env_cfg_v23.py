"""V23 Drive. Windowed stop guards and conservative leg capture."""

import math

from isaaclab.utils import configclass

from s10_locomotion.wheel_control import HoldingWheelHandover, make_wheel_reference_controller

from . import rewards_v23
from .env_cfg_v22 import S10Stage1DriveV22EnvCfg, S10Stage1DriveV22PPORunnerCfg
from .full_holding import LoadAwareFullHolding

BLEND_S = 0.30
YAW_PEAK = 0.10
LEG_KD = 1.5


def load_window(original, kp, kd):
    # V21/22 gated on target drift. V23 checks the load instead.
    return dict(
        {k: v for k, v in original.items() if k != "target_range"},
        joint_speed=0.25,
        joint_range=0.03,
        capture_s=0.20,
        nominal_kp=kp,
        nominal_kd=kd,
        load_rms=15.0,
        load_peak=20.0,
        load_std=1.0,
    )


@configclass
class S10Stage1DriveV23EnvCfg(S10Stage1DriveV22EnvCfg):
    stage1_revision: int = 23
    turn_mirror_factor: float = 2.0
    # Keep full observation amplitude on 80% of stop episodes.
    stop_noise_mix: dict = dict(fractions=(0.65, 0.15, 0.10, 0.10), action_factor=0.5, sensor_factor=0.1)

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.stop_profile.update(entry_yaw_peak=YAW_PEAK, entry_sample_s=0.02)
        self.actions.wheel.holding_blend_s = BLEND_S
        motor = self.scene.robot.actuators["joint"]
        motor.damping = LEG_KD
        self.full_hold = load_window(self.full_hold, motor.stiffness, motor.damping)
        self.rewards.turn_geometry.func = rewards_v23.geometry
        self.rewards.turn_geometry.params.update(
            moving_margin_m=0.015, moving_span_scale_m=0.06, turn_collapse_weight=2.0
        )
        self.rewards.posture.params.update(holding_weight=0.20)
        self.rewards.joint_torques_l2.params.update(peak_extra=4.0)
        self.rewards.hold_leg_motion.params.update(grace_s=0.30, ramp_s=0.70)
        self.rewards.hold_drift.params.update(speed_mps=0.025)

    def validate_control_contract(self):
        super().validate_control_contract()
        stop = self.commands.base_velocity.stop_profile
        h = self.full_hold
        motor = self.scene.robot.actuators["joint"]
        if not (
            stop["entry_gyro_z"] < stop["entry_yaw_peak"] < stop["exit_gyro"]
            and math.isclose(stop["entry_sample_s"], self.sim.dt * self.decimation, abs_tol=1e-7)
            and 0 < h["load_std"] < h["load_rms"] < h["load_peak"] <= motor.actuator_effort_limit
            and h["nominal_kp"] == motor.stiffness
            and h["nominal_kd"] == motor.damping
            and h["minimum_s"] + h["capture_s"] < self.commands.base_velocity.stop_resampling_time_range[0]
        ):
            raise ValueError("Invalid V23 handover timing, load guards or nominal gains.")

    def validate_config(self):
        super().validate_config()
        p = self.rewards.turn_geometry.params
        if not (
            0 < self.turn_mirror_factor < math.inf
            and 0 < p["moving_span_scale_m"] < math.inf
            and 0 <= p["moving_margin_m"] < p["max_skew_m"]
        ):
            raise ValueError("Invalid V23 turn parameters.")


@configclass
class S10Stage1DriveV23PPORunnerCfg(S10Stage1DriveV22PPORunnerCfg):
    experiment_name = "s10_stage1_drive_v23"


def install_handover_trial(base, term, kd=None):
    """Evaluation only, after strict validation and loading of the V22 actor."""
    if base.cfg.stage1_revision != 22 or base.common_step_counter != 0:
        raise ValueError("V23 trial requires a fresh V22 evaluation.")
    previous = term.controller
    q = previous.reference
    cfg = term.cfg
    profile = dict(cfg.stop_profile, entry_yaw_peak=YAW_PEAK, entry_sample_s=base.step_dt)
    term.controller = make_wheel_reference_controller(
        q, base.cfg.sim.dt, cfg.reference_delay_s, profile, cfg.transition_rule
    )
    motor = base.cfg.scene.robot.actuators["joint"]
    params = load_window(base.cfg.full_hold, motor.stiffness, motor.damping if kd is None else kd)
    term.full_hold = LoadAwareFullHolding(q, base.step_dt, params)
    term.full_hold.trace_releases = True
    wheel = base.action_manager.get_term("wheel")
    wheel.holding_handover = HoldingWheelHandover(q, base.cfg.sim.dt, BLEND_S, quintic=True)
