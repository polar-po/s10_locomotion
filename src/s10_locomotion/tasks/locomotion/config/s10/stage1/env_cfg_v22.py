"""V22 Drive. Keep V21's actor layout, PD, entry criteria and six episode types."""

import math

from isaaclab.utils import configclass

from . import rewards_v22
from .env_cfg_v21 import S10Stage1DriveV21EnvCfg, S10Stage1DriveV21PPORunnerCfg
from .stop_training import mixed_policy_sensor


@configclass
class S10Stage1DriveV22EnvCfg(S10Stage1DriveV21EnvCfg):
    stage1_revision: int = 22
    # Training-only pilot settings. Order: usual / low action / low sensors / both.
    stop_noise_mix: dict = dict(fractions=(0.50, 0.125, 0.125, 0.25), action_factor=0.5, sensor_factor=0.1)

    def __post_init__(self):
        super().__post_init__()
        torque = self.rewards.joint_torques_l2
        torque.func = rewards_v22.joint_torques
        torque.params.update(mean_extra=1.0, peak_extra=3.0, grace_s=0.2, ramp_s=0.8)
        geometry = self.rewards.turn_geometry
        geometry.func = rewards_v22.geometry
        geometry.params.update(turn_skew_weight=0.7, turn_skew_scale_m=0.06, turn_collapse_weight=1.5)
        # Add the original uniform noise exactly once, before clipping, scaling
        # and insertion in the time-ordered history. Never modify the critic.
        for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            obs = getattr(self.observations.policy, name)
            if obs.noise.operation != "add" or obs.noise.n_min != -obs.noise.n_max:
                raise ValueError(f"V22 expects symmetric additive noise for {name}.")
            obs.params.update(sensor=name, amplitude=obs.noise.n_max)
            obs.noise = None
            obs.func = mixed_policy_sensor

    def validate_config(self):
        super().validate_config()
        mix = self.stop_noise_mix
        fractions = mix["fractions"]
        if (
            len(fractions) != 4
            or not all(0 <= x <= 1 for x in fractions)
            or not math.isclose(sum(fractions), 1.0)
            or not 0 < mix["action_factor"] <= 1
            or not 0 <= mix["sensor_factor"] <= 1
        ):
            raise ValueError("Invalid V22 episode noise mixture.")
        for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            obs = getattr(self.observations.policy, name)
            if (
                obs.func is not mixed_policy_sensor
                or obs.noise is not None
                or obs.params.get("sensor") != name
                or not 0 <= obs.params["amplitude"] < math.inf
            ):
                raise ValueError(f"Invalid V22 policy sensor configuration for {name}.")
        cost = self.rewards.joint_torques_l2
        p = cost.params
        if not (
            -math.inf < cost.weight <= 0
            and 0 <= p["mean_extra"] < math.inf
            and 0 <= p["peak_extra"] < math.inf
            and 0 <= p["grace_s"] < math.inf
            and 0 < p["ramp_s"] < math.inf
        ):
            raise ValueError("Invalid V22 leg load cost.")
        p = self.rewards.turn_geometry.params
        if not all(0 < p[key] < math.inf for key in ("turn_skew_weight", "turn_skew_scale_m", "turn_collapse_weight")):
            raise ValueError("Invalid V22 turn geometry parameters.")


@configclass
class S10Stage1DriveV22PPORunnerCfg(S10Stage1DriveV21PPORunnerCfg):
    experiment_name = "s10_stage1_drive_v22"
