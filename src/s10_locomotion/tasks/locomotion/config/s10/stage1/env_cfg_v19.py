"""V19 Drive training coverage and four-wheel support during turns."""

import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass, replace

from . import rewards_v19
from .env_cfg_v17 import BaselineRewardsCfg
from .env_cfg_v18 import S10Stage1DriveV18EnvCfg, S10Stage1DriveV18PPORunnerCfg, StopSequenceCommandCfg
from .sensor_control import applied_last_action
from .stop_training import BalancedStopTrainingCommand, StopTrainingCommand


@configclass
class StopTrainingCommandCfg(StopSequenceCommandCfg):
    class_type: type = StopTrainingCommand
    prepared_stop_fraction: float = 0.10
    preparation_min_s: float = 0.24
    preparation_dwell_s: float = 0.10
    preparation_timeout_s: float = 0.90
    disturbance_fractions: tuple[float, float] = (0.15, 0.15)
    weak_disturbance: tuple[float, float] = (0.15, 0.35)
    strong_disturbance: tuple[float, float] = (0.45, 1.05)
    disturbance_after_holding_s: float = 0.90
    disturbance_observe_s: float = 0.70
    recovery_restart_fraction: float = 0.25


@configclass
class DriveTrainingRewardsCfg(BaselineRewardsCfg):
    turning_support = RewTerm(
        func=rewards_v19.turning_support,
        weight=-0.25,
        params={"min_load_n": 8.0, "yaw_start_radps": 0.10, "yaw_full_radps": 0.30},
    )


@configclass
class S10Stage1DriveV19EnvCfg(S10Stage1DriveV18EnvCfg):
    stage1_revision: int = 19
    rewards: DriveTrainingRewardsCfg = DriveTrainingRewardsCfg()
    balanced_training: bool = False
    scenario_fractions: tuple[float, ...] = (0.40, 0.30, 0.05, 0.10, 0.12, 0.03)
    recovery_push_fractions: tuple[float, float, float] = (0.50, 0.25, 0.25)
    leg_noise_scales: tuple[float, float, float, float] = (1.0, 0.5, 0.25, 0.25)
    deceleration_noise_scale: float | None = None
    recovery_noise_taper: bool = True
    stop_surface_min_travel_m: float = 0.4
    stop_spawn_plateau_width_m: float = 1.2

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity = StopTrainingCommandCfg()
        self.observations.policy.actions.func = applied_last_action
        self.observations.critic.actions.func = applied_last_action
        self.rewards.action_rate_l2.func = rewards_v19.applied_action_rate_l2

    def use_legacy_feedback(self):
        """Only for pre-mask V19 playback or validating the source of a warm start."""
        from isaaclab.envs import mdp

        self.observations.policy.actions.func = mdp.last_action
        self.observations.critic.actions.func = mdp.last_action
        self.rewards.action_rate_l2.func = mdp.action_rate_l2

    def validate_config(self):
        scale = self.deceleration_noise_scale
        if scale is not None and (not self.balanced_training or not 0 < scale <= 1):
            raise ValueError("V19 deceleration noise requires balanced training and a scale in (0, 1].")
        profile = self.commands.base_velocity.stop_profile
        if (
            self.recovery_noise_taper
            and scale is not None
            and (max(profile["entry_gyro_xy"], profile["entry_gyro_z"]) >= profile["exit_gyro"])
        ):
            raise ValueError("V19 Recovery taper requires gyro entry thresholds below the exit threshold.")
        if self.balanced_training:
            self.configure_training_mix()
        super().validate_config()
        c = self.commands.base_velocity
        if not 0.0 < c.prepared_stop_fraction < c.command_allocation[0]:
            raise ValueError("V19 needs both prepared and natural initial stops.")
        if not 0.0 < c.preparation_dwell_s <= c.preparation_min_s < c.preparation_timeout_s < self.episode_length_s:
            raise ValueError("Invalid prepared stop timing.")
        if not (min(c.disturbance_fractions) > 0 and sum(c.disturbance_fractions) < 1.0):
            raise ValueError("V19 needs weak, strong, and undisturbed stops.")
        if not all(
            0.0 < weak < strong < math.inf
            for weak, strong in zip(c.weak_disturbance, c.strong_disturbance, strict=True)
        ):
            raise ValueError("Require finite, ordered disturbance magnitudes.")
        if not (
            self.actions.wheel.holding_blend_s <= c.disturbance_after_holding_s
            and c.disturbance_observe_s > 0.0
            and c.disturbance_after_holding_s + c.disturbance_observe_s < c.stop_resampling_time_range[0]
            and 0.0 < c.recovery_restart_fraction < 1.0
        ):
            raise ValueError("Disturbance timing must leave time to observe Holding or Recovery.")
        p = self.rewards.turning_support.params
        if not (0.0 < p["min_load_n"] < math.inf and 0.10 <= p["yaw_start_radps"] < p["yaw_full_radps"] < math.inf):
            raise ValueError("Turning support needs a positive load and a yaw interval outside the stop deadband.")

    def configure_training_mix(self):
        for values, count in ((self.scenario_fractions, 6), (self.recovery_push_fractions, 3)):
            if len(values) != count or any(not 0 <= value <= 1 for value in values) or not math.isclose(sum(values), 1):
                raise ValueError("The V19 scenario and disturbance fractions must each sum to one.")
        if len(self.leg_noise_scales) != 4 or any(not 0 < value <= 1 for value in self.leg_noise_scales):
            raise ValueError("V19 leg noise needs a positive scale for each of its four controller states.")
        if not 0 < self.stop_surface_min_travel_m < math.inf:
            raise ValueError("V19 surface stops require a positive finite travel distance.")
        if not 0 < self.stop_spawn_plateau_width_m < min(self.scene.terrain.terrain_generator.size):
            raise ValueError("The V19 slope plateau must fit in its terrain tile.")
        c = self.commands.base_velocity
        if c.class_type is not StopTrainingCommand:
            return
        c.class_type = BalancedStopTrainingCommand
        self._install_stop_terrain()

    def _install_stop_terrain(self):
        from .stop_spawn import StopScenarioRootReset, StopSurfaceTerrainGeneratorCfg

        c = self.commands.base_velocity
        generator = self.scene.terrain.terrain_generator
        self.scene.terrain.terrain_generator = StopSurfaceTerrainGeneratorCfg(
            **{key: value for key, value in vars(generator).items() if key != "class_type"},
            spawn_wheel_xy=c.nominal_xy,
        )
        terrains = self.scene.terrain.terrain_generator.sub_terrains
        for name in ("slope", "slope_inv"):
            terrains[name] = replace(terrains[name], platform_width=self.stop_spawn_plateau_width_m)
        self.events.randomize_reset_base.func = StopScenarioRootReset


@configclass
class S10Stage1DriveV19PPORunnerCfg(S10Stage1DriveV18PPORunnerCfg):
    experiment_name = "s10_stage1_drive_v19"
    initial_v19_checkpoint: str | None = None

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "s10_locomotion.baseline_runner:PreparedStopPPO"
