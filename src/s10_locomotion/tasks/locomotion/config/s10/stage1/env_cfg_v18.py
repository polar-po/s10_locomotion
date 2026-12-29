"""Drive PPO trained with wheel holding and deliberate stop/restart sequences."""

import math

from isaaclab.utils import configclass

from .env_cfg_v17 import (
    RelativeWheelActionCfg,
    S10Stage1DriveV17EnvCfg,
    S10Stage1DriveV17PPORunnerCfg,
    SensorControlCommandCfg,
)
from .sensor_control import HoldingWheelAction, StopSequenceCommand


@configclass
class StopSequenceCommandCfg(SensorControlCommandCfg):
    class_type: type = StopSequenceCommand
    stop_resampling_time_range: tuple = (5.0, 9.0)


@configclass
class HoldingWheelActionCfg(RelativeWheelActionCfg):
    class_type: type = HoldingWheelAction
    holding_blend_s: float = 0.15


@configclass
class S10Stage1DriveV18EnvCfg(S10Stage1DriveV17EnvCfg):
    stage1_revision: int = 18
    posture_diagnostics: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity = StopSequenceCommandCfg()
        self.actions.wheel = HoldingWheelActionCfg()
        self.events.randomize_push_robot = None

    def validate_config(self):
        super().validate_config()
        command = self.commands.base_velocity
        initial_stop, longitudinal, lateral, yaw, combined = command.command_allocation
        walk = self.stage1_revision in (25, 26, 27, 28) and command.walking
        if initial_stop >= 1.0 or (not walk and (lateral != 0 or any(command.ranges.lin_vel_y) or command.walking)):
            raise ValueError("V18 Drive stop sequences require a mixture of forward/backward and/or yaw commands.")
        for weight, (low, high), deadband in (
            (longitudinal + combined, command.ranges.lin_vel_x, 0.05),
            (yaw + combined, command.ranges.ang_vel_z, 0.10),
        ):
            valid_range = math.isfinite(low) and math.isfinite(high) and low < high
            if weight and not (valid_range and (low < -deadband or high > deadband)):
                raise ValueError("Every sampled movement axis needs a finite range outside its stop deadband.")
        for low, high in (command.stop_resampling_time_range, command.resampling_time_range):
            if not (0.0 < low <= high and math.isfinite(high)):
                raise ValueError("Command durations require finite positive bounds.")

    def validate_control_contract(self):
        super().validate_control_contract()
        if self.controller_variant != "C":
            raise ValueError("V18 wheel Holding uses the variant C position action.")
        blend_s = self.actions.wheel.holding_blend_s
        if not math.isfinite(blend_s) or blend_s <= 0.0:
            raise ValueError("V18 wheel Holding blend duration must be finite and positive.")


@configclass
class S10Stage1DriveV18PPORunnerCfg(S10Stage1DriveV17PPORunnerCfg):
    experiment_name = "s10_stage1_drive_v18"
