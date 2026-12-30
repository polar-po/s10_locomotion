"""One sensor policy for V26 Drive, V28 Walk and their bidirectional transitions."""

import math

import torch

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass, replace

from ..stage1.env_cfg_v28 import S10Stage1WalkV28EnvCfg, S10Stage1WalkV28PPORunnerCfg
from ..stage1.stop_spawn import StopSurfaceTerrainGeneratorCfg
from . import rewards_v1
from .commands import UnifiedCommand
from .curriculum import mode_terrain_levels


def locomotion_mode(env):
    walk = env.command_manager.get_term("base_velocity").walk_requested
    return torch.stack((~walk, walk), dim=1).float()


def gait_amplitude(env):
    return env.command_manager.get_term("base_velocity").gait_amplitude[:, None]


def gait_frequency(env):
    term = env.command_manager.get_term("base_velocity")
    return torch.where(term.gait_amplitude > 0, term.gait_frequency, 0.0)[:, None]


def gait_duty(env):
    term = env.command_manager.get_term("base_velocity")
    return torch.where(term.gait_amplitude > 0, term.gait_duty, 0.0)[:, None]


@configclass
class S10Stage2V1EnvCfg(S10Stage1WalkV28EnvCfg):
    stage1_revision: int = 28
    stage2_revision: int = 1
    turn_mirror_factor: float = 3.0
    mode_schedule: tuple[int, int, int] = (500, 1500, 3000)
    mode_fractions: tuple[float, ...] = (0.35, 0.35, 0.125, 0.125, 0.05)

    def __post_init__(self):
        super().__post_init__()
        c = self.commands.base_velocity
        c.class_type = UnifiedCommand
        # The command term enforces the smaller per-mode limits.
        c.keyboard_ranges = ((-1.5, 1.5), (-0.25, 0.25), (-1.0, 1.0))
        c.ranges = replace(
            c.ranges, lin_vel_x=c.keyboard_ranges[0], lin_vel_y=c.keyboard_ranges[1], ang_vel_z=c.keyboard_ranges[2]
        )
        self.curriculum.terrain_levels.func = mode_terrain_levels
        for group in (self.observations.policy, self.observations.critic):
            # The phase pair already fades with the applied amplitude. Mask
            # the remaining clock inputs without zeroing the internal frequency.
            group.gait_frequency.func = gait_frequency
            group.gait_duty.func = gait_duty
            group.locomotion_mode = ObsTerm(func=locomotion_mode)
            group.gait_amplitude = ObsTerm(func=gait_amplitude)

        r = self.rewards
        r.track_lin_vel_xy_exp.func = rewards_v1.track_linear
        r.orientation.func = rewards_v1.orientation
        r.posture.func = rewards_v1.posture
        r.posture.params.update(drive_moving_weight=0.20)
        r.drive_contact = RewTerm(func=rewards_v1.drive_contact, weight=0.5)
        r.turning_support.func = rewards_v1.turning_support
        r.turning_support.weight = -0.15
        r.turning_support.params.update(fourth_weight=0.20)
        r.turn_geometry.func = rewards_v1.geometry
        r.turn_geometry.params.update(span_buffer_m=0.01, width_weight=0.15, forward_relief_m=0.0)

    def configure_training_mix(self):
        super().configure_training_mix()
        # UnifiedCommand already includes V19's balanced sampler. Install the
        # matching terrain once, leaving playback command sources untouched.
        c = self.commands.base_velocity
        if c.class_type is UnifiedCommand and not isinstance(
            self.scene.terrain.terrain_generator, StopSurfaceTerrainGeneratorCfg
        ):
            self._install_stop_terrain()

    def _valid_gait_support(self):
        r = self.rewards
        return (
            r.drive_contact is not None
            and r.drive_contact.func is rewards_v1.drive_contact
            and 0 < r.drive_contact.weight < math.inf
            and r.turning_support.func is rewards_v1.turning_support
            and r.turning_support.weight < 0
            and 0 < r.turning_support.params["fourth_weight"] < 1
        )

    def _valid_posture_reward(self):
        r = self.rewards.posture
        return r.func is rewards_v1.posture and 0 < r.params["drive_moving_weight"] < math.inf

    def _expected_stage2_revision(self):
        return 1

    def validate_control_contract(self):
        super().validate_control_contract()
        expected = self._expected_stage2_revision()
        if self.stage2_revision != expected:
            raise ValueError(f"Stage2V{expected} requires stage2_revision={expected}.")
        for group in (self.observations.policy, self.observations.critic):
            if (
                group.gait_frequency.func is not gait_frequency
                or group.gait_duty.func is not gait_duty
                or group.locomotion_mode.func is not locomotion_mode
                or group.gait_amplitude.func is not gait_amplitude
            ):
                raise ValueError("Stage2V1 requires both requested mode and applied gait observations.")

    def validate_config(self):
        super().validate_config()
        schedule = self.mode_schedule
        if (
            len(schedule) != 3
            or not all(type(value) is int for value in schedule)
            or not 0 <= schedule[0] < schedule[1] < schedule[2]
        ):
            raise ValueError("Stage2V1 mode_schedule needs three increasing nonnegative iterations.")
        if (
            len(self.mode_fractions) != 5
            or not all(0 <= value <= 1 for value in self.mode_fractions)
            or sum(self.mode_fractions[:2]) <= 0
            or not math.isclose(sum(self.mode_fractions), 1.0)
        ):
            raise ValueError("Stage2V1 mode_fractions requires a single-mode share and five fractions summing to one.")
        r = self.rewards
        g = r.turn_geometry.params
        if (
            r.track_lin_vel_xy_exp.func is not rewards_v1.track_linear
            or r.orientation.func is not rewards_v1.orientation
            or r.turn_geometry.func is not rewards_v1.geometry
            or not 0.0 <= g["forward_relief_m"] <= g["span_buffer_m"]
        ):
            raise ValueError("Invalid Stage2V1 tracking, orientation or geometry reward.")


@configclass
class S10Stage2V1PPORunnerCfg(S10Stage1WalkV28PPORunnerCfg):
    experiment_name = "s10_stage2_v1_unified"
