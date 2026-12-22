"""Independent sensor-history PPO baseline; no V5–V16 environment inheritance."""

import math

from isaaclab.envs import mdp as lab_mdp
from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.managers import ActionTermCfg, CommandTermCfg, CurriculumTermCfg, EventTermCfg, SceneEntityCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass, replace
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

import s10_locomotion.tasks.locomotion.mdp as mdp
from s10_locomotion.assets.stage1_model import STAGE1_USD_PATH, nominal_joint_positions
from s10_locomotion.wheel_control import WHEEL_REFERENCE_RULES

from ..agents.rsl_rl_ppo_cfg import DeeproboticsS10RoughPPORunnerCfg
from ..base_env_cfg import S10BaseEnvCfg
from ..events import PhysicalInertiaRandomization, joint_pos_without_wheel, reset_stage1_joints
from . import rewards_v17 as reward
from .observations import amplitude_gait_observation, gait_duty_observation, gait_frequency_observation
from .sensor_control import (
    RelativeWheelAction,
    SensorControlCommand,
    distance_terrain_levels,
    wheel_mapping,
    wheel_reference_error,
)
from .terrains import STAGE1_TERRAINS


@configclass
class SensorControlCommandCfg(CommandTermCfg):
    class_type: type = SensorControlCommand
    asset_name: str = "robot"
    resampling_time_range: tuple = (4.0, 8.0)
    debug_vis: bool = False
    walking: bool = False
    controller_variant: str = "C"
    transition_rule: str = "posture_no_wheel_exit"
    ranges: UniformVelocityCommandCfg.Ranges = UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-1.5, 1.5),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(-1.0, 1.0),
        heading=None,
    )
    command_allocation: tuple = (0.20, 0.50, 0.00, 0.15, 0.15)
    keyboard_ranges: tuple = ((-0.3, 0.3), (0.0, 0.0), (-0.3, 0.3))
    reference_delay_s: float = 0.005
    stop_profile: dict = {
        "entry_wheel_speed": 0.25,
        "entry_leg_speed": 0.5,
        "entry_gyro_xy": 0.10,
        "entry_gyro_z": 0.05,
        "entry_tilt": math.radians(20),
        "entry_dwell_s": 0.20,
        "exit_tilt": math.radians(30),
        "exit_gyro": 0.5,
        "exit_wheel_speed": 1.0,
        "exit_displacement": 0.5,
        "exit_dwell_s": (0.04, 0.06, 0.06),
    }
    nominal_xy: tuple = ((0.2277, 0.181191), (0.2277, -0.181191), (-0.2277, 0.181191), (-0.2277, -0.181191))
    gait_scheduler: dict = {
        "frequency_range": (2.0, 3.0),
        "preferred_frequency": (2.0, 2.5),
        "duty_range": (0.55, 0.70),
        "preferred_duty": (0.65, 0.55),
        "speed_range": (0.30, 1.0),
        "half_travel_m": (0.12, 0.05),
        "minimum_swing_s": 0.14,
        "duty_candidates": 61,
    }
    frequency_filter_s: float = 0.20
    gait_transition_time: float = 0.30
    confirmed_rest_time: float = 0.50
    foot_clearance: float = 0.05


@configclass
class RelativeWheelActionCfg(ActionTermCfg):
    class_type: type = RelativeWheelAction
    asset_name: str = "robot"
    joint_names: list = [f"{leg}_wheel_joint" for leg in ("fl", "fr", "hl", "hr")]
    controller_variant: str = "C"
    position_scale: float = 0.20
    velocity_scale: float = 5.0


@configclass
class BaselineCurriculumCfg:
    terrain_levels = CurriculumTermCfg(func=distance_terrain_levels)


@configclass
class BaselineRewardsCfg:
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=5.0,
        params={"std": math.sqrt(0.15), "command_name": "base_velocity"},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=3.0,
        params={"std": math.sqrt(0.25), "command_name": "base_velocity"},
    )
    lin_vel_z_l2 = RewTerm(func=lab_mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=lab_mdp.ang_vel_xy_l2, weight=-0.05)
    joint_torques_l2 = RewTerm(
        func=lab_mdp.joint_torques_l2,
        weight=-2e-5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*(hipx|hipy|knee)_joint")},
    )
    joint_acc_l2 = RewTerm(
        func=lab_mdp.joint_acc_l2,
        weight=-2e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*(hipx|hipy|knee)_joint")},
    )
    action_rate_l2 = RewTerm(func=lab_mdp.action_rate_l2, weight=-0.025)
    undesired_contacts = RewTerm(
        func=lab_mdp.undesired_contacts,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="^(?!.*wheel).*$"), "threshold": 1.0},
    )
    joint_pos_limits = RewTerm(
        func=lab_mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*(hipx|hipy|knee)_joint")},
    )
    posture = RewTerm(
        func=reward.posture,
        weight=-1.0,
        params={"moving_weight": 0.20, "stopped_weight": 1.5, "hipx_weight": 4.0, "settle_s": 1.0},
    )
    height = RewTerm(func=reward.height, weight=-0.5, params={"target": 0.40, "tolerance": 0.03, "scale": 0.03})
    orientation = RewTerm(
        func=reward.orientation,
        weight=-0.5,
        params={"tolerance": (math.radians(5), math.radians(15)), "scale": math.radians(10)},
    )
    drive_contact = RewTerm(func=reward.contact, weight=0.5)
    trot_contact = None
    swing_clearance = None
    swing_shortfall = None
    contact_motion = None
    passive_wheel = None


@configclass
class S10Stage1DriveV17EnvCfg(S10BaseEnvCfg):
    stage1_revision: int = 17
    controller_variant: str = "C"
    observations_history_length: int = 5
    rewards: BaselineRewardsCfg = BaselineRewardsCfg()
    curriculum: BaselineCurriculumCfg = BaselineCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 20.0
        for sensor in (self.scene.height_scanner, self.scene.height_scanner_base):
            sensor.global_world_only = True
        self.scene.terrain.terrain_generator = replace(STAGE1_TERRAINS)
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.robot.spawn = replace(
            self.scene.robot.spawn,
            usd_path=str(STAGE1_USD_PATH),
            articulation_props=[
                PhysxArticulationCfg(
                    enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=1
                ),
                NewtonArticulationCfg(self_collision_enabled=True),
            ],
        )
        self.scene.robot.init_state = replace(
            self.scene.robot.init_state, pos=(0.0, 0.0, 0.43), joint_pos=nominal_joint_positions()
        )
        self.commands.base_velocity = SensorControlCommandCfg()
        self.actions.joint_vel = None
        self.actions.wheel = RelativeWheelActionCfg()
        wheel = self.scene.robot.actuators["wheel"]
        wheel.stiffness, wheel.damping = 10.0, 0.25
        # Reference measurement delay is separate from target-delivery delay.
        wheel.min_delay = wheel.max_delay = 0
        wheel.PD_random_range = wheel.motor_strength = (1.0, 1.0)
        wheel.pos_bias_range = (0.0, 0.0)
        # Keep the original motor torque-speed randomization and leg actuator.
        # Body DR is fixed, independent of command/terrain proficiency.
        self.events.randomize_actuator_gains.params["asset_cfg"].joint_names = self.leg_joint_names
        from ..events import SynchronizedActuatorGains

        self.events.randomize_actuator_gains.func = SynchronizedActuatorGains
        self.events.randomize_rigid_body_inertia.func = PhysicalInertiaRandomization
        self.events.randomize_rigid_body_inertia.params.pop("operation", None)
        self.events.randomize_apply_external_force_torque = None
        self.events.randomize_push_robot = EventTermCfg(
            func=lab_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(10.0, 15.0),
            params={"velocity_range": {"x": (-0.2, 0.2), "y": (-0.2, 0.2)}},
        )
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.25, 0.25),
                "y": (-0.25, 0.25),
                "roll": (-math.radians(3), math.radians(3)),
                "pitch": (-math.radians(3), math.radians(3)),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {key: (0.0, 0.0) for key in ("x", "y", "z", "roll", "pitch", "yaw")},
        }
        self.events.randomize_reset_joints.func = reset_stage1_joints
        self.events.randomize_reset_joints.params = {
            "position_range": (-0.03, 0.03),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=self.leg_joint_names),
            "wheel_cfg": SceneEntityCfg("robot", joint_names=self.wheel_joint_names),
        }
        self.terminations.illegal_contact = DoneTerm(
            func=lab_mdp.illegal_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[self.base_link_name]), "threshold": 1.0},
        )
        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos.func = joint_pos_without_wheel
            group.joint_pos.params["asset_cfg"].joint_names = self.joint_names
            group.joint_pos.params["asset_cfg"].preserve_order = True
            group.joint_vel.params["asset_cfg"].joint_names = self.joint_names
            group.joint_vel.params["asset_cfg"].preserve_order = True
            group.wheel_mapping = ObsTerm(func=wheel_mapping)
            group.wheel_reference_error = ObsTerm(func=wheel_reference_error)
        self.observations.policy.history_length = self.observations_history_length
        self.observations.policy.flatten_history_dim = True
        self.observations.policy.history_order = "time"
        # Critic observes one current privileged frame; height rays are not stacked.
        self.observations.critic.history_length = 0
        self.observations.critic.base_ang_vel.scale = 0.25
        self.observations.critic.joint_vel.scale = 0.05

    def validate_control_contract(self):
        if self.commands.base_velocity.transition_rule not in WHEEL_REFERENCE_RULES:
            raise ValueError("Unknown wheel Holding/Recovery transition rule.")
        if self.controller_variant not in ("A", "B", "C"):
            raise ValueError("controller_variant must be A, B, or C")
        if self.observations_history_length != 5:
            raise ValueError("V17 baseline requires five sensor frames.")
        # Called after Hydra overrides and before creating a simulator.
        self.commands.base_velocity.controller_variant = self.controller_variant
        self.actions.wheel.controller_variant = self.controller_variant

    def validate_config(self):
        self.validate_control_contract()
        c = self.commands.base_velocity
        policy = self.observations.policy
        if (
            policy.history_length != 5
            or policy.history_order != "time"
            or not policy.flatten_history_dim
            or policy.base_lin_vel is not None
            or policy.height_scan is not None
        ):
            raise ValueError(
                "V17 actor requires five time-ordered sensor frames, without body velocity or height rays."
            )
        if self.actions.joint_vel is not None:
            raise ValueError("V17 must not combine the old wheel velocity action with the new wheel action.")
        if (
            len(c.command_allocation) != 5
            or min(c.command_allocation) < 0
            or not math.isclose(sum(c.command_allocation), 1)
        ):
            raise ValueError("Five non-negative command allocation fractions must sum to one.")
        delay_steps = c.reference_delay_s / self.sim.dt
        if delay_steps < 1 or not math.isclose(delay_steps, round(delay_steps), abs_tol=1e-6):
            raise ValueError("Encoder reference delay must be an integer number of physics steps.")
        if not math.isclose(self.sim.dt * self.decimation, 0.02, abs_tol=1e-8):
            raise ValueError("V17 sensor-history policy interval must remain 20ms.")
        if self.sim.use_newton_actuators:
            raise ValueError("V17 requires external actuator updates at every physics step.")
        wheel = self.scene.robot.actuators["wheel"]
        if (
            not all(math.isfinite(x) for x in (wheel.stiffness, wheel.damping, self.actions.wheel.position_scale))
            or wheel.stiffness <= 0
            or wheel.damping < 0
            or self.actions.wheel.position_scale <= 0
        ):
            raise ValueError("Positive wheel stiffness/action scale and non-negative damping are required.")
        if wheel.min_delay != 0 or wheel.max_delay != 0 or wheel.pos_bias_range != (0.0, 0.0):
            raise ValueError("V17 initial comparison requires zero wheel target delay and encoder bias.")
        if wheel.PD_random_range != (1.0, 1.0) or wheel.motor_strength != (1.0, 1.0):
            raise ValueError("V17 initial comparison uses fixed wheel gains/strength.")
        stop = c.stop_profile
        scalars = [value for key, value in stop.items() if key != "exit_dwell_s"]
        dwells = stop["exit_dwell_s"]
        if (
            len(dwells) != 3
            or not all(math.isfinite(x) and x > 0 for x in (*scalars, *dwells))
            or stop["entry_tilt"] >= stop["exit_tilt"]
            or stop["entry_wheel_speed"] >= stop["exit_wheel_speed"]
        ):
            raise ValueError("Stop guards require positive finite thresholds/dwells and separate entry/exit bounds.")
        p = c.gait_scheduler
        if (
            not 0.5 < p["duty_range"][0] < p["duty_range"][1] < 1
            or not 0 < p["frequency_range"][0] < p["frequency_range"][1]
            or p["minimum_swing_s"] <= 0
            or p["duty_candidates"] < 2
            or c.frequency_filter_s <= 0
            or c.gait_transition_time <= 0
            or c.confirmed_rest_time <= 0
            or self.rewards.posture.params["settle_s"] <= 0
        ):
            raise ValueError("Invalid gait/duration bounds.")


@configclass
class S10Stage1WalkV17EnvCfg(S10Stage1DriveV17EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        command = self.commands.base_velocity
        command.walking = True
        command.keyboard_ranges = ((-0.3, 0.3), (-0.1, 0.1), (-0.3, 0.3))
        command.ranges = replace(command.ranges, lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.25, 0.25), ang_vel_z=(-0.8, 0.8))
        command.command_allocation = (0.20, 0.35, 0.15, 0.15, 0.15)
        for group in (self.observations.policy, self.observations.critic):
            group.gait_phase = ObsTerm(func=amplitude_gait_observation)
            group.gait_frequency = ObsTerm(func=gait_frequency_observation)
            group.gait_duty = ObsTerm(func=gait_duty_observation)
        self.rewards.posture.params["moving_weight"] = 0.03
        self.rewards.drive_contact = None
        self.rewards.trot_contact = RewTerm(func=reward.trot_contact, weight=3.0)
        self.rewards.swing_clearance = RewTerm(func=reward.swing_clearance, weight=-1.0, params={"scale": 0.025})
        self.rewards.swing_shortfall = RewTerm(
            func=reward.swing_shortfall, weight=-0.75, params={"tolerance": 0.005, "scale": 0.015}
        )
        self.rewards.contact_motion = RewTerm(func=reward.contact_motion, weight=-0.5, params={"scale": 0.10})
        self.rewards.passive_wheel = RewTerm(func=reward.passive_wheel, weight=-0.5, params={"scale": 0.05})


@configclass
class S10Stage1DriveV17PPORunnerCfg(DeeproboticsS10RoughPPORunnerCfg):
    max_iterations = 5000
    init_at_random_ep_len = False
    experiment_name = "s10_stage1_drive_v17"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry_cfg = None


@configclass
class S10Stage1WalkV17PPORunnerCfg(S10Stage1DriveV17PPORunnerCfg):
    experiment_name = "s10_stage1_walk_v17"
