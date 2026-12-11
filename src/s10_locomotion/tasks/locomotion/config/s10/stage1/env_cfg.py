"""1단계 v5 주행·보행 독립 task."""

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass, replace
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

import s10_locomotion.tasks.locomotion.mdp as mdp
from s10_locomotion.assets.stage1_model import STAGE1_USD_PATH, nominal_joint_positions

from ..agents.rsl_rl_ppo_cfg import DeeproboticsS10RoughPPORunnerCfg
from ..base_env_cfg import S10BaseEnvCfg
from ..events import (
    PhysicalInertiaRandomization,
    SynchronizedActuatorGains,
    joint_pos_without_wheel,
    reset_stage1_joints,
)
from .commands import Stage1VelocityCommandCfg, curriculum_push, gait_observation, stage1_curriculum
from .rewards import (
    Stage1RewardsCfg,
    swing_clearance,
    swing_height_shortfall,
    trot_contact,
    walk_track_linear_velocity,
    walk_track_yaw_velocity,
    walking_contact_motion,
)
from .terrains import STAGE1_TERRAINS


@configclass
class Stage1CurriculumCfg:
    # 지형·속도 통계를 reset 이전에 한 번에 읽습니다.
    forward_speed = CurrTerm(func=stage1_curriculum)


@configclass
class S10Stage1DriveEnvCfg(S10BaseEnvCfg):
    stage1_revision: int = 5
    rewards: Stage1RewardsCfg = Stage1RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 30.0
        # Newton은 mesh_prim_paths만으로 자기 로봇을 제외하지 않습니다.
        # 학습용 지면 높이는 모든 환경이 공유하는 지형에서만 측정합니다.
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
            self.scene.robot.init_state,
            pos=(0.0, 0.0, 0.43),
            joint_pos=nominal_joint_positions(),
        )
        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos.func = joint_pos_without_wheel
        self.commands.base_velocity = Stage1VelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(10.0, 10.0),
            heading_command=False,
            rel_heading_envs=0.0,
            rel_standing_envs=0.0,
            debug_vis=False,
            advanced_curriculum=True,
            improved_control=True,
            ranges=Stage1VelocityCommandCfg.Ranges(
                lin_vel_x=(-1.5, 1.5),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-1.0, 1.0),
                heading=None,
            ),
        )
        self.curriculum = Stage1CurriculumCfg()
        self.rewards = Stage1RewardsCfg()
        self.rewards.mirror_posture.params["turning_weight"] = 0.25
        self.rewards.mirror_posture.weight = -0.1
        self.rewards.posture.params.update(moving_weight=0.20, stopped_weight=2.0, hipx_weight=6.0)
        self.rewards.quiet_legs.weight = -0.05
        self.rewards.posture_excess.weight = -0.5
        self.rewards.track_ang_vel_z_exp.weight = 4.0
        self.rewards.stop_motion.weight = -3.0
        self.rewards.wheel_rotation.weight = -0.75
        self.rewards.wheel_rotation.params["velocity_scale"] = 0.02 / 0.081
        self.rewards.standing_quality.weight = 2.0
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.25, 0.25),
                "y": (-0.25, 0.25),
                "roll": (-math.radians(3), math.radians(3)),
                "pitch": (-math.radians(3), math.radians(3)),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {axis: (0.0, 0.0) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
        }
        self.events.randomize_reset_joints.func = reset_stage1_joints
        self.events.randomize_reset_joints.params = {
            "position_range": (-0.03, 0.03),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=self.leg_joint_names),
            "wheel_cfg": SceneEntityCfg("robot", joint_names=self.wheel_joint_names),
        }
        self.events.randomize_actuator_gains.func = SynchronizedActuatorGains
        self.events.randomize_rigid_body_inertia.func = PhysicalInertiaRandomization
        self.events.randomize_rigid_body_inertia.params.pop("operation")
        self.events.randomize_apply_external_force_torque = None
        self.events.randomize_push_robot = EventTerm(
            func=curriculum_push,
            mode="interval",
            interval_range_s=(10.0, 15.0),
            params={"max_delta": 0.20},
        )
        self.terminations.illegal_contact = DoneTerm(
            func=mdp.illegal_contact,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=[self.base_link_name]), "threshold": 1.0},
        )


@configclass
class S10Stage1WalkEnvCfg(S10Stage1DriveEnvCfg):
    stage1_revision: int = 5

    def __post_init__(self):
        super().__post_init__()
        command = self.commands.base_velocity
        command.walking = True
        command.initial_ranges = ((-0.3, 0.3), (-0.1, 0.1), (-0.3, 0.3))
        command.ranges.lin_vel_x = (-0.8, 0.8)
        command.ranges.lin_vel_y = (-0.25, 0.25)
        command.ranges.ang_vel_z = (-0.8, 0.8)
        # 2Hz 고정 trot의 시계만 제공합니다. 관절 궤적을 재생하지 않습니다.
        self.observations.policy.gait_phase = ObsTerm(func=gait_observation)
        self.observations.critic.gait_phase = ObsTerm(func=gait_observation)
        self.rewards.posture.params["moving_weight"] = 0.03
        self.rewards.wheel_rotation.params["only_stopped"] = False
        self.rewards.wheel_rotation.params.update(
            contact_only=True, velocity_scale=0.05 / 0.081, stopped_velocity_scale=0.02 / 0.081
        )
        self.rewards.track_lin_vel_xy_exp.func = walk_track_linear_velocity
        self.rewards.track_ang_vel_z_exp.func = walk_track_yaw_velocity
        self.rewards.drive_contact = None
        self.rewards.quiet_legs = None
        self.rewards.posture_excess = None
        self.rewards.mirror_posture.params["only_stopped"] = True
        self.rewards.trot_contact = RewTerm(func=trot_contact, weight=3.0)
        self.rewards.swing_clearance = RewTerm(func=swing_clearance, weight=-1.0)
        self.rewards.swing_height_shortfall = RewTerm(func=swing_height_shortfall, weight=-0.75)
        self.rewards.walking_contact_motion = RewTerm(func=walking_contact_motion, weight=-0.5)


@configclass
class S10Stage1DrivePPORunnerCfg(DeeproboticsS10RoughPPORunnerCfg):
    max_iterations = 5000
    experiment_name = "s10_stage1_drive_v5"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=False,
            data_augmentation_func="s10_locomotion.tasks.locomotion.config.s10.stage1.symmetry:augment",
        )


@configclass
class S10Stage1WalkPPORunnerCfg(S10Stage1DrivePPORunnerCfg):
    experiment_name = "s10_stage1_walk_v5"
