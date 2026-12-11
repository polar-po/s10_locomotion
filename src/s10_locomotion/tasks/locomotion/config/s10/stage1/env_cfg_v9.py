"""Stage1 v9: 기초 경험 보장·성능 기반 승급·지형 적응 정지.

설정과 보상 연결/가중치는 이 파일에서 관리합니다. v5~v8은 유지합니다.
교사 PPO → 10프레임 속도 추정기를 사용하는 학생 모방학습 구조는 유지합니다.
"""

import math

from isaaclab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from .curriculum import CapabilityVelocityCommand, capability_curriculum
from .env_cfg_v8 import (
    S10Stage1DriveV8StudentRunnerCfg,
    S10Stage1DriveV8TeacherEnvCfg,
    S10Stage1DriveV8TeacherPPORunnerCfg,
    S10Stage1WalkV8TeacherEnvCfg,
    TaskVelocityCommandCfg,
)
from .events import PyramidSupportReset, ScheduledActuatorRandomization, capability_push
from .rewards_v9 import (
    alive,
    bounded_stop_motion,
    compliant_orientation,
    compliant_posture,
    height_comfort,
    standing_support,
    support_recovery,
    track_linear_velocity,
    track_yaw_velocity,
    wheel_motion_cost,
)


@configclass
class CapabilityVelocityCommandCfg(TaskVelocityCommandCfg):
    class_type: type = CapabilityVelocityCommand
    start_time_range: tuple = (0.6, 1.2)
    first_hold_range: tuple = (2.5, 3.5)
    middle_hold_range: tuple = (1.0, 1.5)
    motion_end_s: float = 8.0
    score_settle_s: float = 0.8
    transition_probability: float = 0.5
    support_tilt_rad: float = math.radians(25)
    support_joint_speed: float = 1.0
    quiet_linear_speed: float = 0.02
    quiet_yaw_speed: float = 0.05
    support_linear_speed: float = 0.15
    support_yaw_speed: float = 0.10
    exposure_height: float = 0.002
    gait_quality_threshold: float = 0.5
    walk_wheel_speed: float = 0.05
    capability: dict = {
        "stages": 4,
        "terrain_levels": (0, 2, 4, 6, 9),
        "initial_terrain_weights": (0.60, 0.25, 0.075, 0.075),
        "final_terrain_weights": (0.40, 0.25, 0.175, 0.175),
        "minimum_episodes": 128,
        "tracking": 0.80,
        "survival": 0.95,
        "gait": 0.75,
        "exposure": 0.50,
        "retreat_survival": 0.80,
        "retreat_tracking": 0.50,
        "retreat_windows": 2,
    }


def configure_environment(cfg):
    previous = cfg.commands.base_velocity
    # v8 공통 필드를 이어받고 새로운 v9 설정은 위 클래스에서 지정합니다.
    command = CapabilityVelocityCommandCfg(
        **{key: value for key, value in vars(previous).items() if key != "class_type"}
    )
    command.initial_progress = command.initial_yaw_progress = 0.0
    cfg.commands.base_velocity = command
    # 평지는 별도 열에 있습니다. 경사 최저 행도 높이 차가 있는 완경사를 제공합니다.
    for name in ("slope", "slope_inv"):
        cfg.scene.terrain.terrain_generator.sub_terrains[name].slope_range = (
            math.tan(math.radians(1)),
            math.tan(math.radians(15)),
        )
    cfg.curriculum.forward_speed = CurriculumTermCfg(func=capability_curriculum)
    cfg.events.randomize_reset_base.func = PyramidSupportReset
    cfg.events.randomize_reset_base.params.update(
        slope_start_probability=0.5, slope_offset_fraction=0.25, support_extent=0.5, clearance_margin=0.02
    )
    cfg.events.randomize_push_robot = EventTermCfg(
        func=capability_push,
        mode="interval",
        interval_range_s=(2.0, 4.0),
        params={"initial_delta": 0.02, "final_delta": 0.20},
    )
    # startup 물성은 좁게 유지하고, 모터/지연/외란은 실제 숙달도에 따라 확대합니다.
    cfg.events.randomize_rigid_body_material.params.update(
        static_friction_range=(0.6, 1.0), dynamic_friction_range=(0.6, 1.0), restitution_range=(0.0, 0.05)
    )
    cfg.events.randomize_rigid_body_mass.params["mass_distribution_params"] = (0.95, 1.05)
    cfg.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-0.5, 0.5)
    cfg.events.randomize_rigid_body_inertia.params["inertia_distribution_params"] = (0.95, 1.05)
    cfg.events.randomize_com_positions.params["com_range"] = {
        "x": (-0.01, 0.01),
        "y": (-0.01, 0.01),
        "z": (-0.005, 0.005),
    }
    cfg.events.randomize_actuator_gains = EventTermCfg(
        func=ScheduledActuatorRandomization,
        mode="reset",
        params={
            "initial_pd": (0.95, 1.05),
            "final_pd": (0.85, 1.15),
            "initial_strength": (0.95, 1.05),
            "final_strength": (0.8, 1.1),
            "initial_bias": (-0.01, 0.01),
            "final_bias": (-0.04, 0.04),
            "initial_delay": {"joint": 1, "wheel": 1},
            "final_delay": {"joint": 5, "wheel": 3},
            "initial_t_n_vel": (0.35, 0.35),
            "final_t_n_vel": (0.2, 0.5),
        },
    )
    # nominal PD·모터 제한은 유지하고 랜덤화를 reset 이벤트로 통합합니다.
    for actuator in cfg.scene.robot.actuators.values():
        actuator.motor_strength = actuator.PD_random_range = (1.0, 1.0)
        actuator.pos_bias_range = (0.0, 0.0)
        actuator.t_n_vel_range = (0.35, 0.35)
        # 지연 버퍼 용량은 유지하고 실제 지연은 reset 이벤트에서 지정합니다.
        actuator.min_delay = 0

    cfg.rewards.alive = RewardTermCfg(func=alive, weight=1.0)
    cfg.rewards.track_lin_vel_xy_exp.func = track_linear_velocity
    cfg.rewards.track_lin_vel_xy_exp.weight = 5.0
    cfg.rewards.track_lin_vel_xy_exp.params = {"command_name": "base_velocity", "std": 0.25}
    cfg.rewards.track_ang_vel_z_exp.func = track_yaw_velocity
    cfg.rewards.track_ang_vel_z_exp.weight = 4.0
    cfg.rewards.track_ang_vel_z_exp.params = {"command_name": "base_velocity", "std": 0.50}
    cfg.rewards.posture.func = compliant_posture
    cfg.rewards.posture.params = dict(
        moving_hip=0.4 if command.walking else 0.5,
        moving_leg=0.03 if command.walking else 0.10,
        stopped_hip=0.5,
        stopped_leg=0.10,
        deadband=0.10,
    )
    cfg.rewards.stop_motion.func = bounded_stop_motion
    cfg.rewards.stop_motion.weight = -1.0
    cfg.rewards.stop_motion.params = {"linear_scale": 0.10, "yaw_scale": 0.15}
    cfg.rewards.standing_quality.func = standing_support
    cfg.rewards.standing_quality.weight = 2.0
    cfg.rewards.standing_quality.params = {"joint_speed_scale": 1.0}
    cfg.rewards.standing_contact.func = support_recovery
    cfg.rewards.standing_contact.weight = -2.0
    cfg.rewards.standing_contact.params = {"clearance_scale": 0.05}
    cfg.rewards.orientation_band.func = compliant_orientation
    cfg.rewards.orientation_band.params = {"tolerance_rad": math.radians(12), "scale_rad": math.radians(15)}
    cfg.rewards.standing_level = cfg.rewards.standing_posture = cfg.rewards.mirror_posture = None
    cfg.rewards.height_band.func = height_comfort
    cfg.rewards.height_band.params = {"target": 0.40, "tolerance": 0.06, "scale": 0.08}
    cfg.rewards.support_width.weight = -0.1
    cfg.rewards.support_width.params = {"tolerance": 0.08, "scale": 0.10}
    cfg.rewards.wheel_rotation.func = wheel_motion_cost
    cfg.rewards.wheel_rotation.params = {
        "only_stopped": not command.walking,
        "contact_only": command.walking,
        "moving_scale": 0.05,
        "stopped_scale": 0.08,
    }
    cfg.rewards.wheel_rotation.weight = -0.75 if command.walking else -0.5
    # Go1W IROS 2025 Table II를 참고해 바퀴 가속도 규제를 다리와 구분합니다.
    cfg.rewards.joint_acc_wheel_l2.weight = -2.5e-9


@configclass
class S10Stage1DriveV9TeacherEnvCfg(S10Stage1DriveV8TeacherEnvCfg):
    stage1_revision: int = 9

    def __post_init__(self):
        super().__post_init__()
        configure_environment(self)


@configclass
class S10Stage1WalkV9TeacherEnvCfg(S10Stage1WalkV8TeacherEnvCfg):
    stage1_revision: int = 9

    def __post_init__(self):
        super().__post_init__()
        configure_environment(self)


@configclass
class S10Stage1DriveV9StudentEnvCfg(S10Stage1DriveV9TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1WalkV9StudentEnvCfg(S10Stage1WalkV9TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class JointGroupGaussianCfg(RslRlMLPModelCfg.GaussianDistributionCfg):
    class_name: str = "s10_locomotion.teacher_student:JointGroupGaussianDistribution"
    init_std: float = 0.5
    wheel_init_std: float = 1.0
    std_type: str = "log"


@configclass
class S10Stage1DriveV9TeacherPPORunnerCfg(S10Stage1DriveV8TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_drive_v9_teacher"

    def __post_init__(self):
        super().__post_init__()
        self.actor.distribution_cfg = JointGroupGaussianCfg()


@configclass
class S10Stage1WalkV9TeacherPPORunnerCfg(S10Stage1DriveV9TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_walk_v9_teacher"


@configclass
class S10Stage1DriveV9StudentRunnerCfg(S10Stage1DriveV8StudentRunnerCfg):
    experiment_name: str = "s10_stage1_drive_v9_student"


@configclass
class S10Stage1WalkV9StudentRunnerCfg(S10Stage1DriveV9StudentRunnerCfg):
    experiment_name: str = "s10_stage1_walk_v9_student"
