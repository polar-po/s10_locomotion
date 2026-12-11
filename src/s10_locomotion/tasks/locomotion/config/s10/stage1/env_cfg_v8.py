"""Stage1 v8: 직접 바퀴 출력, 특권 교사 PPO → 기존 추정기 학생 DAgger.

이 버전의 환경·리워드 스케일은 이 파일에 모읍니다. 과거 Task를 변경하지 않습니다.
"""

import copy
import math

from isaaclab.managers import CurriculumTermCfg, ObservationTermCfg
from isaaclab.utils import configclass, replace

from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
)

import s10_locomotion.tasks.locomotion.mdp as mdp

from .commands import Stage1VelocityCommandCfg
from .curriculum import TaskVelocityCommand, task_curriculum
from .env_cfg_v6 import S10Stage1DriveV6EnvCfg, S10Stage1DriveV6PPORunnerCfg, S10Stage1WalkV6EnvCfg
from .env_cfg_v7 import VelocityActorCfg, VelocityTargetCfg
from .observations import wheel_contact_forces, wheel_contacts
from .rewards_v8 import split_posture, stop_motion, support_width, track_linear_velocity, track_yaw_velocity
from .terrains import LowRoughTerrainCfg


@configclass
class TaskVelocityCommandCfg(Stage1VelocityCommandCfg):
    class_type: type = TaskVelocityCommand
    bin_edges: tuple = (0.0, 0.2, 0.5, 1.0)
    minimum_linear_command: float = 0.05
    minimum_yaw_command: float = 0.15
    motion_start_s: float = 1.0
    motion_end_s: float = 8.0
    lp_temperature: float = 0.05
    exploration_fraction: float = 0.10
    rehearsal_fraction: float = 0.20
    score_ema: float = 0.20
    score_tilt_scale_rad: float = 0.35
    failed_episode_score_factor: float = 0.50


def configure_environment(cfg):
    previous = cfg.commands.base_velocity
    cfg.commands.base_velocity = TaskVelocityCommandCfg(
        **{name: value for name, value in vars(previous).items() if name != "class_type"}
    )
    command = cfg.commands.base_velocity
    command.resampling_time_range = (1000.0, 1000.0)
    command.rest_episode_probability = 0.0
    command.initial_progress = command.initial_yaw_progress = 1.0
    command.initial_disturbance_progress = 0.0
    cfg.episode_length_s = 10.0
    # 피라미드 중앙 평탄부의 terrain origin 높이에서 기존 방식으로 시작합니다.
    # 이전 경사판의 추가 낙하 높이는 적용하지 않습니다.
    cfg.curriculum.forward_speed = CurriculumTermCfg(func=task_curriculum)
    # 출력은 16개입니다. 바퀴는 기구학 기준을 합산하지 않는 직접 목표속도입니다.
    cfg.actions.joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=cfg.wheel_joint_names,
        scale=5.0,
        use_default_offset=False,
        clip={".*": (-100.0, 100.0)},
        preserve_order=True,
    )
    generator = cfg.scene.terrain.terrain_generator
    # 초기 yaw가 임의이므로 X/Y 양쪽에서 1.5m/s × 7초의 이동 여유를 확보합니다.
    generator.size = (24.0, 24.0)
    generator.num_rows, generator.num_cols = 10, 4
    generator.sub_terrains = {
        "flat": replace(generator.sub_terrains["flat"], proportion=0.25),
        "low_rough": LowRoughTerrainCfg(
            proportion=0.25,
            amplitude_range=(0.005, 0.03),
            noise_range=(-0.005, 0.005),
            noise_step=0.001,
            downsampled_scale=0.20,
            border_width=0.25,
        ),
        "slope": replace(
            generator.sub_terrains["slope"],
            proportion=0.25,
            slope_range=(0.0, math.tan(math.radians(15))),
            platform_width=2.0,
            border_width=0.25,
        ),
        "slope_inv": replace(
            generator.sub_terrains["slope_inv"],
            proportion=0.25,
            slope_range=(0.0, math.tan(math.radians(15))),
            platform_width=2.0,
            border_width=0.25,
        ),
    }
    # v8에서 사용하는 보상 함수와 스케일을 여기에 명시합니다.
    cfg.rewards.track_lin_vel_xy_exp.func = track_linear_velocity
    cfg.rewards.track_lin_vel_xy_exp.weight = 5.0
    cfg.rewards.track_ang_vel_z_exp.func = track_yaw_velocity
    cfg.rewards.track_ang_vel_z_exp.weight = 4.0
    cfg.rewards.posture.func = split_posture
    cfg.rewards.posture.weight = -1.0
    cfg.rewards.posture.params = {
        "moving_hipx_weight": 0.4 if command.walking else 2.0,
        "moving_leg_weight": 0.03 if command.walking else 0.20,
        "stopped_hipx_weight": 12.0,
        "stopped_leg_weight": 2.0,
    }
    cfg.rewards.stop_motion.func = stop_motion
    cfg.rewards.stop_motion.weight = -3.0
    cfg.rewards.stop_motion.params = {"linear_scale": 0.02, "yaw_scale": 0.05}
    cfg.rewards.support_width.func = support_width
    cfg.rewards.support_width.weight = -0.5
    cfg.rewards.support_width.params = {"tolerance": 0.05, "scale": 0.05}

    teacher = copy.deepcopy(cfg.observations.critic)
    teacher.enable_corruption = False
    teacher.wheel_contacts = ObservationTermCfg(func=wheel_contacts)
    teacher.wheel_contact_forces = ObservationTermCfg(func=wheel_contact_forces, scale=0.01)
    cfg.observations.teacher = teacher
    cfg.observations.critic = copy.deepcopy(teacher)
    cfg.observations.velocity_target = VelocityTargetCfg()
    if cfg.learning_role == "student":
        cfg.observations.policy.history_length = 10
        cfg.observations.policy.flatten_history_dim = True
        cfg.observations.policy.history_order = "time"


@configclass
class S10Stage1DriveV8TeacherEnvCfg(S10Stage1DriveV6EnvCfg):
    stage1_revision: int = 8
    learning_role: str = "teacher"
    velocity_source: str = "privileged"
    velocity_history_length: int = 0

    def __post_init__(self):
        super().__post_init__()
        configure_environment(self)


@configclass
class S10Stage1WalkV8TeacherEnvCfg(S10Stage1WalkV6EnvCfg):
    stage1_revision: int = 8
    learning_role: str = "teacher"
    velocity_source: str = "privileged"
    velocity_history_length: int = 0

    def __post_init__(self):
        super().__post_init__()
        configure_environment(self)


@configclass
class S10Stage1DriveV8StudentEnvCfg(S10Stage1DriveV8TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1WalkV8StudentEnvCfg(S10Stage1WalkV8TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1DriveV8TeacherPPORunnerCfg(S10Stage1DriveV6PPORunnerCfg):
    experiment_name: str = "s10_stage1_drive_v8_teacher"
    init_at_random_ep_len: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = {"actor": ["teacher"], "critic": ["critic"]}
        self.actor_initial_checkpoint = None


@configclass
class S10Stage1WalkV8TeacherPPORunnerCfg(S10Stage1DriveV8TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_walk_v8_teacher"


@configclass
class VelocityDistillationCfg(RslRlDistillationAlgorithmCfg):
    class_name: str = "s10_locomotion.teacher_student:VelocityDistillation"
    num_learning_epochs: int = 4
    num_mini_batches: int = 4
    gradient_length: int = 1
    learning_rate: float = 0.001
    max_grad_norm: float = 1.0
    estimator_loss_coef: float = 1.0


@configclass
class VelocityStudentActorCfg(VelocityActorCfg):
    class_name: str = "s10_locomotion.teacher_student:VelocityStudentActor"


@configclass
class S10Stage1DriveV8StudentRunnerCfg(RslRlDistillationRunnerCfg):
    experiment_name: str = "s10_stage1_drive_v8_student"
    num_steps_per_env: int = 24
    max_iterations: int = 5000
    save_interval: int = 100
    init_at_random_ep_len: bool = False
    clip_actions: float = 100.0
    obs_groups: dict = {"student": ["policy"], "teacher": ["teacher"]}
    student: VelocityStudentActorCfg = VelocityStudentActorCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=None,
    )
    teacher: RslRlMLPModelCfg = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="log"),
    )
    algorithm: VelocityDistillationCfg = VelocityDistillationCfg()
    # 교사 평가를 통과한 파일을 CLI에서 지정합니다. 학생 resume에는 필요하지 않습니다.
    teacher_gate: str | None = None


@configclass
class S10Stage1WalkV8StudentRunnerCfg(S10Stage1DriveV8StudentRunnerCfg):
    experiment_name: str = "s10_stage1_walk_v8_student"
