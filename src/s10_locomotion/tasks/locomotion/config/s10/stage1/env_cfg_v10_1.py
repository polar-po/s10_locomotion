"""Stage1 v10_1: v10 교사 정책 보존형 지지 형상 미세조정."""

from isaaclab.utils import configclass

from .curriculum import PostureDiagnosticVelocityCommand
from .env_cfg_v10 import (
    ProgressiveVelocityCommandCfg,
    S10Stage1DriveV10StudentRunnerCfg,
    S10Stage1DriveV10TeacherEnvCfg,
    S10Stage1DriveV10TeacherPPORunnerCfg,
    S10Stage1WalkV10StudentRunnerCfg,
    S10Stage1WalkV10TeacherEnvCfg,
    S10Stage1WalkV10TeacherPPORunnerCfg,
)
from .rewards_v10_1 import support_geometry


@configclass
class PostureDiagnosticVelocityCommandCfg(ProgressiveVelocityCommandCfg):
    class_type: type = PostureDiagnosticVelocityCommand


def configure_posture(cfg):
    previous = cfg.commands.base_velocity
    cfg.commands.base_velocity = PostureDiagnosticVelocityCommandCfg(
        **{**vars(previous), "class_type": PostureDiagnosticVelocityCommand}
    )
    # 보상 이름을 보존하여 보고서 비교가 가능하도록 합니다. 계산은 X/Y 모두 사용합니다.
    term = cfg.rewards.support_width
    term.func = support_geometry
    term.weight = -0.30
    term.params = {
        "stop_xy": (0.03, 0.03),
        "drive_xy": (0.05, 0.04),
        "turn_extra": (0.03, 0.03),
        "walk_xy": (0.05, 0.04),
        "terrain_extra": (0.05, 0.05),
        "terrain_span": (0.01, 0.15),
        "scale": 0.05,
    }


# 내부 정수 계약 101은 10과 구분합니다. 공개 Task/실험 이름은 v10_1입니다.
@configclass
class S10Stage1DriveV10_1TeacherEnvCfg(S10Stage1DriveV10TeacherEnvCfg):
    stage1_revision: int = 101

    def __post_init__(self):
        super().__post_init__()
        configure_posture(self)


@configclass
class S10Stage1WalkV10_1TeacherEnvCfg(S10Stage1WalkV10TeacherEnvCfg):
    stage1_revision: int = 101

    def __post_init__(self):
        super().__post_init__()
        configure_posture(self)


@configclass
class S10Stage1DriveV10_1StudentEnvCfg(S10Stage1DriveV10_1TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1WalkV10_1StudentEnvCfg(S10Stage1WalkV10_1TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1DriveV10_1TeacherPPORunnerCfg(S10Stage1DriveV10TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_drive_v10_1_teacher"
    max_iterations: int = 500
    finetune_checkpoint: str | None = None

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 1.0e-5
        self.algorithm.schedule = "adaptive"


@configclass
class S10Stage1WalkV10_1TeacherPPORunnerCfg(S10Stage1WalkV10TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_walk_v10_1_teacher"
    max_iterations: int = 500
    finetune_checkpoint: str | None = None

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 2.25e-5
        self.algorithm.schedule = "adaptive"


@configclass
class S10Stage1DriveV10_1StudentRunnerCfg(S10Stage1DriveV10StudentRunnerCfg):
    experiment_name: str = "s10_stage1_drive_v10_1_student"


@configclass
class S10Stage1WalkV10_1StudentRunnerCfg(S10Stage1WalkV10StudentRunnerCfg):
    experiment_name: str = "s10_stage1_walk_v10_1_student"
