"""Stage1 v11: 이동 보상을 보존하면서 정지 시 지지 형상 규제만 강화합니다."""

from isaaclab.utils import configclass

from .env_cfg_v10_1 import (
    PostureDiagnosticVelocityCommandCfg,
    S10Stage1DriveV10_1StudentRunnerCfg,
    S10Stage1DriveV10_1TeacherEnvCfg,
    S10Stage1DriveV10_1TeacherPPORunnerCfg,
    S10Stage1WalkV10_1StudentRunnerCfg,
    S10Stage1WalkV10_1TeacherEnvCfg,
    S10Stage1WalkV10_1TeacherPPORunnerCfg,
)
from .rewards_v11 import support_geometry


@configclass
class PostureRecoveryVelocityCommandCfg(PostureDiagnosticVelocityCommandCfg):
    diagnostic_prefix: str = "posture"


def configure_posture_recovery(cfg):
    cfg.commands.base_velocity = PostureRecoveryVelocityCommandCfg(**vars(cfg.commands.base_velocity))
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
        # 실험 후보: 이동 -0.30은 유지하고 정지만 -0.60으로 강화합니다.
        "stopped_multiplier": 2.0,
    }


@configclass
class S10Stage1DriveV11TeacherEnvCfg(S10Stage1DriveV10_1TeacherEnvCfg):
    stage1_revision: int = 11

    def __post_init__(self):
        super().__post_init__()
        configure_posture_recovery(self)


@configclass
class S10Stage1WalkV11TeacherEnvCfg(S10Stage1WalkV10_1TeacherEnvCfg):
    stage1_revision: int = 11

    def __post_init__(self):
        super().__post_init__()
        configure_posture_recovery(self)


@configclass
class S10Stage1DriveV11StudentEnvCfg(S10Stage1DriveV11TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1WalkV11StudentEnvCfg(S10Stage1WalkV11TeacherEnvCfg):
    learning_role: str = "student"
    velocity_source: str = "estimated"
    velocity_history_length: int = 10


@configclass
class S10Stage1DriveV11TeacherPPORunnerCfg(S10Stage1DriveV10_1TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_drive_v11_teacher"
    max_iterations: int = 5000
    save_interval: int = 100
    finetune_checkpoint: str | None = None
    finetune_learning_rate: float = 1.0e-5

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 1.0e-3
        self.algorithm.schedule = "adaptive"


@configclass
class S10Stage1WalkV11TeacherPPORunnerCfg(S10Stage1WalkV10_1TeacherPPORunnerCfg):
    experiment_name: str = "s10_stage1_walk_v11_teacher"
    max_iterations: int = 5000
    save_interval: int = 100
    finetune_checkpoint: str | None = None
    finetune_learning_rate: float = 2.25e-5

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.learning_rate = 1.0e-3
        self.algorithm.schedule = "adaptive"


@configclass
class S10Stage1DriveV11StudentRunnerCfg(S10Stage1DriveV10_1StudentRunnerCfg):
    experiment_name: str = "s10_stage1_drive_v11_student"


@configclass
class S10Stage1WalkV11StudentRunnerCfg(S10Stage1WalkV10_1StudentRunnerCfg):
    experiment_name: str = "s10_stage1_walk_v11_student"
