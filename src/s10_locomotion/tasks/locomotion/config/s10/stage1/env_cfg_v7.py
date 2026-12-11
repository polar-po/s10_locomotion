"""v6를 기준으로 속도 추정 / 실제 속도 입력만 비교하는 독립 실험."""

from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlPpoAlgorithmCfg

import s10_locomotion.tasks.locomotion.mdp as mdp

from .env_cfg_v6 import (
    S10Stage1DriveV6EnvCfg,
    S10Stage1DriveV6PPORunnerCfg,
    S10Stage1WalkV6EnvCfg,
    S10Stage1WalkV6PPORunnerCfg,
)


@configclass
class VelocityTargetCfg(ObservationGroupCfg):
    """지도학습 정답 / Oracle 입력. 추정 Actor의 forward에서는 읽지 않습니다."""

    base_lin_vel = ObservationTermCfg(func=mdp.base_lin_vel)
    enable_corruption = False
    concatenate_terms = True


def configure_velocity_observations(cfg):
    cfg.observations.velocity_target = VelocityTargetCfg()
    # 같은 노이즈가 적용된 관측을 Actor의 현재 프레임과 추정기에 함께 사용합니다.
    if cfg.velocity_source == "estimated":
        cfg.observations.policy.history_length = cfg.velocity_history_length
        cfg.observations.policy.flatten_history_dim = True
        cfg.observations.policy.history_order = "time"


@configclass
class S10Stage1DriveV7EnvCfg(S10Stage1DriveV6EnvCfg):
    stage1_revision: int = 7
    velocity_source: str = "estimated"
    velocity_history_length: int = 10

    def __post_init__(self):
        super().__post_init__()
        configure_velocity_observations(self)


@configclass
class S10Stage1WalkV7EnvCfg(S10Stage1WalkV6EnvCfg):
    stage1_revision: int = 7
    velocity_source: str = "estimated"
    velocity_history_length: int = 10

    def __post_init__(self):
        super().__post_init__()
        configure_velocity_observations(self)


@configclass
class S10Stage1DriveV7OracleEnvCfg(S10Stage1DriveV7EnvCfg):
    velocity_source: str = "oracle"
    velocity_history_length: int = 0


@configclass
class S10Stage1WalkV7OracleEnvCfg(S10Stage1WalkV7EnvCfg):
    velocity_source: str = "oracle"
    velocity_history_length: int = 0


@configclass
class VelocityActorCfg(RslRlMLPModelCfg):
    class_name: str = "s10_locomotion.velocity_learning:VelocityActor"
    history_length: int = 10
    estimator_hidden_dims: list[int] = [256, 128, 64]


@configclass
class VelocityPPOCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "s10_locomotion.velocity_learning:VelocityPPO"
    estimator_loss_coef: float = 1.0


def configure_velocity_agent(cfg, walking, oracle=False):
    cfg.experiment_name = f"s10_stage1_{'walk' if walking else 'drive'}_v7{'_oracle' if oracle else ''}"
    if oracle:
        cfg.obs_groups = {"actor": ["policy", "velocity_target"], "critic": ["critic"]}
    else:
        cfg.actor = VelocityActorCfg(
            **(cfg.actor.to_dict() | {"class_name": "s10_locomotion.velocity_learning:VelocityActor"})
        )
        cfg.algorithm = VelocityPPOCfg(
            **(cfg.algorithm.to_dict() | {"class_name": "s10_locomotion.velocity_learning:VelocityPPO"})
        )
    # 입력 구조가 바뀐 v7은 v5 → v6 Actor 초기화를 사용하지 않습니다.
    cfg.actor_initial_checkpoint = None


@configclass
class S10Stage1DriveV7PPORunnerCfg(S10Stage1DriveV6PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_velocity_agent(self, walking=False)


@configclass
class S10Stage1WalkV7PPORunnerCfg(S10Stage1WalkV6PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_velocity_agent(self, walking=True)


@configclass
class S10Stage1DriveV7OraclePPORunnerCfg(S10Stage1DriveV6PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_velocity_agent(self, walking=False, oracle=True)


@configclass
class S10Stage1WalkV7OraclePPORunnerCfg(S10Stage1WalkV6PPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_velocity_agent(self, walking=True, oracle=True)
