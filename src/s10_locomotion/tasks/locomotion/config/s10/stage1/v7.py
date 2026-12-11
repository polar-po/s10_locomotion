"""이전 설정의 import 경로 호환용. 실제 v7 설정은 env_cfg_v7.py에 있습니다."""

from .env_cfg_v7 import (  # noqa: F401
    S10Stage1DriveV7EnvCfg,
    S10Stage1DriveV7OracleEnvCfg,
    S10Stage1DriveV7OraclePPORunnerCfg,
    S10Stage1DriveV7PPORunnerCfg,
    S10Stage1WalkV7EnvCfg,
    S10Stage1WalkV7OracleEnvCfg,
    S10Stage1WalkV7OraclePPORunnerCfg,
    S10Stage1WalkV7PPORunnerCfg,
    VelocityActorCfg,
    VelocityPPOCfg,
    VelocityTargetCfg,
    configure_velocity_agent,
    configure_velocity_observations,
)
