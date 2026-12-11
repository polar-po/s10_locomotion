"""이전 설정의 import 경로 호환용. 실제 v6 설정은 env_cfg_v6.py에 있습니다."""

from .env_cfg_v6 import (  # noqa: F401
    S10Stage1DriveV6EnvCfg,
    S10Stage1DriveV6PPORunnerCfg,
    S10Stage1WalkV6EnvCfg,
    S10Stage1WalkV6PPORunnerCfg,
)
