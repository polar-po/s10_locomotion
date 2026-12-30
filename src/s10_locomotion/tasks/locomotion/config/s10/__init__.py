# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD 3-Clause

import gymnasium as gym

from . import agents

gym.register(
    id="Research-S10-Stage2V3-Unified",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage2.env_cfg_v3:S10Stage2V3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage2.env_cfg_v3:S10Stage2V3PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage2V1-Unified",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage2.env_cfg_v1:S10Stage2V1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage2.env_cfg_v1:S10Stage2V1PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V28-Walk",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v28:S10Stage1WalkV28EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v28:S10Stage1WalkV28PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V27-Walk",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v27:S10Stage1WalkV27EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v27:S10Stage1WalkV27PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V26-Drive",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v26:S10Stage1DriveV26EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v26:S10Stage1DriveV26PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V26-Walk",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v26:S10Stage1WalkV26EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v26:S10Stage1WalkV26PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V25-Drive",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v25:S10Stage1DriveV25EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v25:S10Stage1DriveV25PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V25-Walk",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v25:S10Stage1WalkV25EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v25:S10Stage1WalkV25PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V24-Drive",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v24:S10Stage1DriveV24EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v24:S10Stage1DriveV24PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V23-Drive",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v23:S10Stage1DriveV23EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v23:S10Stage1DriveV23PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V22-Drive",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v22:S10Stage1DriveV22EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v22:S10Stage1DriveV22PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V21-Drive",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v21:S10Stage1DriveV21EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v21:S10Stage1DriveV21PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V20-Drive",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v20:S10Stage1DriveV20EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v20:S10Stage1DriveV20PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V19-Drive",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v19:S10Stage1DriveV19EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v19:S10Stage1DriveV19PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Research-S10-Stage1V18-Drive",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v18:S10Stage1DriveV18EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v18:S10Stage1DriveV18PPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)

for mode, config_name in (("Drive", "S10Stage1Drive"), ("Walk", "S10Stage1Walk")):
    gym.register(
        id=f"Research-S10-Stage1V17-{mode}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v17:{config_name}V17EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v17:{config_name}V17PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id=f"Research-S10-Stage1V16-{mode}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v16:{config_name}V16EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v16:{config_name}V16PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id=f"Research-S10-Stage1V15-{mode}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v15:{config_name}V15EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v15:{config_name}V15PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id=f"Research-S10-Stage1V14-{mode}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v14:{config_name}V14EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v14:{config_name}V14PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id=f"Research-S10-Stage1-{mode}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.stage1.env_cfg:{config_name}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg:{config_name}PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )

    gym.register(
        id=f"Research-S10-Stage1V6-{mode}",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v6:{config_name}V6EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v6:{config_name}V6PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )

    for suffix in ("", "Oracle"):
        gym.register(
            id=f"Research-S10-Stage1V7-{mode}{'-Oracle' if suffix else ''}",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v7:{config_name}V7{suffix}EnvCfg",
                "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v7:{config_name}V7{suffix}PPORunnerCfg",
                "default_agent": "rsl_rl",
            },
        )

    for role in ("Teacher", "Student"):
        runner_name = f"{config_name}V8{role}{'PPO' if role == 'Teacher' else ''}RunnerCfg"
        gym.register(
            id=f"Research-S10-Stage1V8-{mode}-{role}",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.stage1.env_cfg_v8:{config_name}V8{role}EnvCfg",
                "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v8:{runner_name}",
                "default_agent": "rsl_rl",
            },
        )

    for revision in (9, 10, "10_1", 11, 12, 13):
        for role in ("Teacher", "Student"):
            runner_name = f"{config_name}V{revision}{role}{'PPO' if role == 'Teacher' else ''}RunnerCfg"
            gym.register(
                id=f"Research-S10-Stage1V{revision}-{mode}-{role}",
                entry_point="isaaclab.envs:ManagerBasedRLEnv",
                disable_env_checker=True,
                kwargs={
                    "env_cfg_entry_point": (
                        f"{__name__}.stage1.env_cfg_v{revision}:{config_name}V{revision}{role}EnvCfg"
                    ),
                    "rsl_rl_cfg_entry_point": f"{__name__}.stage1.env_cfg_v{revision}:{runner_name}",
                    "default_agent": "rsl_rl",
                },
            )
