"""시뮬레이션 없이 S10 Task와 설정을 조회합니다."""

import gymnasium as gym

import s10_locomotion.tasks  # noqa: F401

for task_id, spec in gym.registry.items():
    if task_id.startswith("Research-S10-"):
        print(task_id)
        for name, value in spec.kwargs.items():
            print(f"  {name}: {value}")
