"""Isaac Lab 3.0의 공식 RSL-RL 학습 진입점을 사용합니다."""

from isaaclab.cli import train

import s10_locomotion.tasks  # noqa: F401
from s10_locomotion.training import install_training_runner

if __name__ == "__main__":
    import sys

    from s10_locomotion.training import preflight_student_training, v19_training_args

    preflight_student_training(sys.argv[1:])
    install_training_runner()
    train(v19_training_args(sys.argv[1:]))
