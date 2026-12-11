"""v6 주행의 바퀴 속도 기준과 잔차. PD·토크 제한·물리 모델은 변경하지 않습니다."""

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointVelocityActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointVelocityAction
from isaaclab.utils import configclass

# 원본 URDF와 nominal_joint_positions()의 d 자세에서 얻은 기하입니다.
WHEEL_RADIUS = 0.081
NOMINAL_WHEEL_Y = (0.181191, -0.181191, 0.181191, -0.181191)
WHEEL_SIGNS = (-1.0, -1.0, -1.0, -1.0)
WHEEL_NAMES = tuple(f"{leg}_wheel_joint" for leg in ("fl", "fr", "hl", "hr"))


def wheel_velocity_reference(command, wheel_y, radius=WHEEL_RADIUS, signs=WHEEL_SIGNS):
    """몸통 전방 +x·왼쪽 +y·좌회전 +yaw의 평면 근사. 실제 속도를 강제하지 않습니다."""
    y = torch.as_tensor(wheel_y, device=command.device, dtype=command.dtype)
    direction = torch.as_tensor(signs, device=command.device, dtype=command.dtype)
    return direction * (command[:, 0:1] - command[:, 2:3] * y) / radius


class KinematicWheelVelocityAction(JointVelocityAction):
    """4개 바퀴에 기구학 목표속도와 정책 잔차를 합산합니다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if tuple(self._joint_names) != WHEEL_NAMES:
            raise ValueError(f"기구학 바퀴 순서는 {WHEEL_NAMES}여야 합니다.")
        if cfg.wheel_radius <= 0 or len(cfg.wheel_y) != 4 or len(cfg.wheel_signs) != 4:
            raise ValueError("양의 바퀴 반지름과 4개 바퀴의 위치·축 부호가 필요합니다.")
        self.base_velocity = torch.zeros_like(self._processed_actions)

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)
        command = self._env.command_manager.get_command(self.cfg.command_name)
        self.base_velocity.copy_(
            wheel_velocity_reference(command, self.cfg.wheel_y, self.cfg.wheel_radius, self.cfg.wheel_signs)
        )
        self._processed_actions = self._raw_actions * self._scale + self._offset + self.base_velocity
        # 기존 속도 행동의 물리 단위 clip은 합산한 최종 목표에 적용합니다.
        if self.cfg.clip is not None:
            self._processed_actions.clamp_(min=self._clip[:, :, 0], max=self._clip[:, :, 1])

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._processed_actions[ids] = 0
        self.base_velocity[ids] = 0


@configclass
class KinematicWheelVelocityActionCfg(JointVelocityActionCfg):
    class_type: type = KinematicWheelVelocityAction
    command_name: str = "base_velocity"
    wheel_radius: float = WHEEL_RADIUS
    wheel_y: tuple = NOMINAL_WHEEL_Y
    wheel_signs: tuple = WHEEL_SIGNS
    use_default_offset: bool = False
