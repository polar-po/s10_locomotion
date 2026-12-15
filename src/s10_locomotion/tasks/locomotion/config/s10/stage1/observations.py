"""보행 clock과 교사 전용 접촉 관측. 접촉값은 학생 입력에 연결하지 않습니다."""

import torch

from isaaclab.utils.math import quat_apply_inverse


def amplitude_gait_observation(env, command_name="base_velocity"):
    """진폭을 원점으로 축소합니다. 반 주기 이동은 모든 진폭에서 부호 반전입니다."""
    term = env.command_manager.get_term(command_name)
    angle = 2 * torch.pi * term.phase
    return term.gait_amplitude[:, None] * torch.stack((angle.sin(), angle.cos()), dim=1)


def gait_frequency_observation(env, command_name="base_velocity"):
    """가변 clock의 현재 주파수 [Hz]. 지형·접촉 정답은 포함하지 않습니다."""
    return env.command_manager.get_term(command_name).gait_frequency[:, None]


def gait_duty_observation(env, command_name="base_velocity"):
    """필터·안전 갱신을 거쳐 현재 실제로 사용하는 duty. 지형 정답을 포함하지 않습니다."""
    return env.command_manager.get_term(command_name).gait_duty[:, None]


def wheel_contacts(env):
    term = env.command_manager.get_term("base_velocity")
    forces = env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, term.contact_ids]
    return (forces.norm(dim=-1).amax(dim=1) > 3.0).float()


def wheel_contact_forces(env):
    term = env.command_manager.get_term("base_velocity")
    forces = env.scene["contact_forces"].data.net_forces_w_history.torch[:, -1, term.contact_ids]
    quat = env.scene["robot"].data.root_quat_w.torch[:, None].expand(-1, 4, -1)
    return quat_apply_inverse(quat.reshape(-1, 4), forces.reshape(-1, 3)).reshape(env.num_envs, 12)
