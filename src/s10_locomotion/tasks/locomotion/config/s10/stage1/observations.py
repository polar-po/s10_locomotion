"""교사 전용 접촉 관측. 학생의 policy/추정기에는 연결하지 않습니다."""

from isaaclab.utils.math import quat_apply_inverse


def wheel_contacts(env):
    term = env.command_manager.get_term("base_velocity")
    forces = env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, term.contact_ids]
    return (forces.norm(dim=-1).amax(dim=1) > 3.0).float()


def wheel_contact_forces(env):
    term = env.command_manager.get_term("base_velocity")
    forces = env.scene["contact_forces"].data.net_forces_w_history.torch[:, -1, term.contact_ids]
    quat = env.scene["robot"].data.root_quat_w.torch[:, None].expand(-1, 4, -1)
    return quat_apply_inverse(quat.reshape(-1, 4), forces.reshape(-1, 3)).reshape(env.num_envs, 12)
