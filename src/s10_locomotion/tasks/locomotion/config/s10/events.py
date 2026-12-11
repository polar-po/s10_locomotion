"""S10 공통 리셋·관측 보정·물성 랜덤화입니다."""

import torch

from isaaclab.envs import mdp
from isaaclab.envs.mdp.events import randomize_actuator_gains
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import sample_uniform

from s10_locomotion.actuator.PDActuator import RandomPDActuator


def reset_stage1_joints(env, env_ids, position_range, velocity_range, asset_cfg, wheel_cfg):
    mdp.reset_joints_by_offset(env, env_ids, position_range, velocity_range, asset_cfg)
    # 바퀴는 임의 각도 오프셋을 주지 않되 각도·속도 모두 기본값으로 씁니다.
    mdp.reset_joints_by_offset(env, env_ids, (0.0, 0.0), (0.0, 0.0), wheel_cfg)


class SynchronizedActuatorGains(randomize_actuator_gains):
    """현재 reset에서 뽑은 두 PD 배율을 현재 에피소드에 함께 적용합니다."""

    def __call__(
        self,
        env,
        env_ids,
        asset_cfg,
        stiffness_distribution_params=None,
        damping_distribution_params=None,
        operation="abs",
        distribution="uniform",
    ):
        ids = slice(None) if env_ids is None else env_ids
        scales = {}
        for name, actuator in self.asset.actuators.items():
            if not isinstance(actuator, RandomPDActuator):
                continue
            stiffness, damping = actuator.stiffness[ids], actuator.damping[ids]
            scales[name] = torch.where(
                stiffness.abs() > 1e-8,
                actuator.random_stiffness[ids] / stiffness.clamp_min(1e-8),
                actuator.random_damping[ids] / damping.clamp_min(1e-8),
            )
        super().__call__(
            env, env_ids, asset_cfg, stiffness_distribution_params, damping_distribution_params, operation, distribution
        )
        for name, scale in scales.items():
            actuator = self.asset.actuators[name]
            actuator.random_stiffness[ids] = actuator.stiffness[ids] * scale
            actuator.random_damping[ids] = actuator.damping[ids] * scale


def physical_inertia(inertia, factors):
    """질량의 2차 모멘트를 변형하여 양의 관성과 삼각 부등식을 유지합니다."""
    matrix = inertia.reshape(*inertia.shape[:-1], 3, 3)
    matrix = (matrix + matrix.transpose(-1, -2)) * 0.5
    identity = torch.eye(3, device=inertia.device, dtype=inertia.dtype)
    second_moment = 0.5 * matrix.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * identity - matrix
    # 큰 GPU 배치의 고유값 분해가 요구하는 임시 메모리를 제한합니다.
    # 각 행렬은 독립적이므로 계산 장치·수식·랜덤화 순서는 유지됩니다.
    decomposed = [torch.linalg.eigh(batch) for batch in second_moment.reshape(-1, 3, 3).split(256)]
    values = torch.cat([values for values, _ in decomposed]).reshape(*matrix.shape[:-2], 3)
    axes = torch.cat([axes for _, axes in decomposed]).reshape_as(matrix)
    scale = matrix.abs().amax(dim=(-1, -2)).clamp_min(1e-12)
    if (values[..., 0] < -1e-5 * scale).any():
        raise ValueError("랜덤화 전 관성이 물리적 삼각 부등식을 만족하지 않습니다.")
    values = values.clamp_min(0) * factors
    second_moment = (axes * values[..., None, :]) @ axes.transpose(-1, -2)
    result = values.sum(-1)[..., None, None] * identity - second_moment
    return result.reshape_as(inertia)


class PhysicalInertiaRandomization(ManagerTermBase):
    def __call__(self, env, env_ids, asset_cfg, inertia_distribution_params):
        asset = env.scene[asset_cfg.name]
        # startup 질량 변경과 재계산을 마친 현재 관성을 기준으로 합니다.
        ids = torch.arange(env.num_envs, device=asset.device) if env_ids is None else env_ids
        if isinstance(ids, slice):
            ids = torch.arange(env.num_envs, device=asset.device)[ids]
        body_ids = asset_cfg.body_ids
        rows = ids[:, None] if not isinstance(ids, slice) and not isinstance(body_ids, slice) else ids
        inertia = asset.data.body_inertia.torch[rows, body_ids].clone()
        factors = sample_uniform(*inertia_distribution_params, (*inertia.shape[:-1], 3), device=asset.device)
        asset.set_inertias_index(inertias=physical_inertia(inertia, factors), body_ids=body_ids, env_ids=ids)


def joint_pos_without_wheel(env, asset_cfg: SceneEntityCfg, wheel_asset_cfg: SceneEntityCfg):
    data = env.scene[asset_cfg.name].data
    # 네이티브 배열에서 바퀴를 지운 후 관측 순서로 재배열합니다.
    relative = (data.joint_pos.torch - data.default_joint_pos.torch).clone()
    relative[:, wheel_asset_cfg.joint_ids] = 0
    return relative[:, asset_cfg.joint_ids]
