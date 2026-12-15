"""RSL-RL 좌우 반전 증강. 모델 고유 관절 순서와 관측 순서를 따로 처리합니다."""

import math

import torch


def joint_reflection(names, device):
    opposite = {"fl": "fr", "fr": "fl", "hl": "hr", "hr": "hl"}
    lookup = {name: i for i, name in enumerate(names)}
    indices, signs = [], []
    for name in names:
        leg, suffix = name.split("_", 1)
        indices.append(lookup[f"{opposite[leg]}_{suffix}"])
        # 모든 바퀴 축은 -Y. Y 반전에서 축벡터 Y 성분의 부호는 그대로입니다.
        signs.append(-1.0 if suffix == "hipx_joint" else 1.0)
    return torch.tensor(indices, device=device), torch.tensor(signs, device=device)


def observation_reflection(env, group, device):
    manager = env.observation_manager
    cfg = getattr(env.cfg.observations, group)
    history = cfg.history_length or 1
    if history > 1 and (cfg.history_order != "time" or not cfg.flatten_history_dim):
        raise ValueError("히스토리 좌우 반전은 time 순서의 평탄화된 관측만 지원합니다.")
    permutation, signs, offset = [], [], 0
    for name, shape in zip(manager.active_terms[group], manager.group_obs_term_dim[group], strict=True):
        if math.prod(shape) % history:
            raise ValueError("히스토리 길이와 관측 차원이 다릅니다.")
        size = math.prod(shape) // history
        order = torch.arange(size, device=device)
        sign = torch.ones(size, device=device)
        if name in {"base_lin_vel", "projected_gravity"}:
            sign[1] = -1
        elif name == "base_ang_vel":
            sign[[0, 2]] = -1
        elif name == "velocity_commands":
            sign[[1, 2]] = -1
        elif name in {"joint_pos", "joint_vel"}:
            asset_cfg = getattr(cfg, name).params["asset_cfg"]
            _, names = env.scene["robot"].find_joints(asset_cfg.joint_names, preserve_order=True)
            order, sign = joint_reflection(names, device)
        elif name == "actions":
            order, sign = joint_reflection(env.cfg.leg_joint_names + env.cfg.wheel_joint_names, device)
        elif name == "gait_phase":
            # 좌우 반전은 trot 위상에 반 주기를 더합니다.
            sign[:] = -1
        elif name in {"gait_frequency", "gait_duty"}:
            pass  # 주파수는 좌우 반전에서 불변입니다.
        elif name == "wheel_contacts":
            order = order.new_tensor([1, 0, 3, 2])
        elif name == "wheel_contact_forces":
            order = order.reshape(4, 3)[[1, 0, 3, 2]].flatten()
            sign = sign.reshape(4, 3)
            sign[:, 1] = -1
            sign = sign.flatten()
        elif name == "height_scan":
            from isaaclab.sensors.ray_caster.patterns import grid_pattern

            sensor = getattr(cfg, name).params["sensor_cfg"].name
            pattern = getattr(env.cfg.scene, sensor).pattern_cfg
            points, _ = grid_pattern(pattern, device=device)
            nx = round(pattern.size[0] / pattern.resolution) + 1
            ny = round(pattern.size[1] / pattern.resolution) + 1
            if points.shape[0] != nx * ny or size != nx * ny:
                raise ValueError("높이 관측 크기와 실제 격자 크기가 다릅니다.")
            order = (
                order.reshape(ny, nx).flip(0).flatten()
                if pattern.ordering == "xy"
                else order.reshape(nx, ny).flip(1).flatten()
            )
            reflected = points.clone()
            reflected[:, 1] *= -1
            if not torch.allclose(points[order], reflected, atol=1e-6):
                raise ValueError("높이 격자가 좌우 대칭이 아닙니다.")
        else:
            raise ValueError(f"좌우 반전이 정의되지 않은 관측: {group}/{name}")
        if len(order) != size or len(sign) != size:
            raise ValueError(f"좌우 반전 관측 차원 불일치: {group}/{name}")
        permutation.append(order + offset)
        signs.append(sign)
        offset += size
    order, sign = torch.cat(permutation), torch.cat(signs)
    if history > 1:
        order = (order[None] + torch.arange(history, device=device)[:, None] * offset).flatten()
        sign = sign.repeat(history)
    return order, sign


def augment(env, obs=None, actions=None):
    """원본 N개 뒤에 반전 N개를 붙입니다. 실제 병렬 환경 수는 늘리지 않습니다."""
    base = env.unwrapped
    cache = getattr(base, "_s10_symmetry", None)
    if cache is None:
        cache = {}
        base._s10_symmetry = cache
    augmented_obs = None
    if obs is not None:
        reflected = obs.clone()
        for group, values in obs.items():
            key = (group, str(values.device))
            if key not in cache:
                cache[key] = observation_reflection(base, group, values.device)
            order, sign = cache[key]
            if values.shape[-1] != order.numel():
                raise ValueError(f"증강 대상 관측 크기가 다릅니다: {group}")
            reflected[group] = values[..., order] * sign
        augmented_obs = torch.cat((obs, reflected), dim=0)
    augmented_actions = None
    if actions is not None:
        key = ("action", str(actions.device))
        if key not in cache:
            cache[key] = joint_reflection(base.cfg.leg_joint_names + base.cfg.wheel_joint_names, actions.device)
        order, sign = cache[key]
        if actions.shape[-1] != order.numel():
            raise ValueError("증강 대상 행동은 16차원이어야 합니다.")
        augmented_actions = torch.cat((actions, actions[..., order] * sign), dim=0)
    return augmented_obs, augmented_actions
