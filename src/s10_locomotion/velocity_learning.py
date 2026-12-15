# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# SPDX-License-Identifier: BSD-3-Clause
"""S10 속도 지도학습과 PPO.

PPO.update는 rsl-rl-lib 5.5.1의 구현에서 가져왔습니다. PPO 손실·증강·KL·GAE는
유지하고 같은 minibatch/optimizer step에 속도 MSE만 추가합니다. 외부 패키지는 수정하지 않습니다.
"""

import copy

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from torch import nn


class VelocityActor(MLPModel):
    """관측은 oldest → newest, 추정기 입력은 current → past 순서입니다.

    policy 프레임 순서: 각속도(3), 중력(3), 명령(3), 관절각(16), 관절속도(16),
    이전 행동(16), 선택적인 보행 위상(2). 바퀴 관절각 4개는 기존처럼 0입니다.
    추정기에는 명령·바퀴 관절각·보행 위상을 제외한 50개 센서/행동 값만 전달합니다.
    """

    frame_sizes = (57, 59)

    def __init__(
        self, obs, obs_groups, obs_set, output_dim, history_length=10, estimator_hidden_dims=(256, 128, 64), **kwargs
    ):
        if history_length != 10 or obs_groups[obs_set] != ["policy"]:
            raise ValueError("v7 추정 Actor는 policy 그룹의 10프레임을 사용합니다.")
        if kwargs.get("obs_normalization", False):
            raise ValueError("v7은 기존 센서 스케일을 사용하며 추가 관측 정규화는 지원하지 않습니다.")
        self.history_length = history_length
        if obs["policy"].shape[-1] not in tuple(size * history_length for size in self.frame_sizes):
            raise ValueError(f"policy는 {self.frame_sizes}차원 프레임 × 10이어야 합니다.")
        self.frame_dim = obs["policy"].shape[-1] // history_length
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        self.register_buffer("estimator_indices", torch.tensor([*range(6), *range(9, 21), *range(25, 57)]))
        self.estimator = MLP(50 * history_length, 3, estimator_hidden_dims, kwargs.get("activation", "elu"))

    def _get_latent_dim(self):
        return self.frame_dim + 3

    def estimate_velocity(self, obs):
        frames = obs["policy"].reshape(-1, self.history_length, self.frame_dim)
        sensors = frames.flip(1).index_select(-1, self.estimator_indices)
        return self.estimator(sensors.flatten(1))

    def get_latent(self, obs, masks=None, hidden_state=None):
        current = obs["policy"].reshape(-1, self.history_length, self.frame_dim)[:, -1]
        # 속도 추정기는 MSE로만 학습합니다. PPO가 속도의 물리적 의미를 바꾸지 않게 합니다.
        velocity = self.estimate_velocity(obs).detach()
        return torch.cat((current, velocity), dim=-1)

    def supervised_loss(self, obs):
        target = obs["velocity_target"]
        if target.shape[-1] != 3:
            raise ValueError("속도 정답은 몸통 좌표계의 3차원 m/s 값이어야 합니다.")
        return nn.functional.mse_loss(self.estimate_velocity(obs), target.detach())

    def as_jit(self):
        return _ExportVelocityActor(self)

    def as_onnx(self, verbose=False):
        return _ExportVelocityActor(self, verbose)


class SensorVelocityActor(VelocityActor):
    """기존 추정기를 유지하고 Walk의 주파수 관측 한 개만 추가 허용합니다."""

    frame_sizes = (57, 60)


class GaitVelocityActor(VelocityActor):
    """센서 50개 추정기는 유지하고 Walk 현재 Duty 관측을 추가합니다."""

    frame_sizes = (57, 61)


class _ExportVelocityActor(nn.Module):
    """policy 히스토리만 입력받습니다. Critic/속도 정답은 내보내지 않습니다."""

    is_recurrent: bool = False

    def __init__(self, model, verbose=False):
        super().__init__()
        self.verbose = verbose
        self.input_size = model.obs_dim
        self.frame_dim = model.frame_dim
        self.history_length = model.history_length
        self.register_buffer("estimator_indices", model.estimator_indices.detach().clone())
        self.estimator = copy.deepcopy(model.estimator)
        self.mlp = copy.deepcopy(model.mlp)
        self.deterministic_output = (
            model.distribution.as_deterministic_output_module() if model.distribution is not None else nn.Identity()
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        frames = obs.reshape(-1, self.history_length, self.frame_dim)
        sensors = frames.flip(1).index_select(-1, self.estimator_indices).flatten(1)
        velocity = self.estimator(sensors)
        return self.deterministic_output(self.mlp(torch.cat((frames[:, -1], velocity), dim=-1)))

    @torch.jit.export
    def reset(self) -> None:
        # 히스토리는 ObservationManager/호출자가 관리합니다.
        pass

    def get_dummy_inputs(self):
        return (torch.zeros(1, self.input_size),)

    @property
    def input_names(self) -> list[str]:
        return ["obs"]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


class VelocityPPO(PPO):
    def __init__(self, *args, estimator_loss_coef=1.0, **kwargs):
        if estimator_loss_coef <= 0:
            raise ValueError("속도 추정기 손실 계수는 양수여야 합니다.")
        super().__init__(*args, **kwargs)
        if not isinstance(self._raw_actor, VelocityActor):
            raise TypeError("VelocityPPO에는 VelocityActor가 필요합니다.")
        self.estimator_loss_coef = estimator_loss_coef
        self._velocity_sse = torch.zeros(3, device=self.device)
        self._velocity_error = torch.zeros(3, device=self.device)
        self._velocity_samples = 0

    def act(self, obs):
        actions = super().act(obs)
        with torch.no_grad():
            error = self._raw_actor.estimate_velocity(obs) - obs["velocity_target"]
            self._velocity_sse += error.square().sum(0)
            self._velocity_error += error.sum(0)
            self._velocity_samples += error.shape[0]
            recorder = getattr(self, "record_velocity_context", None)
            if recorder is not None:
                recorder(error)
        return actions

    def update(self) -> dict[str, float]:
        """Run optimization epochs over stored batches and return mean losses."""
        mean_value_loss = 0
        mean_estimator_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        # Get mini-batch generator
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over mini-batches
        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            # Check if we should normalize advantages per mini-batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)  # type: ignore

            # Perform symmetric augmentation if enabled
            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            # Optionally use mixed precision for the forward pass and loss computation
            with torch.amp.autocast(  # type: ignore
                device_type=torch.device(self.device).type, enabled=self.use_mixed_precision, dtype=torch.bfloat16
            ):
                # Recompute actions log prob and entropy for current batch of transitions
                # Note: We need to do this because we updated the policy with new parameters
                self.actor(
                    batch.observations,
                    masks=batch.masks,
                    hidden_state=batch.hidden_states[0],
                    stochastic_output=True,
                )
                actions_log_prob = self.actor.get_output_log_prob(batch.actions)  # type: ignore
                values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
                # Note: We only keep the following tensors for the original samples in case of symmetry augmentation
                distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
                entropy = self.actor.output_entropy[:original_batch_size]

                # Compute KL divergence and adapt the learning rate
                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.inference_mode():
                        kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)  # type: ignore
                        kl_mean = torch.mean(kl)

                        # Reduce the KL divergence across all GPUs
                        if self.is_multi_gpu:
                            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                            kl_mean /= self.gpu_world_size

                        # Update the learning rate only on the main process
                        if self.gpu_global_rank == 0:
                            if kl_mean > self.desired_kl * 2.0:
                                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                                self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                        # Update the learning rate for all GPUs
                        if self.is_multi_gpu:
                            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                            torch.distributed.broadcast(lr_tensor, src=0)
                            self.learning_rate = lr_tensor.item()

                        # Update the learning rate for all parameter groups
                        for param_group in self.optimizer.param_groups:
                            param_group["lr"] = self.learning_rate

                # Surrogate loss
                ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))  # type: ignore
                surrogate = -torch.squeeze(batch.advantages) * ratio  # type: ignore
                surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(  # type: ignore
                    ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
                )
                surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

                # Value function loss
                if self.use_clipped_value_loss:
                    value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                    value_losses = (values - batch.returns).pow(2)
                    value_losses_clipped = (value_clipped - batch.returns).pow(2)
                    value_loss = torch.max(value_losses, value_losses_clipped).mean()
                else:
                    value_loss = (batch.returns - values).pow(2).mean()

                loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()

                estimator_loss = self._raw_actor.supervised_loss(batch.observations)
                loss = loss + self.estimator_loss_coef * estimator_loss

                # RND loss
                rnd_loss = self.rnd.compute_loss(batch.observations[:original_batch_size]) if self.rnd else None  # type: ignore

                # Symmetry loss
                if self.symmetry:
                    symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                    if self.symmetry.use_mirror_loss:
                        loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            # Compute the gradients for PPO
            self.optimizer.zero_grad()
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd:
                self.rnd.optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_estimator_loss += estimator_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Update the normalizers
        obs = self.storage.observations.flatten(0, 1)
        self.actor.update_normalization(obs)  # type: ignore
        self.critic.update_normalization(obs)  # type: ignore
        if self.rnd:
            self.rnd.update_normalization(obs)  # type: ignore

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Construct the loss dictionary
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        loss_dict["velocity_mse"] = mean_estimator_loss / num_updates
        # 실행 당시(업데이트 이전) 추정 오차를 별도로 기록합니다.
        samples = torch.tensor(float(self._velocity_samples), device=self.device)
        if self.is_multi_gpu:
            for metric in (self._velocity_sse, self._velocity_error, samples):
                torch.distributed.all_reduce(metric)
        if samples.item() > 0:
            rmse = (self._velocity_sse / samples).sqrt()
            bias = self._velocity_error / samples
            for axis, value in zip("xyz", rmse, strict=True):
                loss_dict[f"velocity_rollout_rmse_{axis}"] = value.item()
            for axis, value in zip("xyz", bias, strict=True):
                loss_dict[f"velocity_rollout_bias_{axis}"] = value.item()
        self._velocity_sse.zero_()
        self._velocity_error.zero_()
        self._velocity_samples = 0

        # Clear the storage
        self.storage.clear()

        return loss_dict


class ContextVelocityPPO(VelocityPPO):
    """정책/추정 손실은 기존과 동일. rollout 오차를 상황별로 별도 집계합니다."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.velocity_context_provider = None
        self.velocity_context_statistics = {}

    def record_velocity_context(self, error):
        if self.velocity_context_provider is None:
            return
        for name, mask in self.velocity_context_provider().items():
            if mask.shape != error.shape[:1] or mask.dtype != torch.bool:
                raise ValueError("추정기 진단 mask는 환경별 bool이어야 합니다.")
            if name not in self.velocity_context_statistics:
                # act는 inference_mode 안에서 실행되지만 update는 그 밖에서 통계를 비웁니다.
                with torch.inference_mode(False):
                    self.velocity_context_statistics[name] = torch.zeros(7, device=self.device)
            sums = self.velocity_context_statistics[name]
            weight = mask[:, None]
            sums[:3] += (error.square() * weight).sum(0)
            sums[3:6] += (error * weight).sum(0)
            sums[6] += mask.sum()

    def update(self):
        result = super().update()
        for name, sums in self.velocity_context_statistics.items():
            if self.is_multi_gpu:
                torch.distributed.all_reduce(sums)
            count = sums[6].item()
            result[f"velocity_context_{name}_samples"] = count
            if count:
                for i, axis in enumerate("xyz"):
                    result[f"velocity_context_{name}_rmse_{axis}"] = (sums[i] / count).sqrt().item()
                    result[f"velocity_context_{name}_bias_{axis}"] = (sums[3 + i] / count).item()
            sums.zero_()
        return result
