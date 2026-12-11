"""특권 교사의 출력 분포와 학생의 행동·실제 선속도 지도학습입니다.

RSL-RL Distillation의 관측/정답 저장·체크포인트·모델 구성을 재사용합니다.
PPO 보상/크리틱 손실은 학생 업데이트에 사용하지 않습니다.
"""

import torch
from rsl_rl.algorithms import Distillation
from rsl_rl.modules.distribution import GaussianDistribution
from torch import nn

from s10_locomotion.velocity_learning import VelocityActor


class JointGroupGaussianDistribution(GaussianDistribution):
    """다리 탐색만 완화하고 직접 바퀴 출력의 초기 탐색 폭은 유지합니다."""

    def __init__(self, output_dim, init_std, wheel_init_std, **kwargs):
        if output_dim != 16 or init_std <= 0 or wheel_init_std <= 0:
            raise ValueError("S10의 양수인 다리/바퀴 탐색 표준편차와 16개 출력이 필요합니다.")
        super().__init__(output_dim, init_std=init_std, **kwargs)
        with torch.no_grad():
            if self.std_type == "log":
                self.log_std_param[12:] = torch.tensor(wheel_init_std).log()
            else:
                self.std_param[12:] = wheel_init_std


class VelocityStudentActor(VelocityActor):
    """기존 추정기/MLP에 결정론적 행동과 RSL logger용 0 표준편차만 적용합니다."""

    @property
    def output_std(self):
        return next(self.parameters()).new_zeros(16)


class VelocityDistillation(Distillation):
    def __init__(self, *args, num_mini_batches=4, estimator_loss_coef=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self._raw_student, VelocityActor) or self.student.is_recurrent:
            raise TypeError("v8 학생은 기존 10프레임 VelocityActor를 사용합니다.")
        if num_mini_batches < 1 or estimator_loss_coef <= 0:
            raise ValueError("minibatch 수와 속도 지도학습 계수는 양수여야 합니다.")
        self.num_mini_batches = num_mini_batches
        self.estimator_loss_coef = estimator_loss_coef
        self._raw_teacher.requires_grad_(False)
        # 학생은 결정론적으로 행동합니다. PPO용 탐색 표준편차를 모방으로 학습하지 않습니다.
        if self._raw_student.distribution is not None:
            self._raw_student.distribution.requires_grad_(False)
        self._velocity_sse = torch.zeros(3, device=self.device)
        self._velocity_bias = torch.zeros_like(self._velocity_sse)
        self._samples = 0

    def act(self, obs):
        with torch.no_grad():
            self.transition.actions = self.student(obs).detach()
            self.transition.privileged_actions = self.teacher(obs).detach()
            error = self._raw_student.estimate_velocity(obs) - obs["velocity_target"]
            self._velocity_sse += error.square().sum(0)
            self._velocity_bias += error.sum(0)
            self._samples += len(error)
        self.transition.observations = obs
        return self.transition.actions

    def update(self):
        obs = self.storage.observations.flatten(0, 1)
        targets = self.storage.privileged_actions.flatten(0, 1)
        count = obs.batch_size[0]
        if self.num_mini_batches > count:
            raise ValueError("minibatch 수가 표본 수보다 많습니다.")
        totals = dict(behavior_legs=0.0, behavior_wheels=0.0, velocity_mse=0.0)
        updates = 0
        for _ in range(self.num_learning_epochs):
            permutation = torch.randperm(count, device=self.device)
            for ids in permutation.tensor_split(self.num_mini_batches):
                batch = obs[ids]
                action = self.student(batch)
                error = (action - targets[ids].detach()).square()
                legs, wheels = error[:, :12].mean(), error[:, 12:].mean()
                velocity = self._raw_student.supervised_loss(batch)
                # 12:4 차원 수 때문에 바퀴 모방 오차가 묻히지 않게 그룹별 평균을 사용합니다.
                loss = 0.5 * (legs + wheels) + self.estimator_loss_coef * velocity
                if not torch.isfinite(loss):
                    raise RuntimeError("v8 학생 지도학습 손실에 NaN/Inf가 있습니다.")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                if self.max_grad_norm:
                    nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
                self.optimizer.step()
                for name, value in (("behavior_legs", legs), ("behavior_wheels", wheels), ("velocity_mse", velocity)):
                    totals[name] += value.item()
                updates += 1
        metrics = {name: total / updates for name, total in totals.items()}
        samples = torch.tensor(float(self._samples), device=self.device)
        if self.is_multi_gpu:
            for value in (self._velocity_sse, self._velocity_bias, samples):
                torch.distributed.all_reduce(value)
        if samples > 0:
            for i, axis in enumerate("xyz"):
                metrics[f"velocity_rollout_rmse_{axis}"] = (self._velocity_sse[i] / samples).sqrt().item()
                metrics[f"velocity_rollout_bias_{axis}"] = (self._velocity_bias[i] / samples).item()
        self._velocity_sse.zero_()
        self._velocity_bias.zero_()
        self._samples = 0
        self.student.update_normalization(obs)
        self.storage.clear()
        self.num_updates += 1
        return metrics
