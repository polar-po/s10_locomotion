"""ProxyArray·이벤트·RSL-RL 저장/로드 API를 시뮬레이션 없이 확인합니다."""

from types import SimpleNamespace

import torch
import warp as wp
from tensordict import TensorDict

from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils.warp import ProxyArray

from isaaclab_rl.rsl_rl import create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

from s10_locomotion.tasks.locomotion.config.s10.agents.rsl_rl_ppo_cfg import DeeproboticsS10RoughPPORunnerCfg
from s10_locomotion.tasks.locomotion.mdp.events import randomize_rigid_body_inertia
from s10_locomotion.tasks.locomotion.mdp.rewards import track_lin_vel_xy_yaw_frame_exp


def proxy(tensor):
    return ProxyArray(wp.from_torch(tensor))


def test_scripted_quaternion_math_receives_tensor_in_xyzw_order():
    data = SimpleNamespace(
        root_quat_w=proxy(torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 2**-0.5, 2**-0.5]])),
        root_lin_vel_w=proxy(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])),
    )
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)},
        command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[1.0, 0.0, 0.0]]).repeat(2, 1)),
    )
    torch.testing.assert_close(track_lin_vel_xy_yaw_frame_exp(env, 0.5, "base_velocity"), torch.ones(2))


def test_inertia_uses_original_baseline_and_independent_diagonal_samples():
    baseline = torch.eye(3).flatten().repeat(4, 2, 1)
    received = {}
    asset = SimpleNamespace(
        device="cpu",
        num_bodies=2,
        data=SimpleNamespace(body_inertia=proxy(baseline)),
        set_inertias_index=lambda **kwargs: received.update(kwargs),
    )
    env = SimpleNamespace(num_envs=4, device="cpu", scene={"robot": asset})
    asset_cfg = SceneEntityCfg("robot")
    term_cfg = EventTermCfg(func=randomize_rigid_body_inertia, mode="startup", params={"asset_cfg": asset_cfg})
    term = randomize_rigid_body_inertia(term_cfg, env)
    baseline.mul_(9)  # 질량 이벤트가 초기 관성을 바꿔도 원본 초기 관성에서 시작해야 합니다.
    term(env, torch.tensor([1, 3]), asset_cfg, (0.85, 1.15), "scale")
    actual = received["inertias"]
    assert actual.shape == (2, 2, 9)
    diagonal = actual[..., [0, 4, 8]]
    assert ((diagonal >= 0.85) & (diagonal <= 1.15)).all()
    assert not torch.equal(diagonal[..., 0], diagonal[..., 1])
    assert torch.count_nonzero(actual[..., [1, 2, 3, 5, 6, 7]]) == 0
    assert received["env_ids"].tolist() == [1, 3]


def test_rsl_runner_checkpoint_roundtrip_without_environment_steps(tmp_path):
    # 물리 환경을 만들지 않으며 step/learn을 호출하면 실패하게 합니다.
    class TensorOnlyEnv:
        num_envs, num_actions, device, cfg = 2, 16, "cpu", {}

        def get_observations(self):
            return TensorDict({"policy": torch.ones(2, 57), "critic": torch.ones(2, 247)}, batch_size=[2])

        def step(self, _):
            raise AssertionError("이 테스트에서 환경 step은 금지합니다.")

    cfg = handle_deprecated_rsl_rl_cfg(DeeproboticsS10RoughPPORunnerCfg(), "5.5.1")
    cfg.device = "cpu"
    env = TensorOnlyEnv()
    runner = create_rsl_rl_runner(env, cfg)
    with torch.inference_mode():
        before = runner.get_inference_policy()(env.get_observations()).clone()
    checkpoint = tmp_path / "model.pt"
    runner.save(str(checkpoint))
    runner.load(str(checkpoint), map_location="cpu")
    with torch.inference_mode():
        after = runner.get_inference_policy()(env.get_observations())
    assert after.shape == (2, 16)
    torch.testing.assert_close(before, after)
