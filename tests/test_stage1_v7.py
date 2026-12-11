"""v7 관측·지도학습·PPO·체크포인트·추론 계약. 물리 step/runner.learn은 금지합니다."""

import copy
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
import yaml
from tensordict import TensorDict
from test_stage1_v5 import wrapped_fixture

from isaaclab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg

from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

from s10_locomotion.playback import parse_args, prepare_configs, validate_checkpoint_revision
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v6 import S10Stage1DriveV6EnvCfg, S10Stage1WalkV6EnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v7 import (
    S10Stage1DriveV7EnvCfg,
    S10Stage1DriveV7OracleEnvCfg,
    S10Stage1DriveV7OraclePPORunnerCfg,
    S10Stage1DriveV7PPORunnerCfg,
    S10Stage1WalkV7EnvCfg,
    S10Stage1WalkV7OracleEnvCfg,
    S10Stage1WalkV7OraclePPORunnerCfg,
    S10Stage1WalkV7PPORunnerCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.symmetry import augment
from s10_locomotion.training import create_playback_runner, create_training_runner
from s10_locomotion.velocity_learning import VelocityPPO


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def v7_fixture(walking=False, oracle=False):
    env, term, wrapped, old_obs, calls = wrapped_fixture(walking)
    configs = {
        (False, False): (S10Stage1DriveV7EnvCfg, S10Stage1DriveV7PPORunnerCfg),
        (True, False): (S10Stage1WalkV7EnvCfg, S10Stage1WalkV7PPORunnerCfg),
        (False, True): (S10Stage1DriveV7OracleEnvCfg, S10Stage1DriveV7OraclePPORunnerCfg),
        (True, True): (S10Stage1WalkV7OracleEnvCfg, S10Stage1WalkV7OraclePPORunnerCfg),
    }
    env_type, agent_type = configs[walking, oracle]
    env.cfg = wrapped.cfg = env_type()
    history = 1 if oracle else 10
    dims = env.observation_manager.group_obs_term_dim
    dims["policy"] = [(history * shape[0],) for shape in dims["policy"]]
    env.observation_manager.active_terms["velocity_target"] = ["base_lin_vel"]
    dims["velocity_target"] = [(3,)]
    frame = old_obs["policy"].shape[-1]
    obs = TensorDict(
        {
            "policy": torch.randn(4, history * frame),
            "critic": old_obs["critic"].clone(),
            "velocity_target": torch.randn(4, 3),
        },
        batch_size=[4],
    )
    # 실제 critic의 첫 관측은 몸통 선속도입니다.
    obs["critic"][:, :3] = obs["velocity_target"]
    wrapped.get_observations = lambda: obs
    cfg = handle_deprecated_rsl_rl_cfg(agent_type(), "5.5.1")
    cfg.device = "cpu"
    cfg.num_steps_per_env = 2
    cfg.algorithm.num_learning_epochs = 1
    cfg.algorithm.num_mini_batches = 1
    return env, term, wrapped, obs, cfg, calls


@pytest.mark.parametrize("walking", (False, True))
@pytest.mark.parametrize("oracle", (False, True))
def test_v7_config_changes_observations_only_and_registers_tasks(walking, oracle):
    env, _, _, _, agent, _ = v7_fixture(walking, oracle)
    baseline = (S10Stage1WalkV6EnvCfg if walking else S10Stage1DriveV6EnvCfg)()
    env.cfg.validate()
    for name in ("scene", "actions", "rewards", "commands", "events", "curriculum", "terminations"):
        assert getattr(env.cfg, name).to_dict() == getattr(baseline, name).to_dict()
    assert env.cfg.observations.critic.to_dict() == baseline.observations.critic.to_dict()
    assert agent.actor.hidden_dims == [512, 256, 128]
    assert agent.actor_initial_checkpoint is None
    assert agent.obs_groups["critic"] == ["critic"]
    mode = "Walk" if walking else "Drive"
    spec = gym.spec(f"Research-S10-Stage1V7-{mode}{'-Oracle' if oracle else ''}")
    assert "env_cfg_v7:" in spec.kwargs["env_cfg_entry_point"]


@pytest.mark.parametrize("walking", (False, True))
def test_actor_estimator_inputs_and_privileged_information_do_not_leak(walking):
    _, _, wrapped, obs, cfg, _ = v7_fixture(walking)
    runner = create_training_runner(wrapped, cfg)
    actor = runner.alg.get_policy()
    assert isinstance(runner.alg, VelocityPPO)
    assert actor.mlp[0].in_features == (62 if walking else 60)
    minimal = TensorDict({"policy": obs["policy"]}, batch_size=[4])
    torch.testing.assert_close(actor(obs), actor(minimal))
    changed = obs.clone()
    changed["critic"].add_(1000)
    changed["velocity_target"].add_(1000)
    torch.testing.assert_close(actor(obs), actor(changed))
    # 명령·바퀴 위치·보행 위상은 속도 추정기 입력이 아닙니다.
    changed = obs.clone()
    frames = changed["policy"].view(4, 10, actor.frame_dim)
    frames[..., 6:9] += 500
    frames[..., 21:25] += 500
    if walking:
        frames[..., 57:] += 500
    torch.testing.assert_close(actor.estimate_velocity(obs), actor.estimate_velocity(changed))
    inputs = []
    handle = actor.estimator.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
    actor.estimate_velocity(obs)
    handle.remove()
    expected = obs["policy"].view(4, 10, actor.frame_dim).flip(1)[..., actor.estimator_indices].flatten(1)
    torch.testing.assert_close(inputs[0], expected)
    assert inputs[0].shape == (4, 500)


def test_only_supervised_loss_updates_estimator_and_policy_loss_updates_actor():
    _, _, wrapped, obs, cfg, _ = v7_fixture()
    actor = create_training_runner(wrapped, cfg).alg.get_policy()
    actor(obs).square().mean().backward()
    assert all(p.grad is None for p in actor.estimator.parameters())
    assert any(p.grad is not None for p in actor.mlp.parameters())
    actor.zero_grad(set_to_none=True)
    actor.supervised_loss(obs).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.estimator.parameters())
    assert all(p.grad is None for p in actor.mlp.parameters())


@pytest.mark.parametrize("walking", (False, True))
@pytest.mark.parametrize("oracle", (False, True))
def test_history_and_velocity_target_mirror_twice_returns_original(walking, oracle):
    _, _, wrapped, obs, _, _ = v7_fixture(walking, oracle)
    actions = torch.randn(4, 16)
    mirrored, mirrored_actions = augment(wrapped, obs, actions)
    twice, twice_actions = augment(wrapped, mirrored[4:], mirrored_actions[4:])
    torch.testing.assert_close(twice[4:], obs)
    torch.testing.assert_close(twice_actions[4:], actions)
    torch.testing.assert_close(mirrored["velocity_target"][4:], obs["velocity_target"] * torch.tensor([1, -1, 1]))
    if not oracle:
        width = 59 if walking else 57
        old = obs["policy"].view(4, 10, width)
        new = mirrored["policy"][4:].view(4, 10, width)
        torch.testing.assert_close(new[..., :3], old[..., :3] * torch.tensor([-1, 1, -1]))
        if walking:
            torch.testing.assert_close(new[..., -2:], -old[..., -2:])


def read_sensor(env):
    return env.sensor


def test_native_history_does_not_advance_on_reads_and_partial_reset_discards_old_episode():
    group = ObservationGroupCfg(history_length=10, flatten_history_dim=True, history_order="time")
    group.sensor = ObservationTermCfg(func=read_sensor)
    env = SimpleNamespace(
        num_envs=2, device="cpu", sensor=torch.tensor([[1.0], [10.0]]), sim=SimpleNamespace(is_playing=lambda: True)
    )
    manager = ObservationManager({"policy": group}, env)
    first = manager.compute(update_history=True)["policy"]
    assert first[0].eq(1).all() and first[1].eq(10).all()
    env.sensor[:] = torch.tensor([[2.0], [20.0]])
    second = manager.compute(update_history=True)["policy"].clone()
    assert second[0, -2:].tolist() == [1, 2]
    torch.testing.assert_close(manager.compute()["policy"], second)
    manager.reset(torch.tensor([0]))
    env.sensor[:] = torch.tensor([[3.0], [30.0]])
    third = manager.compute(update_history=True)["policy"]
    assert third[0].eq(3).all()
    assert third[1, -3:].tolist() == [10, 20, 30]


def test_real_ppo_update_adds_mse_keeps_symmetry_and_roundtrips_optimizer(tmp_path):
    env, _, wrapped, obs, cfg, _ = v7_fixture()
    runner = create_training_runner(wrapped, cfg)
    actor = runner.alg.get_policy()
    before = copy.deepcopy(actor.state_dict())
    for _ in range(cfg.num_steps_per_env):
        with torch.inference_mode():
            runner.alg.act(obs)
            runner.alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
    with torch.inference_mode():
        runner.alg.compute_returns(obs)
    losses = runner.alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
    assert losses["velocity_mse"] > 0 and losses["velocity_rollout_rmse_x"] > 0
    assert not torch.equal(before["estimator.0.weight"], actor.state_dict()["estimator.0.weight"])
    assert not torch.equal(before["mlp.0.weight"], actor.state_dict()["mlp.0.weight"])
    checkpoint = tmp_path / "model.pt"
    runner.save(str(checkpoint))
    restored = create_training_runner(wrapped, cfg)
    restored.load(str(checkpoint), map_location="cpu")
    assert restored.alg.optimizer.state
    torch.testing.assert_close(restored.alg.get_policy()(obs), actor(obs))
    assert env.cfg.stage1_revision == 7


@pytest.mark.parametrize("walking", (False, True))
def test_jit_and_onnx_wrappers_include_estimator_and_take_no_privileged_inputs(walking, tmp_path):
    _, _, wrapped, obs, cfg, _ = v7_fixture(walking)
    runner = create_training_runner(wrapped, cfg)
    actor = runner.get_inference_policy()
    with torch.inference_mode():
        expected = actor(obs)
        torch.testing.assert_close(actor.as_onnx()(obs["policy"]), expected)
    runner.export_policy_to_jit(str(tmp_path))
    policy = torch.jit.load(str(tmp_path / "policy.pt"))
    torch.testing.assert_close(policy(obs["policy"]), expected)
    policy.reset()


@pytest.mark.parametrize("walking", (False, True))
def test_real_onnx_export_matches_actor_without_simulation(walking, tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx.reference import ReferenceEvaluator

    _, _, wrapped, obs, cfg, _ = v7_fixture(walking)
    runner = create_training_runner(wrapped, cfg)
    actor = runner.get_inference_policy()
    runner.export_policy_to_onnx(str(tmp_path))
    exported = onnx.load(str(tmp_path / "policy.onnx"))
    onnx.checker.check_model(exported)
    policy_obs = obs["policy"][:1]
    result = ReferenceEvaluator(exported).run(None, {"obs": policy_obs.numpy()})[0]
    with torch.inference_mode():
        expected = actor(obs[:1])
    torch.testing.assert_close(torch.from_numpy(result), expected, atol=1e-5, rtol=1e-4)


def test_oracle_uses_current_true_velocity_and_refuses_estimated_checkpoint(tmp_path):
    _, _, wrapped, obs, cfg, _ = v7_fixture(oracle=True)
    oracle = create_training_runner(wrapped, cfg)
    assert not isinstance(oracle.alg, VelocityPPO)
    assert oracle.alg.get_policy().obs_dim == 60
    changed = obs.clone()
    changed["velocity_target"].add_(2)
    assert not torch.allclose(oracle.alg.get_policy()(obs), oracle.alg.get_policy()(changed))
    _, _, wrapped_est, obs_est, cfg_est, _ = v7_fixture()
    trained = create_training_runner(wrapped_est, cfg_est)
    checkpoint = tmp_path / "model.pt"
    trained.save(str(checkpoint))
    with pytest.raises(ValueError, match="추정/Oracle"):
        oracle.load(str(checkpoint))
    playback = create_playback_runner(wrapped_est, cfg_est)
    playback.load(str(checkpoint), map_location="cpu")
    assert not playback.alg.optimizer.state
    torch.testing.assert_close(playback.get_inference_policy()(obs_est), trained.alg.get_policy()(obs_est))


def test_playback_checks_v7_variant_walking_and_history_metadata(tmp_path):
    env, _, _, _, _, _ = v7_fixture()
    (tmp_path / "params").mkdir()
    path = tmp_path / "params/env.yaml"
    path.write_text(yaml.dump(env.cfg.to_dict()))
    validate_checkpoint_revision(tmp_path / "model.pt", env.cfg)
    with pytest.raises(ValueError, match="추정/Oracle"):
        validate_checkpoint_revision(tmp_path / "model.pt", S10Stage1DriveV7OracleEnvCfg())
    with pytest.raises(ValueError, match="주행/보행"):
        validate_checkpoint_revision(tmp_path / "model.pt", S10Stage1WalkV7EnvCfg())


@pytest.mark.parametrize("walking", (False, True))
@pytest.mark.parametrize("oracle", (False, True))
def test_keyboard_cli_resolves_real_v7_task_and_preserves_history(walking, oracle, tmp_path):
    env, _, _, _, _, _ = v7_fixture(walking, oracle)
    (tmp_path / "params").mkdir()
    (tmp_path / "params/env.yaml").write_text(yaml.dump(env.cfg.to_dict()))
    mode = "Walk" if walking else "Drive"
    task = f"Research-S10-Stage1V7-{mode}{'-Oracle' if oracle else ''}"
    args, overrides = parse_args(["--task", task, "--checkpoint", str(tmp_path / "model.pt")])
    cfg, agent = prepare_configs(args, overrides)
    assert cfg.scene.num_envs == 1 and not cfg.observations.policy.enable_corruption
    assert cfg.observations.policy.history_length == (None if oracle else 10)
    assert agent.algorithm.symmetry_cfg is None
    assert cfg.velocity_source == ("oracle" if oracle else "estimated")
    assert agent.obs_groups["actor"] == (["policy", "velocity_target"] if oracle else ["policy"])
