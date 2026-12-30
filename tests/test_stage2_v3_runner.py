"""Stage2 V3 checkpoint metadata and synthetic CPU tensors only."""

from types import SimpleNamespace

import pytest
import test_stage1_v26 as v26
import torch
from tensordict import TensorDict

from isaaclab.managers import ObservationManager

from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

from isaaclab_tasks.utils import resolve_task_config

import s10_locomotion.tasks  # noqa: F401
from s10_locomotion import baseline_runner as runner
from s10_locomotion.holding_ppo import Stage2ModeStats, _sample_actor_gradients
from s10_locomotion.sensor_symmetry import SensorReflection
from s10_locomotion.stop_smoothness import WEIGHT_KEY, StopSmoothness
from s10_locomotion.training import create_training_runner, v19_training_args

pytestmark = pytest.mark.unit
TASK = "Research-S10-Stage2V3-Unified"


def config(task=TASK, *, play=False):
    overrides = () if play else tuple(v19_training_args(["--task", task])[2:])
    return resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=overrides, play_mode=play)


def test_controller_runner_and_resume_agree(monkeypatch):
    monkeypatch.setattr(v26, "config", lambda _: config())
    env, term, _, _, agent = v26.fixture(monkeypatch)
    term.stop.fill_(True)
    term.controller.state[:] = torch.tensor([1, 2, 2, 3])
    term.full_hold.active[2] = True
    manager = ObservationManager(env.cfg.observations, env)
    obs = TensorDict(manager.compute(update_history=True), batch_size=[4])
    states = obs["policy"][:, -71:][:, 57:60]
    assert states.tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]]
    agent = handle_deprecated_rsl_rl_cfg(agent, "5.5.1")
    agent.device = "cpu"
    agent.num_steps_per_env = 2
    wrapper = SimpleNamespace(
        unwrapped=env,
        cfg=env.cfg,
        num_envs=4,
        num_actions=16,
        device="cpu",
        get_observations=lambda: obs,
        reset=lambda: (obs, {}),
    )
    instance = create_training_runner(wrapper, agent)
    alg = instance.alg
    assert alg.stage2 and alg.stable_holding and alg.smoother is not None and alg.sensor_mirror is not None
    scales = alg.rollout_observations(obs)[runner.NOISE_SCALE_KEY]
    assert (scales > 0).sum(1).tolist() == [16, 12, 12, 16]
    infos = {}
    monkeypatch.setattr(runner.OnPolicyRunner, "save", lambda self, path, data: infos.update(data))
    monkeypatch.setattr(runner.OnPolicyRunner, "load", lambda *a, **kw: None)
    monkeypatch.setattr(runner.torch, "load", lambda *a, **kw: {"infos": infos, "iter": 99})
    instance.current_learning_iteration = 99
    term.mode_levels[:, 1] = 1
    instance.save("synthetic.pt")
    assert infos["s10_stage2_v3_profile"] == runner.training_profile(env.cfg)
    assert "s10_stage2_v1_profile" not in infos and "s10_v28_profile" not in infos
    term.mode_levels.zero_()
    instance.load("synthetic.pt")
    assert (term.mode_levels[:, 1] == 1).all() and instance.current_learning_iteration == 100


def test_training_guards_and_contract(monkeypatch):
    for override in (
        "env.stage1_revision=28",
        "env.stage2_revision=1",
        "env.balanced_training=false",
        "agent.initial_v19_checkpoint=old.pt",
    ):
        with pytest.raises(ValueError, match="Stage2"):
            v19_training_args(["--task", TASK, override])
    cfg, agent = config()
    cfg.validate()
    assert agent.max_iterations == 5000
    assert cfg.balanced_training and cfg.deceleration_noise_scale == 0.05
    contract = runner.control_contract(cfg)
    assert contract["stage2_revision"] == 3 and contract["command_profile"] == "accel_ramp"
    assert contract["holding_order"][-1] == "StableHolding"
    assert contract["rewards"]["posture"]["params"] == cfg.rewards.posture.params
    saved_motion = contract["rewards"]["hold_leg_motion"]["params"]
    for key in ("pose_deadband_rad", "pose_scale_rad", "pose_weight"):
        assert saved_motion[key] == cfg.rewards.hold_leg_motion.params[key]
        saved_motion[key] *= 1.1
        with pytest.raises(ValueError, match="contract differs"):
            runner.validate_contract(cfg, contract)
        saved_motion[key] = cfg.rewards.hold_leg_motion.params[key]
    assert runner._profile_prefix(cfg) == "s10_stage2_v3"
    profile = runner.training_profile(cfg)
    assert profile["command_profile"] == cfg.command_profile and profile["mode_schedule"] == cfg.mode_schedule
    playback, _ = config(play=True)
    runner.prepare_playback_contract(playback, contract)
    resume = object.__new__(runner.SensorHistoryRunner)
    resume.env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=cfg))
    for task in ("Research-S10-Stage2V1-Unified", "Research-S10-Stage1V28-Walk"):
        old, _ = config(task)
        saved = runner.control_contract(old)
        assert "command_profile" not in saved and "command_profile" not in runner.training_profile(old)
        with pytest.raises(ValueError, match="contract differs"):
            runner.prepare_playback_contract(old, contract)
        with pytest.raises(ValueError, match="contract differs"):
            runner.prepare_playback_contract(playback, saved)
        monkeypatch.setattr(
            runner.torch, "load", lambda *a, data=saved, **kw: {"infos": {"s10_control_contract": data}}
        )
        with pytest.raises(ValueError, match="contract differs"):
            resume.load("synthetic.pt")
    infos = {
        "s10_control_contract": contract,
        "s10_stage2_v1_profile": profile,
        "s10_stage2_v1_training_mix": runner.digest(profile),
    }
    monkeypatch.setattr(runner.torch, "load", lambda *a, **kw: {"infos": infos})
    with pytest.raises(ValueError, match="training profile"):
        resume.load("synthetic.pt")


def test_stable_actor_ownership_and_quiet_weights():
    cfg, _ = config()
    state = torch.tensor([0, 1, 2, 2, 2, 2, 2, 3])
    stable = torch.tensor([False, False, False, True, True, True, True, False])
    quiet = torch.zeros(8, 3)
    leg_std = torch.tensor([1.0, 0.05, 0.05, 0.025, 0.05, 0.025, 0.05, 0.05])
    term = SimpleNamespace(
        cfg=cfg.commands.base_velocity,
        stop=state != 0,
        robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_w=quiet, root_ang_vel_b=quiet)),
        controller=SimpleNamespace(state=state, holding=state == 2, MOVING=0, DECELERATION=1, HOLDING=2),
        full_hold=SimpleNamespace(active=stable, active_legs=True, released=torch.zeros_like(stable)),
        preparing=torch.arange(8) == 4,
        pending_disturbance=(torch.arange(8) == 5).long(),
        gait_amplitude=(torch.arange(8) == 6).float(),
        action_noise_scales=lambda: torch.stack((leg_std, torch.ones(8))),
        _settle_age=torch.full((8,), 3.0),
    )
    alg = SimpleNamespace(
        command=term,
        device="cpu",
        noise_slices=[slice(0, 12), slice(12, 16)],
        mask_wheels=True,
        smoother=StopSmoothness(cfg, "cpu"),
        storage=SimpleNamespace(actions=torch.zeros(1, 8, 16)),
    )
    policy = torch.zeros(8, 5, 71)
    policy[:, :-1, 59] = 1  # Prior states must not count toward the current rollout.
    policy[:, -1, 57:60] = torch.stack((state != 2, (state == 2) & ~stable, stable), dim=1)
    policy[:, -1, 68:70] = torch.tensor([[1, 0], [0, 1]] * 4)
    obs = {"policy": policy.flatten(1)}
    reflected = SensorReflection(cfg, "cpu").policy(obs["policy"]).view_as(policy)
    assert torch.equal(reflected[:, :, 57:60], policy[:, :, 57:60])
    assert torch.equal(alg.smoother.perturb(obs["policy"]).view_as(policy)[:, :, 41:], policy[:, :, 41:])
    batch = runner.PreparedStopPPO.rollout_observations(alg, obs)
    scales = batch[runner.NOISE_SCALE_KEY]
    torch.testing.assert_close(scales[:, :12], leg_std[:, None].expand(-1, 12))
    assert torch.equal(scales[:, 12:] == 0, (state == 2)[:, None].expand(-1, 4))
    assert batch[WEIGHT_KEY].flatten().tolist() == [0, 1, 1, 1, 0, 0, 0, 0]
    assert batch[runner.PHASE_KEY].flatten().tolist() == state.tolist()
    rows = (~term.preparing).nonzero().flatten()
    stats = Stage2ModeStats(obs["policy"], rows, rows, torch.zeros(len(rows)), stable_holding=True)
    out = {}
    stats.write(out, False)
    assert out["Stage2/PPO/Drive/stable_actor_rows"] == 1 and out["Stage2/PPO/Walk/stable_actor_rows"] == 2
    assert out["Stage2/PPO/Drive/full_rows"] == out["Stage2/PPO/Walk/full_rows"] == 0
    term.full_hold.active_legs = False
    legacy = runner.PreparedStopPPO.rollout_observations(alg, obs)
    assert not legacy[runner.NOISE_SCALE_KEY][stable].any() and not legacy[WEIGHT_KEY][stable].any()


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_gradient_probe_preserves_backward_and_rng(weight):
    mean = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    std = torch.nn.Parameter(torch.tensor(1.0))
    alg = SimpleNamespace(actor=torch.nn.ParameterList([mean, std]), is_multi_gpu=False, update_stats={})
    surrogate = 3 * mean[0] + 4 * std
    smooth = -weight * mean[0]
    state = torch.get_rng_state()
    _sample_actor_gradients(alg, surrogate, smooth)
    assert mean.grad is None and std.grad is None
    assert torch.equal(state, torch.get_rng_state())
    prefix = "Stage2/PPO/Gradient/"
    assert alg.update_stats[prefix + "surrogate_norm"] == 5.0
    assert alg.update_stats[prefix + "smooth_norm"] == weight
    if weight:
        assert alg.update_stats[prefix + "cosine"] == pytest.approx(-0.6)
    else:
        assert prefix + "cosine" not in alg.update_stats
    (surrogate + smooth).backward()
    torch.testing.assert_close(mean.grad, torch.tensor([3.0 - weight, 0.0]))
    assert std.grad == 4.0


@pytest.mark.parametrize("settled", [False, True])
def test_v3_synthetic_ppo_including_all_stable_minibatch(monkeypatch, settled):
    """No saved policy or physics. Exercise two on-policy samples from each of four fake robots."""
    monkeypatch.setattr(v26, "config", lambda _: config())
    env, term, leg, wheel, agent = v26.fixture(monkeypatch)
    term.mode.reset(slice(None), torch.tensor([True, False, True, False]))
    term.stop.fill_(True)
    term.controller.state.fill_(term.controller.HOLDING)
    term.full_hold.active.fill_(settled)
    term.full_hold.wheel_age.fill_(120)
    term._settle_age.fill_(2.4 if settled else 0)
    term.preparing.zero_()
    term.pending_disturbance.zero_()
    manager = ObservationManager(env.cfg.observations, env)
    obs = TensorDict(manager.compute(update_history=True), batch_size=[4])
    agent = handle_deprecated_rsl_rl_cfg(agent, "5.5.1")
    agent.device = "cpu"
    agent.num_steps_per_env = 2
    agent.algorithm.num_learning_epochs = agent.algorithm.num_mini_batches = 1
    wrapper = SimpleNamespace(
        unwrapped=env,
        cfg=env.cfg,
        num_envs=4,
        num_actions=16,
        device="cpu",
        get_observations=lambda: obs,
        reset=lambda: (obs, {}),
    )
    alg = create_training_runner(wrapper, agent).alg
    before = [p.detach().clone() for p in alg.actor.parameters()]
    with torch.inference_mode():
        for _ in range(2):
            actions = alg.act(obs)
            assert not actions[:, 12:].any() and actions[:, :12].any()
            leg.process_actions(actions[:, :12])
            wheel.process_actions(actions[:, 12:])
            assert wheel.held.all() and not leg.motor.frozen.any()
            obs = TensorDict(manager.compute(update_history=True), batch_size=[4])
            alg.process_env_step(obs, torch.arange(1, 5).float(), torch.zeros(4, dtype=torch.long), {})
        alg.compute_returns(obs)
    losses = alg.update()
    stats = alg.update_stats
    assert all(torch.isfinite(torch.as_tensor(v)) for v in losses.values())
    assert stats["actor_rows"] == stats["critic_rows"] == 8
    assert stats["full_rows"] == 0 and stats["Holding/wheel_std"] == 0
    assert stats["Holding/leg_std"] > 0 and stats["Holding/kl"] < 1e-4
    for mode in ("Drive", "Walk"):
        assert stats[f"Stage2/PPO/{mode}/stable_actor_rows"] == (4 if settled else 0)
    assert stats["Stage2/PPO/Gradient/surrogate_norm"] > 0
    assert (stats["Stage2/PPO/Gradient/smooth_norm"] > 0) == settled
    assert any(not torch.equal(p, q) for p, q in zip(alg.actor.parameters(), before, strict=True))
