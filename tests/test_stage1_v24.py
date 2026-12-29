"""V24 contracts and CPU-only synthetic rollout tests."""

import pytest
import test_stage1_v21 as prior
import test_stage1_v22 as v22
import test_stage1_v23 as v23
import torch

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.baseline_runner import NOISE_SCALE_KEY, control_contract, training_profile, validate_contract
from s10_locomotion.playback import configure_keyboard
from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.stop_recovery_cases import make_cases
from s10_locomotion.stop_recovery_evaluation import configure_evaluation
from s10_locomotion.stop_smoothness import WEIGHT_KEY, StopSmoothness, settling_weight
from s10_locomotion.training import v19_training_args

TASK = "Research-S10-Stage1V24-Drive"
pytestmark = pytest.mark.unit


def training_config():
    overrides = v19_training_args(["--task", TASK])[2:]
    return resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=tuple(overrides))


def test_contract():
    cfg, agent = training_config()
    cfg.validate()
    assert agent.max_iterations == 5000 and agent.experiment_name == "s10_stage1_drive_v24"
    assert cfg.balanced_training and cfg.deceleration_noise_scale == 0.05
    old, _ = v23.training_config()
    old.validate()
    assert cfg.turn_mirror_factor == 3 and old.turn_mirror_factor == 2
    assert cfg.rewards.posture.params["holding_weight"] == 0.15 and old.rewards.posture.params["holding_weight"] == 0.2
    assert len([r for r in vars(cfg.rewards).values() if hasattr(r, "weight") and r.weight]) == 17
    contract = control_contract(cfg)
    old_contract = control_contract(old)
    for name in contract.keys() - {"revision", "rewards"}:
        assert old_contract[name] == contract[name]
    assert training_profile(cfg)["stop_smoothness"] == cfg.stop_smoothness
    assert "stop_smoothness" not in training_profile(old)
    with pytest.raises(ValueError, match="contract differs"):
        validate_contract(old, contract)
    for manual in (True, False):
        other, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True, overrides=())
        if manual:
            configure_keyboard(other)
            configure_compact_terrain(other)
        else:
            configure_evaluation(other, make_cases(["flat"], ["initial_stop"], 1), 42)
        other.validate()
        validate_contract(other, contract)
    with pytest.raises(ValueError, match="balanced"):
        v19_training_args(["--task", TASK, "env.balanced_training=false"])


def test_ppo_and_history(monkeypatch, tmp_path):
    monkeypatch.setattr(prior, "training_config", training_config)
    v22.test_ppo_and_history(prior.control_fixture(), tmp_path)


def test_settling_weights(monkeypatch):
    monkeypatch.setattr(prior, "training_config", training_config)
    env, t, *_ = prior.control_fixture()
    p = env.cfg.stop_smoothness
    t.stop.fill_(True)
    t.controller.state[:] = torch.arange(4)
    t._settle_age.fill_(1)
    t.robot.data.root_lin_vel_w.torch.zero_()
    t.robot.data.root_ang_vel_b.torch.zero_()
    assert settling_weight(t, p).tolist() == [0, 1, 1, 0]
    t._settle_age[1] = 0.1
    t.full_hold.active[2] = True
    assert not settling_weight(t, p).any()
    t._settle_age[1] = 0.5
    t.full_hold.active.zero_()
    t.pending_disturbance[2] = 1
    torch.testing.assert_close(settling_weight(t, p), torch.tensor([0.0, 0.5, 0.0, 0.0]))
    t.robot.data.root_lin_vel_w.torch[1, 0] = 0.3
    t.pending_disturbance.zero_()
    t.robot.data.root_ang_vel_b.torch[2, 2] = 0.35
    assert not settling_weight(t, p).any()


def test_spatial_branch_preserves_rollout_and_gaussian(monkeypatch):
    monkeypatch.setattr(prior, "training_config", training_config)
    runner, obs, t, *_ = prior.cpu_runner()
    alg = runner.alg
    t.stop.fill_(True)
    t.controller.state[:] = torch.tensor([1, 2, 2, 3])
    t.full_hold.active[2] = True
    t._settle_age.fill_(1.0)
    t.robot.data.root_lin_vel_w.torch.zero_()
    t.robot.data.root_ang_vel_b.torch.zero_()
    batch = alg.rollout_observations(obs)
    assert batch[WEIGHT_KEY].flatten().tolist() == [1, 1, 0, 0]
    before = batch["policy"].clone()
    a = alg.actor(batch, stochastic_output=True)
    old = alg.actor.output_distribution_params
    logp = alg.actor.get_output_log_prob(a).clone()
    state = torch.get_rng_state()
    loss = alg.smoother.loss(alg.actor, batch)
    assert loss.requires_grad and torch.isfinite(loss) and loss > 0
    assert torch.equal(state, torch.get_rng_state())
    torch.testing.assert_close(old, alg.actor.output_distribution_params)
    torch.testing.assert_close(alg.actor.get_output_log_prob(a), logp)
    assert torch.equal(before, batch["policy"])
    assert alg.smoother.stats[:, 0].tolist() == [1, 1]
    batch[NOISE_SCALE_KEY].zero_()
    assert alg.smoother.loss(alg.actor, batch) == 0


def test_only_sensor_fields_are_perturbed():
    cfg, _ = training_config()
    loss = StopSmoothness(cfg, "cpu")
    delta = loss.perturb(torch.zeros(30, 320)).reshape(30, 5, 64)
    assert not delta[:, :, 6:9].any() and not delta[:, :, 41:].any()
    assert delta[:, :, :6].abs().max() <= 0.025 and delta[:, :, 9:25].abs().max() <= 0.005
    assert delta[:, :, 25:41].abs().max() <= 0.0375
    assert (delta[:, :, 9:41].abs().sum(0) > 0).all()


def test_friction_and_noise_trials(monkeypatch):
    from s10_locomotion.stop_recovery_evaluation import SENSOR_TRIALS, candidate_settings
    from s10_locomotion.tasks.locomotion.config.s10.stage1.stop_training import mixed_policy_sensor

    cfg, _ = training_config()
    cfg.validate()
    before = control_contract(cfg)
    candidate = candidate_settings("baseline", "actor", None, trial="obs_velocity", mu=0.45)
    assert candidate["candidate"] == "holding_obs_velocity__mu_0.45"
    cases = make_cases(["flat"], ["full_push_roll_strong", "full_push_yaw_strong", "full_push_side_strong"], 1)
    assert all(x["impulse"]["require_full"] for x in cases)
    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True, overrides=())
    configure_evaluation(cfg, cases, 42, wheel_mu=0.45)
    params = cfg.events.randomize_rigid_body_material.params
    assert params["static_friction_range"] == (0.45, 0.45)
    assert len(params["asset_cfg"].body_names) == 4
    validate_contract(cfg, before)
    monkeypatch.setattr(prior, "training_config", training_config)
    env, t, *_ = prior.control_fixture()
    env.cfg.observations.policy.enable_corruption = True
    env.cfg._evaluation_noise_sensor = SENSOR_TRIALS["obs_velocity"]
    t.sensor_noise_factor.fill_(1)
    env.cfg.observations.policy.enable_corruption = False
    clean = mixed_policy_sensor(env, "base_ang_vel", 0.2)
    env.cfg.observations.policy.enable_corruption = True
    torch.testing.assert_close(mixed_policy_sensor(env, "base_ang_vel", 0.2), clean)
    env.cfg._evaluation_noise_sensor = "base_ang_vel"
    assert not torch.equal(mixed_policy_sensor(env, "base_ang_vel", 0.2), clean)


def test_training_summary(monkeypatch):
    from s10_locomotion.experiment_reports import _v19_progress
    from s10_locomotion.sensor_measurements import sample_snapshot

    monkeypatch.setattr(prior, "training_config", training_config)
    _, term, leg, wheel, _ = prior.control_fixture()
    term.scenario[:] = 1
    term.noise_group.zero_()
    term.stop.fill_(True)
    leg.process_actions(torch.zeros(4, 12))
    wheel.process_actions(torch.zeros(4, 4))
    cov = term.coverage
    cov.start(1000)
    s = sample_snapshot(term)
    valid = torch.ones(4, dtype=torch.bool)
    term.controller.state.fill_(1)
    cov.sample(term, s, valid)
    term.controller.state.fill_(2)
    cov.sample(term, s, valid)
    term.full_hold.active.fill_(True)
    cov.sample(term, s, valid)
    for i in range(249):
        s["torque"].fill_(3 if i < 40 else 6)
        cov.quality.sample(term, s, valid)
    cov.segments.close([0, 1, 2, 3])
    events = cov.iteration_events()
    assert events["usual_wheel_to_full_s"] == pytest.approx(0.08)
    assert events["usual_full_by_5s"] == 4 and events["long_n"] == 4
    assert events["long_last_rms"] == pytest.approx(24.0)
    lines = _v19_progress({f"V24/Events/{k}": [(500, v, 0)] for k, v in events.items()})
    assert "V24 정지 지연" in "\n".join(lines)
    assert not any(cov.iteration_events().values())


def test_zero_auxiliary_is_equivalent_to_v23_update(monkeypatch):
    # Same synthetic history, rewards, masks, actor weights, mirror settings and RNG.
    def disabled():
        cfg, agent = training_config()
        cfg.stop_smoothness["coefficient"] = 0.0
        cfg.turn_mirror_factor = 2.0
        return cfg, agent

    def step(config):
        monkeypatch.setattr(prior, "training_config", config)
        torch.manual_seed(650)
        runner, obs, t, *_ = prior.cpu_runner()
        alg = runner.alg
        t.stop.fill_(True)
        t.controller.state[:] = torch.tensor([1, 2, 2, 3])
        t.full_hold.active[2] = True
        with torch.inference_mode():
            for _ in range(2):
                alg.act(obs)
                alg.process_env_step(obs, torch.tensor([1.0, 3.0, 2.0, 0.0]), torch.zeros(4, dtype=torch.long), {})
            alg.compute_returns(obs)
        losses = alg.update()
        assert "smoothness" not in losses
        return losses, alg.learning_rate, alg.actor.state_dict(), alg.critic.state_dict()

    torch.testing.assert_close(step(disabled), step(v23.training_config), rtol=0, atol=0)


def test_update_includes_only_active_rows(monkeypatch):
    monkeypatch.setattr(prior, "training_config", training_config)
    runner, obs, t, *_ = prior.cpu_runner()
    alg = runner.alg
    t.stop.fill_(True)
    t.controller.state[:] = torch.tensor([1, 2, 2, 3])
    t.full_hold.active[2] = True
    t._settle_age.fill_(1.0)
    t.robot.data.root_lin_vel_w.torch.zero_()
    t.robot.data.root_ang_vel_b.torch.zero_()
    with torch.inference_mode():
        for _ in range(2):
            alg.act(obs)
            alg.process_env_step(obs, torch.tensor([1.0, 3.0, 2.0, 0.0]), torch.zeros(4, dtype=torch.long), {})
        alg.compute_returns(obs)
    losses = alg.update()
    assert losses["smoothness"] > 0
    stats = alg.update_stats
    assert stats["Deceleration/smooth_samples"] == stats["Holding/smooth_samples"] == 2
    assert stats["Holding/mean_pairs"] == 1 and "Holding/wheel_kl" not in stats
    assert "Recovery/smooth_mse" not in stats and stats["Recovery/mean_pairs"] == 1
    assert stats["Deceleration/kl"] == pytest.approx(
        12 * stats["Deceleration/leg_kl"] + 4 * stats["Deceleration/wheel_kl"], abs=1e-6
    )


def test_auxiliary_masks_gradients():
    from s10_locomotion.baseline_runner import PHASE_KEY

    cfg, _ = training_config()
    loss = StopSmoothness(cfg, "cpu")
    prediction = torch.ones(5, 16, requires_grad=True)
    base = torch.zeros_like(prediction, requires_grad=True)

    class Actor:
        output_distribution_params = (base,)

        def __call__(self, batch, stochastic_output):
            assert not stochastic_output
            return prediction

    batch = {
        "policy": torch.ones(5, 320),
        PHASE_KEY: torch.tensor([[0], [1], [2], [2], [3]]),
        WEIGHT_KEY: torch.ones(5, 1),
        NOISE_SCALE_KEY: torch.ones(5, 16),
    }
    batch[NOISE_SCALE_KEY][2, 12:] = 0
    batch[NOISE_SCALE_KEY][3, :] = 0
    loss.loss(Actor(), batch).backward()
    assert base.grad is None
    assert prediction.grad[1].all() and prediction.grad[2, :12].all()
    assert not prediction.grad[2, 12:].any() and not prediction.grad[[0, 3, 4]].any()


def test_evaluation_candidate_matrix_without_physics(capsys):
    import json

    from s10_locomotion.stop_recovery_evaluation import main

    main(
        [
            "--task",
            TASK,
            "--plan",
            "--holding-trial",
            "baseline",
            "obs",
            "obs_gyro",
            "obs_gravity",
            "obs_position",
            "obs_velocity",
            "--wheel-friction",
            "0.3",
            "0.8",
            "--profiles",
            "full_push_roll_strong",
            "--terrains",
            "flat",
            "--repeats",
            "1",
        ]
    )
    out = capsys.readouterr().out
    plan = json.loads(out[out.index("{") :])
    assert plan["total_cases"] == 12 and len({c["candidate"] for c in plan["candidates"]}) == 12


def test_resume_continues_independent_noise(monkeypatch, tmp_path):
    monkeypatch.setattr(prior, "training_config", training_config)
    runner, *_ = prior.cpu_runner()
    history = torch.zeros(4, 320)
    runner.alg.smoother.perturb(history)
    path = tmp_path / "resume.pt"
    runner.save(path)
    expected = runner.alg.smoother.perturb(history)
    restored, *_ = prior.cpu_runner()
    restored.load(path)
    assert torch.equal(restored.alg.smoother.perturb(history), expected)


def test_friction_readback(monkeypatch):
    import sys
    from types import SimpleNamespace

    from s10_locomotion.stop_recovery_evaluation import verify_wheel_friction

    monkeypatch.setitem(sys.modules, "warp", SimpleNamespace(to_torch=lambda x: x))
    mu = torch.full((2, 1, 7), 0.45)
    view = SimpleNamespace(body_shapes={3: [1, 2], 1: [3], 5: [4], 2: [5]}, get_attribute=lambda name, model: mu)
    robot = SimpleNamespace(_root_view=view, map_body_ids_to_backend=lambda ids: ids)
    term = SimpleNamespace(robot=robot, wheel_ids=[3, 1, 5, 2])
    base = SimpleNamespace(sim=SimpleNamespace(physics_manager=SimpleNamespace(get_model=lambda: None)))
    readback = verify_wheel_friction(base, term, 0.45)
    assert list(readback) == ["fl", "fr", "hl", "hr"] and len(readback["fl"][0]) == 2
    mu[1, 0, 2] = 0.3
    with pytest.raises(RuntimeError, match="fl wheel friction"):
        verify_wheel_friction(base, term, 0.45)
