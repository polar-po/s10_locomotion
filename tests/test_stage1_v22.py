"""V22 CPU fixtures only. No physics, robot files or trained policies are executed."""

import math

import pytest
import test_stage1_v21 as prior
import torch

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.baseline_runner import control_contract, training_profile, validate_contract
from s10_locomotion.playback import configure_keyboard
from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.stop_recovery_cases import make_cases
from s10_locomotion.stop_recovery_evaluation import configure_evaluation
from s10_locomotion.training import v19_training_args

pytestmark = pytest.mark.unit
TASK = "Research-S10-Stage1V22-Drive"


def training_config():
    args = v19_training_args(["--task", TASK])
    return resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=tuple(args[2:]))


@pytest.fixture
def v22(monkeypatch):
    monkeypatch.setattr(prior, "training_config", training_config)
    return prior.control_fixture()


def test_contract():
    old, _ = prior.training_config()
    cfg, agent = training_config()
    cfg.validate()
    assert cfg.stage1_revision == 22 and agent.max_iterations == 5000
    assert agent.experiment_name == "s10_stage1_drive_v22"
    assert cfg.scenario_fractions == old.scenario_fractions
    assert cfg.full_hold == old.full_hold
    assert cfg.rewards.turn_geometry.params != old.rewards.turn_geometry.params
    assert set(vars(cfg.rewards)) == set(vars(old.rewards))
    assert training_profile(cfg)["stop_noise_mix"] == cfg.stop_noise_mix
    saved = control_contract(cfg)
    with pytest.raises(ValueError, match="contract differs"):
        validate_contract(old, saved)
    for keyboard in (True, False):
        other, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True, overrides=())
        if keyboard:
            configure_keyboard(other)
            configure_compact_terrain(other)
        else:
            configure_evaluation(other, make_cases(["flat"], ["initial_stop"], repeats=1), 42)
        other.validate()
        validate_contract(other, saved)
    with pytest.raises(ValueError, match="balanced"):
        v19_training_args(["--task", TASK, "env.balanced_training=false"])


def test_ownership(v22):
    env, term, leg, wheel, _ = v22
    h = term.full_hold
    term.controller.state.fill_(2)
    term.controller.hold.fill_(0.08)
    zero = torch.zeros(4, 12)
    for _ in range(50):
        leg.process_actions(zero)
        prior.motor_step(leg.motor, leg.processed_actions.flip(1))
        term._update_command()
    assert h.active.all()
    term.noise_group[:] = torch.arange(4)
    data = term.robot.data
    data.joint_pos.torch[:, term.leg_ids[0]] += 0.055
    data.joint_vel.torch[1, term.leg_ids[0]] = 0.5
    term.requested[2, 0] = 0.8
    data.joint_pos.torch[3, term.wheel_joint_ids] = 0.7
    for _ in range(5):
        leg.process_actions(zero + 3)
        term._update_command()
    assert term.controller.state.tolist() == [2, 2, 0, 3]
    assert h.slow_release.tolist() == [True, False, False, False]
    assert h.released.tolist() == [True, True, False, False]
    assert not h.age.any() and h.wheel_age.tolist() == [55, 55, 0, 0]
    assert term.action_noise_scales()[0, 0].item() == pytest.approx(0.05)
    leg.process_actions(zero + 1)
    wheel.process_actions(torch.ones(4, 4))
    assert wheel.held.tolist() == [True, True, False, False]
    assert not leg.held.any()
    torch.testing.assert_close(leg.raw_actions[0], torch.full((12,), 1 - math.exp(-0.2)))
    torch.testing.assert_close(leg.raw_actions[1:], torch.ones(3, 12))
    torch.testing.assert_close(h.mean_target, leg.processed_actions)
    term.reset(torch.tensor([0]))
    assert not h.slow_release[0] and h.wheel_age[1] == 55 and not h.wheel_age[0]


def test_ppo_and_history(v22, tmp_path):
    runner, obs, term, leg, wheel = prior.cpu_runner()
    alg = runner.alg
    term.controller.state.fill_(2)
    term.stop.fill_(True)
    term.full_hold.wheel_age.fill_(50)
    term.noise_group[:] = torch.arange(4)
    with torch.inference_mode():
        for i in range(2):
            term.full_hold.active[:] = torch.tensor([False, i == 1, False, True])
            actions = alg.act(obs)
            scale = alg.transition.observations[prior.NOISE_SCALE_KEY]
            assert not scale[:, 12:].any() and not actions[3].any()
            expected = torch.tensor([0.05, 0 if i else 0.025, 0.05, 0])
            torch.testing.assert_close(scale[:, :12], expected[:, None].expand(-1, 12))
            leg.process_actions(actions[:, :12])
            wheel.process_actions(actions[:, 12:])
            alg.process_env_step(obs, torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.zeros(4, dtype=torch.long), {})
        alg.compute_returns(obs)
        s = alg.storage
        torch.testing.assert_close(
            s.returns[0, 1], 2 + alg.gamma * (s.values[1, 1] + alg.lam * (s.returns[1, 1] - s.values[1, 1]))
        )
    losses = alg.update()
    assert all(math.isfinite(value) for value in losses.values())
    stats = alg.update_stats
    assert stats["actor_rows"] == 5 and stats["critic_rows"] == 8 and stats["full_rows"] == 3
    assert stats["Holding/mirror_samples"] == 5 and stats["Holding/wheel_std"] == 0
    assert max(v for k, v in stats.items() if k.endswith("/kl")) < 1e-4
    path = tmp_path / "fake.pt"
    runner.save(path)
    restored, *_ = prior.cpu_runner()
    restored.load(path)
    assert restored.alg.optimizer.param_groups[0]["lr"] == alg.optimizer.param_groups[0]["lr"]
    restored.env.unwrapped.cfg.stop_noise_mix["sensor_factor"] = 0.03
    with pytest.raises(ValueError, match="training mix"):
        restored.load(path)
    prior.test_full_only_critic_update_leaves_actor_and_lr_intact()


def test_noise_is_applied_once_to_new_frame(v22):
    from types import SimpleNamespace

    env, term, leg, _, _ = v22
    group = env.cfg.observations.policy
    assert group.enable_corruption
    h = term.full_hold
    term.controller.state.fill_(2)
    term.noise_group[:] = torch.arange(4)
    term.stop.fill_(True)
    leg.process_actions(torch.zeros(4, 12))
    h.wheel_age.fill_(48)
    term._update_command()
    torch.testing.assert_close(term.sensor_noise_factor, torch.tensor([1.0, 1.0, 0.1, 0.1]))
    torch.testing.assert_close(term.action_noise_scales()[0], torch.tensor([0.05, 0.025, 0.05, 0.025]))
    term.robot.data.projected_gravity_b = SimpleNamespace(torch=torch.zeros(4, 3))
    for field in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
        entry = getattr(group, field)
        assert entry.noise is None
        for name, ids in (("asset_cfg", slice(None)), ("wheel_asset_cfg", term.wheel_joint_ids)):
            if name in entry.params:
                entry.params[name].joint_ids = ids
        group.enable_corruption = False
        clean = entry.func(env, **entry.params).clone()
        group.enable_corruption = True
        torch.manual_seed(42)
        noisy = entry.func(env, **entry.params)
        torch.manual_seed(42)
        a = entry.params["amplitude"]
        assert a > 0
        expected = torch.empty_like(clean).uniform_(-a, a) * term.sensor_noise_factor[:, None]
        torch.testing.assert_close(noisy, clean + expected)
    term.requested[2:, 0] = 1
    term._update_command()
    assert term.sensor_noise_factor.eq(1).all()
    assert term.action_noise_scales()[0, 2:].eq(1).all()
    term.noise_group[3] = 3
    term.reset(torch.tensor([1]))
    assert term.noise_group[3] == 3


def test_cost_scope_and_live_rollout(v22):
    from s10_locomotion.experiment_reports import _v19_progress
    from s10_locomotion.sensor_measurements import sample_snapshot
    from s10_locomotion.tasks.locomotion.config.s10.stage1 import rewards_v21

    env, term, leg, wheel, _ = v22
    term.controller.state[:] = torch.tensor([0, 2, 2, 3])
    term.stop[:] = torch.tensor([False, True, True, True])
    term.command[0, 2] = 1
    term.noise_group[:] = torch.arange(4)
    h = term.full_hold
    h.active[2] = True
    h.wheel_age.fill_(50)

    class Actuators(dict):
        pass

    motors = Actuators(term.robot.actuators)
    term.robot.actuators = motors
    motor_torque = torch.zeros(4, 16)
    motor_torque[:, term.leg_ids[:2]] = torch.tensor([3.0, 4.0])
    motor_torque[:, term.wheel_joint_ids] = 42
    motors.applied_effort = motor_torque
    cost = env.cfg.rewards.joint_torques_l2
    cost.params["asset_cfg"].joint_ids = term.leg_ids
    torch.testing.assert_close(cost.func(env, **cost.params), torch.tensor([25.0, 98.0, 98.0, 25.0]))
    h.wheel_age.zero_()
    torch.testing.assert_close(cost.func(env, **cost.params), torch.tensor([25.0, 25.0, 98.0, 25.0]))
    geo = env.cfg.rewards.turn_geometry
    term.robot.data.joint_pos.torch[:, term.leg_ids[1]] -= 1
    old = rewards_v21.geometry(env, **{k: v for k, v in geo.params.items() if not k.startswith("turn_")})
    current = geo.func(env, **geo.params)
    torch.testing.assert_close(old[1:], current[1:])
    assert current[0] > old[0] > 0 and current[3] == 0
    term.command[0, 2] = 0
    assert geo.func(env, **geo.params)[0] == 0
    leg.process_actions(torch.zeros(4, 12))
    wheel.process_actions(torch.zeros(4, 4))
    cov = term.coverage
    cov.start(1000)
    snapshot = sample_snapshot(term)
    snapshot["torque"][:, 0] = 7
    cov.sample(term, snapshot, torch.ones(4, dtype=torch.bool))
    events = cov.iteration_events()
    assert events["action_holding_seconds"] == pytest.approx(0.02)
    assert events["sensor_full_seconds"] == pytest.approx(0.02)
    assert events["full_peak_integral"] == pytest.approx(0.14)
    assert not any(cov.iteration_events().values())
    assert "V22 다리 PD 인계" in "\n".join(cov.report())
    output = "\n".join(_v19_progress({f"V22/Events/{k}": [(500, v, 0)] for k, v in events.items()}))
    assert "잡음 조건별" in output and "7.00 / 7.00" in output


def test_matched_holding_trials(v22):
    from s10_locomotion.stop_recovery_evaluation import holding_action_sampler

    runner, obs, term, _, _ = prior.cpu_runner()
    policy = runner.alg.actor
    term.controller.state[:] = torch.tensor([2, 2, 2, 0])
    term.full_hold.active[2] = True
    term.full_hold.wheel_age[1] = 50
    settings = dict(start=0.25, taper_start_s=0.15, taper_end_s=0.5, noise_floor=0.05)
    with torch.inference_mode():
        mean = policy(obs)
        samples, scales = holding_action_sampler(policy, term, "cpu", 42, settings)(obs)
        torch.testing.assert_close(scales, torch.tensor([0.25, 0.05, 0, 0]))
        torch.testing.assert_close(term.full_hold.policy_mean, mean[:, :12])
        torch.testing.assert_close(samples[2:], mean[2:])
        torch.testing.assert_close(samples[:, 12:], mean[:, 12:])
        assert not torch.equal(samples[:2, :12], mean[:2, :12])
        torch.testing.assert_close(samples, holding_action_sampler(policy, term, "cpu", 42, settings)(obs)[0])


def test_report_separates_response_from_new_stop(tmp_path):
    import numpy as np
    from test_stop_recovery_evaluation import analyze, arrays

    from s10_locomotion.stop_recovery_analysis import write_report
    from s10_locomotion.stop_recovery_cases import suite_profiles

    assert "full_push_roll" not in suite_profiles("extended")
    assert make_cases(["up15"], ["full_push_roll"], 1)[0]["impulse"]["require_full"]
    rows = arrays(100)
    full = np.zeros((100, 1), bool)
    full[10:25] = full[35:50] = full[80:] = True
    rows["mode"][60:70] = 0
    rows["command_body"][60:70, 0, 2] = 1.0
    rows.update(
        diagnostic_full_holding=full,
        diagnostic_full_span_m=np.full((100, 1), 0.4),
        diagnostic_wheel_since_full_rad=np.zeros((100, 1, 4)),
        diagnostic_slip_approx=np.zeros((100, 1, 4)),
        diagnostic_leg_release_causes=np.zeros((100, 1, 5), bool),
        diagnostic_leg_release_slow=np.zeros((100, 1), bool),
        diagnostic_leg_release_filtered=np.zeros((100, 1), bool),
        diagnostic_leg_pd_applied_rad=np.zeros((100, 1, 12)),
        diagnostic_wheel_center_body_m=np.zeros((100, 1, 4, 3)),
    )
    rows["diagnostic_leg_release_causes"][25, 0, 0] = True
    rows["diagnostic_gyro"][26, 0, 0] = 0.3
    rows["diagnostic_leg_pd_applied_rad"][26, 0, 5] = 0.04
    rows["diagnostic_torque"][20:26, 0, 5] = 4.0
    rows["diagnostic_wheel_center_body_m"][:, :, 0:2, 0] = 0.35
    report = analyze(rows)
    blocks = [r for r in report["state_intervals"] if r["state"] == "FullHolding"]
    assert blocks[0]["last_worst_index"] == 5 and blocks[0]["last_worst_rms_nm"] == 4.0
    assert blocks[0]["release_flags"] == "joint"
    assert blocks[0]["relatch_s"] == 1 and "relatch_s" not in blocks[1]
    summary = report["summary"]
    assert summary["release_target_step_rad"] == 0.04
    assert summary["release_torque_step_nm"] == 4
    assert summary["release_gyro_next_radps"] == 0.3
    assert summary["turn_span_p05_m"] == 0.35
    write_report(tmp_path, [report], {"task": TASK, "protocol": "synthetic", "protocol_sha256": "test"})
    assert "V22 다리 고정" in (tmp_path / "report.md").read_text()


def test_trial_matrix_and_pretraining_plan(capsys):
    import json

    from s10_locomotion.stop_recovery_evaluation import main

    main(["--holding-check", "--task", TASK, "--plan"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["task"] == TASK and plan["total_cases"] == 32 and plan["checkpoint"] is None
    assert plan["protocol"] == "s10_v22_holding_check_1"
    shared = [
        "--terrains",
        "flat",
        "up15",
        "down15",
        "rough3cm",
        "--profiles",
        "initial_stop",
        "restart",
        "turn_left",
        "turn_right",
        "combined_left",
        "combined_right",
        "--repeats",
        "1",
        "--batch-size",
        "8",
        "--plan",
    ]
    main(["--task", prior.TASK, "--holding-trial", "baseline", "smooth", "obs", "action", "both", *shared])
    trials = json.loads(capsys.readouterr().out)
    assert trials["total_cases"] == 120
    assert trials["candidates"][3]["holding_action_scales"]["noise_floor"] == 0.05
    main(["--task", TASK, *shared])
    normal = json.loads(capsys.readouterr().out)
    assert trials["cases"] == normal["cases"] and normal["total_cases"] == 24
    with pytest.raises(SystemExit):
        main(["--task", TASK, "--holding-trial", "smooth", "--plan"])
    with pytest.raises(SystemExit):
        main(["--task", prior.TASK, "--holding-trial", "both", "--deceleration-noise", "mean", "--plan"])
    with pytest.raises(SystemExit):
        main(["--profiles", "full_push_side", "--plan"])


def test_invalid_parameters():
    for group, name, value in (
        ("stop_noise_mix", "fractions", (0.5, 0.25, 0.25, 0.25)),
        ("stop_noise_mix", "action_factor", 0.0),
        ("stop_noise_mix", "sensor_factor", float("nan")),
        ("turn_geometry", "turn_skew_weight", float("nan")),
        ("joint_torques_l2", "peak_extra", -4.0),
    ):
        cfg, _ = training_config()
        target = cfg.stop_noise_mix if group == "stop_noise_mix" else getattr(cfg.rewards, group).params
        target[name] = value
        with pytest.raises(ValueError, match="V22"):
            cfg.validate()


def test_manager_binds_only_leg_torques_and_labels_events(v22):
    from types import SimpleNamespace

    from test_sensor_metrics import RecordingLogger

    from isaaclab.managers import RewardManager

    from s10_locomotion.sensor_metrics import SensorMetricsLogger

    env, term, _, _, _ = v22

    class Motors(dict):
        pass

    motors = Motors(term.robot.actuators)
    motors.applied_effort = torch.ones(4, 16)
    motors.applied_effort[:, term.wheel_joint_ids] = 99
    term.robot.actuators = motors
    term.stop.fill_(False)
    term.controller.state.zero_()
    term.command.zero_()
    names = ("joint_torques_l2", "turn_geometry")
    manager = RewardManager({k: getattr(env.cfg.rewards, k) for k in names}, env)
    torch.testing.assert_close(manager.compute(env.step_dt), torch.full((4,), -2e-5 * 12 * env.step_dt))
    env.common_step_counter = 0
    term.coverage.start(10)
    logger = SensorMetricsLogger(RecordingLogger(), term.diagnostics)
    logger.coverage = term.coverage
    logger.ppo = SimpleNamespace(update_stats={"Moving/mirror_mse": 0.01})
    logger.log(it=0)
    events = {key: value for key, value, _ in logger.wrapped.rows}
    assert events["V22/PPO/Moving/mirror_mse"] == 0.01
    assert events["V22/Events/usual_holding_seconds"] == 0
    assert events["V22/Events/recovery"] == 0
    assert not any(key.startswith("V21/") for key in events)


def test_trial_workers_reconstruct_parent_without_simulation(monkeypatch, tmp_path):
    import json

    from s10_locomotion import stop_recovery_evaluation as evaluation
    from s10_locomotion.validation import training_guard

    runner, _, _, _, _ = prior.cpu_runner()
    fake = tmp_path / "fake.pt"
    runner.save(fake)
    out = tmp_path / "matrix"
    calls = []

    def batch(args, cfg, agent, cases, output):
        calls.append(args.holding_trial)
        output.mkdir()
        (output / "summary.json").write_text(
            json.dumps([dict(case=case, summary=dict(case_id=case["id"])) for case in cases])
        )

    monkeypatch.setattr(training_guard, "active_training", lambda: False)
    monkeypatch.setattr(evaluation, "run_batch", batch)
    monkeypatch.setattr(evaluation, "write_report", lambda *a: None)
    monkeypatch.setattr(evaluation, "write_diagnostic_plots", lambda *a: None)
    monkeypatch.setattr(evaluation.subprocess, "run", lambda argv, **kw: evaluation.main(argv[5:]))
    evaluation.main(
        [
            "--task",
            prior.TASK,
            "--checkpoint",
            str(fake),
            "--holding-trial",
            "baseline",
            "smooth",
            "obs",
            "action",
            "both",
            "--repeats",
            "1",
            "--profiles",
            "initial_stop",
            "--terrains",
            "flat",
            "--output",
            str(out),
        ]
    )
    assert calls == [["baseline"], ["smooth"], ["obs"], ["action"], ["both"]]
    assert len((out / "comparison.csv").read_text().splitlines()) == 6
    assert json.loads((out / "holding_action" / "metadata.json").read_text())["holding_action_scales"]["start"] == 0.25
