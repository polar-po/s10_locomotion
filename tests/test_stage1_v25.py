"""CPU-only tests for the separate V25 tasks."""

from types import SimpleNamespace

import pytest
import test_stage1_v21 as prior
import torch
from tensordict import TensorDict

from isaaclab.managers import ObservationManager

from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.baseline_runner import NOISE_SCALE_KEY, control_contract, validate_contract
from s10_locomotion.playback import configure_keyboard
from s10_locomotion.sensor_symmetry import SensorReflection
from s10_locomotion.stop_recovery_cases import make_cases
from s10_locomotion.stop_recovery_evaluation import configure_evaluation
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v25 import width_cost
from s10_locomotion.tasks.locomotion.config.s10.stage1.stop_training import filtered_rate
from s10_locomotion.training import create_training_runner, v19_training_args

pytestmark = pytest.mark.unit


def config(kind, play=False):
    task = f"Research-S10-Stage1V25-{kind}"
    args = () if play else tuple(v19_training_args(["--task", task])[2:])
    return resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=args, play_mode=play)


@pytest.mark.parametrize("kind", ["Drive", "Walk"])
def test_config(kind):
    cfg, agent = config(kind)
    cfg.validate()
    assert agent.experiment_name == f"s10_stage1_{kind.lower()}_v25" and agent.max_iterations == 5000
    assert cfg.stage1_revision == 25 and cfg.balanced_training and cfg.deceleration_noise_scale == 0.05
    assert cfg.commands.base_velocity.walking == (kind == "Walk")
    if kind == "Drive":
        assert len([r for r in vars(cfg.rewards).values() if getattr(r, "weight", 0)]) == 17
    else:
        assert cfg.rewards.turning_support.weight == 0 and cfg.rewards.drive_contact is None
    contract = control_contract(cfg)
    for keys in (True, False):
        other, _ = config(kind, True)
        if keys:
            configure_keyboard(other)
        else:
            configure_evaluation(other, make_cases(["flat"], ["initial_stop"], 1), 42)
        other.validate()
        validate_contract(other, contract)
    different, _ = config("Drive" if kind == "Walk" else "Walk")
    with pytest.raises(ValueError, match="contract differs"):
        validate_contract(different, contract)


def fixture(monkeypatch, kind):
    monkeypatch.setattr(prior, "training_config", lambda: config(kind))
    return prior.control_fixture()


@pytest.mark.parametrize("kind", ["Drive", "Walk"])
def test_ppo(monkeypatch, kind, tmp_path):
    env, term, leg, wheel, agent = fixture(monkeypatch, kind)
    size = 68 if kind == "Walk" else 64
    manager = ObservationManager(env.cfg.observations, env)
    obs = TensorDict(manager.compute(update_history=True), batch_size=[4])
    assert obs["policy"].shape == (4, 5 * size)
    ref = SensorReflection(env.cfg, "cpu")
    x = torch.randn_like(obs["policy"])
    torch.testing.assert_close(x, ref.policy(ref.policy(x)))
    if kind == "Walk":
        tail = ref.policy(x).reshape(4, 5, size)[:, :, 64:]
        torch.testing.assert_close(tail, x.reshape(4, 5, size)[:, :, 64:] * torch.tensor([-1, -1, 1, 1]))
    agent = handle_deprecated_rsl_rl_cfg(agent, "5.5.1")
    agent.device = "cpu"
    agent.num_steps_per_env = 2
    agent.algorithm.num_learning_epochs = agent.algorithm.num_mini_batches = 1
    wrapped = SimpleNamespace(
        unwrapped=env,
        cfg=env.cfg,
        num_envs=4,
        num_actions=16,
        device="cpu",
        get_observations=lambda: obs,
        reset=lambda: (obs, {}),
    )
    runner = create_training_runner(wrapped, agent)
    alg = runner.alg
    term.stop.fill_(True)
    term.controller.state[:] = torch.tensor([1, 2, 2, 3])
    term.full_hold.active[2] = True
    term._settle_age.fill_(1.0)
    term.robot.data.root_lin_vel_w.torch.zero_()
    term.robot.data.root_ang_vel_b.torch.zero_()
    masked = alg.rollout_observations(obs)[NOISE_SCALE_KEY]
    assert (masked > 0).sum(1).tolist() == [16, 12, 0, 16]
    with torch.inference_mode():
        for _ in range(2):
            alg.act(obs)
            alg.process_env_step(obs, torch.arange(4, dtype=torch.float), torch.zeros(4, dtype=torch.long), {})
        alg.compute_returns(obs)
    result = alg.update()
    assert "smoothness" in result and "symmetry" in result
    path = tmp_path / "resume.pt"
    runner.save(path)
    runner.load(path)


def test_walk_commands(monkeypatch):
    env, t, *_ = fixture(monkeypatch, "Walk")
    t.scenario.zero_()
    t.command_counter.zero_()
    t.cfg.command_allocation = (0.2, 0, 0.8, 0, 0)
    ids = torch.arange(4)
    t._resample_command(ids)
    assert (t.requested[:, 1].abs() >= 0.05).all() and not t.requested[:, [0, 2]].any()
    t.scenario.fill_(1)
    t.command_counter.fill_(1)
    t._resample_command(ids)
    assert not t.requested.any() and (t.stop_origin_kind >= 8).all()


def test_rate_and_width(monkeypatch):
    _, t, *_ = fixture(monkeypatch, "Drive")
    t.stop.fill_(True)
    t.controller.state[:] = torch.tensor([1, 2, 2, 3])
    t.full_hold.active[2] = True

    def tick(step, v):
        return filtered_rate(t, "joint_vel", torch.full((4, 16), v, dtype=torch.float), step, 0.02, 0.02)

    tick(0, 0)
    out = tick(1, 1)
    assert 0 < out[1, 0] < 1 and (out[[0, 2, 3]] == 1).all()
    assert tick(1, 1)[1, 0] == out[1, 0]
    t.controller.state[1] = 3
    assert (tick(2, 2) == 2).all()
    t.controller.state[1] = 2
    assert (tick(3, 3) == 3).all()
    costs = width_cost(torch.tensor([[0.36, 0.38], [0.22, 0.4], [0.5, 0.36]]), 0.28, 0.45, 0.06)
    assert costs[0] == 0 and (costs[1:] > 0).all()


@pytest.mark.parametrize("kind", ["Drive", "Walk"])
def test_counters_and_rewards(monkeypatch, kind):
    from s10_locomotion.experiment_reports import _v19_progress
    from s10_locomotion.sensor_measurements import sample_snapshot

    env, t, leg, wheel, _ = fixture(monkeypatch, kind)
    cov = t.coverage
    cov.start(500)
    t.stop[:] = False
    t.vel_command_b[:, 2] = 0.8
    t.gait.amplitude[:] = 1 if kind == "Walk" else 0
    leg.process_actions(torch.zeros(4, 12))
    wheel.process_actions(torch.zeros(4, 4))
    act = leg.motor
    f = torch.zeros_like(act.applied_target, dtype=torch.bool)
    f[0, leg.order[0]] = True
    for _ in range(2):
        act.reversals.sample(f, act.applied_target)
    valid = torch.ones(4, dtype=torch.bool)
    snap = sample_snapshot(t)
    cov.sample(t, snap, valid)
    ev = cov.iteration_events()
    assert ev["flip_fl_hipx"] == 2 and ev["flip_repeat"] == 1 and ev["flip_fixed"] == 2
    assert ev["shape_pivot_left_frames"] == 4
    assert not any(cov.iteration_events().values())
    lines = "\n".join(_v19_progress({f"V25/Events/{k}": [(1, v, 0)] for k, v in ev.items()}))
    assert "V25 방향별" in lines and "V25 다리" in lines
    assert ("V25 트롯" in lines) == (kind == "Walk")
    geo = env.cfg.rewards.turn_geometry
    value = geo.func(env, **geo.params)
    assert torch.isfinite(value).all()
    if kind == "Walk":
        assert not value.any()
        for name in ("trot_contact", "swing_shortfall", "swing_clearance", "passive_wheel", "contact_motion"):
            term = getattr(env.cfg.rewards, name)
            assert torch.isfinite(term.func(env, **term.params)).all()
    act.reversals.reset([0])
    assert not act.reversals.last_flip.any()


def test_geometry_does_not_constrain_straight_stop_or_common_lean(monkeypatch):
    from s10_locomotion.tasks.locomotion.config.s10.stage1 import rewards_v23

    env, term, *_ = fixture(monkeypatch, "Drive")
    geo = env.cfg.rewards.turn_geometry
    previous = {
        k: v
        for k, v in geo.params.items()
        if k not in ("span_buffer_m", "width_bounds_m", "width_weight", "width_scale_m")
    }
    term.stop[:] = torch.tensor([True, False, False, False])
    term.vel_command_b[:, 0] = torch.tensor([0.0, 1.0, 1.0, 1.0])
    term.vel_command_b[:, 2] = torch.tensor([0.0, 0.0, 1.0, -1.0])
    data = term.robot.data
    ys = torch.tensor([0.18, -0.18, 0.10, -0.10])
    data.body_pos_w.torch[:, term.wheel_ids, 1] = ys
    data.body_pos_w.torch[3, term.wheel_ids, 1] = ys + 0.04
    v25 = geo.func(env, **geo.params)
    v24 = rewards_v23.geometry(env, **previous)
    torch.testing.assert_close(v25[:2], v24[:2])
    assert v25[1] == 0 and (v25[2:] > v24[2:]).all()
    torch.testing.assert_close(v25[2], v25[3])
    term.controller.state[0] = term.controller.RECOVERY
    assert geo.func(env, **geo.params)[0] == 0


def test_walk_stop_waits_for_last_swing_and_restores_control(monkeypatch):
    _, term, leg, wheel, _ = fixture(monkeypatch, "Walk")
    term.requested.zero_()
    term.requested[:, 0] = 0.35
    term._update_command()
    term.gait.phase.fill_(0.78)
    term.gait.amplitude.fill_(1.0)
    term.requested.zero_()
    term._update_command()
    assert term.stop.all() and (term.gait_amplitude > 0).all()
    assert not term.dynamic_gait_reference()[0].all()
    for _ in range(50):
        if (term.gait_amplitude > 0).any():
            assert not term.controller.holding.any()
        term._update_command()
    assert term.controller.holding.all() and not term.gait_amplitude.any()
    term.requested[0, 1] = -0.20
    term._update_command()
    leg.process_actions(torch.zeros(4, 12))
    wheel.process_actions(torch.zeros(4, 4))
    assert not term.stop[0] and not wheel.held[0] and not leg.held[0]
    assert (term.gait_amplitude[0] > 0) and wheel.held[1:].all()


def test_playback_rate_and_ground_transfer_contract():
    from s10_locomotion.baseline_runner import prepare_playback_contract
    from s10_locomotion.ground_study.online_scene import configure

    for kind in ("Drive", "Walk"):
        source, _ = config(kind)
        source.holding_rate_tau_s = 0.02
        saved = control_contract(source)
        play, _ = config(kind, True)
        prepare_playback_contract(play, saved)
        assert play.holding_rate_tau_s == 0.02
        configure(play, SimpleNamespace(seed=12, num_envs=64, stairs=True))
        validate_contract(play, saved)


def test_turn_summary_uses_paired_turn_frames():
    import numpy as np

    from s10_locomotion.stop_recovery_analysis import turn_metrics

    cmd = np.array([[0, 0, 0], [1.5, 0, 1], [1.5, 0, -1]])
    centers = np.zeros((3, 1, 4, 3))
    centers[1:, 0, :, 1] = [[0.20, -0.2, 0.125, -0.125], [0.20, -0.2, 0.175, -0.175]]
    tau = np.zeros((3, 1, 16))
    tau[1:, 0, :12:3] = 4.0
    trace = dict(diagnostic_wheel_center_body_m=centers, diagnostic_torque=tau)
    summary = turn_metrics(cmd, cmd, trace)
    assert summary["turn_rear_width_p50_m"] == pytest.approx(0.3)
    assert summary["turn_width_outside_fraction"] == 0.5 and summary["turn_hipx_rms_nm"] == 4
    assert summary["turn_yaw_rmse_radps"] == summary["turn_vx_rmse_mps"] == 0


@pytest.mark.parametrize(
    "task,profiles",
    [
        ("V25-Walk", ["lateral_left", "lateral_right", "turn_left", "turn_right"]),
        ("V24-Drive", ["fast_left", "fast_right"]),
        ("V25-Drive", ["combined_left", "combined_right", "fast_left", "fast_right"]),
    ],
)
def test_protocol_plan_no_checkpoint_or_physics(task, profiles, capsys):
    import json

    from s10_locomotion.stop_recovery_evaluation import main

    capsys.readouterr()
    main(
        [
            "--plan",
            "--task",
            "Research-S10-Stage1" + task,
            "--profiles",
            *profiles,
            "--terrains",
            "flat",
            "--repeats",
            "1",
            "--holding-trial",
            "obs",
            "obs_rate20",
            "obs_rate40",
            "--viz",
            "none",
        ]
    )
    output = json.loads(capsys.readouterr().out)
    assert output["case_count"] == len(profiles) and output["total_cases"] == 3 * len(profiles)
    assert output["control_contract"]["walking"] == task.endswith("Walk")


def test_foreground_launcher_is_serial_and_stops_on_error(tmp_path):
    import os
    import shutil
    import subprocess
    from pathlib import Path

    # Only a stand-in 'uv' is on the execution path. No Python entrypoint is copied or invoked.
    launch = Path("scripts/train_stage1_v25.sh")
    (tmp_path / "scripts").mkdir()
    shutil.copyfile(launch, tmp_path / launch)
    fake = tmp_path / "uv"
    fake.write_text('#!/bin/bash\necho "$*" >> jobs\nif [[ "$*" == *"$FAIL_JOB"* ]]; then exit 45; fi\n')
    fake.chmod(0o700)

    def launch_queue(fail):
        env = dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin", FAIL_JOB=fail)
        return subprocess.run(["bash", str(launch), "all"], cwd=tmp_path, env=env, capture_output=True)

    log = tmp_path / "jobs"
    assert launch_queue("never").returncode == 0
    jobs = log.read_text().splitlines()
    assert len(jobs) == 5 and "--iterations 5000" in jobs[0] and "--expanded" in jobs[0]
    assert "--evaluate-from" in jobs[1] and "--stairs" in jobs[2]
    assert "V25-Drive" in jobs[3] and "V25-Walk" in jobs[4] and all("--max_iterations 5000" in j for j in jobs[3:])
    assert launch_queue("V25-Drive").returncode == 45
    assert len(log.read_text().splitlines()) == 9


@pytest.mark.parametrize("seed", [42, 92])
def test_rough_spawn_regular_grid_after_cubic_overshoot(seed):
    import numpy as np

    from isaaclab.terrains.height_field.hf_terrains import random_uniform_terrain
    from isaaclab.utils import replace

    from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import (
        STAGE1_TERRAINS,
        curriculum_rough,
        surface_spawn_samples,
    )

    gen = STAGE1_TERRAINS
    rough = replace(
        gen.sub_terrains["low_rough"],
        size=gen.size,
        horizontal_scale=gen.horizontal_scale,
        vertical_scale=gen.vertical_scale,
        slope_threshold=gen.slope_threshold,
    )
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        original, _ = random_uniform_terrain(1.0, replace(rough, noise_range=(-0.03, 0.03)))
        np.random.seed(seed)
        tiles, origin = curriculum_rough(1.0, rough)
    finally:
        np.random.set_state(state)
    mesh = tiles[0]
    mesh.apply_translation((-2.0, -2.0, 0.0))
    samples = surface_spawn_samples(mesh, gen.size, gen.horizontal_scale, 1.2, 0.5)
    assert np.isfinite(samples).all() and len(samples) == 24**2
    assert len(np.unique(mesh.vertices[:, :2], axis=0)) == 41**2
    assert abs(mesh.vertices[:, 2]).max() <= 0.030001 and abs(origin[2]) <= 0.030001
    assert rough.slope_threshold == gen.slope_threshold
    if seed == 42:
        old = original[0]
        old.apply_translation((-2.0, -2.0, 0.0))
        old.vertices[:, 2] = old.vertices[:, 2].clip(-0.03, 0.03)
        np.testing.assert_array_equal(mesh.vertices, old.vertices)
        np.testing.assert_array_equal(mesh.faces, old.faces)
