"""v14 CPU 계약 검사. 시뮬레이터·학습 rollout·저장된 정책은 실행하지 않습니다."""

import copy
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from test_stage1_v13 import fixture as previous_fixture

from isaaclab.managers import ObservationTermCfg, RewardManager

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.control_telemetry import summarize_velocity_estimator
from s10_locomotion.playback import SensorKeyboardVelocityCommand, configure_keyboard
from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import (
    gait_period_steps,
    gait_reference,
    gait_stance_time,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum import (
    SensorVelocityCommand,
    adaptive_terrain_curriculum,
    command_gait_frequency,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v14 import (
    S10Stage1DriveV14EnvCfg,
    S10Stage1WalkV14EnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v14 import rest_weight
from s10_locomotion.tasks.locomotion.config.s10.stage1.symmetry import augment
from s10_locomotion.training import create_playback_runner, create_training_runner, curriculum_state, restore_progress
from s10_locomotion.velocity_learning import ContextVelocityPPO, SensorVelocityActor


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture(walking=False, count=8):
    env, _ = previous_fixture(walking, count)
    env.cfg = S10Stage1WalkV14EnvCfg() if walking else S10Stage1DriveV14EnvCfg()
    env.scene.terrain.cfg = env.cfg.scene.terrain
    term = SensorVelocityCommand(env.cfg.commands.base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: term, get_command=lambda _: term.command)
    env.episode_length_buf.zero_()
    adaptive_terrain_curriculum(env, None)
    term.reset()
    term.command.zero_()
    term.segment_age.fill_(2)
    return env, term


@pytest.mark.parametrize("walking", (False, True))
def test_keyboard_preserves_frequency_observation_clock_and_reset(walking):
    env, _ = fixture(walking)
    configure_keyboard(env.cfg)
    command_cfg = env.cfg.commands.base_velocity
    assert command_cfg.class_type is SensorKeyboardVelocityCommand
    command_cfg.keyboard_raw = True
    command_cfg.keyboard_untrained = True
    keys = set()
    env.sim.visualizers = [
        SimpleNamespace(cfg=SimpleNamespace(visualizer_type="newton_gl"), is_key_down=keys.__contains__)
    ]
    term = command_cfg.class_type(command_cfg, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: term, get_command=lambda _: term.command)
    before = env.scene.terrain.terrain_types.clone()
    term.assign_tasks(torch.arange(env.num_envs))
    torch.testing.assert_close(env.scene.terrain.terrain_types, before)
    term.reset()
    assert term.gait_frequency.eq(2).all()
    if walking:
        for group in (env.cfg.observations.policy, env.cfg.observations.critic):
            obs = group.gait_frequency
            torch.testing.assert_close(obs.func(env, **obs.params), term.gait_frequency[:, None])
    keys.update({"shift", "i"})
    for _ in range(150):
        term._update_command()
    assert term.command[:, 0].eq(command_cfg.ranges.lin_vel_x[1]).all()
    expected_frequency = 2.5 if walking else 2.0
    torch.testing.assert_close(term.gait_frequency, torch.full_like(term.phase, expected_frequency))
    keys.clear()
    for _ in range(100):
        term._update_command()
    assert not term.command.any()
    assert not term.gait_amplitude.any()
    if walking:
        assert gait_reference(term)[0].all()  # 착지 후 이중 지지 상태로 정지해야 합니다.
        assert term.posture_blend.eq(1).all()
    term.reset(torch.tensor([1, 3]))
    assert term.gait_frequency[[1, 3]].eq(2).all()


def runner_fixture(walking):
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

    env, term = fixture(walking, 4)
    mode = "Walk" if walking else "Drive"
    _, cfg = resolve_task_config(f"Research-S10-Stage1V14-{mode}", "rsl_rl_cfg_entry_point", overrides=())
    sizes = dict(
        base_lin_vel=3,
        base_ang_vel=3,
        projected_gravity=3,
        velocity_commands=3,
        joint_pos=16,
        joint_vel=16,
        actions=16,
        height_scan=187,
        gait_phase=2,
        gait_frequency=1,
        wheel_contacts=4,
        wheel_contact_forces=12,
    )
    terms, dims, values = {}, {}, {}
    for group in ("policy", "critic", "velocity_target"):
        obs_cfg = getattr(env.cfg.observations, group)
        history = obs_cfg.history_length or 1
        terms[group] = [name for name, value in vars(obs_cfg).items() if isinstance(value, ObservationTermCfg)]
        dims[group] = [(sizes[name] * history,) for name in terms[group]]
        values[group] = torch.randn(4, sum(shape[0] for shape in dims[group]))
    env.observation_manager = SimpleNamespace(active_terms=terms, group_obs_term_dim=dims)
    obs = TensorDict(values, batch_size=[4])
    wrapped = SimpleNamespace(
        unwrapped=env,
        cfg=env.cfg,
        num_envs=4,
        num_actions=16,
        device="cpu",
        get_observations=lambda: obs,
        reset=lambda: (obs, {}),
    )
    wrapped.step = lambda _: pytest.fail("CPU 검사에서 물리 step 금지")
    cfg = handle_deprecated_rsl_rl_cfg(cfg, "5.5.1")
    cfg.device = "cpu"
    cfg.num_steps_per_env = 2
    cfg.algorithm.num_learning_epochs = cfg.algorithm.num_mini_batches = 1
    return env, term, wrapped, obs, cfg


@pytest.mark.parametrize("walking", (False, True))
def test_config_direct_ppo_observability_and_preserved_legacy(walking):
    from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v13 import (
        S10Stage1DriveV13TeacherEnvCfg,
        S10Stage1WalkV13TeacherEnvCfg,
    )

    old_type = S10Stage1WalkV13TeacherEnvCfg if walking else S10Stage1DriveV13TeacherEnvCfg
    old = old_type().to_dict()
    env, term, _, _, cfg = runner_fixture(walking)
    env.cfg.validate()
    assert env.cfg.learning_role == "rl" and env.cfg.velocity_source == "estimated"
    assert env.cfg.observations.teacher is None
    assert env.cfg.observations.policy.history_length == 10
    assert env.cfg.observations.policy.base_lin_vel is None and env.cfg.observations.policy.height_scan is None
    assert env.cfg.observations.critic.base_lin_vel is not None
    assert env.cfg.observations.critic.wheel_contact_forces is not None
    assert cfg.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    assert "ContextVelocityPPO" in cfg.algorithm.class_name
    assert cfg.max_iterations == 5000 and cfg.actor_initial_checkpoint is None and cfg.finetune_checkpoint is None
    assert env.cfg.episode_length_s == 20 and cfg.init_at_random_ep_len is False
    for name in ("scene", "actions", "events", "terminations"):
        assert getattr(env.cfg, name).to_dict() == old[name]
    assert term.cfg.duty_factor == 0.6 and term.cfg.foot_clearance == 0.05
    assert term.cfg.ranges.lin_vel_x == ((-1.0, 1.0) if walking else (-1.5, 1.5))
    assert old_type().to_dict() == old


@pytest.mark.parametrize("walking", (False, True))
def test_actor_has_no_privileged_leak_and_estimator_is_supervised_only(walking):
    _, _, wrapped, obs, cfg = runner_fixture(walking)
    runner = create_training_runner(wrapped, cfg)
    actor = runner.alg.get_policy()
    assert isinstance(actor, SensorVelocityActor) and isinstance(runner.alg, ContextVelocityPPO)
    assert actor.frame_dim == (60 if walking else 57)
    only_policy = TensorDict({"policy": obs["policy"]}, batch_size=[4])
    torch.testing.assert_close(actor(obs), actor(only_policy))
    changed = obs.clone()
    changed["critic"] += 100
    changed["velocity_target"] += 100
    torch.testing.assert_close(actor(obs), actor(changed))
    frames = changed["policy"].view(4, 10, actor.frame_dim)
    frames[..., 6:9] += 100
    frames[..., 21:25] += 100
    frames[..., 57:] += 100
    torch.testing.assert_close(actor.estimate_velocity(obs), actor.estimate_velocity(changed))
    actor(obs).square().mean().backward()
    assert all(p.grad is None for p in actor.estimator.parameters())
    actor.zero_grad(set_to_none=True)
    actor.supervised_loss(obs).backward()
    assert all(p.grad is None for p in actor.mlp.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.estimator.parameters())
    torch.testing.assert_close(actor.as_jit()(obs["policy"]), actor(obs))


def test_frequency_uses_turn_and_lateral_speed_and_is_reflection_invariant():
    _, term = fixture(True)
    commands = torch.tensor([[0.0, 0.0, 0.0], [0.3, 0, 0], [1.0, 0, 0], [0, 0.8, 1.0], [-1, 0, 0]])
    f = term.frequency_for(commands)
    assert f[0] == f[1] == 2 and f[2] == f[4] == 2.5
    assert f[3] > 2
    reflected = commands * torch.tensor([1, -1, -1])
    torch.testing.assert_close(f, term.frequency_for(reflected))
    assert term.frequency_for(commands.repeat(2, 1, 1)).shape == (2, 5)
    with pytest.raises(ValueError):
        command_gait_frequency(commands[:, :2], term.nominal_xy, (2, 2.5), (0.3, 1))


def test_stop_finishes_swing_then_restores_without_phase_jump_or_air_target():
    _, term = fixture(True)
    term.phase[:] = torch.tensor([0.0, 0.1, 0.100001, 0.49, 0.5, 0.6, 0.600001, 0.99])
    term.gait_amplitude.fill_(1)
    initial_contact, _ = gait_reference(term)
    term.command.zero_()
    for _ in range(40):
        old_phase = term.phase.clone()
        old_contact, _ = gait_reference(term)
        term._advance_gait()
        contact, height = gait_reference(term)
        delta = (term.phase - old_phase).remainder(1)
        assert (delta <= 0.051).all()
        assert (height >= 0).all() and (height <= 0.05 + 1e-6).all()
        assert ((term.gait_amplitude >= 1 - 1e-6) | contact.all(1)).all()
        if not old_contact.all():
            assert (term.posture_settle_age[~old_contact.all(1)] == 0).all()
    assert not initial_contact.all()
    assert term.gait_amplitude.eq(0).all() and term.posture_settle_age.gt(0).all()
    assert gait_reference(term)[0].all() and rest_weight(term).eq(1).all()
    phase = term.phase.clone()
    term._advance_gait()
    torch.testing.assert_close(term.phase, phase)
    term.command[:, 0] = 0.3
    term._advance_gait()
    assert term.posture_settle_age.eq(0).all() and term.gait_amplitude.gt(0).all()


def test_swing_height_zero_end_slopes_and_same_peak():
    _, term = fixture(True)
    phase = torch.tensor([0.6, 0.60001, 0.8, 0.99999, 1.0])
    from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import trot_reference

    _, height = trot_reference(phase, torch.ones(5), smooth=True)
    assert height[2, 0] == pytest.approx(0.05)
    assert height[[0, 1, 3, 4], 0].abs().max() < 1e-8
    assert term.cfg.smooth_swing


@pytest.mark.parametrize("walking", (False, True))
def test_reward_manager_binds_transition_terms_and_returns_finite_costs(walking):
    env, term = fixture(walking)
    env.sim.is_playing = lambda: True
    env.max_episode_length_s = 20
    names = ["posture", "support_width", "standing_contact", "standing_quality", "stop_motion", "wheel_rotation"]
    if walking:
        names += ["trot_contact", "swing_clearance", "swing_height_shortfall"]
    manager = RewardManager({name: getattr(env.cfg.rewards, name) for name in names}, env)
    for command, amplitude, age in ((0.0, 1.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 2.0), (0.8, 1.0, 0.0)):
        env.common_step_counter += 1
        term.command[:, 0] = command
        term.gait_amplitude.fill_(amplitude if walking else 0)
        term.posture_settle_age.fill_(age)
        assert torch.isfinite(manager.compute(env.step_dt)).all()


def test_stop_keeps_swing_reward_until_landing_and_holds_static_penalty():
    env, term = fixture(True)
    term.phase.fill_(0.8)
    term.gait_amplitude.fill_(1)
    term.command.zero_()
    data = env.scene["robot"].data
    data.body_pos_w.torch[:, :, 2] = 0.081
    shortfall = env.cfg.rewards.swing_height_shortfall.func
    assert shortfall(env).gt(0).all()  # 정지 명령이어도 남은 스윙은 평가합니다.
    cfg = env.cfg.rewards.posture
    fn = cfg.func(cfg, env)
    data.joint_pos.torch[:, term.leg_ids] += 0.2
    moving = fn(env, **cfg.params)
    term.gait_amplitude.zero_()
    term.posture_settle_age.fill_(2)
    term.posture_blend.fill_(1)
    env.common_step_counter += 1
    assert (fn(env, **cfg.params) > moving).all()


def test_dynamic_cycle_window_and_geometry_use_current_frequency():
    env, term = fixture(True)
    term.command[:, 0] = 1
    term.gait_amplitude.fill_(1)
    term.gait_frequency[:4] = 2
    term.gait_frequency[4:] = 2.5
    assert gait_period_steps(term).tolist() == [25] * 4 + [20] * 4
    torch.testing.assert_close(gait_stance_time(term), torch.tensor([0.3] * 4 + [0.24] * 4))
    assert term.sequence_cycle_periods.shape == (8, 4)
    # 이전 5개 샘플의 오차는 2.5Hz 주기 창에 들어가지 않습니다.
    term.mastery_history[:, :5, 0] = 100
    term.mastery_history[:, 5:, 0] = 1
    term.mastery_count.fill_(25)
    term.mastery_command.copy_(term.command)
    env.scene["robot"].data.root_lin_vel_w.torch[:, 0] = 1
    before = term.task_cycle_sum.clone()
    term._accumulate_capability_metrics(torch.ones(8, dtype=torch.bool))
    diff = term.task_cycle_sum - before
    assert diff[:4].eq(0).all() and diff[4:].eq(1).all()


def test_frontier_exposure_preserves_group_terrain_mass_and_promotion_thresholds():
    from s10_locomotion.task_curriculum import IndependentTerrainTaskSampler

    _, term = fixture(True)
    sampler = term.sampler
    old = IndependentTerrainTaskSampler.probabilities(sampler)
    new = sampler.probabilities()
    assert new.sum().item() == pytest.approx(1)
    assert new[old == 0].eq(0).all()
    for group in range(len(sampler.groups)):
        for terrain in range(4):
            mask = (sampler.group_ids == group) & (sampler.table_terrain == terrain)
            assert new[mask].sum().item() == pytest.approx(old[mask].sum().item())
            assert new[mask & sampler.frontier].sum() >= new[mask].sum() * 0.35 - 1e-7
    assert sampler.capability_cfg["tracking"] == (0.70, 0.65, 0.60, 0.60)
    assert sampler.capability_cfg["gait"] == (0.70, 0.65, 0.60, 0.60)


@pytest.mark.parametrize("walking", (False, True))
def test_synthetic_ppo_update_context_metrics_resume_and_playback(walking, tmp_path):
    env, term, wrapped, obs, cfg = runner_fixture(walking)
    runner = create_training_runner(wrapped, cfg)
    term.command[:, 0] = torch.tensor([0.0, 0.2, 0.5, 1.0])
    original = copy.deepcopy(runner.alg.get_policy().state_dict())
    for _ in range(2):
        with torch.inference_mode():
            runner.alg.act(obs)
            runner.alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
    with torch.inference_mode():
        runner.alg.compute_returns(obs)
    losses = runner.alg.update()
    assert all(np.isfinite(value) for value in losses.values())
    assert losses["velocity_context_stop_samples"] == 2
    assert losses["velocity_context_speed_high_samples"] == 2
    assert "velocity_context_straight_bias_x" in losses
    assert not torch.equal(original["estimator.0.weight"], runner.alg.get_policy().state_dict()["estimator.0.weight"])
    assert not torch.equal(original["mlp.0.weight"], runner.alg.get_policy().state_dict()["mlp.0.weight"])
    path = tmp_path / "model.pt"
    runner.save(str(path))
    restore = create_training_runner(wrapped, cfg)
    restore.load(str(path), map_location="cpu")
    assert restore.current_learning_iteration == runner.current_learning_iteration + 1
    play = create_playback_runner(wrapped, cfg)
    play.load(str(path), map_location="cpu")
    torch.testing.assert_close(play.alg.get_policy()(obs), runner.alg.get_policy()(obs))
    state = curriculum_state(env)
    assert state["revision"] == 14 and state["learning_role"] == "rl"
    state["revision"] = 13
    with pytest.raises(ValueError):
        restore_progress(env, state)


def test_partial_reset_clears_gait_and_estimator_context_but_preserves_other_envs():
    _, term = fixture(True)
    term.gait_frequency.fill_(2.5)
    term.posture_settle_age.fill_(2)
    term.posture_blend.fill_(1)
    term.reset(torch.tensor([1, 3]))
    assert term.gait_frequency[[1, 3]].eq(2).all() and term.gait_frequency[[0, 2]].eq(2.5).all()
    assert term.posture_settle_age[[1, 3]].eq(0).all() and term.posture_settle_age[[0, 2]].eq(2).all()
    assert term.posture_blend[[1, 3]].eq(0).all() and term.posture_blend[[0, 2]].eq(1).all()


def test_departure_blends_posture_instead_of_dropping_it_at_command_threshold():
    _, term = fixture(True)
    term.gait_amplitude.zero_()
    term.posture_blend.fill_(1)
    term.posture_settle_age.fill_(2)
    term.command[:, 0] = 0.3
    previous_phase = term.phase.clone()
    term._advance_gait()
    assert ((term.posture_blend > 0.9) & (term.posture_blend < 1)).all()
    assert rest_weight(term).gt(0.9).all()
    assert ((term.phase - previous_phase).remainder(1) <= 0.05).all()
    for _ in range(16):
        term._advance_gait()
    assert term.posture_blend.eq(0).all() and term.gait_amplitude.eq(1).all()


def test_symmetry_of_frequency_and_full_history():
    env, _, _, obs, _ = runner_fixture(True)
    env.unwrapped = env
    mirrored, action = augment(env, obs, torch.randn(4, 16))
    twice, _ = augment(env, mirrored[4:], action[4:])
    torch.testing.assert_close(twice[4:], obs)
    torch.testing.assert_close(
        mirrored["policy"][4:].reshape(4, 10, 60)[..., -1], obs["policy"].reshape(4, 10, 60)[..., -1]
    )


def test_estimator_summary_bias_delay_and_no_false_static_delay():
    fields = [
        "time_before_s",
        "reset",
        "command_vx",
        "command_vy",
        "command_yaw",
        "command_age_s",
        *[f"body_{kind}_{axis}" for kind in ("true", "estimate") for axis in ("vx", "vy", "vz")],
    ]
    rows = np.zeros(300, dtype=[(name, "f8") for name in fields])
    rows["time_before_s"] = np.arange(300) * 0.02
    rows["body_true_vx"] = np.sin(np.arange(300) * 0.1)
    rows["body_estimate_vx"] = np.roll(rows["body_true_vx"], 3)
    rows["body_estimate_vy"] = 0.02
    report = summarize_velocity_estimator(rows)
    assert report["delay_candidates"]["vx"]["seconds"] == pytest.approx(0.06)
    assert report["delay_candidates"]["vy"] is None
    assert report["by_context"]["all"]["bias_mps"]["vy"] == pytest.approx(0.02)
    json.dumps(report, allow_nan=False)
    rows["body_estimate_vx"] = np.nan
    assert summarize_velocity_estimator(rows) == {"available": False}


def test_train_script_dispatches_both_without_running_training(tmp_path):
    root = Path(__file__).resolve().parents[1]
    executable = tmp_path / "uv"
    log = tmp_path / "arguments"
    executable.write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\n"
        'with open(os.environ["ARG_LOG"], "a") as f:\n'
        ' f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
    )
    executable.chmod(0o755)
    env = os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}", "ARG_LOG": str(log)}
    result = subprocess.run(
        ["bash", "scripts/legacy/train_stage1_v14.sh", "both", "--max_iterations", "7"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 2
    for mode, arguments in zip(("Drive", "Walk"), lines, strict=True):
        assert arguments[arguments.index("--task") + 1] == f"Research-S10-Stage1V14-{mode}"
        assert arguments[-2:] == ["--max_iterations", "7"]
        assert "--checkpoint" not in arguments
    rejected = subprocess.run(
        ["bash", "scripts/legacy/train_stage1_v14.sh", "both", "teacher"], cwd=root, env=env, capture_output=True, text=True
    )
    assert rejected.returncode == 2 and len(log.read_text().splitlines()) == 2
