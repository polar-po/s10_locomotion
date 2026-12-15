"""v15 수식·CPU 명령·합성 PPO·평가·호환성 검사. 물리 step/기존 정책 추론 금지."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from test_stage1_v13 import fixture as previous_fixture

from isaaclab.managers import ObservationTermCfg, RewardManager

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.evaluation import (
    KinematicEvaluationCommand,
    cases_for,
    configure_evaluation,
    evaluation_clearance,
    summarize,
)
from s10_locomotion.kinematics import LegKinematics, analyze_gait_workspace
from s10_locomotion.playback import KinematicKeyboardVelocityCommand, configure_keyboard
from s10_locomotion.quality_metrics import enrich_quality_summary
from s10_locomotion.stage1_gate import assess_quality_gate, quality_gate_cases, validate_gate_report
from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import gait_reference, gait_stance_time
from s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum import (
    KinematicVelocityCommand,
    quality_terrain_curriculum,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v14 import (
    S10Stage1DriveV14EnvCfg,
    S10Stage1WalkV14EnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v15 import (
    KinematicVelocityCommandCfg,
    S10Stage1DriveV15EnvCfg,
    S10Stage1WalkV15EnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.gait_scheduler import (
    constrained_gait,
    phase_window,
    smooth_reference,
    stance_rate,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v14 import wheel_motion_cost as previous_wheel_cost
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v15 import active_tracking, inactive_motion
from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import (
    adaptive_support_state,
    axis_tracking,
    balanced_phase_rates,
    pseudo_huber,
    stop_recovery_state,
    wheel_centers_body_xy,
    wheel_ground,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.symmetry import augment
from s10_locomotion.training import create_training_runner, curriculum_state, restore_progress
from s10_locomotion.velocity_learning import GaitVelocityActor

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture(walking=False, count=8):
    env, _ = previous_fixture(walking, count)
    env.cfg = S10Stage1WalkV15EnvCfg() if walking else S10Stage1DriveV15EnvCfg()
    env.scene.terrain.cfg = env.cfg.scene.terrain
    term = KinematicVelocityCommand(env.cfg.commands.base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: term, get_command=lambda _: term.command)
    env.episode_length_buf.zero_()
    quality_terrain_curriculum(env, None)
    term.reset()
    term.command.zero_()
    term.segment_age.fill_(2)
    return env, term


def runner_fixture(walking=False):
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

    env, term = fixture(walking, 4)
    _, cfg = resolve_task_config(
        f"Research-S10-Stage1V15-{'Walk' if walking else 'Drive'}", "rsl_rl_cfg_entry_point", overrides=()
    )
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
        gait_duty=1,
        wheel_contacts=4,
        wheel_contact_forces=12,
    )
    terms, dims, values = {}, {}, {}
    for group in ("policy", "critic", "velocity_target"):
        obs_cfg = getattr(env.cfg.observations, group)
        terms[group] = [name for name, value in vars(obs_cfg).items() if isinstance(value, ObservationTermCfg)]
        dims[group] = [(sizes[name] * (obs_cfg.history_length or 1),) for name in terms[group]]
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
def test_config_and_legacy_contract(walking):
    old_type = S10Stage1WalkV14EnvCfg if walking else S10Stage1DriveV14EnvCfg
    old = old_type().to_dict()
    env, term, _, _, cfg = runner_fixture(walking)
    env.cfg.validate()
    assert env.cfg.stage1_revision == 15 and env.cfg.episode_length_s == 20
    assert env.cfg.observations.policy.base_lin_vel is None and env.cfg.observations.policy.height_scan is None
    assert env.cfg.observations.critic.base_lin_vel is not None and env.cfg.observations.teacher is None
    assert env.cfg.observations.policy.history_length == 10
    for name in ("scene", "events", "actions", "terminations"):
        assert getattr(env.cfg, name).to_dict() == old[name]
    assert term.cfg.capability["tracking"] == old_type().commands.base_velocity.capability["tracking"]
    assert cfg.actor_initial_checkpoint is None and cfg.finetune_checkpoint is None
    assert cfg.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    assert old_type().to_dict() == old


@pytest.mark.parametrize("walking", (False, True))
def test_actor_supervision_symmetry_export_and_cpu_update(walking, tmp_path):
    env, term, wrapped, obs, cfg = runner_fixture(walking)
    runner = create_training_runner(wrapped, cfg)
    actor = runner.alg.get_policy()
    assert isinstance(actor, GaitVelocityActor) and actor.frame_dim == (61 if walking else 57)
    changed = obs.clone()
    frames = changed["policy"].view(4, 10, actor.frame_dim)
    frames[..., 6:9] += 30
    frames[..., 21:25] += 30
    frames[..., 57:] += 30
    torch.testing.assert_close(actor.estimate_velocity(obs), actor.estimate_velocity(changed))
    actor(obs).square().mean().backward()
    assert all(p.grad is None for p in actor.estimator.parameters())
    actor.zero_grad(set_to_none=True)
    actor.supervised_loss(obs).backward()
    assert any(p.grad is not None for p in actor.estimator.parameters())
    torch.testing.assert_close(actor.as_jit()(obs["policy"]), actor(obs))
    augmented, _ = augment(wrapped, obs)
    twice, _ = augment(wrapped, augmented[4:])
    torch.testing.assert_close(twice[4:]["policy"], obs["policy"])
    if walking:
        # 현재 프레임의 마지막 Duty는 좌우 반전에서 불변입니다.
        torch.testing.assert_close(augmented["policy"][4:, -1], obs["policy"][:, -1])
    for _ in range(2):
        runner.alg.act(obs)
        runner.alg.process_env_step(obs, torch.randn(4), torch.zeros(4, dtype=torch.bool), {})
    runner.alg.compute_returns(obs)
    losses = runner.alg.update()
    assert all(np.isfinite(float(v)) for v in losses.values())
    state = curriculum_state(env)
    assert state["revision"] == 15 and "context_score" in state["task_sampler"]
    restore_progress(env, state)
    path = tmp_path / "synthetic_model.pt"
    runner.save(str(path))
    restored = create_training_runner(wrapped, cfg)
    restored.load(str(path), map_location="cpu")
    assert restored.current_learning_iteration == runner.current_learning_iteration + 1
    torch.testing.assert_close(restored.alg.get_policy().estimator[0].weight, actor.estimator[0].weight)
    env.cfg.rewards.wheel_rotation.params["stop_tail_gain"] = 0.4
    with pytest.raises(ValueError, match="v15 보상 설정"):
        restored.load(str(path), map_location="cpu")
    env.cfg.rewards.wheel_rotation.params["stop_tail_gain"] = 0.2
    if not walking:
        env.cfg.rewards.support_width.params["inner_turn_gain"] = 0
        with pytest.raises(ValueError, match="v15 보상 설정"):
            restored.load(str(path), map_location="cpu")
        env.cfg.rewards.support_width.params["inner_turn_gain"] = 0.5
    bad = copy.deepcopy(state)
    bad["revision"] = 14
    with pytest.raises(ValueError):
        restore_progress(env, bad)


@pytest.mark.parametrize("command", ((0.3, 0, 0), (-0.3, 0, 0), (0, 0.1, 0), (0, 0, 0.3), (0.3, 0, 0.3)))
def test_axis_quality_and_no_stationary_success(command):
    cfg = KinematicVelocityCommandCfg()
    cmd = torch.tensor([command])
    perfect = axis_tracking(cmd, cmd, cfg.tracking_profile)
    assert perfect["passed"].all() and perfect["quality"].eq(1).all()
    idle = axis_tracking(cmd, torch.zeros_like(cmd), cfg.tracking_profile)
    assert not idle["passed"].any()
    if command[0]:
        deviated = cmd.clone()
        deviated[:, 1] = 0.04
        assert not axis_tracking(cmd, deviated, cfg.tracking_profile)["passed"].any()


def test_inactive_tolerance_does_not_grow_with_forward_speed():
    cmd = torch.tensor([[0.3, 0, 0], [1.5, 0, 0]])
    value = axis_tracking(cmd, cmd, KinematicVelocityCommandCfg().tracking_profile)
    torch.testing.assert_close(value["tolerance"][:, 1], torch.tensor([0.03, 0.03]))


def test_reward_combined_axis_and_continuity():
    env, term = fixture()
    term.command[:, 0] = 0.3
    term.command[:, 2] = 0.3
    data = env.scene["robot"].data
    data.root_lin_vel_w.torch[:, 0] = 0.3
    data.root_ang_vel_w.torch[:, 2] = 0.3
    params = env.cfg.rewards.track_lin_vel_xy_exp.params
    perfect = active_tracking(env, **params)
    data.root_ang_vel_w.torch[:, 2] = 0
    missed = active_tracking(env, **params)
    assert (perfect > missed).all()
    term.command.zero_()
    data.root_lin_vel_w.torch.zero_()
    quiet = inactive_motion(env, **env.cfg.rewards.inactive_motion.params)
    data.root_lin_vel_w.torch[:, 1] = 0.5
    assert (inactive_motion(env, **env.cfg.rewards.inactive_motion.params) > quiet).all()
    for boundary in (0.02, 0.05):
        term.command[:, 0] = boundary - 1e-6
        before = active_tracking(env, **params)
        term.command[:, 0] = boundary + 1e-6
        after = active_tracking(env, **params)
        assert (after - before).abs().max() < 1e-3


def test_pseudo_huber_symmetric_non_saturating():
    x = torch.tensor([0, 0.01, 0.1, 1, 5, 10.0])
    cost = pseudo_huber(x)
    torch.testing.assert_close(cost, pseudo_huber(-x))
    assert torch.diff(cost).gt(0).all() and cost[-1] > 18


def test_phase_normalization_is_duty_independent_and_missing_swing_fails():
    stance = torch.tensor([[60.0, 60, 60, 60], [70.0, 70, 70, 70]])
    swing = 100 - stance
    quality = balanced_phase_rates(stance, 0.8 * stance, swing, 0.6 * swing)
    torch.testing.assert_close(quality, torch.full((2,), 0.6))
    assert balanced_phase_rates(stance, stance, torch.zeros_like(swing), torch.zeros_like(swing)).eq(0).all()


def test_drive_moving_gait_is_not_mistaken_for_stationary_support():
    env, term = fixture(False)
    env.episode_length_buf.fill_(100)
    term.command[:, 0] = 0.3
    env.scene["robot"].data.root_lin_vel_w.torch[:, 0] = 0.3
    term._accumulate_capability_metrics(torch.ones(env.num_envs, dtype=torch.bool))
    assert term.task_gait_separate.eq(1).all()
    assert term.task_instant_sum.eq(1).all()


def test_existing_tracking_log_keys_use_new_inactive_axis_tolerance():
    env, term = fixture(False)
    env.episode_length_buf.fill_(1)
    term.command[:, 0] = 0.3
    env.scene["robot"].data.root_lin_vel_w.torch[:, :2] = torch.tensor([0.3, 0.04])
    term._update_metrics()
    assert term.metrics["forward_tracking_pass"].eq(0).all()


def test_active_axis_terrain_tracking_allowance_is_preserved():
    env, term = fixture(False)
    slope_task = next(i for i, t in enumerate(term.sampler.tasks) if t.group == "forward" and t.terrain == 2)
    term.task_ids.fill_(slope_task)
    term.command[:, 0] = 1
    env.scene["robot"].data.root_lin_vel_w.torch[:, 0] = 0.66
    term._accumulate_capability_metrics(torch.ones(env.num_envs, dtype=torch.bool))
    assert term.task_instant_sum.eq(1).all()  # 경사 relative tolerance 0.35를 보존합니다.


def test_clock_fallback_override_is_resolved_without_simulator():
    cfg, _ = resolve_task_config(
        "Research-S10-Stage1V15-Walk",
        "rsl_rl_cfg_entry_point",
        overrides=("env.commands.base_velocity.gait_scheduler_enabled=False",),
    )
    assert cfg.commands.base_velocity.gait_scheduler_enabled is False


def test_drive_turn_comparison_changes_only_inner_turn_penalty():
    original = S10Stage1DriveV15EnvCfg()
    cfg, agent = resolve_task_config(
        "Research-S10-Stage1V15-Drive",
        "rsl_rl_cfg_entry_point",
        overrides=(
            "env.rewards.support_width.params.inner_turn_gain=0.0",
            "agent.experiment_name=s10_stage1_drive_v15_turn_relaxed",
        ),
    )
    assert agent.experiment_name == "s10_stage1_drive_v15_turn_relaxed"
    expected = original.rewards.to_dict()
    expected["support_width"]["params"]["inner_turn_gain"] = 0.0
    assert cfg.rewards.to_dict() == expected
    for name in ("scene", "events", "actions", "observations", "commands", "terminations"):
        assert getattr(cfg, name).to_dict() == getattr(original, name).to_dict()
    assert S10Stage1WalkV15EnvCfg().rewards.support_width.params["inner_turn_gain"] == 0.5


@pytest.mark.parametrize("walking", (False, True))
def test_wheel_stop_non_saturation_terrain_allowance_and_moving_preservation(walking):
    env, term = fixture(walking)
    data = env.scene["robot"].data
    cfg = env.cfg.rewards.wheel_rotation
    env.scene.terrain.terrain_types.zero_()
    term.posture_settle_age.fill_(2)
    if walking:
        term.posture_blend.fill_(1)
    data.joint_vel.torch[:, term.wheel_joint_ids] = 0.02 / 0.081
    at_tolerance = cfg.func(env, **cfg.params)
    torch.testing.assert_close(at_tolerance, torch.full_like(at_tolerance, 0.75 * 2 * (2**0.5 - 1)))
    env.common_step_counter += 1
    data.joint_vel.torch[:, term.wheel_joint_ids] = 0.10 / 0.081
    fast = cfg.func(env, **cfg.params)
    original_fast = 0.75 * 2 * (26**0.5 - 1)
    torch.testing.assert_close(fast, at_tolerance + 0.2 * (original_fast - at_tolerance))
    assert (fast > at_tolerance).all() and (fast < at_tolerance * 3).all()
    env.common_step_counter += 1
    data.joint_vel.torch[:, term.wheel_joint_ids] = 0.20 / 0.081
    assert (cfg.func(env, **cfg.params) > fast).all()
    env.common_step_counter += 1
    data.joint_vel.torch[:, term.wheel_joint_ids] = 0.10 / 0.081
    env.common_step_counter += 1
    data.joint_vel.torch[:, term.wheel_joint_ids[1:]] = 0
    one_wheel = cfg.func(env, **cfg.params)
    torch.testing.assert_close(one_wheel, 0.625 * fast)
    env.scene.terrain.terrain_types.fill_(2)
    env.scene["height_scanner"].data.ray_hits_w.torch[..., 2] = torch.tensor([0.0, 0.15, 0.0, 0.15])
    env.common_step_counter += 1
    assert (cfg.func(env, **cfg.params) < one_wheel).all()
    term.command[:, 0] = 0.3
    term.gait_amplitude.fill_(1)
    if walking:
        term.posture_blend.zero_()
    env.common_step_counter += 1
    params = {k: v for k, v in cfg.params.items() if k not in {"stop_cost_scale", "stop_gain", "stop_tail_gain"}}
    torch.testing.assert_close(cfg.func(env, **cfg.params), previous_wheel_cost(env, **params), rtol=0, atol=0)


@pytest.mark.parametrize("walking", (False, True))
def test_recovery_trace_matches_existing_stop_posture_and_geometry_criteria(walking):
    from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v10_1 import geometry_tolerances
    from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import nominal_wheel_xy_tensor

    env, term = fixture(walking)
    ground = wheel_ground(env, term.wheel_ids)
    support = adaptive_support_state(env, ground=ground)
    values = stop_recovery_state(env, support, ground)
    torch.testing.assert_close(values["recovery_posture_ratio"], support["ratios"][:, 4])
    local = wheel_centers_body_xy(env.scene["robot"].data, term.wheel_ids)
    nominal = nominal_wheel_xy_tensor(term, local)
    params = env.cfg.rewards.support_width.params
    tolerance = geometry_tolerances(
        term.command,
        nominal,
        ground.amax(1) - ground.amin(1),
        walking,
        gait_stance_time(term),
        **{
            name: params[name]
            for name in ("stop_xy", "drive_xy", "turn_extra", "walk_xy", "terrain_extra", "terrain_span")
        },
    )
    torch.testing.assert_close(values["recovery_geometry_ratio"], ((local - nominal).abs() / tolerance).amax((1, 2)))
    assert values["posture_error_rad"].shape == (env.num_envs, 12)
    assert values["recovery_valid"].all()
    env.scene["height_scanner"].data.ray_hits_w.torch.fill_(1e8)
    assert not stop_recovery_state(env, support, ground)["recovery_valid"].any()


@pytest.mark.parametrize("walking", (False, True))
def test_reward_manager_and_clock_aggregation(walking):
    env, term = fixture(walking)
    env.episode_length_buf.fill_(1)
    env.sim.is_playing = lambda: True
    env.max_episode_length_s = 20
    names = [
        "posture",
        "support_width",
        "standing_contact",
        "standing_quality",
        "stop_motion",
        "wheel_rotation",
        "track_lin_vel_xy_exp",
        "inactive_motion",
    ]
    if walking:
        names += ["trot_contact", "swing_clearance", "swing_height_shortfall"]
    env.reward_manager = RewardManager({name: getattr(env.cfg.rewards, name) for name in names}, env)
    for _ in range(10):
        term._update_metrics()
        env.common_step_counter += 1
        assert torch.isfinite(env.reward_manager.compute(env.step_dt)).all()
    before_frequency = term.gait_frequency.clone()
    result = term.reset()
    torch.testing.assert_close(result["gait_frequency_hz"], before_frequency.mean())
    assert term.metrics["gait_frequency_hz"].data_ptr() != term.gait_frequency.data_ptr()
    assert term.gait_frequency.eq(2).all()


def test_scheduler_feasibility_reflection_and_infeasible_detection():
    _, term = fixture(True)
    commands = torch.tensor([[0, 0, 0], [0.3, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 0.25, 0.8], [1, 0, 0.8]])
    p = term.cfg.gait_scheduler
    f, d, possible = constrained_gait(commands, term.nominal_xy, p)
    assert possible.all()
    assert (f + 1e-6 >= d * stance_rate(commands, term.nominal_xy, p["half_travel_m"])).all()
    assert ((1 - d) / f >= p["minimum_swing_s"] - 1e-6).all()
    reflected = constrained_gait(commands * torch.tensor([1, -1, -1]), term.nominal_xy, p)
    torch.testing.assert_close(f, reflected[0])
    torch.testing.assert_close(d, reflected[1])
    assert not constrained_gait(commands + 100, term.nominal_xy, p)[2].any()
    assert constrained_gait(commands.repeat(2, 1, 1), term.nominal_xy, p)[0].shape == (2, 6)


def test_duty_updates_do_not_cut_swing_and_stop_at_double_support():
    env, term = fixture(True)
    term.phase[:] = torch.tensor([0, 0.09, 0.11, 0.3, 0.49, 0.5, 0.61, 0.99])
    term.gait_amplitude.fill_(1)
    term.command[:, 0] = 1
    for _ in range(80):
        old_phase, old_duty = term.phase.clone(), term.gait_duty.clone()
        old_contact, _ = gait_reference(term)
        term._advance_gait()
        changed = term.gait_duty != old_duty
        assert old_contact[changed].all()
        # 새 duty를 이전 위상에 적용해도 스윙/높이 기준이 바뀌지 않습니다.
        new_at_old, heights = smooth_reference(old_phase, term.gait_amplitude, term.gait_duty, 0.05)
        assert torch.equal(new_at_old, old_contact)
        assert heights[changed].eq(0).all()
        assert (term.gait_frequency - term.cfg.gait_scheduler["frequency_range"][1]).max() < 1e-5
    term.command.zero_()
    for _ in range(60):
        term._advance_gait()
    assert gait_reference(term)[0].all() and term.gait_amplitude.eq(0).all()
    torch.testing.assert_close(gait_stance_time(term), term.gait_duty / term.gait_frequency)
    assert env.step_dt == 0.02


def test_actual_phase_window_distinguishes_oscillation_and_resets():
    history = torch.zeros(2, 80, 3)
    increments = torch.zeros(2, 80)
    for k in range(40):
        velocity = torch.zeros(2, 3)
        velocity[0, 0] = 0.3
        velocity[1, 0] = 0.3 + (0.2 if k % 2 else -0.2)
        history, increments, mean, variance, complete = phase_window(
            history, increments, velocity, torch.full((2,), 0.025), torch.ones(2, dtype=torch.bool)
        )
    assert complete.all()
    torch.testing.assert_close(mean[:, 0], torch.tensor([0.3, 0.3]))
    assert variance[0, 0] < 1e-6 and variance[1, 0] > 0.039
    *_, complete = phase_window(history, increments, velocity, torch.ones(2), torch.zeros(2, dtype=torch.bool))
    assert not complete.any()


def test_preview_distribution_context_isolation_and_checkpoint():
    torch.manual_seed(40)
    _, term = fixture(True)
    sampler = term.sampler
    probability = sampler.probabilities()
    assert probability.sum() == pytest.approx(1)
    initial_tasks, stages, roles = sampler.sample_context(256)
    assert not (roles == 3).any()  # 최초에는 생존 근거가 없습니다.
    sampler.context_count[0, 0] = 64
    sampler.context_survival[0, 0] = 1
    tasks, stages, roles = sampler.sample_context(4096)
    groups = sampler.group_ids[tasks]
    assert 0.07 < (roles == 3).float().mean() < 0.13
    delta = stages[:, 0] - sampler.speed_stage[groups] + stages[:, 1] - sampler.terrain_stage_for(tasks)
    assert delta[roles == 3].eq(1).all()
    assert (stages[roles != 3] == 0).all()
    task = initial_tasks[:1]
    sampler.update_context(task, torch.tensor([[1, 0]]), torch.ones(1), torch.ones(1, dtype=torch.bool))
    assert sampler.context_score[1, 0, task] == 1 and sampler.context_score[0, 0, task] == 0
    snapshot = copy.deepcopy(sampler.state_dict())
    sampler.context_score.zero_()
    sampler.load_state_dict(snapshot)
    torch.testing.assert_close(sampler.context_score, snapshot["context_score"])
    corrupt = copy.deepcopy(snapshot)
    corrupt["context_progress"][0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        sampler.load_state_dict(corrupt)


def test_preview_cannot_promote_and_early_failure_not_forgiven():
    env, term = fixture(True)
    env.episode_length_buf.fill_(50)
    env.termination_manager.terminated.fill_(True)
    term.assigned_role.fill_(3)
    for values in term.sequence_scores.values():
        values.zero_()
    result = quality_terrain_curriculum(env, None)
    assert term.sampler.speed_stage.eq(0).all()
    assert term.sampler.mastery_windows.eq(0).all()
    assert all(float(v) == 0 for k, v in result.items() if k.endswith("preview/cycle_pass"))


def test_workspace_fk_jacobian_and_sampled_swing_limits():
    model = LegKinematics("fl")
    eps = 1e-6
    numerical = np.stack(
        [
            (model.forward(model.nominal + np.eye(3)[i] * eps) - model.forward(model.nominal - np.eye(3)[i] * eps))
            / (2 * eps)
            for i in range(3)
        ],
        1,
    )
    np.testing.assert_allclose(model.forward(model.nominal, True), numerical, atol=1e-8)
    for row in analyze_gait_workspace(directions=8, samples=21):
        assert row["maximum_position_error_m"] < 1e-6
        assert row["maximum_joint_speed_radps"] < 25.76
        assert row["minimum_joint_margin_rad"] > 0.02


def trace(count=1, oscillating=False):
    time = np.arange(1, 801) * 0.02
    shape = (len(time), count)
    command = np.zeros((*shape, 3))
    command[(time >= 2) & (time < 12), :, 0] = 0.3
    velocity = command.copy()
    if oscillating:
        velocity[:, :, 0] += 0.1 * np.where(np.arange(len(time)) % 2, 1, -1)[:, None]
    expected = np.broadcast_to(np.array([True, False, False, True]), (*shape, 4)).copy()
    arrays = dict(
        time=time,
        command=command,
        velocity=velocity,
        done=np.zeros(shape, dtype=bool),
        contact=expected,
        expected_contact=expected,
        wheel_speed=np.zeros((*shape, 4)),
        torque=np.zeros((*shape, 16)),
        q=np.zeros((*shape, 16)),
        qd=np.zeros((*shape, 16)),
        width=np.zeros((*shape, 2)),
        angles=np.zeros((*shape, 2)),
        contact_slip=np.zeros((*shape, 4)),
        clearance=np.zeros((*shape, 4)),
        swing_target=np.zeros((*shape, 4)),
        gait_phase_advance=np.full(shape, 0.04),
    )
    return arrays


def test_common_benchmark_quality_empty_swing_failure_and_cycles():
    cases = [dict(name="forward", command=(0.3, 0, 0), angle=0, repeat=0)]
    arrays = trace()
    profile = KinematicVelocityCommandCfg().tracking_profile
    summary = enrich_quality_summary(summarize(cases, arrays), cases, arrays, profile)
    motion = summary[0]["motion"]
    assert motion["tracking_fraction"] == 1
    assert motion["gait_quality"]["swing_contact_free_rate_each"] == [None, 1, 1, None]
    assert motion["cycle_internal_variance_mean"][0] < 1e-10
    oscillating = trace(oscillating=True)
    noisy = enrich_quality_summary(summarize(cases, oscillating), cases, oscillating, profile)
    assert noisy[0]["motion"]["cycle_internal_variance_mean"][0] > 0.009
    arrays["done"][300, 0] = True
    failed = enrich_quality_summary(summarize(cases, arrays), cases, arrays, profile)
    assert failed[0]["motion"]["tracking_fraction"] < 0.3
    assert failed[0]["braking"]["tracking_fraction"] == 0
    json.dumps(failed, allow_nan=False)


def recovery_trace():
    arrays = trace(count=3)
    time = arrays["time"]
    shape = arrays["done"].shape
    arrays["posture_error_rad"] = np.full((*shape, 12), 0.2)
    arrays["geometry_xy_error"] = np.full((*shape, 4, 2), 0.06)
    arrays["stance_length"] = np.full(shape, 0.45)
    arrays["absolute_wheel_axis_speed"] = np.zeros((*shape, 4))
    arrays["root_position"] = np.zeros((*shape, 3))
    arrays["root_quaternion"] = np.zeros((*shape, 4))
    arrays["root_quaternion"][..., 0] = 1
    arrays["recovery_posture_ratio"] = np.full(shape, 2.0)
    arrays["recovery_geometry_ratio"] = np.full(shape, 2.0)
    arrays["recovery_valid"] = np.ones(shape, dtype=bool)
    arrays["recovery_posture_ratio"][(time >= 12.2) & (time < 12.4)] = 0.5  # 0.2초의 일시 통과는 무시.
    arrays["recovery_posture_ratio"][time >= 13] = 0.5
    arrays["posture_error_rad"][time >= 13] = 0.02
    arrays["recovery_geometry_ratio"][time >= 14] = 0.5
    arrays["geometry_xy_error"][time >= 14] = 0.01
    arrays["done"][np.searchsorted(time, 12.5), 1] = True
    arrays["recovery_valid"][time < 15.8, 2] = False  # 남은 0.2초는 연속 정착 시간에 부족.
    return arrays


def test_stop_recovery_separates_body_joint_and_geometry_settling_and_masks_failure():
    arrays = recovery_trace()
    cases = [dict(name="forward", command=(0.3, 0, 0), angle=0, repeat=i) for i in range(3)]
    result = enrich_quality_summary(
        summarize(cases, arrays), cases, arrays, KinematicVelocityCommandCfg().tracking_profile
    )
    event = result[0]["transitions"][1]
    assert event["settling_time_s"] == pytest.approx(0)
    recovery = event["recovery"]
    assert recovery["posture"]["settling_time_s"] == pytest.approx(1)
    assert recovery["geometry"]["settling_time_s"] == pytest.approx(2)
    assert recovery["geometry"]["delay_after_velocity_settling_s"] == pytest.approx(2)
    assert recovery["posture"]["remains_settled"]
    bins = recovery["error_by_elapsed_s"]
    assert bins[0]["joint_error_rms_rad"] == pytest.approx(0.2)
    assert bins[-1]["joint_error_rms_rad"] == pytest.approx(0.02)
    assert bins[-1]["geometry_xy_error_mean_m"] == pytest.approx([0.01, 0.01])
    for row in result[1:]:
        recovery = row["transitions"][1]["recovery"]
        assert recovery["posture"]["settling_time_s"] is None
        assert recovery["geometry"]["settling_time_s"] is None
        assert recovery["valid_samples"] < recovery["scheduled_samples"]
    json.dumps(result, allow_nan=False)


def test_stop_recovery_missing_trace_and_failed_entire_window_cannot_pass():
    arrays = trace()
    arrays["done"][300] = True
    cases = [dict(name="forward", command=(0.3, 0, 0), angle=0, repeat=0)]
    result = enrich_quality_summary(
        summarize(cases, arrays), cases, arrays, KinematicVelocityCommandCfg().tracking_profile
    )
    recovery = result[0]["transitions"][1]["recovery"]
    assert recovery["valid_samples"] == 0
    assert recovery["posture"]["available"] is False
    assert recovery["geometry"]["settling_time_s"] is None
    assert all(row["valid_samples"] == 0 for row in recovery["error_by_elapsed_s"])
    json.dumps(result, allow_nan=False)


def test_fixed_evaluation_uses_dynamic_clock_and_preserves_task():
    cfg = S10Stage1WalkV15EnvCfg()
    cases = cases_for(True)[:8]
    configure_evaluation(cfg, cases, transition=True)
    assert cfg.commands.base_velocity.class_type is KinematicEvaluationCommand
    assert cfg.commands.base_velocity.evaluation_transition
    assert cfg.commands.base_velocity.gait_scheduler == KinematicVelocityCommandCfg().gait_scheduler
    assert S10Stage1WalkV14EnvCfg().commands.base_velocity.class_type is not KinematicEvaluationCommand


def test_rough_terrain_clearance_matches_training_ground_reference():
    env, term = fixture(True)
    ground = torch.tensor([0.0, 0.03, -0.02, 0.01])
    env.scene["height_scanner"].data.ray_hits_w.torch[..., 2] = ground
    env.scene["robot"].data.body_pos_w.torch[..., 2] = ground + 0.081 + 0.05
    normal = torch.tensor([[0.0, 0, 1]]).repeat(env.num_envs, 1)
    expected = evaluation_clearance(env, term, normal, ground_reference=True)
    torch.testing.assert_close(expected, torch.full_like(expected, 0.05))
    assert not torch.allclose(expected, evaluation_clearance(env, term, normal))


def test_keyboard_keeps_dynamic_clock_and_does_not_reassign_terrain():
    env, _ = fixture(True)
    configure_keyboard(env.cfg)
    assert env.cfg.commands.base_velocity.class_type is KinematicKeyboardVelocityCommand
    viewer = SimpleNamespace(cfg=SimpleNamespace(visualizer_type="newton_gl"), is_key_down=lambda _: False)
    env.sim.visualizers = [viewer]
    term = KinematicKeyboardVelocityCommand(env.cfg.commands.base_velocity, env)
    before = env.scene.terrain.terrain_types.clone()
    term.assign_tasks(torch.arange(env.num_envs))
    term._update_command()
    assert hasattr(term, "gait_duty") and term.gait_duty.shape == (env.num_envs,)
    torch.testing.assert_close(env.scene.terrain.terrain_types, before)


def test_new_gate_contract_cannot_accept_missing_swing():
    rows = []
    for case in quality_gate_cases(True):
        motion = dict(
            tracking_fraction=1,
            quiet_fraction=1,
            support_fraction=1,
            terrain_exposure_fraction=1,
            contact_wheel_speed_mean=0,
            gait_quality=dict(
                stance_contact_rate_each=[1] * 4,
                swing_contact_free_rate_each=[1] * 4,
                swing_clearance_rmse_each_m=[0] * 4,
            ),
        )
        rows.append(dict(case, first_reset_s=None, motion=motion, braking=copy.deepcopy(motion)))
    report = assess_quality_gate(rows, "test", True, "rl")
    validate_gate_report(report, True, "rl", 15)
    moving = next(row for row in rows if row["name"] != "stop")
    moving["motion"]["gait_quality"]["swing_contact_free_rate_each"][0] = None
    report = assess_quality_gate(rows, "test", True, "rl")
    assert not report["passed"]
    with pytest.raises(ValueError):
        validate_gate_report(report, True, "rl", 15)
    rows[0]["name"] = "corrupt"
    with pytest.raises(ValueError):
        assess_quality_gate(rows, "test", True, "rl")
