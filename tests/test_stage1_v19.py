"""V19 entry, coverage, and PPO contracts using CPU tensors only."""

import copy
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from test_stage1 import tensor_view
from test_stage1_v17 import fixture

from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.baseline_runner import (
    NOISE_SCALE_KEY,
    PreparedStopPPO,
    SensorHistoryRunner,
    control_contract,
    validate_contract,
)
from s10_locomotion.playback import configure_keyboard
from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.prepared_hold_trace import configure_angular_disturbances
from s10_locomotion.stop_recovery_cases import make_cases
from s10_locomotion.stop_recovery_evaluation import configure_evaluation
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v18 import S10Stage1DriveV18EnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v19 import S10Stage1DriveV19EnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v19 import turning_support
from s10_locomotion.tasks.locomotion.config.s10.stage1.stop_spawn import SLOPE_KEYS
from s10_locomotion.training import create_training_runner

pytestmark = pytest.mark.unit
TASK = "Research-S10-Stage1V19-Drive"


def config_fixture(count):
    env, command, action = fixture(count=count, cfg=S10Stage1DriveV19EnvCfg())
    command.disturbance_kind.zero_()
    return env, command, action


def counts(term, name):
    return term.diagnostics.sums[:, term.diagnostics.index[f"Stop/Training/{name}"]]


def test_v19_keep_v18_control_and_isolate_training_command():
    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=())
    cfg.validate()
    assert agent.max_iterations == 5000 and agent.algorithm.symmetry_cfg is None
    assert agent.algorithm.class_name.endswith(":PreparedStopPPO")
    prior = S10Stage1DriveV18EnvCfg()
    prior.validate()
    v18, v19 = control_contract(prior), control_contract(cfg)
    assert v19["holding_wheel_feedback"] == "applied_v1"
    for name in ("policy", "critic"):
        old, new = copy.deepcopy(v18["observations"][name]), copy.deepcopy(v19["observations"][name])
        assert old["actions"].pop("func") != new["actions"].pop("func")
        assert old == new
    assert v19["actions"] == v18["actions"]
    assert v19["command"]["stop_profile"] == v18["command"]["stop_profile"]
    assert v19["rewards"]["action_rate_l2"]["weight"] == v18["rewards"]["action_rate_l2"]["weight"]
    for name, val in v18["rewards"].items():
        if name != "action_rate_l2":
            assert v19["rewards"][name] == val
    with pytest.raises(ValueError, match="V19 checkpoint contract differs"):
        validate_contract(cfg, v18)
    play = copy.deepcopy(cfg)
    configure_keyboard(play)
    configure_compact_terrain(play)
    assert not play.commands.base_velocity.class_type.stop_training
    validate_contract(play, v19)
    evaluation = copy.deepcopy(cfg)
    configure_evaluation(evaluation, make_cases(["flat"], ["initial_stop"], repeats=1), seed=42)
    assert not evaluation.commands.base_velocity.class_type.stop_training
    validate_contract(evaluation, v19)


def test_prepared_holding_waits_for_support_records_snapshot_and_times_out():
    env, term, _ = config_fixture(3)
    term.preparation_steps.zero_()
    term.support_steps.zero_()
    term.preparing[:] = torch.tensor([True, True, False])
    term.stop_origin_kind[:] = torch.tensor([1, 1, 0])
    term.command_counter.fill_(1)
    term.time_left.fill_(6.0)
    robot = env.scene["robot"]
    forces = env.scene["contact_forces"].data.net_forces_w_history.torch
    forces[[0, 2], :, :, 2] = 20.0
    robot.data.joint_vel.torch[0, term.leg_ids] = 0.7  # misses the natural guard
    robot.data.joint_pos.torch[0, term.wheel_joint_ids] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    for i in range(1, 13):
        env.episode_length_buf.fill_(i)
        term.compute(env.step_dt)
        if i < 12:
            assert not term.controller.holding[0]
    assert term.controller.holding.tolist() == [True, False, True]
    torch.testing.assert_close(term.controller.hold[0], torch.arange(1.0, 5.0))
    torch.testing.assert_close(term.time_left[0], torch.tensor(6.0))
    assert counts(term, "prepared_entered").tolist() == [1.0, 0.0, 0.0]
    assert counts(term, "natural_initial_entered").tolist() == [0.0, 0.0, 1.0]

    for i in range(13, 46):
        env.episode_length_buf.fill_(i)
        term.compute(env.step_dt)
    assert not term.preparing.any()
    assert not term.controller.holding[1]
    assert counts(term, "preparation_timeout").tolist() == [0.0, 1.0, 0.0]
    assert term.stop_origin_kind.tolist() == [1, 0, 0]
    assert term._metrics_valid().all()


def test_initial_sampling_and_natural_stop_history():
    with torch.random.fork_rng():
        torch.manual_seed(28)
        env, term, _ = config_fixture(512)
        term.reset()
    assert 0.05 < term.preparing.float().mean() < 0.15
    assert torch.all(term.stop[term.preparing])
    assert 0.10 < term.stop.float().mean() < 0.30
    # Reuse the late subset to verify history labels on an ordinary motion-to-stop transition.
    ids = torch.arange(6)
    term.command_counter[ids] = 1
    term.requested[ids] = torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 0, 0.4], [0, 0, -0.4], [1, 0, 0.4], [-1, 0, -0.4]])
    term._resample(ids)
    assert term.stop_origin_kind[ids].tolist() == [2, 3, 4, 5, 6, 7]
    assert not term.requested[ids].any()
    assert env.num_envs == 512


def test_disturbance_applied_once_and_recovery_can_be_interrupted():
    env, term, _ = config_fixture(3)
    robot = env.scene["robot"]
    robot.data.root_vel_w = tensor_view(torch.zeros(3, 6))
    writes = []

    def write_velocity(root_velocity, env_ids):
        writes.append((env_ids.tolist(), root_velocity.norm(dim=1).tolist()))
        robot.data.root_vel_w.torch[env_ids] = root_velocity

    robot.write_root_velocity_to_sim_index = write_velocity
    term.preparing.zero_()
    term.controller.state.fill_(term.controller.HOLDING)
    term.disturbance_kind[:] = torch.tensor([1, 2, 0])
    term.restart_on_recovery[:] = torch.tensor([False, True, False])
    term.command_counter.fill_(1)
    term.time_left.fill_(6.0)
    term.diagnostics.hold_age.fill_(1.0)
    term._apply_disturbance()
    term._apply_disturbance()
    assert len(writes) == 1 and writes[0][0] == [0, 1]
    assert writes[0][1][0] == pytest.approx(0.15) or writes[0][1][0] == pytest.approx(0.35)
    assert writes[0][1][1] == pytest.approx(0.45) or writes[0][1][1] == pytest.approx(1.05)
    assert counts(term, "weak_applied").sum() == 1 and counts(term, "strong_applied").sum() == 1
    robot.data.root_ang_vel_b.torch[1, 0] = 0.9
    term._update_command()
    term._update_command()
    assert counts(term, "strong_recovery").tolist() == [0.0, 1.0, 0.0]
    assert counts(term, "strong_restart_requested").sum() == 1
    assert term.time_left[1] == pytest.approx(0.12)
    for _ in range(40):
        term.compute(env.step_dt)
    assert counts(term, "weak_stayed_holding").sum() == 1
    assert term.controller.state[1] == term.controller.MOVING
    events = term.diagnostics.sums[:, term.diagnostics.index["Stop/Events/recovery_interrupted_move"]]
    assert events.tolist() == [0.0, 1.0, 0.0]


def test_fixed_angular_trace_overrides_direction_but_uses_native_disturbance_gate():
    env, term, _ = config_fixture(7)
    robot = env.scene["robot"]
    robot.data.root_vel_w = tensor_view(torch.zeros(7, 6))
    writes = []

    def write_velocity(root_velocity, env_ids):
        writes.append((env_ids.clone(), root_velocity.clone()))

    robot.write_root_velocity_to_sim_index = write_velocity
    term.controller.state.fill_(term.controller.HOLDING)
    term.time_left.fill_(6.0)
    term.diagnostics.hold_age.fill_(0.88)
    term.disturbance_kind.fill_(1)
    term.restart_on_recovery.fill_(True)
    original = term._sample_disturbance_directions
    chosen = torch.arange(1, 7)
    with ExitStack() as cleanup:
        eligible, labels = configure_angular_disturbances(term, chosen, cleanup)
        assert eligible.tolist() == [False, True, True, True, True, True, True]
        assert labels == ["roll+", "roll-", "pitch+", "pitch-", "yaw+", "yaw-"]
        assert not term.restart_on_recovery[chosen].any()
        term._apply_disturbance()
        assert not writes
        term.diagnostics.hold_age.fill_(0.90)
        term._apply_disturbance()
        term._apply_disturbance()
        assert len(writes) == 1
        ids, vel = writes[0]
        torch.testing.assert_close(ids, chosen)
        torch.testing.assert_close(vel[:, :3], torch.zeros(6, 3))
        expected = torch.eye(3).repeat_interleave(2, dim=0) * torch.tensor([1.05, -1.05] * 3)[:, None]
        torch.testing.assert_close(vel[:, 3:], expected)
        assert counts(term, "strong_applied").tolist() == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    assert term._sample_disturbance_directions == original


def test_turning_support_targets_the_weakest_wheel_during_turns_only():
    env, term, _ = config_fixture(5)
    term.command[:, 2] = torch.tensor([0.0, 0.15, -0.30, 0.45, 0.50])
    term.stop[:] = torch.tensor([False, False, False, False, True])
    forces = env.scene["contact_forces"].data.net_forces_w_history.torch
    forces[:, :, :, 2] = 15.0
    forces[[0, 1, 2, 4], :, 0, 2] = 0.0
    forces[3, :, 0, 2] = 4.0
    result = turning_support(env, 8.0, 0.10, 0.30)
    torch.testing.assert_close(result, torch.tensor([0.0, 0.25, 1.0, 0.5, 0.0]))


def test_recovery_can_return_through_the_shared_guard_with_fresh_wheel_angles():
    env, term, _ = config_fixture(1)
    term.preparing.zero_()
    term.command_counter.fill_(2)
    term.time_left.fill_(6.0)
    term.controller.reset(torch.tensor([0]), torch.zeros(1, 4))
    for _ in range(10):
        term._update_command()
    assert counts(term, "natural_after_motion_entered").item() == 1
    robot = env.scene["robot"]
    robot.data.root_ang_vel_b.torch[0, 2] = 0.9
    term._update_command()
    term._update_command()
    assert term.controller.state.item() == term.controller.RECOVERY
    robot.data.root_ang_vel_b.torch.zero_()
    robot.data.joint_pos.torch[0, term.wheel_joint_ids] = torch.tensor([0.2, -0.4, 0.3, -0.5])
    for _ in range(10):
        term._update_command()
    assert term.controller.holding.item()
    torch.testing.assert_close(term.controller.hold[0], torch.tensor([0.2, -0.4, 0.3, -0.5]))
    returned = term.diagnostics.sums[0, term.diagnostics.index["Stop/Events/recovery_returned"]]
    assert returned.item() == 1


def test_ppo_excludes_preparation_from_update_and_normalization(monkeypatch):
    env, term, _ = config_fixture(2)
    _, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=())
    agent = handle_deprecated_rsl_rl_cfg(agent, "5.5.1")
    agent.device = "cpu"
    agent.num_steps_per_env = 2
    agent.algorithm.num_learning_epochs = agent.algorithm.num_mini_batches = 1
    obs = TensorDict({"policy": torch.tensor([[1000.0], [1.0]]), "critic": torch.ones(2, 1)}, batch_size=[2])
    wrapped = SimpleNamespace(unwrapped=env, cfg=env.cfg, num_envs=2, num_actions=16, get_observations=lambda: obs)
    runner = create_training_runner(wrapped, agent)
    alg = runner.alg
    assert isinstance(alg, PreparedStopPPO)
    original = alg.storage
    term.preparing[:] = torch.tensor([True, False])
    assert torch.count_nonzero(alg.act(obs)[0]) == 0
    alg.process_env_step(obs, torch.tensor([9000.0, 1.0]), torch.zeros(2, dtype=torch.long), {})
    torch.testing.assert_close(original.dones[0, :, 0], torch.tensor([1, 0], dtype=torch.uint8))
    term.preparing.zero_()
    obs = TensorDict({"policy": torch.tensor([[2.0], [3.0]]), "critic": torch.ones(2, 1)}, batch_size=[2])
    alg.act(obs)
    alg.process_env_step(obs, torch.ones(2), torch.ones(2, dtype=torch.long), {})
    alg.compute_returns(obs)
    seen = []
    normalizer = alg.actor.update_normalization

    def record(obs):
        seen.append(obs["policy"][:, 0].tolist())
        normalizer(obs)

    monkeypatch.setattr(alg.actor, "update_normalization", record)
    assert all(torch.isfinite(torch.tensor(value)) for value in alg.update().values())
    assert seen == [[1.0, 2.0, 3.0]]
    assert alg.storage is original and original.step == 0
    term.preparing.fill_(True)
    for _ in range(2):
        alg.act(obs)
        alg.process_env_step(obs, torch.ones(2), torch.zeros(2, dtype=torch.long), {})
    alg.compute_returns(obs)
    assert alg.update()["update_skipped"] == 1.0
    assert seen == [[1.0, 2.0, 3.0]] and original.step == 0


def test_balanced_v19_keeps_task_and_checkpoint_contract():
    cfg, agent = resolve_task_config(
        TASK,
        "rsl_rl_cfg_entry_point",
        overrides=(
            "env.balanced_training=true",
            "env.deceleration_noise_scale=0.05",
            "agent.initial_v19_checkpoint=/tmp/test.pt",
        ),
    )
    cfg.validate()
    prior, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=())
    validate_contract(cfg, control_contract(prior))
    assert cfg.deceleration_noise_scale == 0.05
    assert SensorHistoryRunner.training_mix(cfg) != SensorHistoryRunner.training_mix(
        S10Stage1DriveV19EnvCfg(balanced_training=True)
    )
    assert agent.initial_v19_checkpoint == "/tmp/test.pt"
    assert agent.max_iterations == 5000
    gen = cfg.scene.terrain.terrain_generator
    assert [t.proportion for t in gen.sub_terrains.values()] == [0.4, 0.3, 0.15, 0.15]
    assert prior.scene.terrain.terrain_generator.sub_terrains["slope"].platform_width == 2.0
    gen.seed = 42
    surface = gen.class_type(gen, device="cpu")
    origin_y = torch.as_tensor(surface.terrain_origins[..., 1])[:, :, None]
    for direction in SLOPE_KEYS:
        valid = surface.flat_patches[direction][..., 1] - origin_y > 0.5
        assert not valid[:, :14].any()
        assert valid[-1, 14:].any(dim=-1).all()

    env, term, _ = fixture(count=16, cfg=cfg)
    env.common_step_counter = 0
    terrain = env.scene.terrain
    terrain.terrain_origins = torch.as_tensor(surface.terrain_origins, dtype=torch.float32)
    terrain.terrain_types.fill_(14)
    terrain.terrain_levels.fill_(gen.num_rows - 1)
    terrain.flat_patches = surface.flat_patches
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    robot = env.scene["robot"]
    robot.data.default_root_pose = tensor_view(torch.tensor([0.0, 0.0, 0.43, 1.0, 0.0, 0.0, 0.0]).repeat(16, 1))
    robot.data.default_root_vel = tensor_view(torch.zeros(16, 6))
    robot.write_root_pose_to_sim_index = lambda root_pose, env_ids: setattr(robot, "spawn_pose", root_pose)
    robot.write_root_velocity_to_sim_index = lambda root_velocity, env_ids: None
    term.coverage.start(100)
    term.next_scenario.fill_(3)
    term.plan_episode = lambda ids: term.next_scenario[ids]
    reset = cfg.events.randomize_reset_base
    with torch.random.fork_rng():
        torch.manual_seed(42)
        reset.func(reset, env)(env, torch.arange(16), **reset.params)
    assert (robot.spawn_pose[:, :2] - terrain.env_origins[:, :2]).abs().amax(dim=1).min() > 0.25
    assert torch.unique(robot.spawn_pose[:, :2], dim=0).shape[0] == 16
    assert term.coverage.values[term.coverage.fields["slope_spawn"]].sum() == 16


def test_balanced_v19_schedules_six_scenarios_without_forcing_recovery():
    cfg = S10Stage1DriveV19EnvCfg(balanced_training=True)
    env, term, _ = fixture(count=6, cfg=cfg)
    env.common_step_counter = 0
    term.coverage.start(100)
    ids = torch.arange(6)
    term.next_scenario[:] = ids
    term.reset()
    assert term.stop.tolist() == [False, False, True, True, True, True]
    assert term.preparing.tolist() == [False, False, False, True, True, True]
    assert term.disturbance_kind[:4].tolist() == [0, 0, 0, 0]
    assert term.restart_on_recovery.tolist() == [False, False, False, False, False, True]
    assert term.time_left[3] > env.max_episode_length_s
    term.preparing.zero_()
    term._resample(ids)
    term._update_command()
    assert term.stop.tolist() == [False, True, False, True, False, False]
    term._resample(ids)
    term._update_command()
    assert term.stop.tolist() == [False, False, False, True, False, False]


@pytest.mark.parametrize("deceleration_scale", [None, 0.05])
def test_balanced_v19_ppo_replays_the_sampled_standard_deviation(deceleration_scale):
    cfg = S10Stage1DriveV19EnvCfg(balanced_training=True, deceleration_noise_scale=deceleration_scale)
    env, term, _ = fixture(count=5, cfg=cfg)
    env.action_manager.active_terms = ["wheel", "joint_pos"]
    env.action_manager.action_term_dim = [4, 12]
    _, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=())
    agent = handle_deprecated_rsl_rl_cfg(agent, "5.5.1")
    agent.device = "cpu"
    agent.num_steps_per_env = 2
    agent.algorithm.num_learning_epochs = agent.algorithm.num_mini_batches = 1
    obs = TensorDict({"policy": torch.ones(5, 2), "critic": torch.ones(5, 1)}, batch_size=[5])
    wrapped = SimpleNamespace(unwrapped=env, cfg=env.cfg, num_envs=5, num_actions=16, get_observations=lambda: obs)
    alg = create_training_runner(wrapped, agent).alg
    # The last row is a moving command immediately after a reset.
    states = torch.tensor([0, 1, 2, 3, 1])
    term.stop[:] = torch.tensor([False, True, True, True, False])
    term.preparing[0] = True
    # Quiet IMU at the last boundary scales Recovery down to the Deceleration floor.
    legs = [1.0, 0.5, 0.25, 0.25, 1.0] if deceleration_scale is None else [1.0, 0.05, 0.25, 0.05, 1.0]
    wheels = [1.0] * 5 if deceleration_scale is None else [1.0, 0.05, 1.0, 0.05, 1.0]
    for _ in range(2):
        term.controller.state.copy_(states)
        actions = alg.act(obs)
        assert not actions[0].any()
        assert not actions[2, :4].any() and actions[2, 4:].any()
        params = alg.transition.distribution_params
        torch.testing.assert_close(params[1][:, :4], torch.tensor(wheels)[:, None].expand(-1, 4))
        torch.testing.assert_close(params[1][:, 4:], torch.tensor(legs)[:, None].expand(-1, 12))
        term.controller.state.fill_(term.controller.MOVING)
        alg.process_env_step(obs, torch.ones(5), torch.zeros(5, dtype=torch.long), {})
    alg.compute_returns(obs)
    compact = alg._actor_rollout(alg.learnable.flatten().nonzero().flatten())
    batch = next(compact.mini_batch_generator(1, 1))
    alg.actor(batch.observations, stochastic_output=True)
    assert NOISE_SCALE_KEY not in obs
    torch.testing.assert_close(alg.actor.get_output_log_prob(batch.actions), batch.old_actions_log_prob.flatten())
    assert all(torch.isfinite(torch.tensor(v)) for v in alg.update().values())
    assert alg.update_stats["Holding/wheel_std"] == 0
    assert alg.update_stats["Moving/wheel_std"] == 1
    assert alg.update_stats["Holding/kl"] == pytest.approx(0, abs=1e-6)
    assert alg.update_stats["lr_min"] <= alg.update_stats["lr_first"] <= alg.update_stats["lr_max"]


def test_wheel_history_and_rate_follow_executed_interval_through_partial_reset():
    from isaaclab.managers import ObservationManager

    env, term, wheel = config_fixture(2)
    manager = env.action_manager
    manager.active_terms = ["wheel", "joint_pos"]
    manager.action_term_dim = [4, 12]
    obs = ObservationManager(env.cfg.observations, env)
    action = env.cfg.observations.policy.actions.func
    cost = env.cfg.rewards.action_rate_l2.func
    assert env.cfg.observations.critic.actions.func is action
    for i, (state, expected) in enumerate(((0, 16), (2, 12), (2, 12), (3, 12), (1, 16)), 1):
        term.controller.state[:] = torch.tensor([state, 0])
        manager.prev_action.copy_(manager.action)
        manager.action.fill_(float(i))
        wheel.process_actions(manager.action[:, :4])
        term.controller.state.fill_(0 if state == 2 else 2)  # already advanced at observation time
        feedback = action(env)
        assert feedback[0, :4].eq(0 if state == 2 else i).all()
        assert feedback[0, 4:].eq(i).all() and feedback[1].eq(i).all()
        assert manager.action.eq(i).all()
        torch.testing.assert_close(cost(env), torch.tensor([float(expected), 16.0]))
        assert torch.isfinite(obs.compute(update_history=True)["policy"]).all()
    term.controller.state.fill_(2)
    wheel.process_actions(manager.action[:, :4])
    wheel.reset(torch.tensor([0]))
    assert wheel.held.tolist() == [False, True] and not wheel.previously_held[0]


def test_v19_transfer_and_resume_profiles_are_disjoint():
    from s10_locomotion.training import v19_training_args

    task = ["--task", TASK]
    source = ["agent.initial_v19_checkpoint=model_199.pt"]
    opts = v19_training_args(task + source)[2:]
    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=opts)
    cfg.validate()
    assert agent.algorithm.learning_rate == 1e-5 and agent.max_iterations == 5000
    assert cfg.balanced_training and cfg.deceleration_noise_scale == 0.05
    assert cfg.recovery_noise_taper and agent.algorithm.schedule == "adaptive"
    assert not any("learning_rate" in item for item in v19_training_args(task + ["--checkpoint=x"]))
    assert "agent.algorithm.learning_rate=0.00001000" in v19_training_args(
        task + ["--checkpoint", "x", "--no-resume_optimizer_state"]
    )
    with pytest.raises(ValueError, match="never both"):
        v19_training_args(task + source + ["--checkpoint=x"])
    with pytest.raises(ValueError, match="optimizer LR"):
        v19_training_args(task + ["--checkpoint=x", "agent.algorithm.learning_rate=0.001"])
    legacy = ["--task", "Research-S10-Stage1V18-Drive"]
    assert v19_training_args(legacy) == legacy


def test_recovery_tapers_on_imu_only_and_keeps_wheels_available():
    cfg = S10Stage1DriveV19EnvCfg(balanced_training=True, deceleration_noise_scale=0.05)
    env, term, _ = fixture(count=4, cfg=cfg)
    term.preparing.zero_()
    term.controller.state.fill_(term.controller.RECOVERY)
    robot = env.scene["robot"]
    robot.data.root_ang_vel_b.torch[:, 0] = torch.tensor([0.0, 0.10, 0.30, 0.55])
    robot.data.joint_vel.torch[:, term.leg_ids] = 1.0
    term._update_command()
    expected = torch.tensor([[0.05, 0.05, 0.15, 0.25], [0.05, 0.05, 0.525, 1.0]])
    torch.testing.assert_close(term.action_noise_scales(), expected)
    assert (term.controller.state == term.controller.RECOVERY).all()
    assert not term.controller.ready_age.any()
    robot.data.root_ang_vel_b.torch[:, 2] = 0.7
    term._update_command()
    torch.testing.assert_close(term.action_noise_scales(), torch.tensor([[0.25], [1.0]]).expand(2, 4))


def test_legacy_feedback_playback_and_checkpoint_noise_selection():
    from s10_locomotion.baseline_runner import digest, prepare_playback_contract, training_profile
    from s10_locomotion.stop_recovery_evaluation import sampled_noise

    cfg = S10Stage1DriveV19EnvCfg()
    old = copy.deepcopy(cfg)
    old.use_legacy_feedback()
    legacy = control_contract(old)
    with pytest.raises(ValueError, match="contract differs"):
        validate_contract(cfg, legacy)
    play = copy.deepcopy(cfg)
    prepare_playback_contract(play, legacy)
    validate_contract(play, legacy)
    assert play.observations.policy.actions.func != cfg.observations.policy.actions.func
    recipe = {
        "scenarios": cfg.scenario_fractions,
        "disturbances": cfg.recovery_push_fractions,
        "leg_noise": cfg.leg_noise_scales,
        "stop_travel": cfg.stop_surface_min_travel_m,
    }
    assert sampled_noise(cfg, {}) == (1.0, 1.0)
    assert sampled_noise(cfg, {"s10_v19_training_mix": digest(recipe)}) == (0.5, 1.0)
    recipe["deceleration_noise"] = 0.05
    assert sampled_noise(cfg, {"s10_v19_training_mix": digest(recipe)}) == (0.05, 0.05)
    new = S10Stage1DriveV19EnvCfg(balanced_training=True, deceleration_noise_scale=0.07)
    info = {"s10_v19_training_mix": SensorHistoryRunner.training_mix(new), "s10_v19_profile": training_profile(new)}
    assert sampled_noise(cfg, info) == (0.07, 0.07)
    assert not cfg.balanced_training
    info["s10_v19_profile"]["deceleration_noise_scale"] = 0.9
    with pytest.raises(ValueError, match="training profile"):
        sampled_noise(cfg, info)


def test_ppo_holding_wheel_mask_invariant_to_inactive_actions_and_gaussians():
    from s10_locomotion.baseline_runner import PHASE_KEY, PhaseScaledActor

    env, term, _ = config_fixture(2)
    _, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=())
    agent = handle_deprecated_rsl_rl_cfg(agent, "5.5.1")
    agent.device = "cpu"
    obs = TensorDict({"policy": torch.ones(2, 2), "critic": torch.ones(2, 1)}, batch_size=[2])
    wrapped = SimpleNamespace(unwrapped=env, cfg=env.cfg, num_envs=2, num_actions=16, get_observations=lambda: obs)
    alg = create_training_runner(wrapped, agent).alg
    term.stop[:] = torch.tensor([True, False])
    term.controller.state[:] = torch.tensor([2, 0])
    term.preparing.zero_()
    actor = alg.actor
    assert isinstance(actor, PhaseScaledActor)
    action = alg.act(obs)
    assert alg.transition.observations[PHASE_KEY].flatten().tolist() == [2, 0]
    old_log = actor.get_output_log_prob(action)
    changed = action.clone()
    changed[:, 12:] += 50
    new_log = actor.get_output_log_prob(changed)
    assert old_log[0] == new_log[0] and old_log[1] != new_log[1]
    params = actor.output_distribution_params
    changed_mean = params[0].detach().clone()
    changed_mean[:, 12:] += 1
    kl = actor.get_kl_divergence(params, (changed_mean, params[1]))
    torch.testing.assert_close(kl, torch.tensor([0.0, 2.0]))
    entropy = actor.output_entropy
    torch.testing.assert_close(entropy[0], entropy[1] * 12 / 16)
    (old_log[0] + entropy[0]).backward()
    grad = actor.distribution.log_std_param.grad
    assert grad[:12].abs().sum() > 0 and grad[12:].eq(0).all()


def test_v19_rollout_coverage_and_restarts_without_episode_end(monkeypatch):
    from test_sensor_metrics import RecordingLogger

    from s10_locomotion.experiment_reports import _v19_progress
    from s10_locomotion.sensor_metrics import SensorMetricsLogger

    env, term, _ = fixture(count=3, cfg=S10Stage1DriveV19EnvCfg(balanced_training=True))
    env.common_step_counter = 0
    coverage = term.coverage
    coverage.start(100)
    term.next_scenario[:] = torch.tensor([2, 4, 4])
    term.reset()
    term.disturbance_kind.zero_()
    term._update_command()
    monkeypatch.setattr(coverage, "surface_label", lambda *a: torch.full((3,), coverage.SLOPE))
    for _ in range(12):
        term.compute(env.step_dt)
    assert term.controller.holding[0]
    assert term.stop_surface[0].item() == coverage.SLOPE
    assert coverage.values[coverage.fields["natural_stop"], :, 2 * 5 + coverage.SLOPE].sum() == 1
    assert coverage.values[coverage.fields["natural_stop"], :, 2 * 5 + coverage.UNKNOWN].sum() == 0
    logger = SensorMetricsLogger(RecordingLogger(), term.diagnostics)
    logger.coverage = coverage
    logger.log(it=0)
    events = {name: value for name, value, _ in logger.wrapped.rows}
    assert events["V19/Events/initial_natural_stop"] == events["V19/Events/initial_natural_hold"] == 1
    assert events["V19/Events/reset_count"] == 0
    term.preparing.zero_()
    term.controller.state[1:] = 2
    term.pending_disturbance[1] = 2
    env.scene["robot"].data.root_ang_vel_b.torch[1:, 2] = 0.95
    term._update_command()
    term._update_command()
    assert term.push_recovering.tolist() == [False, True, False]
    term.requested[1:, 0] = 0.8
    term._update_command()
    logger.log(it=1)
    events = {name: value for name, value, it in logger.wrapped.rows if it == 1}
    assert events["V19/Events/initial_natural_hold"] == 0
    assert events["V19/Events/recovery"] == 2
    assert events["V19/Events/restart_during_recovery"] == 1
    scalars = {}
    for tag, val, it in logger.wrapped.rows:
        scalars.setdefault(tag, []).append((it, val, 0))
    assert any("| 0–1 | 1 / 1 |" in line for line in _v19_progress(scalars))
    assert any("외란 회복 중 재출발" in line for line in coverage.report())


def test_v19_warm_start_save_and_resume_preserve_optimizer_and_contract(tmp_path):
    from s10_locomotion.baseline_runner import training_profile
    from s10_locomotion.training import create_playback_runner

    cfg, agent = resolve_task_config(
        TASK,
        "rsl_rl_cfg_entry_point",
        overrides=(
            "env.balanced_training=true",
            "env.deceleration_noise_scale=0.05",
            "agent.algorithm.learning_rate=0.00001",
        ),
    )
    env, term, _ = fixture(count=4, cfg=cfg)
    obs = TensorDict({"policy": torch.ones(4, 2), "critic": torch.ones(4, 1)}, batch_size=[4])
    agent = handle_deprecated_rsl_rl_cfg(agent, "5.5.1")
    agent.device = "cpu"
    agent.num_steps_per_env = 2
    agent.algorithm.num_learning_epochs = agent.algorithm.num_mini_batches = 2
    wrapped = SimpleNamespace(
        unwrapped=env,
        cfg=cfg,
        num_envs=4,
        num_actions=16,
        device="cpu",
        get_observations=lambda: obs,
        reset=lambda: (obs, {}),
    )
    runner = create_training_runner(wrapped, agent)
    term.controller.state[:] = torch.arange(4)
    term.stop[:] = torch.tensor([False, True, True, True])
    with torch.inference_mode():
        for i in range(2):
            term.preparing[:] = torch.tensor([False, False, False, i == 0])
            runner.alg.act(obs)
            runner.alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.long), {})
        runner.alg.compute_returns(obs)
    runner.alg.update()
    assert len(runner.alg._step_rates) == 4
    assert runner.alg.update_stats["lr_first"] == pytest.approx(1e-5)
    assert runner.alg.update_stats["Holding/wheel_std"] == 0.0
    runner.current_learning_iteration = 15
    path = tmp_path / "model_15.pt"
    runner.save(str(path))
    saved = torch.load(path, weights_only=False, map_location="cpu")
    assert saved["infos"]["s10_v19_profile"] == training_profile(cfg)
    resumed = create_training_runner(wrapped, agent)
    resumed.load(str(path))
    assert resumed.current_learning_iteration == 16
    assert resumed.alg.learning_rate == runner.alg.learning_rate
    assert resumed.alg.optimizer.state and resumed.resume_info["optimizer_restored"]
    play = create_playback_runner(wrapped, agent)
    play.load(str(path))
    assert play.current_learning_iteration == 0
    legacy = copy.deepcopy(cfg)
    legacy.use_legacy_feedback()
    saved["infos"]["s10_control_contract"] = control_contract(legacy)
    legacy_path = tmp_path / "legacy.pt"
    torch.save(saved, legacy_path)
    with pytest.raises(ValueError, match="contract differs"):
        resumed.load(str(legacy_path))
    with pytest.raises(ValueError, match="precede"):
        resumed.initialize_v19(legacy_path)
    transfer = create_training_runner(wrapped, agent)
    transfer.initialize_v19(legacy_path)
    assert not transfer.alg.optimizer.state and transfer.current_learning_iteration == 0
    assert transfer.alg.learning_rate == pytest.approx(1e-5)
    assert transfer.alg.mask_wheels
    with pytest.raises(ValueError, match="never both"):
        transfer.load(str(path))


def test_v19_stale_lab_reset_log_is_not_recounted_and_ppo_stats_are_written_once():
    from test_sensor_metrics import RecordingLogger

    from s10_locomotion.sensor_metrics import PREFIX, SensorMetricsLogger

    env, term, _ = fixture(count=2, cfg=S10Stage1DriveV19EnvCfg(balanced_training=True))
    env.common_step_counter = 0
    term.coverage.start(50)
    logger = SensorMetricsLogger(RecordingLogger(), term.diagnostics)
    logger.coverage = term.coverage
    logger.ppo = SimpleNamespace(update_stats={"lr_first": 1e-5, "Holding/kl": 0.0001})
    raw = term.diagnostics.reset(
        torch.tensor([0]), terminated=torch.tensor([True, False]), real_episode=torch.tensor([True, True])
    )
    extras = {"log": {PREFIX + k: v for k, v in raw.items()}}
    extras["log"]["Episode_Reward/height"] = -0.25
    extras["log"]["Episode_Termination/bad_orientation_2"] = 0.5
    for i in (0, 1):
        logger.process_env_step(None, None, extras)
        logger.process_env_step(None, None, extras)
        logger.log(it=i)
    rows = logger.wrapped.rows
    assert [v for k, v, _ in rows if k == "V19/Events/terminated_count"] == [1.0, 0.0]
    assert [v for k, v, _ in rows if k == "V19/PPO/lr_first"] == [1e-5, 1e-5]
    assert [i for k, _, i in rows if k == "Episode_Reward/height"] == [0]
    assert [i for k, _, i in rows if k.startswith("Episode_Termination/")] == [0]
