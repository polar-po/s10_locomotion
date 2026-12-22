"""CPU tensors only. No simulator, saved policy, or training process."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from test_stage1_v17 import fixture

from isaaclab.managers import ObservationManager
from isaaclab.utils.types import ArticulationActions

from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.baseline_runner import NOISE_SCALE_KEY, control_contract, validate_contract
from s10_locomotion.kinematics import LegKinematics
from s10_locomotion.playback import configure_keyboard
from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.sensor_symmetry import SensorReflection
from s10_locomotion.stop_recovery_cases import make_cases
from s10_locomotion.stop_recovery_evaluation import configure_evaluation
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v21 import S10Stage1DriveV21EnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.full_holding import (
    FullHolding,
    HoldingLegActuator,
    wheel_x,
)
from s10_locomotion.training import create_training_runner, v19_training_args

pytestmark = pytest.mark.unit
TASK = "Research-S10-Stage1V21-Drive"


def training_config():
    options = v19_training_args(["--task", TASK])
    return resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=tuple(options[2:]))


def test_contract_and_play():
    cfg, agent = training_config()
    cfg.validate()
    assert agent.experiment_name == "s10_stage1_drive_v21" and agent.max_iterations == 5000
    assert cfg.balanced_training and cfg.deceleration_noise_scale == 0.05
    assert cfg.commands.base_velocity.class_type.__name__ == "BalancedStopTrainingCommand"
    saved = control_contract(cfg)
    for keyboard in (True, False):
        other, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True, overrides=())
        other.validate()
        if keyboard:
            configure_keyboard(other)
            configure_compact_terrain(other)
        else:
            configure_evaluation(other, make_cases(["flat"], ["initial_stop"], repeats=1), 42)
        other.validate()
        validate_contract(other, saved)
        other.full_hold["release_wheel"] *= 1.1
        with pytest.raises(ValueError, match="contract differs"):
            validate_contract(other, saved)
    with pytest.raises(ValueError, match="balanced"):
        v19_training_args(["--task", TASK, "env.balanced_training=false"])
    cfg.full_hold["release_s"] = 0.0
    with pytest.raises(ValueError, match="Full Holding"):
        cfg.validate()


def test_fk_matches_urdf():
    q = torch.randn(5, 12, generator=torch.Generator().manual_seed(22))
    for i, name in enumerate(("fl", "fr", "hl", "hr")):
        leg = LegKinematics(name)
        expected = [leg.forward(row[3 * i : 3 * i + 3].numpy())[0] for row in q]
        torch.testing.assert_close(wheel_x(q)[:, i], torch.tensor(expected).float(), atol=1e-6, rtol=0.0)


def test_signal_window_shape_guard_and_release():
    p = S10Stage1DriveV21EnvCfg().full_hold
    q = torch.zeros(6, 12)
    q[1, 1] = -0.8
    active = torch.ones(6, dtype=torch.bool)
    w = torch.zeros(6, 4)
    h = FullHolding(w, 0.02, p)
    applied = torch.zeros_like(q)
    gyro = torch.zeros(6, 3)

    def tick():
        h.advance(
            active, active, q, applied, gyro=gyro, leg_velocity=torch.zeros_like(q), roll_pitch=gyro[:, :2], wheels=w
        )

    for i in range(49):
        applied[2, 1] = 0.02 if i == 24 else 0.0
        h.mean_target[3, 0] = 0.02 if i == 24 else 0.0
        w[4, 0] = 0.05 if i == 24 else 0.0
        tick()
        assert not h.active.any()
    h.reset([5])
    tick()
    assert h.active.tolist() == [True, False, False, False, False, False]
    tick()
    assert h.active.tolist() == [True, False, True, True, True, False]
    assert h.ready_motion[1] and not h.active[1]
    w[0, 0] = 0.16
    q[2, 1] = 0.10
    for _ in range(4):
        tick()
        assert h.active[0] and h.active[2]
    tick()
    assert h.released.tolist() == [True, False, True, False, False, False]
    assert h.active[3] and not h.active[0]
    active[3] = False
    tick()
    assert not h.active[3] and not h.released[3]


def motor(cfg, names, count, delay=0, ids=slice(None)):
    mcfg = deepcopy(cfg.scene.robot.actuators["joint"])
    mcfg.min_delay = mcfg.max_delay = delay
    result = mcfg.class_type(mcfg, joint_names=names, joint_ids=ids, num_envs=count, device="cpu")
    result.reset(None)
    return result


def motor_step(motor, target):
    z = torch.zeros_like(target)
    controls = ArticulationActions(joint_positions=target.clone(), joint_velocities=z.clone(), joint_efforts=z.clone())
    return motor.compute(controls, z, z).joint_efforts.clone()


@pytest.mark.parametrize("delay", [0, 1, 5])
def test_delay_freeze_prevents_stale_target_and_preserves_torque(delay):
    cfg = S10Stage1DriveV21EnvCfg()
    m = motor(cfg, list(cfg.leg_joint_names), 2, delay)
    assert isinstance(m, HoldingLegActuator)
    for i in range(8):
        effort = motor_step(m, torch.full((2, 12), 0.01 * i))
    old = m.applied_target.clone()
    torch.testing.assert_close(old, torch.full_like(old, 0.01 * (7 - delay)))
    m.frozen[0] = True
    for _ in range(8):
        inputs = torch.full_like(old, 0.15)
        inputs[0] = old[0]
        now = motor_step(m, inputs)
        torch.testing.assert_close(now[0], effort[0])
        torch.testing.assert_close(m.applied_target[0], old[0])
    assert (m.applied_target[1] == 0.15).all()
    m.reset(torch.tensor([1]))
    assert m.frozen[0] and not m.frozen[1] and not m.applied_target[1].any()
    m.frozen[0] = False
    for _ in range(delay + 1):
        motor_step(m, torch.full_like(old, 0.17))
    torch.testing.assert_close(m.applied_target, torch.full_like(old, 0.17))


def control_fixture(count=4):
    cfg, agent = training_config()
    env, term, wheel = fixture(count=count, cfg=cfg)
    robot = env.scene["robot"]
    names = list(reversed(cfg.leg_joint_names))
    robot.actuators["joint"] = motor(cfg, names, count, ids=torch.tensor(term.leg_ids[::-1]))
    find = robot.find_joints

    class JointIds(list):
        @property
        def torch(self):
            return torch.tensor(self, dtype=torch.long)

    def find_proxy(patterns, **kwargs):
        ids, names = find(patterns, **kwargs)
        return (JointIds(ids) if kwargs.get("as_proxy") else ids), names

    robot.find_joints = find_proxy
    leg = env.cfg.actions.joint_pos.class_type(env.cfg.actions.joint_pos, env)
    env.action_manager.get_term = {"joint_pos": leg, "wheel": wheel}.__getitem__
    env.action_manager.prev_action = env.action_manager.action.clone()
    term.disturbance_kind.zero_()
    term.preparing.zero_()
    return env, term, leg, wheel, agent


def test_end_to_end_latch_and_ownership():
    env, term, leg, wheel, _ = control_fixture()
    target = torch.linspace(0.01, 0.08, 12).expand(4, -1).clone()
    data = term.robot.data
    term.controller.state.fill_(term.controller.HOLDING)
    term.controller.hold.fill_(0.08)
    ref = term.controller.hold.clone()
    for _ in range(50):
        leg.process_actions(target)
        motor_step(leg.motor, leg.processed_actions.flip(1))
        term._update_command()
    h = term.full_hold
    assert h.active.all()
    torch.testing.assert_close(h.target, leg.processed_actions)
    assert not torch.allclose(h.target, data.joint_pos.torch[:, term.leg_ids])
    leg.process_actions(torch.randn(4, 12))
    wheel.process_actions(torch.randn(4, 4))
    torch.testing.assert_close(leg.raw_actions, target)
    torch.testing.assert_close(leg.processed_actions, h.target)
    assert not wheel.raw_actions.any()
    torch.testing.assert_close(term.controller.hold, ref)
    torch.testing.assert_close(env.cfg.observations.policy.actions.func(env)[:, :12], target)
    term.requested[1, 0] = 0.8
    data.joint_pos.torch[2, term.wheel_joint_ids] = 0.7
    data.joint_pos.torch[3, term.leg_ids[0]] += 0.07
    for _ in range(5):
        term._update_command()
    assert term.controller.state.tolist() == [2, 0, 3, 2]
    assert h.active.tolist() == [True, False, False, False]
    torch.testing.assert_close(term.controller.hold[3], ref[3])
    leg.process_actions(torch.ones_like(target))
    wheel.process_actions(torch.ones(4, 4))
    assert leg.held.tolist() == [True, False, False, False]
    assert wheel.held.tolist() == [True, False, False, True]
    term.reset(torch.tensor([0]))
    assert not h.active.any() and not h.target[0].any()


def cpu_runner():
    env, term, leg, wheel, agent = control_fixture()
    manager = ObservationManager(env.cfg.observations, env)
    obs = TensorDict(manager.compute(update_history=True), batch_size=[4])
    assert obs["policy"].shape == (4, 320)
    reflection = SensorReflection(env.cfg, "cpu")
    sample = torch.randn(4, 320)
    torch.testing.assert_close(reflection.policy(reflection.policy(sample)), sample)
    torch.testing.assert_close(reflection.policy(sample)[:, 59::64], sample[:, 59::64])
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
    return create_training_runner(wrapped, agent), obs, term, leg, wheel


def test_active_ppo_critic_full_gae_and_checkpoint(tmp_path):
    runner, obs, term, leg, wheel = cpu_runner()
    alg = runner.alg
    term.controller.state[:] = torch.tensor([2, 2, 3, 1])
    term.full_hold.age.fill_(50)
    term.stop[:] = True
    with torch.inference_mode():
        for i in range(2):
            term.preparing[:] = torch.tensor([False, False, False, i == 0])
            term.full_hold.active[:] = torch.tensor([True, i == 1, False, False])
            actions = alg.act(obs)
            scale = alg.transition.observations[NOISE_SCALE_KEY]
            assert not scale[0].any() and not scale[1, 12:].any()
            assert (scale[1, :12] == (0.05 if not i else 0.0)).all()
            assert not actions[0].any()
            leg.process_actions(actions[:, :12])
            wheel.process_actions(actions[:, 12:])
            torch.testing.assert_close(
                term.full_hold.mean_target[2],
                alg.transition.distribution_params[0][2, :12] * leg._scale[2] + leg._offset[2],
            )
            alg.process_env_step(obs, torch.tensor([1.0, 2.0, 3.0, 4.0]), torch.zeros(4, dtype=torch.long), {})
        alg.compute_returns(obs)
        assert not alg.storage.dones[:, 1].any()
        assert alg.storage.dones[0, 3]
        s = alg.storage
        # Reward paid after handover contributes to the previous actor transition.
        torch.testing.assert_close(
            s.returns[0, 1], 2 + alg.gamma * (s.values[1, 1] + alg.lam * (s.returns[1, 1] - s.values[1, 1]))
        )
    losses = alg.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in losses.values())
    stats = alg.update_stats
    assert stats["actor_rows"] == 4 and stats["critic_rows"] == 7 and stats["full_rows"] == 3
    assert stats["Holding/mirror_samples"] == 1 and stats["Holding/wheel_std"] == 0
    assert max(stats[k] for k in stats if k.endswith("/kl")) < 1e-4
    assert stats["Holding/leg_std"] > 0
    path = tmp_path / "fake.pt"
    runner.save(path)
    restored, *_ = cpu_runner()
    restored.load(path)
    assert restored.alg.optimizer.param_groups[0]["lr"] == alg.optimizer.param_groups[0]["lr"]
    assert restored.current_learning_iteration == runner.current_learning_iteration + 1
    restored.env.unwrapped.cfg.settling_training["noise_floor"] *= 0.5
    with pytest.raises(ValueError, match="training mix"):
        restored.load(path)


def test_full_only_critic_update_leaves_actor_and_lr_intact():
    runner, obs, term, _, _ = cpu_runner()
    alg = runner.alg
    old_lr = alg.learning_rate
    term.controller.state.fill_(2)
    term.full_hold.active.fill_(True)
    old_actor = deepcopy(alg.actor.state_dict())
    old_critic = deepcopy(alg.critic.state_dict())
    with torch.inference_mode():
        for _ in range(2):
            assert not alg.act(obs).any()
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.long), {})
        alg.compute_returns(obs)
    losses = alg.update()
    assert losses["surrogate"] == losses["entropy"] == losses["symmetry"] == 0
    assert alg.update_stats["critic_rows"] == 8 and alg.update_stats["actor_rows"] == 0
    assert old_lr == alg.learning_rate
    assert all(torch.equal(value, old_actor[key]) for key, value in alg.actor.state_dict().items())
    assert any(not torch.equal(value, old_critic[key]) for key, value in alg.critic.state_dict().items())


def test_costs_and_progress():
    from s10_locomotion.experiment_reports import _v19_progress
    from s10_locomotion.sensor_diagnostics import control_snapshot
    from s10_locomotion.sensor_measurements import sample_snapshot

    env, term, leg, wheel, _ = control_fixture()
    cfg = env.cfg
    data = term.robot.data
    term.controller.state[:] = torch.tensor([0, 2, 2, 3])
    term.stop[:] = torch.tensor([False, True, True, True])
    term.command[0, 2] = 1.0
    term.full_hold.active[2] = True
    term.full_hold.age.fill_(50)
    data.root_lin_vel_w.torch[:, 0] = 0.03

    def cost(name):
        r = getattr(cfg.rewards, name)
        return r.func(env, **r.params)

    torch.testing.assert_close(cost("hold_drift"), torch.tensor([0.0, 0.5, 0.5, 0.0]))
    term.full_hold.age.zero_()
    torch.testing.assert_close(cost("hold_drift"), torch.tensor([0.0, 0.0, 0.5, 0.0]))
    assert not cost("turn_geometry").any()
    data.joint_pos.torch[:, term.leg_ids[1]] -= 1.0
    assert (cost("turn_geometry")[:3] > 1).all() and cost("turn_geometry")[3] == 0.0
    assert cost("posture")[2] == 0 and cost("posture")[1] > 0.0
    assert not cost("hold_leg_motion").any()
    leg.process_actions(torch.ones(4, 12))
    wheel.process_actions(torch.ones(4, 4))
    env.action_manager.action.fill_(1.0)
    torch.testing.assert_close(cost("action_rate_l2"), torch.tensor([16.0, 12.0, 0.0, 16.0]))
    term.coverage.start(1000)
    term.coverage.sample(term, sample_snapshot(term), torch.ones(4, dtype=torch.bool))
    assert control_snapshot(env)["diagnostic_full_holding"].tolist() == [False, False, True, False]
    assert "V21 다리 PD 인계" in "\n".join(term.coverage.report())
    events = term.coverage.iteration_events()
    assert events["full_seconds"] == pytest.approx(0.02)
    assert events["holding_seconds"] == pytest.approx(0.04)
    assert "바퀴와 다리" in "\n".join(_v19_progress({f"V21/Events/{k}": [(1, v, 0)] for k, v in events.items()}))


def test_fixed_evaluation_splits_holding_and_preserves_original_suites(tmp_path):
    import numpy as np
    from test_stop_recovery_evaluation import analyze, arrays

    from s10_locomotion.stop_recovery_analysis import write_report
    from s10_locomotion.stop_recovery_cases import suite_profiles

    assert "initial_stop_600" not in suite_profiles("extended")
    assert make_cases(["up15"], ["initial_stop_600"], 1)[0]["duration_s"] == 600.0
    rows = arrays(100)
    full = np.zeros((100, 1), dtype=bool)
    full[10:30] = True
    full[40:50] = True
    rows["mode"][50:60] = 3
    rows.update(
        diagnostic_full_holding=full,
        diagnostic_full_span_m=np.full((100, 1), 0.31),
        diagnostic_wheel_since_full_rad=np.zeros((100, 1, 4)),
        diagnostic_slip_approx=np.full((100, 1, 4), 0.02),
    )
    result = analyze(rows)
    s = result["summary"]
    assert s["full_entries"] == 2 and s["full_entered_segments"] == 1
    assert s["full_holding_s"] == 3 and s["wheel_only_s"] == 6
    assert s["full_to_adjust"] == 1 and s["full_to_recovery"] == 1
    assert result["stop_segments"][0]["first_full_latency_s"] == 1
    write_report(tmp_path, [result], {"protocol": "test", "protocol_sha256": "synthetic"})
    assert "V21" in (tmp_path / "report.md").read_text()
    assert len((tmp_path / "fullholding_intervals.csv").read_text().splitlines()) == 3


def test_target_noise_filter_and_prompt_release():
    # Sensor values held constant. Isolate how often the target range *alone*
    # excludes a stationary mean with the late-V20 mean leg std and V21 scale.
    count = 128
    env, term, leg, _, _ = control_fixture(count)
    h = term.full_hold
    term.controller.state.fill_(2)
    generator = torch.Generator().manual_seed(21)
    raw, filtered = [], []
    h.age.zero_()
    for _ in range(64):
        h.policy_mean = torch.zeros(count, 12)
        action = torch.randn(count, 12, generator=generator) * (0.178 * 0.05)
        leg.process_actions(action)
        raw.append(action * leg._scale)
        filtered.append(leg.processed_actions.clone())
        h.age += 1

    def passing(values):
        data = torch.stack(values[-h.window :])
        delta = (data.amax(0) - data.amin(0)).amax(1)
        return int((delta <= h.p["target_range"]).sum())

    before, after = passing(raw), passing(filtered)
    print(f"Stationary synthetic target windows meeting bounds, raw={before}/{count}, filtered={after}/{count}")
    assert before < count // 2 and after > 0.95 * count
    torch.testing.assert_close(h.mean_target, leg._offset)
    term.controller.state.fill_(3)
    leg.process_actions(torch.ones(count, 12))
    torch.testing.assert_close(leg.processed_actions, leg._offset + leg._scale)


def test_push_schedule_and_partial_reset_do_not_force_full_holding():
    from test_stage1 import tensor_view

    env, term, leg, _, _ = control_fixture()
    term.robot.data.root_vel_w = tensor_view(torch.zeros(4, 6))
    writes = []
    term.robot.write_root_velocity_to_sim_index = lambda root_velocity, env_ids: writes.extend(env_ids.tolist())
    term.time_left.fill_(6.0)
    term.controller.state.fill_(2)
    term.late_push[:] = torch.tensor([False, True, True, True])
    term.disturbance_kind.fill_(1)
    term.full_hold.active[:] = torch.tensor([False, True, False, False])
    term.diagnostics.hold_age.fill_(1.1)
    term._apply_disturbance()
    assert writes == [0]
    for _ in range(21):
        term._apply_disturbance()
    assert writes == [0, 1]
    term.diagnostics.hold_age[2] = 3.6
    term._apply_disturbance()
    assert writes == [0, 1, 2] and not term.full_hold.active[2]
    term.reset(torch.tensor([3]))
    assert term.full_hold.active[1] and term.full_push_age[3] == 0
    leg.process_actions(torch.randn(4, 12))
    assert leg.held[1]


def test_ppo_non_divisible_batch_and_controlled_sample_counts():
    runner, obs, term, _, _ = cpu_runner()
    alg = runner.alg
    alg.num_mini_batches = 3
    alg.num_learning_epochs = 2
    term.controller.state.fill_(2)
    term.stop.fill_(True)
    with torch.inference_mode():
        for i in range(2):
            term.preparing[:] = torch.tensor([False, False, False, i == 0])
            term.full_hold.active[:] = torch.tensor([True, False, False, False])
            alg.act(obs)
            alg.process_env_step(obs, torch.arange(4, dtype=torch.float32), torch.zeros(4, dtype=torch.long), {})
        alg.compute_returns(obs)
    losses = alg.update()
    assert all(torch.isfinite(torch.tensor(x)) for x in losses.values())
    assert alg.update_stats["Holding/mirror_samples"] == 10
    assert alg.update_stats["critic_rows"] == 7 and alg.update_stats["actor_rows"] == 5
    assert alg.update_stats["lr_last"] == alg.learning_rate
    assert len(alg._step_rates) == 6
