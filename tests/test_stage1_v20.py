"""V20 Drive contracts on synthetic CPU data. No physics or trained policy required."""

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from test_stage1_v17 import fixture

from isaaclab.managers import ObservationManager
from isaaclab.utils.math import quat_apply

from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.baseline_runner import (
    NOISE_SCALE_KEY,
    PHASE_KEY,
    control_contract,
    training_profile,
    validate_contract,
)
from s10_locomotion.experiment_reports import _stop_progress, _v19_progress
from s10_locomotion.sensor_measurements import boundary_snapshot
from s10_locomotion.sensor_symmetry import POLICY_TERMS, SensorMirrorLoss, SensorReflection
from s10_locomotion.stop_recovery_evaluation import sampled_noise
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v19 import S10Stage1DriveV19EnvCfg
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v20 import S10Stage1DriveV20EnvCfg
from s10_locomotion.training import create_playback_runner, create_training_runner, v19_training_args

pytestmark = pytest.mark.unit
TASK = "Research-S10-Stage1V20-Drive"


def training_config(*options):
    args = v19_training_args(["--task", TASK, *options])
    return resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=tuple(args[2:]))


def test_v20_isolated_task_and_unchanged_stop_contract():
    prev, _ = resolve_task_config(
        TASK.replace("V20", "V19"),
        "rsl_rl_cfg_entry_point",
        overrides=("env.balanced_training=true", "env.deceleration_noise_scale=0.05"),
    )
    prev.validate()
    cfg, agent = training_config()
    cfg.validate()
    assert cfg.stage1_revision == 20
    assert agent.experiment_name == "s10_stage1_drive_v20" and agent.max_iterations == 5000
    assert agent.algorithm.symmetry_cfg is None and agent.algorithm.schedule == "adaptive"
    assert cfg.balanced_training and cfg.deceleration_noise_scale == 0.05
    assert cfg.scenario_fractions == prev.scenario_fractions
    assert cfg.mirror_loss_coeff == 0.01
    assert cfg.rewards.turning_support.weight == -0.35 and cfg.rewards.turn_geometry.weight == -0.20
    assert prev.rewards.turning_support.weight == -0.25
    assert not hasattr(S10Stage1DriveV19EnvCfg().rewards, "turn_geometry")
    old, new = control_contract(prev), control_contract(cfg)
    for key in old.keys() - {"revision", "rewards"}:
        assert old[key] == new[key], key
    for key in old["rewards"].keys() - {"turning_support"}:
        assert old["rewards"][key] == new["rewards"][key], key
    with pytest.raises(ValueError):
        validate_contract(cfg, old)
    with pytest.raises(ValueError):
        v19_training_args(["--task", TASK, "agent.initial_v19_checkpoint=old.pt"])
    with pytest.raises(ValueError):
        v19_training_args(["--task", TASK, "env.balanced_training=false"])


def test_real_history_layout_and_reflection_for_every_frame():
    env, term, _ = fixture(cfg=S10Stage1DriveV20EnvCfg())
    env.cfg.observations.policy.enable_corruption = False
    obs = ObservationManager(env.cfg.observations, env)
    assert tuple(obs.active_terms["policy"]) == POLICY_TERMS
    mirror = SensorReflection(env.cfg, "cpu")
    for t in range(5):
        term.command[:] = torch.tensor([1.0 + t, 0.0, 0.25])
        env.action_manager.action[:] = torch.arange(16.0) + 20 * t
        history = obs.compute(update_history=True)["policy"]
    assert history.shape == (4, 315)
    reflected = mirror.policy(history)
    torch.testing.assert_close(mirror.policy(reflected), history)
    before, after = history.reshape(4, 5, 63), reflected.reshape(4, 5, 63)
    assert before[0, :, 6].unique().numel() == 5
    torch.testing.assert_close(after[:, :, 6], before[:, :, 6])
    torch.testing.assert_close(after[:, :, 8], -before[:, :, 8])
    torch.testing.assert_close(after[:, :, 41], -before[:, :, 44])
    x = torch.arange(1, 316, dtype=torch.float).view(1, -1)
    y = mirror.policy(x)
    torch.testing.assert_close(mirror.policy(y), x)
    for a, b in zip(x.view(5, 63), y.view(5, 63), strict=True):
        torch.testing.assert_close(b[:9], a[:9] * torch.tensor([-1, 1, -1, 1, -1, 1, 1, -1, -1]))
        for offset in (9, 25, 41):
            assert b[offset : offset + 16].tolist() == [
                -a[offset + 3],
                a[offset + 4],
                a[offset + 5],
                -a[offset],
                a[offset + 1],
                a[offset + 2],
                -a[offset + 9],
                a[offset + 10],
                a[offset + 11],
                -a[offset + 6],
                a[offset + 7],
                a[offset + 8],
                a[offset + 13],
                a[offset + 12],
                a[offset + 15],
                a[offset + 14],
            ]
        torch.testing.assert_close(b[57:], a[[57, 58, 60, 59, 62, 61]])
    env.cfg.actions.wheel.joint_names.reverse()
    with pytest.raises(ValueError, match="order"):
        SensorReflection(env.cfg, "cpu")


def test_mirror_loss_never_augments_ppo_or_updates_holding_wheels():
    hook = SensorMirrorLoss(S10Stage1DriveV20EnvCfg(), "cpu")
    scale = torch.ones(4, 16)
    scale[2, 12:] = 0.0
    obs = TensorDict(
        {
            "policy": torch.randn(4, 315),
            "critic": torch.randn(4, 70),
            NOISE_SCALE_KEY: scale,
            PHASE_KEY: torch.arange(4).view(-1, 1),
        },
        batch_size=[4],
    )
    original = obs.clone()
    batch = SimpleNamespace(observations=obs)
    teacher = torch.zeros(4, 16, requires_grad=True)
    student = torch.ones(4, 16, requires_grad=True)
    with torch.no_grad():
        student[2, 12:] = 10000.0

    class Actor:
        output_distribution_params = (teacher, scale)

        def __call__(self, mirrored, stochastic_output):
            assert not stochastic_output
            torch.testing.assert_close(mirrored["policy"], hook.reflection.policy(original["policy"]))
            return student

    hook.augment_batch(batch, 4)
    loss = hook.compute_loss(Actor(), batch, 4)
    assert loss.item() == pytest.approx(1.0)
    loss.backward()
    assert teacher.grad is None
    assert student.grad[2, 12:].eq(0).all()
    assert student.grad[:, :12].gt(0).all() and student.grad[[0, 1, 3], 12:].gt(0).all()
    for key in tuple(obs.keys()):
        torch.testing.assert_close(obs[key], original[key])


def test_geometry_uses_body_frame_soft_bounds_and_yaw_ramp():
    env, term, _ = fixture(cfg=S10Stage1DriveV20EnvCfg(), count=7)
    data = term.robot.data
    term.command[:, 2] = torch.tensor([0.0, 0.2, 0.3, -0.3, 0.4, 0.5, 0.3])
    term.stop[:] = torch.tensor([False, False, False, False, True, False, False])
    local = torch.zeros(7, 4, 3)
    local[:, :, 0] = torch.tensor([0.13, 0.13, -0.13, -0.13])
    local[:, :, 2] = torch.tensor([0.0, 0.05, -0.05, 0.1])
    local[5, :, 0] = torch.tensor([0.23, 0.23, -0.23, -0.23])
    local[6, :, 0] = torch.tensor([0.41, 0.23, -0.23, -0.23])
    data.root_quat_w.torch[:] = torch.tensor([0.5, 0.5, 0.5, 0.5])
    q = data.root_quat_w.torch.repeat_interleave(4, dim=0)
    data.body_pos_w.torch[:] = quat_apply(q, local.reshape(-1, 3)).view_as(local) + data.root_pos_w.torch[:, None, :]
    reward = env.cfg.rewards.turn_geometry
    cost = reward.func(env, **reward.params)
    torch.testing.assert_close(cost, torch.tensor([0, 0.125, 0.25, 0.25, 0, 0, 0.125]))


def test_real_ppo_hook_respects_preparation_and_resume(tmp_path):
    cfg, agent = training_config()
    env, term, _ = fixture(count=4, cfg=cfg)
    manager = ObservationManager(cfg.observations, env)
    obs = TensorDict(manager.compute(update_history=True), batch_size=[4])
    agent = handle_deprecated_rsl_rl_cfg(agent, "5.5.1")
    agent.device = "cpu"
    agent.num_steps_per_env = 2
    agent.algorithm.num_learning_epochs = agent.algorithm.num_mini_batches = 1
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
    alg = runner.alg
    assert isinstance(alg.symmetry, SensorMirrorLoss)
    assert not alg.symmetry.use_data_augmentation
    assert alg.symmetry.mirror_loss_coeff == 0.01
    term.controller.state[:] = torch.arange(4)
    term.stop[:] = torch.tensor([False, True, True, True])
    with torch.inference_mode():
        for i in range(2):
            term.preparing[:] = torch.tensor([False, False, False, i == 0])
            alg.act(obs)
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.long), {})
        alg.compute_returns(obs)
    losses = alg.update()
    stats = alg.update_stats
    assert stats["Holding/wheel_std"] == 0
    assert stats["Recovery/mirror_samples"] == 1
    assert stats["Holding/mirror_samples"] == 2
    assert sum(v for k, v in stats.items() if k.endswith("/mirror_samples")) == 7
    assert losses["symmetry"] == pytest.approx(
        sum(
            stats[state + "/mirror_mse"] * stats[state + "/mirror_samples"]
            for state in ("Moving", "Deceleration", "Holding", "Recovery")
        )
        / 7
    )
    assert max(stats[k] for k in stats if k.endswith("/kl")) < 1e-4
    runner.current_learning_iteration = 12
    path = str(tmp_path / "model_12.pt")
    runner.save(path)
    saved = torch.load(path, weights_only=False, map_location="cpu")
    assert saved["infos"]["s10_v20_profile"] == training_profile(cfg)
    assert "s10_v19_profile" not in saved["infos"]
    assert sampled_noise(S10Stage1DriveV20EnvCfg(), saved["infos"]) == (0.05, 0.05)
    resumed = create_training_runner(wrapped, agent)
    resumed.load(path)
    assert resumed.alg.learning_rate == alg.learning_rate
    assert resumed.alg.optimizer.state and resumed.current_learning_iteration == 13
    play = create_playback_runner(wrapped, agent)
    play.load(path)
    cfg.mirror_loss_coeff = 0.0
    unregularized = create_training_runner(wrapped, agent)
    assert unregularized.alg.symmetry is None
    with pytest.raises(ValueError, match="training mix"):
        unregularized.load(path)


def test_direction_metrics_and_stop_origin_do_not_double_count_reentry():
    env, term, _ = fixture(cfg=S10Stage1DriveV20EnvCfg(), count=5)
    term.preparing.zero_()
    term.disturbance_kind.zero_()
    data = term.robot.data
    data.body_pos_w.torch[:, :, :2] = term.gait.nominal
    data.body_pos_w.torch[0, 0, 0] -= 0.15
    term.requested[:] = torch.tensor([[0, 0, 0.4], [0, 0, -0.4], [1, 0, 0.5], [-1, 0, -0.5], [0, 0, 0.5]])
    term._update_command()
    env.episode_length_buf.fill_(1)
    env.episode_length_buf[-1] = 0
    term._update_metrics()
    m = term.diagnostics
    snapshot = boundary_snapshot(term)
    snapshot["stop"] = torch.ones(5, dtype=torch.bool)
    causes = torch.zeros(5, 4, dtype=torch.bool)
    origin = torch.tensor([4, 5, 6, 7, 0])
    prior = torch.zeros(5, dtype=torch.long)
    for state in (1, 2, 3, 2):
        if state == 2 and prior[0] == 1:
            m.stop_age[:] = torch.arange(1, 6)
        if state == 3:
            m.hold_age[:] = torch.tensor([0.25, 0.50, 0.51, 0.75, 0.5])
        snapshot["mode"] = torch.full_like(prior, state)
        m.transition(snapshot, prior, causes, origin=origin)
        prior = snapshot["mode"]
    values = m.reduce(m.sums.sum(0), m.counts.sum(0), m.peaks.amax(0))
    left = "Posture/ByCommand/PureYawLeft/"
    assert values[left + "outside_fraction"] == 1
    assert values["Samples/" + left + "outside_fraction"] == 1
    assert values[left + "front_skew_m"] == pytest.approx(0.15)
    assert values[left + "yaw_rmse_radps"] == pytest.approx(0.4)
    assert values["Posture/ByCommand/PureYawRight/outside_fraction"] == 0
    for i, name in enumerate(("YawLeft", "YawRight", "CombinedLeft", "CombinedRight")):
        prefix = f"Stop/Training/Origin/{name}/"
        for event in ("stops", "first_entries", "recoveries", "returns"):
            assert values[prefix + event] == 1
        assert values[prefix + "early_recoveries"] == int(i < 2)
        assert values[prefix + "first_latency_s"] == i + 1


def test_v20_summary_weights_samples_and_preserves_missing_values():
    def series(*values):
        return [(i, v, 0.0) for i, v in enumerate(values)]

    raw = {
        "V20/Events/recovery": series(1, 0),
        "V20/PPO/Moving/mirror_mse": series(1.0, 0.0),
        "V20/PPO/Moving/mirror_samples": series(1, 3),
    }
    lines = "\n".join(_v19_progress(raw))
    assert "V20 실제" in lines and "V19" not in lines
    assert "0.25 | 미관측 | 미관측 | 미관측" in lines
    base = "Metrics/base_velocity/"
    left = "Posture/ByCommand/PureYawLeft/"
    raw[base + "Exposure/stop_seconds"] = series(1.0)
    for key, vals in (("outside_fraction", (1, 0)), ("yaw_rmse_radps", (2.0, 0.0))):
        raw[base + left + key] = series(*vals)
        raw[base + "Samples/" + left + key] = series(1, 3)
    lines = "\n".join(_stop_progress(raw, 1))
    assert "제자리 좌" in lines and "25.0 | 미관측 | 1.000" in lines


def test_v20_keyboard_and_fixed_map_share_the_control_contract():
    from s10_locomotion.playback import configure_keyboard
    from s10_locomotion.playback_terrain import configure_compact_terrain
    from s10_locomotion.stop_recovery_cases import make_cases
    from s10_locomotion.stop_recovery_evaluation import configure_evaluation

    training, _ = training_config()
    training.validate()
    contract = control_contract(training)
    for keyboard in (True, False):
        cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=())
        cfg.validate()
        if keyboard:
            configure_keyboard(cfg)
            configure_compact_terrain(cfg)
        else:
            configure_evaluation(cfg, make_cases(["flat"], ["initial_stop"], repeats=1), seed=42)
        assert not cfg.commands.base_velocity.class_type.stop_training
        validate_contract(cfg, contract)


def test_background_launcher_command_and_exit_status_with_stubs(tmp_path):
    import os
    import shutil
    import subprocess
    from pathlib import Path

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "train_stage1_v20.sh"
    shutil.copy2(Path(__file__).resolve().parents[1] / "scripts" / script.name, script)
    # Only these stubs may execute. There is no train.py in this sandbox.
    screen = tmp_path / "screen"
    screen.write_text("""#!/bin/bash
if [[ $1 == -ls ]]; then
    if [[ -n $BUSY ]]; then echo ' 123.s10_v20_drive (Detached)'; fi
    exit 0
fi
[[ $1 == -dmS && $2 == s10_v20_drive ]] || exit 88
shift 2
exec "$@"
""")
    uv = tmp_path / "uv"
    uv.write_text("""#!/bin/bash
[[ ! -v PYTHONPATH && $PYTHONUNBUFFERED == 1 ]] || exit 99
echo "$@"
exit "${STUB_RESULT:-0}"
""")
    for stub in (uv, screen):
        stub.chmod(0o700)
    log = tmp_path / "logs/s10_stage1_drive_v20.log"
    env = {"PATH": str(tmp_path) + os.pathsep + "/usr/bin:/bin", "PYTHONPATH": "bad"}
    subprocess.run(["bash", script], env=env, check=True)
    text = log.read_text()
    assert "run --locked python -u scripts/train.py" in text
    assert "--task " + TASK in text and "--num_envs 4096 --max_iterations 5000" in text
    assert "--checkpoint" not in text and "exit=0" in text
    assert subprocess.run(["bash", script, "0"], env=env).returncode == 2
    assert subprocess.run(["bash", script, "7000"], env={**env, "BUSY": "1"}).returncode == 1
    assert log.read_text() == text
    result = subprocess.run(["bash", script, "7000"], env={**env, "STUB_RESULT": "7"})
    assert result.returncode == 7
    assert log.read_text().startswith(text)
    assert "--max_iterations 7000" in log.read_text() and "exit=7" in log.read_text()


def test_reward_manager_binds_turn_costs_and_honors_stop():
    from isaaclab.managers import RewardManager

    env, term, _ = fixture(cfg=S10Stage1DriveV20EnvCfg(), count=3)
    term.command[:] = torch.tensor([[0, 0, 0.4], [0, 0, 0.4], [0.5, 0, 0]])
    term.stop[:] = torch.tensor([False, True, False])
    term.robot.data.body_pos_w.torch[:, :, 0] = torch.tensor([0.13, 0.13, -0.13, -0.13])
    env.scene["contact_forces"].data.net_forces_w_history.torch.zero_()
    names = ("turning_support", "turn_geometry")
    manager = RewardManager({k: getattr(env.cfg.rewards, k) for k in names}, env)
    total = manager.compute(env.step_dt)
    torch.testing.assert_close(total, torch.tensor([-0.35 - 0.20 * 0.25, 0, 0]) * env.step_dt)


def test_coverage_and_ppo_are_labeled_with_the_current_task():
    from test_sensor_metrics import RecordingLogger

    from s10_locomotion.sensor_metrics import SensorMetricsLogger

    cfg, _ = training_config()
    env, term, _ = fixture(count=2, cfg=cfg)
    env.common_step_counter = 0
    term.coverage.start(10)
    logger = SensorMetricsLogger(RecordingLogger(), term.diagnostics)
    logger.ppo = SimpleNamespace(update_stats={"Moving/mirror_mse": 0.01})
    logger.coverage = term.coverage
    logger.log(it=0)
    events = {key: value for key, value, _ in logger.wrapped.rows}
    assert events["V20/PPO/Moving/mirror_mse"] == 0.01
    assert events["V20/Events/recovery"] == 0
    assert not any(k.startswith("V19/") for k in events)
    assert "V20 지지면별 학습 경험" in "\n".join(term.coverage.report())
