"""V17 CPU/synthetic contracts; never starts physics or loads an existing policy."""

import copy
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict
from test_stage1 import fake_env, tensor_view

from isaaclab.managers import ObservationManager

from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.baseline_runner import control_contract, validate_contract
from s10_locomotion.playback import SensorControlKeyboardCommand, configure_keyboard
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v17 import (
    S10Stage1DriveV17EnvCfg,
    S10Stage1WalkV17EnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.gait_scheduler import constrained_gait
from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import (
    distance_terrain_levels,
    wheel_mapping,
    wheel_reference_error,
)
from s10_locomotion.training import create_playback_runner, create_training_runner
from s10_locomotion.wheel_control import WheelReferenceController

pytestmark = pytest.mark.unit


def fixture(walking=False, count=4, variant="C", cfg=None):
    env, _ = fake_env(walking, count=count)
    if cfg is None:
        cfg = S10Stage1WalkV17EnvCfg() if walking else S10Stage1DriveV17EnvCfg()
    env.cfg = cfg
    env.cfg.controller_variant = variant
    env.cfg.validate()
    env.max_episode_length = 1000
    env.max_episode_length_s = 20
    env.sim.is_playing = lambda: True
    robot = env.scene["robot"]
    robot.joint_names = [
        f"{leg}_{joint}_joint" for leg in ("fl", "fr", "hl", "hr") for joint in ("hipx", "hipy", "knee", "wheel")
    ]
    robot.num_joints = 16
    robot.body_names = [f"{leg}_wheel" for leg in ("fl", "fr", "hl", "hr")]
    robot.data.default_joint_vel = tensor_view(torch.zeros(count, 16))
    wheel = SimpleNamespace(
        stiffness=torch.full((count, 4), 10.0),
        random_stiffness=torch.full((count, 4), 10.0),
        random_damping=torch.full((count, 4), 0.25),
        computed_effort=torch.zeros(count, 4),
        applied_effort=torch.zeros(count, 4),
    )
    robot.actuators = {"wheel": wheel}
    robot.set_joint_position_target = lambda value, **_: setattr(robot, "position_target", value.clone())
    robot.set_joint_velocity_target = lambda value, **_: setattr(robot, "velocity_target", value.clone())
    terrain = env.scene.terrain
    terrain.cfg = env.cfg.scene.terrain
    terrain.terrain_types = torch.zeros(count, dtype=torch.long)
    terrain.terrain_origins = torch.zeros(10, 20, 3)
    terrain.env_origins = env.scene.env_origins
    env.scene["height_scanner"].data.pos_w = tensor_view(torch.zeros(count, 3))
    env.scene.sensors["height_scanner"] = env.scene["height_scanner"]
    term = env.cfg.commands.base_velocity.class_type(env.cfg.commands.base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: term, get_command=lambda _: term.command)
    term.reset()
    term.requested.zero_()
    term._update_command()
    action = env.cfg.actions.wheel.class_type(env.cfg.actions.wheel, env)
    env.action_manager.active_terms = ["joint_pos", "wheel"]
    env.action_manager.action_term_dim = [12, 4]
    env.action_manager.get_term = lambda _: action
    return env, term, action


def inputs(controller, stop=True, settled=True):
    q = controller.reference.clone()
    return dict(
        stop=torch.full_like(controller.holding, stop),
        gait_settled=torch.full_like(controller.holding, settled),
        q=q,
        wheel_velocity=torch.zeros_like(q),
        leg_velocity=q.new_zeros(len(q), 12),
        gyro=q.new_zeros(len(q), 3),
        roll_pitch=q.new_zeros(len(q), 2),
        dt=0.02,
    )


@pytest.mark.parametrize("delay", [0.005, 0.015])
def test_physics_delay_and_snapshot_alignment(delay):
    cfg = S10Stage1DriveV17EnvCfg().commands.base_velocity
    c = WheelReferenceController(torch.zeros(2, 4), 0.005, delay, cfg.stop_profile)
    for step in range(4):
        c.sample_before_physics(torch.full((2, 4), step * 0.005))
    c.update(**inputs(c, stop=False))
    torch.testing.assert_close(c.reference, torch.full((2, 4), 0.020 - delay))
    snapshot = c.reference.clone()
    c.sample_before_physics(torch.ones(2, 4))
    torch.testing.assert_close(c.reference, snapshot)


def test_holding_dwell_immutable_target_recovery_and_restart():
    cfg = S10Stage1DriveV17EnvCfg().commands.base_velocity
    c = WheelReferenceController(torch.zeros(2, 4), 0.005, 0.005, cfg.stop_profile)
    x = inputs(c)
    for _ in range(9):
        c.update(**x)
    assert not c.holding.any()
    c.update(**x)
    assert c.holding.all()
    x["q"] += 0.2
    for _ in range(10):
        c.sample_before_physics(x["q"])
        c.update(**x)
    assert c.holding.all()
    assert c.hold.eq(0).all()
    # Leg motion alone never exits Holding.
    x["leg_velocity"].fill_(5)
    c.update(**x)
    assert c.holding.all()
    x["gyro"][:, 2] = 0.6
    c.update(**x)
    assert c.holding.all()
    c.update(**x)
    assert c.state.eq(c.RECOVERY).all()
    x = inputs(c)
    x["q"].fill_(0.3)
    for _ in range(10):
        c.update(**x)
    assert c.holding.all()
    assert c.hold.eq(0.3).all()
    x["stop"].fill_(False)
    c.update(**x)
    assert c.state.eq(c.MOVING).all()


@pytest.mark.parametrize("failure", ["speed", "gyro", "tilt", "leg", "gait"])
def test_hold_entry_requires_all_sensor_guards(failure):
    cfg = S10Stage1DriveV17EnvCfg().commands.base_velocity
    c = WheelReferenceController(torch.zeros(1, 4), 0.005, 0.005, cfg.stop_profile)
    x = inputs(c)
    key, value = {
        "speed": ("wheel_velocity", 1),
        "gyro": ("gyro", 1),
        "tilt": ("roll_pitch", 0.5),
        "leg": ("leg_velocity", 1),
        "gait": ("gait_settled", False),
    }[failure]
    x[key].fill_(value)
    for _ in range(50):
        c.update(**x)
    assert not c.holding.any()


def test_partial_reset_does_not_leak_encoder_history_or_hold():
    env, term, _ = fixture()
    for _ in range(20):
        term._update_command()
    term.controller.hold[1] = 12
    term.robot.data.joint_pos.torch[0, term.wheel_joint_ids] = 8
    term.reset(torch.tensor([0]))
    assert term.controller.history[0].eq(8).all()
    assert term.controller.reference[0].eq(8).all()
    assert term.controller.hold[1].eq(12).all()
    assert term.controller.state[0] == term.controller.DECELERATION


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_action_mapping_residual_and_unwrapped_position(variant):
    env, term, action = fixture(variant=variant)
    term.robot.data.joint_pos.torch[:, term.wheel_joint_ids] = 200
    term.controller.reset(torch.arange(4), torch.full((4, 4), 200.0))
    term.set_command((0.3, 0, 0))
    term._update_command()
    ref = term.controller.reference.clone()
    before = wheel_reference_error(env).clone()
    action.process_actions(torch.ones(4, 4))
    action.apply_actions()
    torch.testing.assert_close(action.reference_used, ref)
    torch.testing.assert_close(wheel_reference_error(env), before)
    assert action.position_mapping.all() == (variant == "C")
    if variant == "C":
        assert env.scene["robot"].position_target.eq(200.2).all()
        assert env.scene["robot"].velocity_target.eq(0).all()
    else:
        assert env.scene["robot"].velocity_target.eq(5).all()
        assert env.scene["robot"].actuators["wheel"].random_stiffness.eq(0).all()
    term.set_command((0, 0, 0))
    for _ in range(20):
        term._update_command()
    action.process_actions(torch.full((4, 4), 0.5))
    action.apply_actions()
    assert action.position_mapping.all() == (variant != "A")
    assert wheel_mapping(env)[:, 1].eq(variant != "A").all()
    if variant != "A":
        assert env.scene["robot"].position_target.eq(200.1).all()  # actor still acts in Holding


@pytest.mark.parametrize("walking,frame", [(False, 63), (True, 67)])
def test_native_observation_manager_shape_history_order_and_reset(walking, frame):
    env, term, _ = fixture(walking)
    env.cfg.observations.policy.enable_corruption = False
    manager = ObservationManager(env.cfg.observations, env)
    first = manager.compute(update_history=True)
    assert first["policy"].shape == (4, 5 * frame)
    assert first["critic"].shape == (4, frame + 3 + 4)  # four fake height rays, actual sensor has 187
    assert torch.equal(first["policy"].reshape(4, 5, frame)[:, 0], first["policy"].reshape(4, 5, frame)[:, -1])
    term.command[:, 0] = 0.7
    second = manager.compute(update_history=True)["policy"].reshape(4, 5, frame)
    assert second[:, -1, 6].eq(0.7).all()
    assert second[:, :-1, 6].eq(0).all()
    # Mask native wheel positions before leg-first reordering.
    term.robot.data.joint_pos.torch[:, term.wheel_joint_ids] = 900
    third = manager.compute(update_history=True)["policy"].reshape(4, 5, frame)
    assert third[:, -1, 9 + 12 : 9 + 16].eq(0).all()
    manager.reset([0])
    term.command[0, 0] = 0.2
    reset = manager.compute(update_history=True)["policy"].reshape(4, 5, frame)
    assert reset[0, :, 6].eq(0.2).all()
    assert not reset[1, :, 6].eq(0.2).any()
    # Privileged velocity cannot affect the sensor-only actor.
    actor = manager.compute()["policy"]
    term.robot.data.root_lin_vel_b.torch.fill_(99)
    torch.testing.assert_close(actor, manager.compute()["policy"])


def test_clock_finishes_swing_and_combined_commands_are_feasible(monkeypatch):
    env, term, _ = fixture(True, count=128)
    term.set_command((1, 0.25, 0.8))
    assert (term.requested.abs() < term.requested.new_tensor([1, 0.25, 0.8])).all()
    _, _, feasible = constrained_gait(term.requested, term.gait.nominal, term.cfg.gait_scheduler)
    assert feasible.all()
    for _ in range(250):
        term._update_command()
    assert (term.gait_frequency <= 3).all()
    assert ((1 - term.gait_duty) / term.gait_frequency >= 0.14 - 1e-6).all()
    term.gait.phase.fill_(0.3)
    term.set_command((0, 0, 0))
    term._update_command()
    assert term.gait_amplitude.eq(1).all()  # ongoing swing is not cut
    for _ in range(60):
        term._update_command()
    assert term.gait_amplitude.eq(0).all()
    assert term.dynamic_gait_reference()[0].all()
    assert term.controller.holding.all()
    assert term.gait.start_ready.all()
    monkeypatch.setattr(torch, "rand_like", lambda value: (torch.arange(len(value)) % 2).to(value))
    term.set_command((0.3, 0, 0))
    term._update_command()
    assert (term.phase[::2] < 0.5).all() and (term.phase[1::2] > 0.5).all()
    assert not term.gait.start_ready.any()


def test_no_command_speed_curriculum_and_stop_yaw_exclusion():
    env, term, _ = fixture()
    captured = []
    env.scene.terrain.update_env_origins = lambda ids, up, down: captured.append((up, down))
    term.start_position.zero_()
    term.robot.data.root_pos_w.torch[:, 0] = 3
    term.commanded_distance[:] = torch.tensor([0, 0, 5, 10.0])
    term.command[2:, 0] = 0.3
    term.robot.data.root_pos_w.torch[3, 0] = 0.1
    distance_terrain_levels(env, None)
    assert captured[0][0].tolist() == [False, False, True, False]
    assert captured[0][1].tolist() == [False, False, False, True]
    assert list(vars(env.cfg.curriculum)) == ["terrain_levels"]
    # Stop/pure yaw must not promote even after previous linear exposure.
    term.command[2:, 0] = 0
    term.command[2, 2] = 0.5
    distance_terrain_levels(env, None)
    assert not captured[-1][0].any() and not captured[-1][1].any()


@pytest.mark.parametrize("task", ["Stage1V17-Drive", "Stage1V17-Walk", "Stage1V18-Drive"])
def test_contract_keyboard_and_synthetic_ppo_checkpoint(tmp_path, task):
    cfg, agent = resolve_task_config(f"Research-S10-{task}", "rsl_rl_cfg_entry_point", overrides=())
    env, term, _ = fixture(cfg=cfg, walking=cfg.commands.base_velocity.walking)
    before = control_contract(env.cfg)
    configured = copy.deepcopy(env.cfg)
    configure_keyboard(configured)
    assert configured.commands.base_velocity.class_type is SensorControlKeyboardCommand
    validate_contract(configured, before)
    bad = copy.deepcopy(env.cfg)
    bad.controller_variant = "B"
    with pytest.raises(ValueError):
        validate_contract(bad, before)
    manager = ObservationManager(env.cfg.observations, env)
    obs = TensorDict(manager.compute(update_history=True), batch_size=[4])
    assert agent.max_iterations == 5000 and agent.algorithm.symmetry_cfg is None
    assert agent.algorithm.class_name == "PPO"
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
    wrapped.step = lambda _: pytest.fail("No physics in CPU tests")
    runner = create_training_runner(wrapped, agent)
    assert not hasattr(runner.alg, "velocity_context_provider")
    # Random networks on synthetic tensors only: test the stock PPO update path.
    for _ in range(2):
        runner.alg.act(obs)
        runner.alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.long), {})
    runner.alg.compute_returns(obs)
    runner.alg.update()
    runner.current_learning_iteration = 7
    path = tmp_path / "model.pt"
    runner.save(str(path))
    runner.load(str(path))
    assert runner.current_learning_iteration == 8
    play = create_playback_runner(wrapped, agent)
    play.load(str(path))
    assert play.current_learning_iteration == 0
    # Same dimensions cannot bypass a changed controller contract.
    env.cfg.controller_variant = "A"
    with pytest.raises(ValueError):
        play.load(str(path))


def test_v18_adds_stop_sequences_and_holding_without_changing_other_training_settings():
    cfg, agent = resolve_task_config("Research-S10-Stage1V18-Drive", "rsl_rl_cfg_entry_point", overrides=())
    v17, _ = resolve_task_config("Research-S10-Stage1V17-Drive", "rsl_rl_cfg_entry_point", overrides=())
    from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import HoldingWheelAction, StopSequenceCommand

    assert agent.experiment_name == "s10_stage1_drive_v18"
    assert cfg.commands.base_velocity.class_type is StopSequenceCommand
    assert cfg.actions.wheel.class_type is HoldingWheelAction
    attrs = cfg.to_dict()
    assert attrs.pop("posture_diagnostics") is True
    assert attrs.pop("stage1_revision") == 18
    baseline = v17.to_dict()
    assert baseline.pop("stage1_revision") == 17
    assert attrs["events"]["randomize_push_robot"] is None
    attrs["events"]["randomize_push_robot"] = baseline["events"]["randomize_push_robot"]
    command = attrs["commands"]["base_velocity"]
    assert command.pop("stop_resampling_time_range") == (5.0, 9.0)
    command["class_type"] = baseline["commands"]["base_velocity"]["class_type"]
    action = attrs["actions"]["wheel"]
    assert action.pop("holding_blend_s") == 0.15
    action["class_type"] = baseline["actions"]["wheel"]["class_type"]
    assert attrs == baseline
    with pytest.raises(ValueError, match="V18 checkpoint contract differs"):
        validate_contract(cfg, control_contract(v17))

    before = control_contract(cfg)
    from s10_locomotion.stop_recovery_cases import make_cases
    from s10_locomotion.stop_recovery_evaluation import configure_evaluation

    evaluation = copy.deepcopy(cfg)
    configure_evaluation(evaluation, make_cases(["flat"], ["initial_stop"], repeats=1), seed=42)
    assert evaluation.actions.wheel.class_type is HoldingWheelAction
    validate_contract(evaluation, before)

    configure_keyboard(cfg)
    from s10_locomotion.playback_terrain import configure_compact_terrain

    configure_compact_terrain(cfg)
    generator = cfg.scene.terrain.terrain_generator
    assert (generator.num_rows, generator.num_cols, generator.size) == (5, 8, (4.0, 4.0))
    validate_contract(cfg, before)


def test_v18_command_sequences_cover_initial_stop_and_move_stop_restart():
    from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import stopped
    from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v18 import S10Stage1DriveV18EnvCfg

    env, term, _ = fixture(count=128, cfg=S10Stage1DriveV18EnvCfg())
    ids = torch.arange(env.num_envs)
    with torch.random.fork_rng():
        torch.manual_seed(42)
        term.reset()
        starts_stopped = stopped(term.requested)
        assert starts_stopped.any() and not starts_stopped.all()
        first_duration = term.time_left.clone()
        first_moves = term.requested[~starts_stopped]
        assert ((first_moves[:, 0] != 0) & (first_moves[:, 2] != 0)).any()
        assert ((first_moves[:, 0] != 0) & (first_moves[:, 2] == 0)).any()
        assert ((first_moves[:, 0] == 0) & (first_moves[:, 2] != 0)).any()
        assert (first_moves[:, 0].abs() <= 1.5).all() and (first_moves[:, 2].abs() <= 1.0).all()
        assert (first_duration[starts_stopped] >= 5.0).all()
        assert (first_duration[starts_stopped] <= 9.0).all()
        assert (first_duration[~starts_stopped] >= 4.0).all()
        assert (first_duration[~starts_stopped] <= 8.0).all()

        term._resample(ids)
        torch.testing.assert_close(stopped(term.requested), ~starts_stopped)
        second_duration = term.time_left.clone()
        assert (second_duration[~starts_stopped] >= 5.0).all()
        assert (second_duration[~starts_stopped] <= 9.0).all()
        assert (first_duration + second_duration < env.max_episode_length_s).all()
        term._resample(ids)
        assert not stopped(term.requested).any()
        term._resample(ids)
        assert not stopped(term.requested).any()

        term.reset(ids[:3])
        assert term.command_counter[:3].eq(1).all()
        assert term.command_counter[3:].eq(4).all()


def test_evaluation_preserves_control_contract_and_telemetry_units(tmp_path):
    from s10_locomotion.sensor_evaluation import FixedSensorCommand, bench_cases, configure_sensor_evaluation

    env, term, action = fixture(count=1)
    contract = control_contract(env.cfg)
    configured = copy.deepcopy(env.cfg)
    configure_sensor_evaluation(configured, bench_cases())
    validate_contract(configured, contract)
    assert configured.commands.base_velocity.class_type is FixedSensorCommand
    assert configured.scene.num_envs == 15
    assert configured.curriculum.terrain_levels is None
    assert configured.events.randomize_push_robot is None
    from s10_locomotion.sensor_diagnostics import SensorControlTelemetry

    telemetry = SensorControlTelemetry(env, tmp_path / "telemetry")
    telemetry.begin({}, torch.zeros(1, 16))
    action.process_actions(torch.ones(1, 4))
    action.apply_actions()
    telemetry.end(torch.zeros(1, dtype=torch.bool))
    assert telemetry.values["after_target_0"] == pytest.approx(0.2)
    assert telemetry.values["after_position_mapping_0"] == 1
    telemetry.begin({}, torch.zeros(1, 16))
    telemetry.end(torch.ones(1, dtype=torch.bool))
    assert torch.isnan(torch.tensor(telemetry.values["after_target_0"]))
    telemetry.close()


def test_metric_means_and_command_integration_include_only_real_intervals():
    env, term, action = fixture()
    term.command[:, 0] = 0.3
    env.episode_length_buf[:] = torch.tensor([0, 1, 1, 1])
    term._update_metrics()
    assert term.metrics["error_vel_xy"][0] == 0
    assert term.metrics["error_vel_xy"][1] == pytest.approx(0.3)
    term.command[:, 0] = 0.5
    term._update_metrics()
    assert term.metrics["error_vel_xy"][1] == pytest.approx(0.4)
    term.commanded_distance.zero_()
    action.process_actions(torch.zeros(4, 4))
    assert term.commanded_distance.eq(0.01).all()
    for _ in range(4):
        action.apply_actions()
    assert term.commanded_distance.eq(0.01).all()  # no fourfold decimation count


def test_vanilla_tracking_and_single_posture_family():
    import math

    from isaaclab.managers import RewardTermCfg

    env, term, _ = fixture()
    term.command[:] = term.command.new_tensor((0.5, 0, 0.2))
    rewards = env.cfg.rewards
    linear = rewards.track_lin_vel_xy_exp
    yaw = rewards.track_ang_vel_z_exp
    torch.testing.assert_close(linear.func(env, **linear.params), torch.full((4,), math.exp(-0.25 / 0.15)))
    torch.testing.assert_close(yaw.func(env, **yaw.params), torch.full((4,), math.exp(-0.04 / 0.25)))
    forbidden = ("support_width", "mirror_posture", "stop_motion", "standing_quality", "posture_excess")
    assert not any(isinstance(getattr(rewards, name, None), RewardTermCfg) for name in forbidden)
    assert not hasattr(env.cfg, "velocity_source")


@pytest.mark.parametrize("change", ["variant", "history", "double_action", "reference_delay"])
def test_invalid_config_fails_before_simulation(change):
    cfg = S10Stage1DriveV17EnvCfg()
    if change == "variant":
        cfg.controller_variant = "D"
    elif change == "history":
        cfg.observations.policy.history_length = 4
    elif change == "double_action":
        cfg.actions.joint_vel = cfg.actions.wheel
    else:
        cfg.commands.base_velocity.reference_delay_s = 0.007
    with pytest.raises(ValueError):
        cfg.validate()


def test_holding_actor_change_can_still_change_torque():
    env, term, action = fixture()
    for _ in range(20):
        term._update_command()
    assert term.controller.holding.all()
    action.process_actions(torch.zeros(4, 4))
    action.process_actions(torch.ones(4, 4))
    # Constant reference and q: gain*position_scale*delta_action = 2 Nm.
    torch.testing.assert_close(action.torque_target_jump, torch.full((4, 4), 2.0))
    assert term.controller.hold.eq(0).all()


def test_script_passes_5000_each_and_stops_on_failure_without_training(tmp_path):
    import json
    import os
    import subprocess
    from pathlib import Path

    executable = tmp_path / "uv"
    executable.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "with open(os.environ['S10_V17_ARGV_LOG'], 'a') as f:\n"
        "    f.write(json.dumps(sys.argv[1:])+'\\n')\n"
        "sys.exit(int(os.environ.get('S10_V17_TEST_EXIT', '0')))\n"
    )
    executable.chmod(0o755)
    log = tmp_path / "argv.jsonl"
    environment = os.environ | {"PATH": str(tmp_path) + os.pathsep + os.environ["PATH"], "S10_V17_ARGV_LOG": str(log)}
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_stage1_v17.sh"
    subprocess.run(["bash", str(script), "both"], env=environment, check=True)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0][rows[0].index("--task") + 1] == "Research-S10-Stage1V17-Drive"
    assert rows[1][rows[1].index("--task") + 1] == "Research-S10-Stage1V17-Walk"
    assert all(row[row.index("--max_iterations") + 1] == "5000" for row in rows)
    log.unlink()
    result = subprocess.run(["bash", str(script), "both"], env=environment | {"S10_V17_TEST_EXIT": "7"})
    assert result.returncode == 7 and len(log.read_text().splitlines()) == 1


def test_real_pd_partial_reset_then_leg_gain_event_keeps_wheel_damping():
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    from s10_locomotion.actuator.PDActuator import RandomPDActuator
    from s10_locomotion.tasks.locomotion.config.s10.events import SynchronizedActuatorGains

    cfg = S10Stage1DriveV17EnvCfg()
    leg = RandomPDActuator(
        cfg.scene.robot.actuators["joint"],
        joint_names=["l0", "l1"],
        joint_ids=torch.tensor([0, 1]),
        num_envs=4,
        device="cpu",
    )
    wheel = RandomPDActuator(
        cfg.scene.robot.actuators["wheel"],
        joint_names=["w0", "w1"],
        joint_ids=torch.tensor([2, 3]),
        num_envs=4,
        device="cpu",
    )
    leg.reset(None)
    wheel.reset(None)
    wheel.random_stiffness.zero_()  # velocity mode before reset
    ids = torch.tensor([1, 3])
    # Matches scene.reset -> reset events in ManagerBasedRLEnv.
    leg.reset(ids)
    wheel.reset(ids)
    asset = SimpleNamespace(
        data=SimpleNamespace(
            joint_stiffness=tensor_view(torch.zeros(4, 4)), joint_damping=tensor_view(torch.zeros(4, 4))
        ),
        actuators={"joint": leg, "wheel": wheel},
        device="cpu",
        num_joints=4,
    )
    env = SimpleNamespace(scene={"robot": asset}, num_envs=4, device="cpu")
    params = dict(
        asset_cfg=SceneEntityCfg("robot", joint_ids=torch.tensor([0, 1])),
        stiffness_distribution_params=(0.85, 0.85),
        damping_distribution_params=(1.15, 1.15),
        operation="scale",
    )
    event = SynchronizedActuatorGains(EventTermCfg(func=SynchronizedActuatorGains, mode="reset", params=params), env)
    event(env, ids, **params)
    assert wheel.random_damping.eq(0.25).all()
    assert wheel.random_stiffness[ids].eq(10).all()
    assert wheel.random_stiffness[[0, 2]].eq(0).all()
    assert wheel.pos_bias.eq(0).all()
