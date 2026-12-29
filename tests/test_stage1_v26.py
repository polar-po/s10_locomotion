"""CPU fixtures only. No simulation or trained policy required."""

import inspect
from types import SimpleNamespace

import pytest
import test_stage1_v21 as prior
import test_stage1_v25 as v25
import torch

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.baseline_runner import control_contract, prepare_playback_contract, validate_contract
from s10_locomotion.playback import SensorControlKeyboardCommand, configure_keyboard
from s10_locomotion.playback_ui import SensorSpeedPanel
from s10_locomotion.tasks.locomotion.config.s10.stage1 import rewards_v25, rewards_v26
from s10_locomotion.training import v19_training_args

pytestmark = pytest.mark.unit


def config(kind, play=False):
    task = f"Research-S10-Stage1V26-{kind}"
    args = () if play else tuple(v19_training_args(["--task", task])[2:])
    return resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=args, play_mode=play)


def fixture(monkeypatch, kind="Walk"):
    monkeypatch.setattr(prior, "training_config", lambda: config(kind))
    env, term, leg, wheel, agent = prior.control_fixture()
    d = term.robot.data
    for k in ("body_link_lin_vel_w", "body_ang_vel_w"):
        setattr(d, k, SimpleNamespace(torch=torch.zeros(4, 4, 3)))
    d.body_link_quat_w = SimpleNamespace(torch=torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(4, 4, 4))
    d.body_pos_w.torch[:, :, :2] = term.gait.nominal
    hits = d.body_pos_w.torch.clone()
    hits[:, :, 2] = 0
    env.scene["height_scanner"].data.ray_hits_w = SimpleNamespace(torch=hits)
    return env, term, leg, wheel, agent


@pytest.mark.parametrize("kind", ("Drive", "Walk"))
def test_contract_and_signatures(kind):
    cfg, agent = config(kind)
    cfg.validate()
    original, _ = v25.config(kind)
    assert cfg.balanced_training and cfg.stage1_revision == 26 and agent.max_iterations == 5000
    assert agent.experiment_name == f"s10_stage1_{kind.lower()}_v26"
    old = control_contract(original)
    new = control_contract(cfg)
    assert old["observations"] == new["observations"]
    assert old["actions"] == new["actions"] and old["command"] == new["command"]
    assert old["rewards"].keys() == new["rewards"].keys()
    if kind == "Drive":
        assert len([r for r in vars(cfg.rewards).values() if getattr(r, "weight", 0)]) == 17
        assert cfg.rewards.turning_support.weight == original.rewards.turning_support.weight == -0.15
        assert cfg.rewards.turning_support.func is rewards_v26.turning_support
        assert cfg.rewards.turn_geometry.params == {**original.rewards.turn_geometry.params, "forward_relief_m": 0.0}
        for name in old["rewards"].keys() - {"turning_support", "turn_geometry"}:
            assert new["rewards"][name] == old["rewards"][name]
    else:
        assert new["rewards"]["turning_support"] == old["rewards"]["turning_support"]
        assert cfg.rewards.turning_support.weight == 0
    other, _ = config(kind, True)
    configure_keyboard(other)
    other.validate()
    validate_contract(other, new)
    with pytest.raises(ValueError, match="contract differs"):
        validate_contract(other, old)
    for r in vars(cfg.rewards).values():
        if getattr(r, "weight", 0) and getattr(r.func, "__module__", "").endswith("rewards_v26"):
            assert set(list(inspect.signature(r.func).parameters)[1:]) == set(r.params)


def test_drive_support_load_order_and_gates(monkeypatch):
    env, t, *_ = fixture(monkeypatch, "Drive")
    r = env.cfg.rewards.turning_support
    t.stop.zero_()
    t.vel_command_b[:, 2] = torch.tensor([0.5, -0.5, 0.5, -0.5])
    forces = env.scene["contact_forces"].data.net_forces_w_history.torch
    forces[..., :2] = 100  # Tangential force must not count as vertical support.
    z = forces[:, 0, :, 2]
    z[:] = torch.tensor([[8, 8, 8, 8], [0, 8, 12, 90], [8, 0, 8, 0], [0, 0, 0, 0]])
    cost = r.func(env, **r.params)
    torch.testing.assert_close(r.weight * cost, torch.tensor([0.0, -0.03, -0.18, -0.18]))
    old, _ = v25.config("Drive")
    prior_term = old.rewards.turning_support
    torch.testing.assert_close(prior_term.func(env, **prior_term.params), torch.tensor([0.0, 1.0, 1.0, 1.0]))
    z[:] = torch.tensor([[4, 8, 8, 8], [8, 4, 8, 8], [0, 4, 8, 8], [8, 8, -1, torch.nan]])
    torch.testing.assert_close(r.func(env, **r.params), torch.tensor([0.1, 0.1, 0.7, 1.2]))
    t.vel_command_b[:, 2] = torch.tensor([0.0, 0.10, -0.2, 0.6])
    t.stop[3] = True
    torch.testing.assert_close(r.func(env, **r.params), torch.tensor([0.0, 0.0, 0.35, 0.0]))
    r.params["fourth_weight"] = 1.0
    with pytest.raises(ValueError, match="fourth-wheel"):
        env.cfg.validate_control_contract()


def test_drive_forward_relief_is_separate_and_replayable(monkeypatch):
    env, t, *_ = fixture(monkeypatch, "Drive")
    task = "Research-S10-Stage1V26-Drive"
    overrides = v19_training_args(["--task", task, "env.rewards.turn_geometry.params.forward_relief_m=0.01"])
    relaxed, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=tuple(overrides[2:]))
    relaxed.validate()
    contract = control_contract(relaxed)
    with pytest.raises(ValueError, match="contract differs"):
        validate_contract(env.cfg, contract)
    play, _ = config("Drive", True)
    prepare_playback_contract(play, contract)
    assert play.rewards.turn_geometry.params["forward_relief_m"] == 0.01
    configure_keyboard(play)
    play.validate()
    validate_contract(play, contract)
    t.stop.zero_()
    t.vel_command_b[:, 0] = torch.tensor([0.6, -0.6, 0.0, 0.0])
    t.vel_command_b[:, 2] = torch.tensor([0.5, -0.5, 0.5, 0.0])
    t.stop[-1] = True
    monkeypatch.setattr(rewards_v25, "wheel_x", lambda q: q.new_tensor([0.19, 0.19, -0.19, -0.19]).expand(4, 4))
    base = env.cfg.rewards.turn_geometry
    other = relaxed.rewards.turn_geometry
    prior_cfg, _ = v25.config("Drive")
    old = prior_cfg.rewards.turn_geometry
    normal = base.func(env, **base.params)
    torch.testing.assert_close(normal, old.func(env, **old.params))
    comparison = other.func(env, **other.params)
    assert normal[0] > comparison[0] and normal[1] > 0
    torch.testing.assert_close(normal[1:], comparison[1:])
    relaxed.rewards.turn_geometry.params["forward_relief_m"] = 0.02
    with pytest.raises(ValueError, match="forward relief"):
        relaxed.validate_control_contract()


def test_drive_distinguishes_contact_from_load_in_report(monkeypatch):
    from s10_locomotion.experiment_reports import _v19_progress
    from s10_locomotion.sensor_measurements import sample_snapshot

    env, t, *_ = fixture(monkeypatch, "Drive")
    t.coverage.start(500)
    t.stop.zero_()
    t.vel_command_b[:, 2] = -0.5
    forces = env.scene["contact_forces"].data.net_forces_w_history.torch
    forces.zero_()
    forces[:, 0, :, 2] = torch.tensor([[8, 8, 8, 8], [8, 8, 8, 0], [8, 8, 4, 0], [8, 0, 8, 0]])
    t.coverage.sample(t, sample_snapshot(t), torch.ones(4, dtype=torch.bool))
    ev = t.coverage.iteration_events()
    assert [ev["shape_pivot_right_" + k] for k in ("contact4", "contact3", "contact_le2")] == [1, 2, 1]
    assert [ev["shape_pivot_right_" + k] for k in ("loaded4", "loaded3", "loaded_le2")] == [1, 1, 2]
    report = "\n".join(_v19_progress({f"V26/Events/{k}": [(1, v, 0)] for k, v in ev.items()}))
    assert "pivot_right | 4 | 25.00 / 50.00 / 25.00 | 25.00 / 25.00 / 50.00" in report
    assert not any(t.coverage.iteration_events().values())
    valid = torch.tensor([False, True, True, True])
    forces[2, 0, 1, 2] = torch.nan
    t.stop[3] = True
    t.coverage.sample(t, sample_snapshot(t), valid)
    next_ev = t.coverage.iteration_events()
    assert [next_ev["shape_pivot_right_" + k] for k in ("contact4", "contact3", "contact_le2")] == [0, 1, 0]
    assert [next_ev["shape_pivot_right_" + k] for k in ("loaded4", "loaded3", "loaded_le2")] == [0, 1, 0]


@pytest.mark.parametrize("kind", ("Drive", "Walk"))
def test_extended_panel(monkeypatch, kind):
    env, t, *_ = fixture(monkeypatch, kind)
    panel = SensorSpeedPanel(t, SimpleNamespace(is_key_down=lambda k: k == "i"), extended=True)
    t.speed_panel = panel
    before = control_contract(env.cfg)
    assert panel.defaults[::2] == ((1.0, 0.25, 0.8) if kind == "Walk" else (1.5, 0, 1.0))
    assert panel.maxima == tuple(2 * v for v in panel.defaults)
    panel.set_value(0, 100)
    value = panel.target(t)
    assert panel.outside and value[0] == panel.maxima[0]
    SensorControlKeyboardCommand.set_command(t, value)
    t._update_command()
    assert t.command[0, 0] == value[0]
    if kind == "Walk":
        assert t.command[0, 0] == 2.0 and not t.gait.feasible[0]
        assert 1.30 < t.feasible_command(t.command)[0, 0] < 1.31
    else:
        assert t.command[0, 0] == 3.0
    panel.speeds[:] = panel.maxima
    panel.viewer.is_key_down = lambda k: k in ("i", "j", "u")
    combined = panel.target(t)
    assert combined == panel.maxima[::2]
    SensorControlKeyboardCommand.set_command(t, combined)
    t._update_command()
    torch.testing.assert_close(t.command[0], torch.tensor(combined))
    panel.reset_speeds()
    assert tuple(panel.speeds) == panel.defaults
    assert panel.target(t) == (0, 0, 0)
    panel.viewer.is_key_down = lambda k: False
    assert panel.target(t) == (0, 0, 0)
    panel.viewer.is_key_down = lambda k: k == "k"
    panel.set_value(1, panel.maxima[1])
    SensorControlKeyboardCommand.set_command(t, panel.target(t))
    t._update_command()
    assert t.command[0, 0] == -panel.maxima[1]
    assert control_contract(env.cfg) == before


def test_live_slider_keeps_held_key_and_respects_focus(monkeypatch):
    from unittest.mock import MagicMock

    _, t, *_ = fixture(monkeypatch)
    keys = {"i"}
    panel = SensorSpeedPanel(t, SimpleNamespace(is_key_down=keys.__contains__), extended=True)
    ui = MagicMock()
    ui.get_io.return_value = io = SimpleNamespace(want_text_input=False, app_focus_lost=False)
    ui.get_main_viewport.return_value = SimpleNamespace(
        work_pos=SimpleNamespace(x=0, y=0), work_size=SimpleNamespace(x=840)
    )
    ui.begin.return_value = (True, True)
    ui.button.return_value = False
    ui.is_mouse_down.return_value = ui.is_item_active.return_value = ui.is_any_item_active.return_value = True
    ui.slider_float.side_effect = lambda label, value, *args: (True, 2.0) if "[I]" in label else (False, value)
    assert panel.target(t) == (1.0, 0, 0)
    panel.draw(ui)
    assert panel.target(t) == (2.0, 0, 0)
    ui.checkbox.assert_not_called()
    for field in ("want_text_input", "app_focus_lost"):
        setattr(io, field, True)
        panel.draw(ui)
        assert panel.target(t) == (0, 0, 0)
        setattr(io, field, False)
        panel.draw(ui)
        assert panel.target(t) == (0, 0, 0)
        keys.clear()
        assert panel.target(t) == (0, 0, 0)
        keys.add("i")
        assert panel.target(t) == (2.0, 0, 0)


def test_walk_first_entry_contract_and_playback():
    from test_stage1_v17 import fixture as control_fixture

    from s10_locomotion.wheel_control import EntryWindow

    task = "Research-S10-Stage1V26-Walk"
    args = v19_training_args(["--task", task, "env.walk_entry_window=true"])
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=tuple(args[2:]))
    cfg.validate()
    original = control_contract(config("Walk")[0])
    comparison = control_contract(cfg)
    assert comparison == {**original, "wheel_first_entry": "xy_yaw_window_v1"}
    with pytest.raises(ValueError, match="contract differs"):
        validate_contract(cfg, original)
    _, train, _ = control_fixture(walking=True, count=2, cfg=cfg)
    assert isinstance(train.controller, EntryWindow) and train.controller.wait == 0
    play, _ = config("Walk", True)
    prepare_playback_contract(play, comparison)
    configure_keyboard(play)
    validate_contract(play, comparison)
    assert play.walk_entry_window is True
    prepare_playback_contract(play, original)
    assert play.walk_entry_window is False
    with pytest.raises(ValueError, match="contract differs"):
        prepare_playback_contract(play, {**original, "wheel_first_entry": "unknown"})


def test_lateral_only_scales_precision_and_preserves_checkpoint_contract(monkeypatch):
    env, t, *_ = fixture(monkeypatch)
    task = "Research-S10-Stage1V26-Walk"
    override = "env.rewards.track_lin_vel_xy_exp.params.lateral_error_scale=1.8"
    args = v19_training_args(["--task", task, override])
    cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=tuple(args[2:]))
    cfg.validate()
    original = control_contract(env.cfg)
    assert "lateral_error_scale" not in original["rewards"]["track_lin_vel_xy_exp"]["params"]
    assert env.cfg.rewards.track_lin_vel_xy_exp.params["lateral_error_scale"] == 1.0
    comparison = control_contract(cfg)
    assert comparison["rewards"]["track_lin_vel_xy_exp"]["params"]["lateral_error_scale"] == 1.8
    with pytest.raises(ValueError, match="contract differs"):
        validate_contract(env.cfg, comparison)
    play, _ = config("Walk", True)
    prepare_playback_contract(play, comparison)
    configure_keyboard(play)
    validate_contract(play, comparison)
    prepare_playback_contract(play, original)
    validate_contract(play, original)

    r = cfg.rewards.track_lin_vel_xy_exp
    old = env.cfg.rewards.track_lin_vel_xy_exp
    t.stop.zero_()
    t.vel_command_b[:] = torch.tensor([[0, 0.2, 0], [0, -0.2, 0], [0.3, 0.2, 0.1], [0, 0, 0]])
    t.stop[-1] = True
    actual = torch.zeros(4, 3)
    actual[-1, 1] = 0.2
    t.robot.data.root_lin_vel_b = SimpleNamespace(torch=actual)
    base = old.func(env, **old.params)
    score = r.func(env, **r.params)
    assert score[0] == score[1] < base[0]
    expected = 0.7 * torch.exp(torch.tensor(-0.36**2 / 0.15)) + 0.3 * torch.exp(torch.tensor(-0.2**2 / 0.49))
    torch.testing.assert_close(score[0], expected)
    assert torch.equal(score[2:], base[2:])
    actual[:2] = t.vel_command_b[:2]
    assert (r.func(env, **r.params)[:2] == 1).all()
    t.vel_command_b[:3] = torch.tensor([[0.5, 0, 0], [0, 0, 0.5], [0, 0.2, 0.5]])
    assert torch.equal(old.func(env, **old.params), r.func(env, **r.params))
    for invalid in (0, -1, float("nan"), float("inf")):
        r.params["lateral_error_scale"] = invalid
        with pytest.raises(ValueError, match="lateral_error_scale"):
            cfg.validate_control_contract()


def test_lateral_metrics_separate_left_right_and_ignore_turns(monkeypatch):
    from s10_locomotion.experiment_reports import _motion_progress
    from s10_locomotion.sensor_measurements import sample_snapshot

    env, t, *_ = fixture(monkeypatch)
    t.coverage.start(500)
    t.stop.zero_()
    t.vel_command_b[:] = torch.tensor([[0, 0.2, 0], [0, -0.2, 0], [0, 0.2, 0.1], [0, 0.2, 0]])
    snap = sample_snapshot(t)
    snap["velocity"] = torch.tensor([[0.1, 0.15, 0.3], [0, -0.1, 0], [0, 0, 0], [0, torch.nan, 0]])
    t.coverage.motion.sample(t, snap, torch.ones(4, dtype=torch.bool))
    ev = t.coverage.iteration_events()
    assert ev["lateral_left_frames"] == ev["lateral_right_frames"] == 1
    assert ev["lateral_left_error_sq"] == pytest.approx(0.05**2)
    assert ev["lateral_right_actual"] == pytest.approx(-0.1)
    assert not any(t.coverage.iteration_events().values())
    series = {f"V26/Events/{k}": {0: v} for k, v in ev.items() if k.startswith("lateral_")}
    report = "\n".join(_motion_progress(series, [(0, 499)], "V26"))
    assert "| left | 1 | 0.2 / 0.15 | 0.05 | 0.1 | 0.3 |" in report
    assert "| right | 1 | -0.2 / -0.1 | 0.1 |" in report


def test_schedule_resume():
    env = SimpleNamespace(common_step_counter=42)
    ramp = (500, 1500, 0.5)
    assert rewards_v26.schedule_scale(env, ramp) == 1
    for it, expected in [(0, 0.5), (500, 0.5), (1000, 0.75), (1500, 1), (4600, 1)]:
        rewards_v26.start_schedule(env, it, 24)
        env.common_step_counter += 24
        assert rewards_v26.schedule_scale(env, ramp) == expected


def test_stance_window_allows_larger_sweep_at_speed_without_enforcing_foot_placement():
    nominal = torch.tensor([[0.23, 0.18], [0.23, -0.18], [-0.23, 0.18], [-0.23, -0.18]])
    actual = nominal.repeat(3, 1, 1)
    actual[:, :, 0] += 0.17
    command = torch.tensor([[0.2, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    duty = torch.full((3,), 0.6)
    frequency = torch.full((3,), 2.5)
    margin = torch.tensor([[0.10, 0.07]]).expand(3, 2)
    excess = rewards_v26.workspace_excess(actual, nominal, command, duty, frequency, margin)
    assert (excess[0, :, 0] > 0).all() and not excess[1:].any()
    actual[2, :, 0] += 0.05
    excess = rewards_v26.workspace_excess(actual, nominal, command, duty, frequency, margin)
    assert (excess[2, ::2, 0] > 0).all() and not excess[2, 1::2].any()
    assert not rewards_v26.workspace_excess(nominal, nominal, command, duty, frequency, margin).any()


def test_resumed_runner_clock(monkeypatch):
    from s10_locomotion import baseline_runner

    runner = object.__new__(baseline_runner.SensorHistoryRunner)
    cfg = SimpleNamespace(stage1_revision=26, commands=SimpleNamespace(base_velocity=SimpleNamespace(walking=True)))
    env = SimpleNamespace(cfg=cfg, common_step_counter=42)
    runner.logger = SimpleNamespace(log_dir=None)
    runner.env = SimpleNamespace(unwrapped=env)
    runner.cfg = {"num_steps_per_env": 24}
    runner.current_learning_iteration = 1000
    runner.alg = object()
    monkeypatch.setattr(baseline_runner.OnPolicyRunner, "learn", lambda *a, **k: None)
    runner.learn(2)
    assert env.walk_schedule == (42, 1000, 24)
    env.common_step_counter += 24
    assert rewards_v26.schedule_scale(env, (500, 1500, 0.5)) == 0.75
    env.common_step_counter += 1
    assert rewards_v26.schedule_scale(env, (500, 1500, 0.5)) == pytest.approx(0.7505)


def test_moving_and_stopped_pitch_and_tracking(monkeypatch):
    env, t, *_ = fixture(monkeypatch)
    t.stop.zero_()
    t.stop[3] = True
    d = t.robot.data
    d.root_lin_vel_b = SimpleNamespace(torch=torch.tensor([0.6, 0.0, 0.0]).expand(4, 3))
    d.projected_gravity_b.torch[:] = torch.tensor([0.20, 0.0, -0.9798])
    hits = env.scene["height_scanner"].data.ray_hits_w.torch
    hits[1, :, 2] = 0.2 * hits[1, :, 0]
    hits[2] = torch.nan
    r = env.cfg.rewards.orientation
    cost = r.func(env, **r.params)
    assert cost[0] > 0 and torch.equal(cost[1:], torch.zeros(3))
    r = env.cfg.rewards.track_lin_vel_xy_exp
    score = r.func(env, **r.params)
    assert score[0] > score[3]
    assert score[3].item() == pytest.approx(torch.exp(torch.tensor(-(0.6**2) / r.params["std"] ** 2)).item())


def test_terms(monkeypatch):
    env, t, *_ = fixture(monkeypatch)
    t.gait.amplitude.fill_(1)
    t.stop.zero_()
    t.vel_command_b[:, 0] = 0.8
    d = t.robot.data
    d.root_lin_vel_b = SimpleNamespace(torch=torch.zeros(4, 3))
    d.body_link_lin_vel_w.torch[:2, :, 0] = 0.081
    d.body_ang_vel_w.torch[0, :, 1] = 1
    d.joint_vel.torch[2, t.wheel_joint_ids] = 4.0
    env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, :, 2] = 10

    def reward(name):
        r = getattr(env.cfg.rewards, name)
        return r.func(env, **r.params)

    assert reward("track_lin_vel_xy_exp")[0] > 0.08
    assert reward("contact_motion")[0] > 0
    pw = reward("passive_wheel")
    assert pw[0] < 1e-6 and pw[1] > 0 and pw[2] == 0
    assert torch.isfinite(reward("orientation")).all()
    assert reward("turn_geometry").max() == 0
    d.body_pos_w.torch[:, 2:, 0] -= 0.30
    assert reward("turn_geometry").min() > 0
    t.stop.fill_(True)
    assert reward("turn_geometry").max() == 0
    t.gait.amplitude.zero_()
    assert reward("contact_motion").max() == reward("passive_wheel").max() == 0


@pytest.mark.parametrize("kind", ("Drive", "Walk"))
def test_v26_flow(monkeypatch, kind):
    from isaaclab.managers import ObservationManager

    from s10_locomotion.experiment_reports import _v19_progress
    from s10_locomotion.sensor_measurements import sample_snapshot
    from s10_locomotion.sensor_symmetry import SensorReflection

    env, t, leg, wheel, _ = fixture(monkeypatch, kind)
    obs = ObservationManager(env.cfg.observations, env).compute(update_history=True)["policy"]
    assert obs.shape == (4, 5 * (68 if kind == "Walk" else 64))
    ref = SensorReflection(env.cfg, "cpu")
    torch.testing.assert_close(obs, ref.policy(ref.policy(obs)))
    cov = t.coverage
    cov.start(500)
    t.stop.zero_()
    t.vel_command_b[:, 0] = 0.8
    leg.process_actions(torch.zeros(4, 12))
    wheel.process_actions(torch.zeros(4, 4))
    motor = leg.motor
    target = torch.zeros(4, 12)
    target[1, leg.order[8]] = 1.0
    prior.motor_step(motor, target)
    prior.motor_step(motor, -target)
    valid = torch.ones(4, dtype=torch.bool)
    t.gait.amplitude.fill_(1.0)
    for phase, dx in ((0.9, 0), (0.1, 0), (0.5, 0.16), (0.76, 0.24)):
        t.gait.phase.fill_(phase)
        snap = sample_snapshot(t)
        snap["wheel_center_body_m"][:, :, 0] -= dx
        cov.sample(t, snap, valid)
    t.vel_command_b[:, 2] = 0.5
    cov.sample(t, sample_snapshot(t), valid)
    ev = cov.iteration_events()
    assert ev["flip_hl_knee"] == ev["large_torque_flips"] == 1
    assert ev["flip_example_axis"] == 8 and ev["flip_example_jump"] > 40
    assert ev["flip_context_clipped"] == 1 and ev["flip_context_p_abs"] > 50
    assert not any(cov.iteration_events().values())
    report = "\n".join(_v19_progress({f"V26/Events/{k}": [(1, v, 0)] for k, v in ev.items()}))
    assert "V26 큰 반전" in report and "hl_knee" in report and "V26 회전 관절" in report
    assert ("V26 직진 보행" in report) == (kind == "Walk")
    if kind == "Walk":
        assert ev["stride_forward_fl_n"] == 4
        assert ev["stride_forward_fl_sweep"] == pytest.approx(0.64)
    motor.reset([1])
    prior.motor_step(motor, target)
    assert not cov.iteration_events()["large_torque_flips"]


@pytest.mark.parametrize("kind", ("Drive", "Walk"))
def test_plan_only(kind, capsys):
    v25.test_protocol_plan_no_checkpoint_or_physics("V26-" + kind, ["turn_left", "turn_right"], capsys)


def test_walk_settling(monkeypatch):
    monkeypatch.setattr(v25, "config", config)
    v25.test_walk_stop_waits_for_last_swing_and_restores_control(monkeypatch)


def test_mock_queue(tmp_path):
    import os
    import shutil
    import subprocess
    from pathlib import Path

    script = Path("scripts/train_stage1_v26.sh")
    (tmp_path / "scripts").mkdir()
    shutil.copyfile(script, tmp_path / script)
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/bash\necho "$*" >> jobs\nif [[ "$*" == *"$FAIL_JOB"* ]]; then exit 45; fi\n')
    uv.chmod(0o700)

    def queue(fail, mode="all"):
        env = dict(os.environ, PATH=f"{tmp_path}:/usr/bin:/bin", FAIL_JOB=fail)
        return subprocess.run(["bash", str(script), mode], cwd=tmp_path, env=env, capture_output=True)

    assert queue("never").returncode == 0
    calls = (tmp_path / "jobs").read_text().splitlines()
    assert len(calls) == 6 and "V26-Walk" in calls[0] and "--max_iterations 5000" in calls[0]
    assert "--local" in calls[1] and "--iterations 5000" in calls[1]
    assert all("--evaluate-from" in x for x in calls[2:])
    assert "--stairs" in calls[3] and "V25-Drive" in calls[4] and "V25-Walk" in calls[5]
    assert queue("V26-Walk").returncode == 45
    assert len((tmp_path / "jobs").read_text().splitlines()) == 7
    assert queue("never", "both").returncode == 0
    assert queue("never", "drive_relaxed").returncode == 0
    drive, walk, relaxed = (tmp_path / "jobs").read_text().splitlines()[7:]
    assert "V26-Drive" in drive and "turn_support_scratch" in drive and "relief" not in drive
    assert "V26-Walk" in walk and "relief" not in walk
    assert "V26-Drive" in relaxed and "env.rewards.turn_geometry.params.forward_relief_m=0.01" in relaxed
    assert queue("V26-Drive", "both").returncode == 45
    assert len((tmp_path / "jobs").read_text().splitlines()) == 11
    assert queue("never", "walk_lateral").returncode == 0
    lateral = (tmp_path / "jobs").read_text().splitlines()[11:]
    assert len(lateral) == 1 and "V26-Walk" in lateral[0] and "--max_iterations 5000" in lateral[0]
    assert "lateral_scratch env.rewards.track_lin_vel_xy_exp.params.lateral_error_scale=1.8" in lateral[0]
    assert queue("never", "walk_window").returncode == 0
    window = (tmp_path / "jobs").read_text().splitlines()[12:]
    assert len(window) == 1 and "V26-Walk" in window[0] and "--max_iterations 5000" in window[0]
    assert "window_scratch env.walk_entry_window=true" in window[0] and "lateral_error" not in window[0]


@pytest.mark.parametrize("kind", ("Drive", "Walk"))
def test_cpu_synthetic_ppo(monkeypatch, kind, tmp_path):
    # V25 unit fixture, fresh CPU tensors, no external policy or simulated environments.
    monkeypatch.setattr(v25, "config", config)
    v25.test_ppo(monkeypatch, kind, tmp_path)
