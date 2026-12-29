"""Sensor guard, feedback, PPO and deployment regression tests for V23."""

import math

import pytest
import test_stage1_v21 as prior
import test_stage1_v22 as v22
import torch

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.baseline_runner import control_contract, validate_contract
from s10_locomotion.playback import configure_keyboard
from s10_locomotion.playback_terrain import configure_compact_terrain
from s10_locomotion.stop_recovery_cases import make_cases
from s10_locomotion.stop_recovery_evaluation import configure_evaluation
from s10_locomotion.tasks.locomotion.config.s10.stage1.full_holding import LoadAwareFullHolding
from s10_locomotion.training import v19_training_args
from s10_locomotion.wheel_control import HoldingWheelHandover, make_wheel_reference_controller

TASK = "Research-S10-Stage1V23-Drive"
pytestmark = pytest.mark.unit


def training_config():
    overrides = v19_training_args(["--task", TASK])[2:]
    return resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=tuple(overrides))


def test_contract():
    cfg, agent = training_config()
    cfg.validate()
    assert agent.max_iterations == 5000 and agent.experiment_name == "s10_stage1_drive_v23"
    assert cfg.balanced_training and cfg.deceleration_noise_scale == 0.05
    old, _ = v22.training_config()
    old.validate()
    assert old.actions.wheel.holding_blend_s == 0.15 and old.scene.robot.actuators["joint"].damping == 2
    assert "entry_yaw_peak" not in old.commands.base_velocity.stop_profile
    assert old.full_hold["joint_range"] == 0.01
    assert len([r for r in vars(cfg.rewards).values() if hasattr(r, "weight") and r.weight]) == 17
    contract = control_contract(cfg)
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


def test_window_yaw_ignores_one_small_spike_not_persistent_or_peak():
    cfg, _ = training_config()
    w = torch.zeros(4, 4)
    c = make_wheel_reference_controller(
        w, 0.005, 0.005, cfg.commands.base_velocity.stop_profile, "posture_no_wheel_exit"
    )
    g = torch.zeros(4, 3)
    stopped = torch.ones(4, dtype=torch.bool)

    def tick():
        c.update(stopped, stopped, w, torch.ones_like(w), torch.zeros(4, 12), g, g[:, :2], 0.02)

    for i in range(10):
        g[:, 2] = torch.tensor([0.08 if i == 5 else 0, 0.06, 0.11 if i == 5 else 0, 0.0])
        if i == 3:
            c.reset([3], w[[3]])
        tick()
    assert c.holding.tolist() == [True, False, False, False]
    g.zero_()
    for _ in range(6):
        tick()
    assert c.holding.all()
    blend = HoldingWheelHandover(w, 0.005, 0.30, quintic=True)
    blend.previous_state.fill_(1)
    for k in range(61):
        actual = blend.update(c, w, w + 1, 10.0)
        u = k / 60
        torch.testing.assert_close(actual, w + (10 * u**3 - 15 * u**4 + 6 * u**5), atol=2e-6, rtol=1e-5)


def test_full_torque_guard_capture_cancel_and_disturbance():
    cfg, _ = training_config()
    q = torch.zeros(6, 12)
    target = q.clone()
    active = torch.ones(6, dtype=torch.bool)
    w = torch.zeros(6, 4)
    g = torch.zeros(6, 3)
    h = LoadAwareFullHolding(w, 0.02, cfg.full_hold)

    def tick():
        h.advance(active, active, q, target, gyro=g, leg_velocity=torch.zeros_like(q), roll_pitch=g[:, :2], wheels=w)

    for k in range(60):
        target[0, 0] = 0.007 * (-1) ** k
        target[1, 0] = 0.21
        target[2, 0] = 0.02 * (-1) ** k
        target[3, 0] = 0.3 if k == 54 else 0
        g[4, 2] = 0.25 if k == 57 else 0
        if k == 52:
            h.reset([5])
        tick()
    assert h.active.tolist() == [True, False, False, False, False, False]
    torch.testing.assert_close(h.target[0], target[0])
    assert not h.capture_age[1:].any()
    q[0, 0] = 0.06
    for _ in range(5):
        tick()
    assert h.slow_release[0] and not h.active[0]
    assert math.isclose(h.seconds[0].item(), 1.30, abs_tol=1e-6)


def test_balanced_ppo_resume_and_history(monkeypatch, tmp_path):
    monkeypatch.setattr(prior, "training_config", training_config)
    v22.test_ppo_and_history(prior.control_fixture(), tmp_path)


def test_sensor_noise_only_new_frames(monkeypatch):
    monkeypatch.setattr(prior, "training_config", training_config)
    v22.test_noise_is_applied_once_to_new_frame(prior.control_fixture())


def test_stop_denominators_and_summary(monkeypatch):
    from s10_locomotion.experiment_reports import _v19_progress
    from s10_locomotion.sensor_measurements import sample_snapshot

    monkeypatch.setattr(prior, "training_config", training_config)
    env, term, leg, wheel, _ = prior.control_fixture()
    term.scenario[:] = torch.tensor([1, 1, 2, 3])
    term.noise_group[:] = torch.arange(4)
    term.stop.fill_(True)
    term.controller.state.fill_(1)
    leg.process_actions(torch.zeros(4, 12))
    wheel.process_actions(torch.zeros(4, 4))
    cov = term.coverage
    cov.start(1000)
    h = term.full_hold

    def tick():
        cov.sample(term, sample_snapshot(term), torch.ones(4, dtype=torch.bool))

    tick()
    term.controller.state[1:] = 2
    tick()
    h.active[2:] = True
    tick()
    h.active[2] = False
    h.released[2] = True
    tick()
    h.released[2] = False
    h.entered[2] = h.active[2] = True
    tick()
    assert cov.iteration_events()["sensor_stops"] == 0
    cov.segments.close([0, 3])
    term.stop.zero_()
    term.controller.state.zero_()
    h.active.zero_()
    h.entered.zero_()
    tick()
    events = cov.iteration_events()
    assert events["usual_stops"] == 1 and events["usual_wheel_hits"] == 0
    assert events["action_wheel_hits"] == 1 and events["action_full_hits"] == 0
    assert events["sensor_full_hits"] == events["sensor_relatches"] == 1
    assert events["sensor_full_wait_s"] == pytest.approx(0.04)
    assert events["both_stops"] == 0
    assert not any(cov.iteration_events().values())
    lines = _v19_progress({f"V23/Events/{k}": [(500, v, 0)] for k, v in events.items()})
    assert "종료된 자연 정지 구간" in "\n".join(lines)
    assert "V23 다리 PD 인계" in "\n".join(cov.report())


def test_rolling_turn_and_marker(monkeypatch):
    from types import SimpleNamespace

    from s10_locomotion.playback_holding import V23_STATES, HoldingDisplay

    monkeypatch.setattr(prior, "training_config", training_config)
    env, term, _, _, _ = prior.control_fixture()
    term.stop.zero_()
    term.command[:] = torch.tensor([[1, 0, 1], [1, 0, -1], [0, 0, 1], [1, 0, 0]])
    term.robot.data.joint_pos.torch[:, term.leg_ids[1]] -= 1
    geo = env.cfg.rewards.turn_geometry
    result = geo.func(env, **geo.params)
    assert result[0] == result[1] and result[0] > result[2] > result[3] == 0
    term.controller.state[:] = torch.tensor([1, 2, 2, 3])
    term.full_hold.active[2] = True
    display = object.__new__(HoldingDisplay)
    display.term = term
    display.states = V23_STATES
    display.model = lambda: None
    display.writer = SimpleNamespace(model=None)
    display.color_dirty = False
    frame = {}
    display.marker = SimpleNamespace(visualize=frame.update)
    display.update()
    assert frame["marker_indices"].tolist() == [1, 2, 4, 3, 4]
    assert V23_STATES[2][1] != V23_STATES[3][1]
    assert (frame["translations"][4, 2] - frame["translations"][2, 2]).item() == pytest.approx(0.105)


def test_turn_mirror_loss_respects_phase_and_mask():
    from types import SimpleNamespace

    from s10_locomotion.baseline_runner import NOISE_SCALE_KEY, PHASE_KEY
    from s10_locomotion.sensor_symmetry import SensorMirrorLoss

    cfg, _ = training_config()
    mirror = SensorMirrorLoss(cfg, "cpu")
    obs = {
        "policy": torch.zeros(5, 5 * 64),
        NOISE_SCALE_KEY: torch.ones(5, 16),
        PHASE_KEY: torch.tensor([[0], [0], [0], [3], [2]]),
    }
    obs["policy"][:, -64 + 8] = torch.tensor([-1.0, 1.0, 0.0, 1.0, 1.0])
    obs[NOISE_SCALE_KEY][-1] = 0

    class Actor:
        output_distribution_params = (torch.zeros(5, 16),)

        def __call__(self, frames, stochastic_output):
            assert not stochastic_output
            return torch.ones(5, 16)

    value = mirror.compute_loss(Actor(), SimpleNamespace(observations=obs), 5)
    assert value.item() == pytest.approx((2 + 2 + 1 + 1 + 0) / 5)
    assert not mirror.use_data_augmentation
