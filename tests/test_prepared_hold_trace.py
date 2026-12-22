import csv
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rsl_rl.modules.distribution import GaussianDistribution

from s10_locomotion.prepared_hold_trace import (
    aligned_trials,
    capture,
    fixed_angular_report,
    followup_report,
    followup_trial,
    holding_action_sampler,
    write_report,
)


@pytest.fixture
def recording():
    """One prepared entry and recovery, one reset, and one unqualified preparation."""
    ticks = np.arange(1, 81)
    frame = {
        "tick": ticks,
        "mode": np.ones((len(ticks), 3), dtype=int),
        "leg_command_rad": np.zeros((len(ticks), 3, 12)),
        "leg_pd_target_rad": np.zeros((len(ticks), 3, 12)),
        "leg_qd_radps": np.zeros((len(ticks), 3, 12)),
        "leg_applied_nm": np.zeros((len(ticks), 3, 12)),
        "wheel_applied_nm": np.zeros((len(ticks), 3, 4)),
        "gyro_radps": np.zeros((len(ticks), 3, 3)),
    }
    frame["mode"][8:20, :2] = 2
    frame["mode"][20:24, 0] = 3
    frame["mode"][24:, 0] = 2  # Subsequent Holding must not contribute to first-entry stats.
    frame["leg_command_rad"][8:, 0, 4] = 0.02
    frame["leg_pd_target_rad"][10:, 0, 4] = 0.02
    frame["gyro_radps"][12:20, 0, 1] = -0.7
    frame["gyro_radps"][24:, 0, 1] = 3.0
    frame["wheel_applied_nm"][20:, 0, 2] = 5.0

    boundary = {
        "tick": ticks[3::4],
        "prepared_entry": np.zeros((20, 3), dtype=bool),
        "mode": np.ones((20, 3), dtype=int),
        "causes": np.zeros((20, 3, 4), dtype=bool),
        "reset": np.zeros((20, 3), dtype=bool),
    }
    boundary["prepared_entry"][1, :2] = True
    boundary["mode"][1:4, :2] = 2
    boundary["mode"][4, 0] = 3
    boundary["causes"][4, 0, 0] = True
    boundary["mode"][5:, 0] = 2
    boundary["reset"][3, 1] = True
    info = {"env_ids": [6, 8, 9], "terrain_levels": [2, 3, 4], "terrain_columns": [1, 3, 2]}
    return info, frame, boundary


def test_trace_times_distinguish_command_actuation_gyro_and_recovery(recording):
    (event, trial), (reset, reset_trace), (no_entry, empty_trace) = aligned_trials(*recording, 0.005, 0.5)
    assert event["entry_s"] == pytest.approx(0.04)
    assert event["leg_command_ms"] == pytest.approx(0.0)
    assert event["leg_pd_target_ms"] == pytest.approx(10.0)
    assert event["gyro_over_limit_ms"] == pytest.approx(25.0)
    assert event["recovery_ms"] == pytest.approx(60.0)
    assert event["recovery_causes"] == "gyro"
    assert event["peak_gyro_holding_radps"] == pytest.approx(0.7)
    assert "wheel_torque_change_ms" not in event
    assert np.allclose(trial["state_ms"] - trial["target_ms"], 5.0)
    assert reset["outcome"] == "reset_in_window"
    assert reset_trace["state_ms"][-1] == pytest.approx(40.0)
    assert no_entry["outcome"] == "no_prepared_entry"
    assert empty_trace is None


def test_trace_outputs_include_raw_trials_and_plot(tmp_path, recording):
    metadata = {"physics_dt_s": 0.005, "gyro_exit_radps": 0.5, "action_mode": "sampled", "iteration": 999}
    write_report(tmp_path, metadata, *recording)
    with (tmp_path / "events.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["outcome"] for row in rows] == ["recovery_in_window", "reset_in_window", "no_prepared_entry"]
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Holding 진입 2개, 300ms 이내 Recovery 1개" in report
    assert "| 다리 지연 후 목표각 | 1 | 0 | 0 |" in report
    assert (tmp_path / "handover.png").stat().st_size > 0
    with np.load(tmp_path / "trace.npz") as raw:
        assert raw["gyro_radps"].shape == (80, 3, 3)
        assert raw["boundary_prepared_entry"][1].tolist() == [True, True, False]


@pytest.mark.parametrize("fixed_angular", [False, True])
def test_capture_uses_training_mask_and_post_physics_state(fixed_angular):
    def actuator(name, index):
        return SimpleNamespace(
            joint_names=[name],
            joint_indices=[index],
            positions_delay_buffer=SimpleNamespace(compute=lambda value: value - 0.5),
            applied_effort=torch.zeros(2, 1),
        )

    leg, wheel = actuator("leg", 0), actuator("wheel", 1)
    initial_delay = leg.positions_delay_buffer.compute
    data = SimpleNamespace(joint_vel=torch.zeros(2, 2), root_ang_vel_b=torch.zeros(2, 3))
    term = SimpleNamespace(
        cfg=SimpleNamespace(preparation_timeout_s=0.01),
        robot=SimpleNamespace(joint_names=["leg", "wheel"], actuators={"joint": leg, "wheel": wheel}, data=data),
        preparing=torch.tensor([True, False]),
        prepared_entry=torch.zeros(2, dtype=torch.bool),
        stop=torch.tensor([True, False]),
        disturbance_kind=torch.tensor([1, 0]),
        pending_disturbance=torch.zeros(2, dtype=torch.long),
        restart_on_recovery=torch.ones(2, dtype=torch.bool),
        _sample_disturbance_directions=lambda env_ids: None,
        controller=SimpleNamespace(state=torch.ones(2, dtype=torch.long), ready_age=torch.zeros(2)),
        diagnostics=SimpleNamespace(last_causes=torch.zeros(2, 4, dtype=torch.bool), hold_age=torch.zeros(2)),
    )
    wheel_action = SimpleNamespace(joint_ids=[1], holding_handover=SimpleNamespace(spring=torch.zeros(2, 1)))

    def update(dt):
        data.root_ang_vel_b[:, 1] = env._sim_step_counter

    scene = SimpleNamespace(
        update=update,
        terrain=SimpleNamespace(terrain_levels=torch.tensor([1, 2]), terrain_types=torch.tensor([1, 1])),
    )
    env = SimpleNamespace(
        _physics_handles_decimation=False,
        _sim_step_counter=40,
        step_dt=0.01,
        scene=scene,
        command_manager=SimpleNamespace(get_term=lambda name: term),
        action_manager=SimpleNamespace(
            get_term=lambda name: wheel_action, active_terms=["joint_pos", "wheel"], action_term_dim=[1, 1]
        ),
    )

    def step(action):
        for _ in range(2):
            env._sim_step_counter += 1
            leg.applied_effort = leg.positions_delay_buffer.compute(action[:, :1])
            wheel.applied_effort = wheel.positions_delay_buffer.compute(action[:, 1:])
            scene.update(dt=0.005)
        term.prepared_entry[:] = term.preparing
        term.controller.state[term.preparing] = 2
        term.preparing[:] = False
        if fixed_angular:
            number = (env._sim_step_counter - 40) // 2
            term.pending_disturbance[0] = 2 if number == 2 else 0
            if number >= 3:
                term.controller.state[0] = 3
        return None, None, torch.zeros(2, dtype=torch.bool), None

    def policy(obs, *, stochastic_output):
        assert stochastic_output
        return torch.ones(2, 2)

    class FrozenActor:
        distribution = GaussianDistribution(2, init_std=0.2)
        is_recurrent = False

        def __call__(self, obs, *, stochastic_output):
            assert not stochastic_output
            return torch.ones(2, 2)

    wrapped = SimpleNamespace(device="cpu", unwrapped=env, get_observations=lambda: None, step=step)
    actor = FrozenActor() if fixed_angular else policy
    runner = SimpleNamespace(load=lambda *args, **kwargs: None, get_inference_policy=lambda device: actor)
    options = {"fixed_angular": True, "noise_scale": 0.25, "recovery_noise_scale": 0.5} if fixed_angular else {}
    info, frames, boundaries = capture(wrapped, runner, "fake.pt", "sampled", **options)
    assert info["env_ids"] == [0]
    assert frames["mode"][:3, 0].tolist() == [1, 1, 2]
    assert frames["leg_command_rad"][:2, 0, 0].tolist() == [0.0, 0.0]
    np.testing.assert_allclose(frames["leg_pd_target_rad"], frames["leg_command_rad"] - 0.5)
    if fixed_angular:
        assert info["disturbance_direction"] == ["roll+"]
        assert boundaries["pending_disturbance"][:4, 0].tolist() == [0, 2, 0, 0]
        assert boundaries["action_leg_noise_scale"][:4, 0].tolist() == [1.0, 0.25, 0.25, 0.5]
    else:
        assert frames["leg_command_rad"][2, 0, 0] == 1.0
    assert frames["gyro_radps"][:3, 0, 1].tolist() == [41.0, 42.0, 43.0]
    assert boundaries["prepared_entry"][:2, 0].tolist() == [True, False]
    assert leg.positions_delay_buffer.compute is initial_delay
    assert scene.update is update


def test_holding_noise_pairs_random_draws_and_only_scales_the_leg_slice():
    class Actor:
        distribution = GaussianDistribution(4, init_std=0.2)
        is_recurrent = False

        def __call__(self, obs, *, stochastic_output):
            assert not stochastic_output
            return obs

    manager = SimpleNamespace(active_terms=["wheel", "joint_pos"], action_term_dim=[2, 2])
    mean = torch.full((5, 4), 0.7)
    states = torch.tensor([2, 2, 2, 3, 0])
    hold_age = torch.tensor([0.0, 0.14, 0.16, 0.0, 0.0])
    rng_before = torch.get_rng_state()
    baseline = holding_action_sampler(Actor(), manager, "cpu", 42, 1.0, None)
    early = holding_action_sampler(Actor(), manager, "cpu", 42, 0.25, 0.15)
    sustained = holding_action_sampler(Actor(), manager, "cpu", 42, 0.5, None)
    baseline_action, _ = baseline(mean, states, hold_age)
    for sampler, expected in ((early, [0.25, 0.25, 1, 1, 1]), (sustained, [0.5, 0.5, 0.5, 1, 1])):
        action, factor = sampler(mean, states, hold_age)
        torch.testing.assert_close(factor, torch.tensor(expected, dtype=torch.float32))
        torch.testing.assert_close(action[:, :2], baseline_action[:, :2])
        torch.testing.assert_close(
            action[:, 2:] - mean[:, 2:], (baseline_action[:, 2:] - mean[:, 2:]) * factor[:, None]
        )
    assert torch.equal(torch.get_rng_state(), rng_before)

    recovery = holding_action_sampler(Actor(), manager, "cpu", 42, 0.5, None, recovery_scale=0.25)
    same_baseline = holding_action_sampler(Actor(), manager, "cpu", 42, 0.5, None, recovery_scale=1.0)
    states = torch.tensor([2, 3, 3, 0, 2])
    pushed = torch.tensor([True, False, True, True, False])
    action, factor = recovery(mean, states, hold_age, pushed)
    original, _ = same_baseline(mean, states, hold_age, pushed)
    torch.testing.assert_close(factor, torch.tensor([0.5, 1.0, 0.25, 1.0, 0.5]))
    torch.testing.assert_close(action[:, :2], original[:, :2])
    torch.testing.assert_close(action[[0, 1, 3, 4]], original[[0, 1, 3, 4]])
    torch.testing.assert_close(action[2, 2:] - mean[2, 2:], (original[2, 2:] - mean[2, 2:]) * 0.25)


@pytest.fixture
def long_recording():
    steps = 160
    return {
        "tick": np.arange(1, steps + 1),
        "mode": np.full((steps, 1), 2),
        "stop": np.ones((steps, 1), dtype=bool),
        "reset": np.zeros((steps, 1), dtype=bool),
        "pending_disturbance": np.zeros((steps, 1), dtype=int),
    }, {
        "followup_s": 3.0,
        "disturbance_gate_s": 0.9,
        "disturbance_observe_s": 0.7,
        "recovery_return_s": 1.0,
        "holding_leg_noise_scale": 0.25,
        "holding_leg_noise_for_s": 0.15,
        "action_noise_seed": 42,
    }


def test_followup_counts_the_applied_push_and_same_stop_recovery_return(long_recording):
    boundaries, metadata = long_recording
    boundaries["pending_disturbance"][45:48, 0] = 2
    boundaries["mode"][48:55, 0] = 3
    event = followup_trial(boundaries, 0, 0, 0.02, metadata)
    assert event["held_to_disturbance_gate"] is True
    assert event["initial_hold_ms"] == pytest.approx(960)
    assert event["disturbance_at_ms"] == pytest.approx(900)
    assert event["disturbance_recovery_ms"] == pytest.approx(60)
    assert event["return_after_recovery_ms"] == pytest.approx(140)
    assert event["disturbance_recovery_outcome"] == "returned"
    report = followup_report([{**event, "assigned_disturbance": "strong"}], metadata)
    assert "| 강 | 1 | 1 | 0 | 1 | 1/1 | 0 | 0 | 0 | 0 |" in report


@pytest.mark.parametrize(
    ("final_state", "outcome"),
    [("restart", "restart"), ("reset", "reset"), ("recording_end", "censored"), ("continued", "no_return")],
)
def test_followup_separates_restart_reset_and_censored_recoveries(long_recording, final_state, outcome):
    boundaries, metadata = long_recording
    boundaries["pending_disturbance"][45:48, 0] = 2
    boundaries["mode"][48:, 0] = 3
    if final_state == "restart":
        boundaries["stop"][54:70, 0] = False
        boundaries["mode"][54:70, 0] = 0
        boundaries["mode"][70:, 0] = 2
    if final_state == "reset":
        boundaries["reset"][54, 0] = True
        boundaries["mode"][55:, 0] = 2
    if final_state == "recording_end":
        metadata["followup_s"] = 1.2
    event = followup_trial(boundaries, 0, 0, 0.02, metadata)
    assert event["disturbance_recovery_outcome"] == outcome
    assert "return_after_recovery_ms" not in event


def test_followup_rejects_disturbance_after_the_first_episode_and_marks_short_holding(long_recording):
    boundaries, metadata = long_recording
    boundaries["reset"][20, 0] = True
    boundaries["pending_disturbance"][77:80, 0] = 1
    event = followup_trial(boundaries, 0, 0, 0.02, metadata)
    assert event["held_to_disturbance_gate"] is False
    assert event["initial_hold_end"] == "reset"
    assert "disturbance" not in event


def test_followup_counts_staying_in_holding_after_a_weak_disturbance(long_recording):
    boundaries, metadata = long_recording
    boundaries["pending_disturbance"][45:80, 0] = 1
    event = followup_trial(boundaries, 0, 0, 0.02, metadata)
    assert event["disturbance_outcome"] == "stayed_holding"
    assert "disturbance_recovery_outcome" not in event


def test_followup_report_preserves_event_columns_and_censors_short_recordings(tmp_path, recording, long_recording):
    info, frames, boundaries = recording
    info["assigned_disturbance"] = ["weak", "strong", "none"]
    boundaries["stop"] = np.ones_like(boundaries["reset"])
    boundaries["pending_disturbance"] = np.zeros_like(boundaries["mode"])
    _, metadata = long_recording
    metadata.update(physics_dt_s=0.005, gyro_exit_radps=0.5, action_mode="sampled", iteration=999)
    write_report(tmp_path, metadata, info, frames, boundaries)
    with (tmp_path / "events.csv").open(newline="", encoding="utf-8") as stream:
        events = list(csv.DictReader(stream))
    assert events[0]["initial_hold_end"] == "recovery"
    assert events[1]["initial_hold_end"] == "reset"
    assert events[2]["assigned_disturbance"] == "none"
    assert events[2]["initial_hold_end"] == ""
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "첫 Holding 900ms 이상 유지 0/2개" in report


@pytest.mark.parametrize(("next_recovery", "outcome"), [(None, "held"), (79, "recovery"), (81, "held")])
def test_fixed_disturbance_requires_sustained_holding_after_return(long_recording, next_recovery, outcome):
    boundaries, metadata = long_recording
    boundaries["pending_disturbance"][45:48, 0] = 2
    boundaries["mode"][48:55, 0] = 3
    boundaries["holding_ready_s"] = np.zeros_like(boundaries["mode"], dtype=float)
    boundaries["holding_ready_s"][54, 0] = 0.18
    if next_recovery is not None:
        boundaries["mode"][next_recovery:, 0] = 3
    metadata.update(
        action_mode="sampled", fixed_disturbance_radps=1.05, recovery_leg_noise_scale=0.25, return_hold_s=0.5
    )
    event = followup_trial(boundaries, 0, 0, 0.02, metadata)
    assert event["disturbance_recovery_outcome"] == "returned"
    assert event["recovery_peak_ready_ms"] == pytest.approx(180)
    assert event["post_return_hold_outcome"] == outcome
    report = fixed_angular_report([{**event, "disturbance_direction": "pitch-"}], metadata)
    assert f"| pitch- | 1 | 1 | 1 | 1 | {int(outcome == 'held')} | 0 |" in report
