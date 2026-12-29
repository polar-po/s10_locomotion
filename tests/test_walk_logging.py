"""CPU-only checks for passive telemetry and storage. Never loads a policy."""

from types import SimpleNamespace

import pytest
import test_stage1_v27 as v27
import torch
from test_sensor_metrics import RecordingLogger

from s10_locomotion import experiment_reports as reports
from s10_locomotion.sensor_measurements import sample_snapshot
from s10_locomotion.sensor_metrics import PREFIX, SensorMetrics, SensorMetricsLogger

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("revision", [26, 27])
def test_pool_preserves_counts_peaks_and_overview(revision):
    metrics = SensorMetrics(torch.zeros(1, 4))
    metrics.revision, metrics.full_detail = revision, True
    wrapped = RecordingLogger()
    logger = SensorMetricsLogger(wrapped, metrics)
    key = "Tracking/Moving/vx_mps/rmse"
    peak = "Posture/All/tilt_peak_deg"
    for it, error, count, angle in [(22, 1, 1, 53), (23, 3, 3, 7)]:
        for _ in range(count):
            metrics.add(
                {
                    k: (torch.tensor([float(v)]), torch.tensor([True]))
                    for k, v in ((key, error**2), (peak, angle), ("Exposure/stop_seconds", 0.02))
                }
            )
        raw = metrics.reset(torch.tensor([0]))
        logger.process_env_step(None, None, {"log": {PREFIX + k: v for k, v in raw.items()}})
        logger.log(it=it)
    assert not any(k == PREFIX + key for k, _, _ in wrapped.rows)
    assert [v for k, v, _ in wrapped.rows if k == PREFIX + "Overview/Tracking/vx_rmse_mps"] == [1, 3]
    assert [v for k, v, _ in wrapped.rows if k == PREFIX + "Samples/Overview/Tracking/vx_rmse_mps"] == [1, 3]
    logger.log(it=24)  # Last iteration of this bin had no resets.
    values = {k: v for k, v, it in wrapped.rows if it == 24}
    assert values[PREFIX + key] == pytest.approx(7**0.5)
    assert values[PREFIX + "Samples/" + key] == 4
    assert values[PREFIX + peak] == 53
    assert values[PREFIX + "Exposure/stop_seconds"] == pytest.approx(0.08)
    assert PREFIX + "Tracking/Moving/yaw_radps/rmse" not in values
    assert not any(k.startswith(PREFIX + "Samples/Overview/") for k in values)
    size = len(wrapped.rows)
    logger.flush_diagnostics()
    assert len(wrapped.rows) == size


def test_partial_window_and_rare_event_on_interrupt(tmp_path, monkeypatch):
    metrics = SensorMetrics(torch.zeros(1, 4))
    metrics.revision, metrics.full_detail = 27, True
    wrapped = RecordingLogger()
    wrapped.log_dir, wrapped.disable_logs = str(tmp_path), False
    logger = SensorMetricsLogger(wrapped, metrics)
    events = iter([{"gait_leg_forward_hl_cycles": 4, "flip_example_jump": 44}, {"gait_leg_forward_hl_cycles": 7}])
    logger.coverage = SimpleNamespace(enabled=True, iteration_events=lambda: next(events))
    monkeypatch.setattr(reports, "project_directory", lambda: tmp_path)
    monkeypatch.setattr(reports, "source_provenance", lambda _: {})
    exported = []
    monkeypatch.setattr(reports, "export_training_report", lambda *a, **kw: exported.extend(wrapped.rows))
    runner = SimpleNamespace(current_learning_iteration=101, logger=logger)
    with pytest.raises(KeyboardInterrupt), reports.training_report_session(runner, 500):
        metrics.add({"Posture/All/tilt_peak_deg": (torch.tensor([42.0]), torch.tensor([True]))})
        raw = metrics.reset(torch.tensor([0]))
        logger.process_env_step(None, None, {"log": {PREFIX + k: v for k, v in raw.items()}})
        logger.log(it=101)
        logger.log(it=102)
        raise KeyboardInterrupt
    assert ("V27/Events/flip_example_jump", 44, 101) in exported
    assert ("V27/Events/gait_leg_forward_hl_cycles", 11, 102) in exported
    assert (PREFIX + "Posture/All/tilt_peak_deg", 42, 102) in exported
    logger.flush_diagnostics()
    assert wrapped.rows == exported


def test_resumed_run_keeps_event_bins_separate_and_flushes_before_close():
    metrics = SensorMetrics(torch.zeros(1, 4))
    metrics.revision, metrics.full_detail = 27, True
    wrapped = RecordingLogger()
    saved = []
    wrapped.stop_logging_writer = lambda: saved.extend(wrapped.rows)
    logger = SensorMetricsLogger(wrapped, metrics)
    logger.coverage = SimpleNamespace(enabled=True, iteration_events=lambda: {"gait_leg_forward_hr_cycles": 1})
    for i in range(101, 603):
        logger.log(it=i)
    logger.stop_logging_writer()
    cycles = [(it, n) for k, n, it in saved if k.endswith("_cycles")]
    assert sum(n for it, n in cycles if it <= 600) == 500
    assert cycles[-2:] == [(600, 1), (602, 2)]


def test_swing_complete_gap_misses_subset_reset_and_direction(monkeypatch):
    _, t, *_ = v27.fixture(monkeypatch)
    t.coverage.start(500)
    t.stop.zero_()
    t.gait.amplitude.fill_(1)
    t.vel_command_b.zero_()
    t.vel_command_b[:, 0] = torch.tensor([0.8, -0.8, 0.8, 0.8])
    motion = t.coverage.motion
    snap = sample_snapshot(t)
    snap["contact"].zero_()
    snap["wheel_lateral_outward_offset_m"][:, 2] = 0.05
    support = torch.ones((4, 4), dtype=torch.bool)
    monkeypatch.setattr(t, "dynamic_gait_reference", lambda: (support, None))

    def step(stance, height):
        support.fill_(stance)
        snap["wheel_ground_clearance_approx_m"].fill_(height)
        motion.sample(t, snap, torch.ones(4, dtype=torch.bool))

    step(True, 1.0)
    step(False, 0.02)
    motion.reset([2])
    snap["command"][3, 0] = 0.6
    snap["wheel_ground_clearance_approx_m"].fill_(0.06)
    snap["wheel_ground_clearance_approx_m"][0, 2] = torch.nan
    snap["wheel_ground_clearance_approx_m"][1, 2] = 0.01
    motion.sample(t, snap, torch.ones(4, dtype=torch.bool))
    step(True, 1.0)
    ev = t.coverage.iteration_events()
    assert ev["gait_leg_forward_hl_cycles"] == ev["gait_leg_backward_hl_cycles"] == 1
    assert ev["gait_leg_forward_hl_valid"] == 0
    assert ev["gait_leg_forward_fl_peak"] == pytest.approx(0.06)
    assert ev["gait_leg_backward_hl_peak"] == pytest.approx(0.02)
    assert ev["gait_leg_backward_hl_low"] == 1
    assert ev["gait_leg_backward_hl_outward"] == pytest.approx(0.2)
    assert ev["gait_leg_backward_hl_free"] == ev["gait_leg_backward_hl_swing"] == 2
    assert not any(t.coverage.iteration_events().values())
    report = "\n".join(reports._v19_progress({f"V27/Events/{k}": [(1, v, 0)] for k, v in ev.items()}))
    assert "직선 보행 다리별 비교" in report and "6 / 6 / — / 6" in report


def test_knee_exposure_at_pd_rate(monkeypatch):
    _, t, leg, *_ = v27.fixture(monkeypatch)
    t.coverage.start(500)
    motor = leg.motor
    counter = motor.reversals
    t.stop.zero_()
    t.gait.amplitude.fill_(1)
    t.gait.phase.fill_(0.3)
    leg.process_actions(torch.zeros(4, 12))
    counter.contact(torch.zeros(4, 4, dtype=torch.bool), torch.tensor([True, True, True, False]))
    leg.process_actions(torch.zeros(4, 12))
    hl = leg.order[8]
    motor.random_damping[:, hl] = torch.tensor([1.70, 1.71, 1.5, 1.74])
    q = torch.zeros_like(motor.applied_effort)
    flip = torch.zeros_like(q, dtype=torch.bool)
    flip[0, hl] = flip[3, hl] = True
    counter.sample_pd(flip, motor, q, q)
    q[1, hl] = torch.pi / 4
    counter.sample_pd(torch.zeros_like(flip), motor, q, q)
    ev = counter.counters()
    assert ev["knee_bin_hl_high_open_ticks"] == 3 and ev["knee_bin_hl_high_open_hits"] == 1
    assert ev["knee_bin_hl_high_bent_ticks"] == 1 and ev["knee_bin_hl_low_open_ticks"] == 2
    assert sum(x for k, x in ev.items() if k.startswith("knee_bin_hr_")) == 0
    counter.clear()
    assert not any(counter.counters().values())


def test_window_veto_overlap_is_read_only(monkeypatch):
    _, t, *_ = v27.fixture(monkeypatch)
    t.coverage.start(500)
    t.stop.fill_(True)
    t.controller.state.fill_(2)
    h = t.full_hold
    h.active.zero_()
    h.age.fill_(max(h.minimum, h.window))
    h.window_span.fill_(0.45)
    h.history.zero_()
    h.yaw_history.zero_()
    h.yaw_history[:, 0] = 0.04  # mean only
    h.yaw_history[::2, 1:3] = 0.06
    h.yaw_history[1::2, 1:3] = -0.06
    h.history[:, :, 29] = h.yaw_history.square()
    h.yaw_ok[:] = torch.tensor([False, False, False, True])
    h.history[0, 2, 0] = h.p["joint_range"] + 0.01
    h.history[1, 3, 32] = h.p["joint_speed"] + 0.01
    h.checks.fill_(True)
    h.checks[2:, 1] = False
    before = h.history.clone()
    t.coverage.quality.sample(t, sample_snapshot(t), torch.ones(4, dtype=torch.bool))
    ev = t.coverage.iteration_events()
    assert ev["capture_n"] == 4
    assert ev["capture_detail_yaw_rms"] == 2 and ev["capture_detail_yaw_mean"] == 1
    assert ev["capture_detail_yaw_only"] == 2 and ev["capture_detail_both"] == 1
    assert ev["capture_detail_joint_range"] == ev["capture_detail_joint_speed"] == 1
    torch.testing.assert_close(before, h.history)
    report = "\n".join(reports._v19_progress({f"V27/Events/{k}": [(1, v, 0)] for k, v in ev.items()}))
    assert "50.000 / 25.000 / 50.000" in report
    assert "25.000 / 25.000 / 25.000" in report
