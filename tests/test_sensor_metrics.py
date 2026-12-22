"""CPU/synthetic metrics tests; no physics or trained-policy execution."""

import copy
from types import SimpleNamespace

import pytest
import torch
from test_stage1 import tensor_view
from test_stage1_v17 import fixture

from s10_locomotion.baseline_runner import control_contract
from s10_locomotion.sensor_measurements import ground_measurements, sample_snapshot
from s10_locomotion.sensor_metrics import PREFIX, RAW_PREFIX, SensorMetrics, SensorMetricsLogger
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v18 import S10Stage1DriveV18EnvCfg

pytestmark = pytest.mark.unit


def summary(metrics, raw):
    return metrics.reduce(*(raw[f"_diagnostic_raw/{name}"] for name in ("sums", "counts", "peaks")))


def prepared(count=1, walking=False):
    env, term, action = fixture(count=count, walking=walking)
    term.diagnostics.reset(torch.arange(count))
    term.controller.reset(torch.arange(count), torch.zeros(count, 4))
    term.requested.zero_()
    term.command.zero_()
    term.stop.fill_(True)
    term._update_command()
    term.controller.ready_age.zero_()  # t=0 has no elapsed physical interval.
    return env, term, action


def tick(env, term):
    env.episode_length_buf += 1
    env.common_step_counter += 1
    term._update_metrics()
    term._update_command()


def test_conditioned_tracking_pools_squared_errors_and_excludes_stop_and_reset():
    env, term, _ = prepared(count=3)
    s = sample_snapshot(term)
    s["stop"] = torch.tensor([False, False, True])
    s["mode"] = torch.tensor([0, 0, 2])
    s["command"] = torch.zeros(3, 3)
    s["command"][:, 0] = torch.tensor([0.5, 1.5, 0])
    s["velocity"][:, 0] = torch.tensor([1.5, 4.5, 100])
    term.diagnostics.sample(s, torch.tensor([True, True, True]), 0.02)
    for _ in range(2):
        term.diagnostics.sample(s, torch.tensor([False, True, True]), 0.02)
    values = summary(term.diagnostics, term.diagnostics.reset(torch.arange(3)))
    assert values["Tracking/Moving/vx_mps/rmse"] == pytest.approx((28 / 4) ** 0.5)
    assert values["Tracking/Moving/vx_mps/bias"] == pytest.approx(2.5)
    assert values["Samples/Tracking/Moving/vx_mps/rmse"] == 4
    assert values["Tracking/Speed_ge10/seconds"] == pytest.approx(0.06)
    assert "Tracking/Backward/vx_mps/rmse" not in values
    assert values["Samples/Tracking/Backward/vx_mps/rmse"] == 0


def test_v18_posture_samples_separate_legs_turns_terrain_and_ground_clearance():
    env, term, _ = fixture(count=6, cfg=S10Stage1DriveV18EnvCfg())
    data = term.robot.data
    env.scene.terrain.terrain_types[:] = torch.tensor([0, 8, 14, 17, 8, 0])
    wheels = data.body_pos_w.torch
    wheels[:, :, :2] = term.gait.nominal
    wheels[:, :, 2] = 0.081
    wheels[0, 0, 1] += 0.07  # FL outward
    wheels[1, 1, 1] += 0.04  # FR inward
    wheels[5, 0, 1] += 1.0   # unobserved reset interval
    wheels[0, 0, 2] += 0.025
    hits = wheels.clone()
    hits[:, :, 2] = 0
    hits[3] = torch.inf
    env.scene["height_scanner"].data.ray_hits_w = tensor_view(hits)
    forces = env.scene["contact_forces"].data.net_forces_w_history.torch
    forces[:, :, :, 2] = 20
    forces[0, :, 0] = 0
    forces[3, :, 3] = 0
    joint = term.leg_ids[0]
    data.joint_pos.torch[0, joint] = data.default_joint_pos.torch[0, joint] + torch.deg2rad(torch.tensor(16.0))
    data.applied_torque.torch[0, joint] = 8
    data.root_ang_vel_b.torch[0] = torch.tensor([0.3, 0.4, 2.0])
    term.requested[:] = torch.tensor(
        [[0, 0, 0.7], [0, 0, -0.8], [0.6, 0, 0.4], [-0.6, 0, -0.4], [0.6, 0, 0], [0, 0, 0.2]]
    )
    term._update_command()
    env.episode_length_buf.zero_()
    env.episode_length_buf[:5] = 1
    term._update_metrics()
    values = summary(term.diagnostics, term.diagnostics.reset(torch.arange(6)))
    left = "Posture/ByCommand/PureYawLeft"
    right = "Posture/ByCommand/PureYawRight"
    assert values[f"{left}/fl/wheel_center_body_y_m"] == pytest.approx(0.251191)
    assert values[f"{left}/fl/wheel_center_body_z_m"] == pytest.approx(-0.294)
    assert values[f"{left}/fl/lateral_outward_peak_m"] == pytest.approx(0.07)
    assert values[f"{right}/fr/lateral_inward_peak_m"] == pytest.approx(0.04)
    assert values[f"{left}/fl/hipx_error_peak_deg"] == pytest.approx(16)
    assert values[f"{left}/fl/hipx_torque_rms_nm"] == pytest.approx(8)
    assert values[f"{left}/roll_pitch_rate_rms_radps"] == pytest.approx(0.5)
    assert values[f"{left}/four_contact_fraction"] == 0
    assert values[f"{left}/fl/clearance_when_unloaded_peak_approx_m"] == pytest.approx(0.025)
    assert values[f"Samples/{left}/fr/clearance_when_unloaded_peak_approx_m"] == 0
    key = "Posture/ByCommand/CombinedRight/hr/clearance_when_unloaded_peak_approx_m"
    assert values[f"Samples/{key}"] == 0 and key not in values
    assert values["Posture/ByTerrain/flat/PureYaw/seconds"] == pytest.approx(0.02)
    assert values["Samples/Posture/ByTerrain/flat/PureYaw/seconds"] == 1
    assert values["Posture/ByTerrain/low_rough/PureYaw/fr/lateral_inward_peak_m"] == pytest.approx(0.04)
    assert values["Posture/ByTerrain/slope/Combined/seconds"] == pytest.approx(0.02)
    assert values["Posture/ByTerrain/slope_inv/Combined/seconds"] == pytest.approx(0.02)
    assert values["Posture/ByTerrain/flat/Combined/seconds"] == 0
    assert "Posture/ByTerrain/flat/Combined/four_contact_fraction" not in values


@pytest.mark.parametrize("walking", [False, True])
def test_holding_latency_occupancy_and_no_wheel_block(walking):
    env, term, _ = prepared(walking=walking)
    env.scene["robot"].data.joint_vel.torch[:, term.wheel_joint_ids] = 5
    for _ in range(10):
        tick(env, term)
    assert term.controller.holding.all()
    for _ in range(5):
        tick(env, term)
    values = summary(term.diagnostics, term.diagnostics.reset(torch.tensor([0])))
    assert values["Stop/Entry/first_holding_latency_s"] == pytest.approx(0.20)
    assert values["Stop/Entry/blocked_wheel_fraction"] == 0
    assert values["Stop/Events/holding_entries"] == 1
    assert values["State/Holding/fraction_of_stop"] == pytest.approx(1 / 3)
    assert "Stop/Recovery/duration_s" not in values
    assert values["Stop/Events/segments_censored_reset"] == 1
    assert values["Stop/Events/segments_without_holding"] == 0


def test_recovery_uses_actual_active_dwell_cause_and_counts_return():
    env, term, _ = prepared()
    for _ in range(10):
        tick(env, term)
    env.scene["robot"].data.root_ang_vel_b.torch[:, 0] = 0.6
    tick(env, term)
    assert term.controller.holding.all()
    tick(env, term)
    assert term.controller.state.item() == 3
    env.scene["robot"].data.root_ang_vel_b.torch.zero_()
    for _ in range(10):
        tick(env, term)
    assert term.controller.holding.all()
    values = summary(term.diagnostics, term.diagnostics.reset(torch.tensor([0])))
    assert values["Stop/Events/recovery_entries"] == 1
    assert values["Stop/Events/recovery_returned"] == 1
    assert values["Stop/Recovery/cause_gyro_count"] == 1
    assert values["Stop/Recovery/cause_wheel_count"] == 0
    assert values["Stop/Recovery/duration_s"] == pytest.approx(0.2)
    assert values["Stop/Recovery/returned_fraction_of_entries"] == 1
    assert values["Stop/Events/holding_entries"] == 2
    assert values["Samples/Stop/Entry/first_holding_latency_s"] == 1


def test_move_command_is_normal_holding_exit_and_closes_stop_segment():
    env, term, _ = prepared()
    for _ in range(15):
        tick(env, term)
    env.scene["robot"].data.root_pos_w.torch[:, 0] = 0.1
    term.requested[:, 0] = 0.3
    tick(env, term)
    values = summary(term.diagnostics, term.diagnostics.reset(torch.tensor([0])))
    assert values["Stop/Events/holding_exits_move"] == 1
    assert values["Stop/Events/recovery_entries"] == 0
    assert values["Stop/Events/segments_completed"] == 1
    assert values["Stop/WholeSegment/final_displacement_m"] == pytest.approx(0.1)
    assert values["Stop/WholeSegment/path_length_m"] == pytest.approx(0.1)
    assert values["Stop/Events/segments_censored_reset"] == 0


def test_partial_reset_does_not_leak_teleport_or_clear_other_env():
    env, term, _ = prepared(count=2)
    tick(env, term)
    before = term.diagnostics.sums[1].clone()
    term.reset(torch.tensor([0]))
    torch.testing.assert_close(term.diagnostics.sums[1], before)
    env.scene["robot"].data.root_pos_w.torch[0, 0] = 100
    env.episode_length_buf[0] = 0
    term._update_metrics()
    assert term.diagnostics.sums[0].eq(0).all()
    term._update_command()
    env.episode_length_buf[0] = 1
    tick(env, term)
    assert term.diagnostics.path[0] == 0


def test_simultaneous_recovery_causes_are_all_counted():
    env, term, _ = prepared()
    for _ in range(10):
        tick(env, term)
    term.controller.exit_age[:, (0, 2)] = 0.1
    env.scene["robot"].data.root_ang_vel_b.torch[:, 0] = 0.6
    env.scene["robot"].data.joint_pos.torch[:, term.wheel_joint_ids] += 0.6
    tick(env, term)
    values = summary(term.diagnostics, term.diagnostics.reset(torch.tensor([0])))
    assert values["Stop/Events/recovery_entries"] == 1
    assert values["Stop/Recovery/cause_gyro_count"] == 1
    assert values["Stop/Recovery/cause_displacement_count"] == 1
    assert values["Stop/Events/recovery_censored_reset"] == 1
    assert "Stop/Recovery/duration_s" not in values


def test_no_control_contract_rng_or_physical_state_mutation():
    env, term, _ = prepared()
    contract = copy.deepcopy(control_contract(env.cfg))
    controller = {k: v.clone() for k, v in vars(term.controller).items() if isinstance(v, torch.Tensor)}
    rng = torch.random.get_rng_state().clone()
    before = env.scene["robot"].data.joint_pos.torch.clone()
    term._update_metrics()
    assert contract == control_contract(env.cfg)
    torch.testing.assert_close(rng, torch.random.get_rng_state())
    torch.testing.assert_close(before, env.scene["robot"].data.joint_pos.torch)
    for key, value in controller.items():
        torch.testing.assert_close(value, getattr(term.controller, key))


def test_ground_plane_and_pure_rolling_are_not_reported_as_slip():
    env, term, _ = prepared()
    d = env.scene["robot"].data
    wheels = d.body_pos_w.torch
    hits = wheels.clone()
    hits[:, :, 2] = 0
    env.scene["height_scanner"].data.ray_hits_w = tensor_view(hits)
    d.body_link_lin_vel_w = tensor_view(torch.zeros(1, 4, 3))
    d.body_ang_vel_w = tensor_view(torch.zeros(1, 4, 3))
    d.body_link_lin_vel_w.torch[:, :, 0] = 0.081
    d.body_ang_vel_w.torch[:, :, 1] = 1
    s = ground_measurements(term, wheels)
    assert s["ground_plane_valid_fraction"].item() == 1
    torch.testing.assert_close(s["slip_approx"], torch.zeros(1, 4), atol=1e-7, rtol=0)
    d.body_ang_vel_w.torch.zero_()
    assert ground_measurements(term, wheels)["slip_approx"].mean() == pytest.approx(0.081)
    env.scene["height_scanner"].data.ray_hits_w.torch.fill_(float("inf"))
    s = ground_measurements(term, wheels)
    assert s["ground_plane_valid_fraction"].item() == 0
    assert s["slip_approx"].isnan().all()
    assert s["height"].isnan().all()


def test_joint_clipping_mapping_respects_actuator_joint_indices_and_strength():
    env, term, _ = prepared()
    d = env.scene["robot"].data
    ids = term.leg_ids[::3] + term.leg_ids[1::3] + term.leg_ids[2::3]
    request = torch.zeros(1, 12)
    request[0, 1] = 100
    applied = request.clamp_max(50) * 0.8
    env.scene["robot"].actuators["joint"] = SimpleNamespace(
        joint_indices=ids,
        computed_effort=request,
        applied_effort=applied,
        motor_strength=torch.full((1, 12), 0.8),
        actuator_effort_limit=torch.full((1, 12), 50.0),
    )
    d.applied_torque.torch[:, ids] = applied
    s = sample_snapshot(term)
    assert s["clipped"][0, 3] == 1  # FR hipx in diagnostic leg-major order.
    assert s["clipped"][0, 1] == 0
    assert s["torque_fraction"][0, 3] == 1


class RecordingLogger:
    def __init__(self):
        self.ep_extras = []
        self.rows = []
        self.writer = SimpleNamespace(add_scalar=lambda k, v, it: self.rows.append((k, v, it)))
        self.console = []

    def process_env_step(self, rewards, dones, extras, intrinsic_rewards=None):
        self.ep_extras.append(extras["log"])

    def log(self, it, **kwargs):
        self.console += self.ep_extras
        for ep in self.ep_extras:
            for k, v in ep.items():
                self.writer.add_scalar(k, v, it)
        self.ep_extras.clear()


def test_logger_pools_raw_batches_once_across_steps_and_iterations_and_keeps_console_small():
    metrics = SensorMetrics(torch.zeros(1, 4))
    wrapped = RecordingLogger()
    logger = SensorMetricsLogger(wrapped, metrics)
    key = "Tracking/Moving/vx_mps/rmse"

    def emit(error, repeats):
        for _ in range(repeats):
            metrics.add({key: (torch.tensor([error**2]), torch.tensor([True]))})
        raw = metrics.reset(torch.tensor([0]))
        return {"log": {PREFIX + k: v for k, v in raw.items()}}

    first = emit(1, 1)
    for _ in range(3):
        logger.process_env_step(None, None, first)
    second = emit(3, 3)
    logger.process_env_step(None, None, second)
    logger.log(it=0)
    values = {k: v for k, v, _ in wrapped.rows}
    assert values[PREFIX + key] == pytest.approx(7**0.5)
    assert values[PREFIX + "Samples/" + key] == 4
    assert not any(RAW_PREFIX in k for ep in wrapped.console for k in ep)
    assert all("Overview/" in k for ep in wrapped.console for k in ep)
    wrapped.rows.clear()
    logger.process_env_step(None, None, second)  # stale extras retained by Lab.
    logger.log(it=1)
    assert wrapped.rows == []


def trace_fixture():
    import numpy as np

    steps = 30
    return {
        "command_body": np.zeros((steps, 1, 3)),
        "velocity_body": np.zeros((steps, 1, 3)),
        "root_position": np.zeros((steps, 1, 3)),
        "roll_pitch": np.zeros((steps, 1, 2)),
        "mode": np.full((steps, 1, 1), 2),
        "reset": np.zeros((steps, 1), dtype=bool),
    }


def test_offline_stop_segments_exclude_reset_teleports_and_classify_censoring():
    from s10_locomotion.sensor_metric_analysis import analyze_sensor_trace

    rows = trace_fixture()
    rows["reset"][9, 0] = True
    rows["root_position"][10:, 0, 0] = 100
    rows["mode"][12:15, 0, 0] = 3
    rows["command_body"][20:, 0, 0] = 0.3
    rows["mode"][20:, 0, 0] = 0
    report = analyze_sensor_trace(rows, 0, 0.02)
    assert len(report["stop_segments"]) == 2
    assert report["stop_segments"][0]["end"] == "reset"
    assert report["stop_segments"][1]["end"] == "move_command"
    assert all(s["path_length_observed_m"] == 0 for s in report["stop_segments"])
    assert report["recovery_episodes"][0]["return_time_s"] == pytest.approx(0.06)
    assert len(report["transitions"]) == 3


def test_fixed_response_requires_dwell_and_does_not_fill_unreached_with_zero():
    from s10_locomotion.sensor_metric_analysis import analyze_sensor_trace

    rows = trace_fixture()
    rows["command_body"][5:, 0, 0] = 0.3
    report = analyze_sensor_trace(rows, 0, 0.02)
    assert report["fixed_command_responses"][0]["settling_time_s"] is None
    rows["velocity_body"][8:, 0, 0] = 0.3
    report = analyze_sensor_trace(rows, 0, 0.02)
    assert report["fixed_command_responses"][0]["settling_time_s"] == pytest.approx(0.26)
    assert report["fixed_command_responses"][0]["overshoot"] == 0


def test_new_training_report_groups_metrics_and_keeps_last_sample_iteration(tmp_path):
    from s10_locomotion.experiment_reports import _metrics, _sensor_metric_tables

    posture = "Posture/ByCommand/CombinedLeft/fl/wheel_center_body_y_m"
    metrics = _metrics(
        {
            PREFIX + "Overview/Tracking/vx_rmse_mps": [(2, 0.1, 0)],
            PREFIX + "Stop/Recovery/duration_s": [(2, 0.4, 0)],
            PREFIX + "Samples/Stop/Recovery/duration_s": [(2, 3, 0), (3, 0, 0)],
            PREFIX + posture: [(2, 0.24, 0)],
            PREFIX + "Samples/" + posture: [(2, 4, 0)],
        },
        3,
        500,
    )
    _sensor_metric_tables(tmp_path, metrics, tmp_path)
    import csv

    with (tmp_path / "metrics/stop.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["last_iteration"] == "2"
    assert row["sample_count_iteration"] == "3"
    assert float(row["last_sample_count"]) == 0
    assert (tmp_path / "metrics/overview.csv").is_file()
    with (tmp_path / "metrics/posture.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["metric"] == posture
    assert float(row["last_sample_count"]) == 4


@pytest.mark.parametrize("csv_input", [False, True])
def test_offline_export_reads_saved_npz_and_keyboard_csv_without_simulation(tmp_path, csv_input):
    import csv
    import json
    import runpy
    from pathlib import Path

    import numpy as np

    module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/export_sensor_metrics.py"))
    arrays = trace_fixture()
    source = tmp_path / ("trace.csv" if csv_input else "trace.npz")
    if csv_input:
        records = []
        for i in range(len(arrays["reset"])):
            row = {"reset": int(arrays["reset"][i, 0]), "time_s": i * 0.02}
            for key, array in arrays.items():
                if key != "reset":
                    for j, value in enumerate(array[i, 0].reshape(-1)):
                        row[f"{key}_{j}"] = value
            records.append(row)
        with source.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    else:
        np.savez(source, **arrays)
    output = tmp_path / "summary"
    module["main"](["--trace", str(source), "--dt", ".02", "--output", str(output)])
    report = json.loads((output / "metrics.json").read_text())[0]
    assert report["stop_segments"][0]["end"] == "trace_end"
    assert report["state"]["Holding"]["speed_mps"]["mean"] == 0
    assert (output / "stop_segments.csv").is_file()
    with pytest.raises(SystemExit):
        module["main"](["--trace", str(source), "--dt", ".02", "--output", str(output)])


def test_yaw_change_unwraps_pi_crossing_without_reset_jump():
    env, term, _ = prepared()
    s = sample_snapshot(term)
    s["mode"] = torch.tensor([2])
    s["yaw"] = torch.tensor([3.13])
    term.diagnostics.previous_yaw[:] = 3.13
    term.diagnostics.sample(s, torch.tensor([True]), 0.02)
    s["yaw"] = torch.tensor([-3.13])
    term.diagnostics.sample(s, torch.tensor([True]), 0.02)
    assert term.diagnostics.hold_yaw.item() == pytest.approx(2 * torch.pi - 6.26, abs=1e-6)


def test_report_plot_handles_new_overview_tags(tmp_path):
    from s10_locomotion.experiment_reports import _plot

    path = tmp_path / "curve.png"
    _plot(path, [{"iteration_end": 0, PREFIX + "Overview/Tracking/vx_rmse_mps": 0.2}])
    assert path.read_bytes().startswith(b"\x89PNG")


def test_first_stop_interval_motion_is_included_in_path():
    env, term, _ = prepared()
    env.scene["robot"].data.root_pos_w.torch[:, 0] = 0.1
    tick(env, term)
    assert term.diagnostics.path.item() == pytest.approx(0.1)


def test_airborne_wheel_does_not_get_slip_samples_in_snapshot():
    env, term, _ = prepared()
    d = env.scene["robot"].data
    hits = d.body_pos_w.torch.clone()
    hits[:, :, 2] = 0
    env.scene["height_scanner"].data.ray_hits_w = tensor_view(hits)
    d.body_link_lin_vel_w = tensor_view(torch.ones(1, 4, 3))
    d.body_ang_vel_w = tensor_view(torch.zeros(1, 4, 3))
    s = sample_snapshot(term)
    assert s["ground_plane_valid_fraction"].item() == 1
    assert not s["contact"].any()
    assert s["slip_approx"].isnan().all()


def test_initial_reset_without_physical_episode_does_not_export_phantom_stop_events():
    env, term, _ = prepared()
    assert term.diagnostics.active.all()
    env.episode_length_buf.zero_()
    raw = term.reset(torch.tensor([0]))
    result = summary(term.diagnostics, raw)
    assert result["Stop/Events/segments_started"] == 0
    assert result["Failure/reset_count"] == 0
