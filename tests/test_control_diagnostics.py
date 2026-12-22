"""제어 계측의 시점·reset 처리·진단 격리를 검사합니다. 물리 환경은 실행하지 않습니다."""

import csv
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import warp as wp
from test_stage1 import fake_env, tensor_view

from isaaclab.utils.warp import ProxyArray

from s10_locomotion.control_telemetry import ControlTelemetry, write_control_report
from s10_locomotion.playback import parse_args as parse_playback_args
from s10_locomotion.tasks.locomotion.config.s10.stage1.actions import wheel_velocity_reference
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v6 import S10Stage1DriveV6EnvCfg
from s10_locomotion.turn_diagnostic import (
    DiagnosticCommand,
    DiagnosticWheelAction,
    diagnostic_config,
    parse_args,
    stance_geometry,
    turn_schedule,
)


def telemetry_fixture(output=None):
    env, term = fake_env(count=1, advanced=True, improved=True)
    term.diagnostic_settled = True
    term.vel_command_b[:] = torch.tensor([[0, 0, 0.4]])
    wheel = SimpleNamespace(processed_actions=torch.zeros(1, 4), base_velocity=torch.zeros(1, 4))
    leg = SimpleNamespace(processed_actions=env.scene["robot"].data.default_joint_pos.torch[:, term.leg_ids].clone())
    env.action_manager.get_term = lambda name: {"joint_vel": wheel, "joint_pos": leg}[name]
    robot = env.scene["robot"]
    robot.actuators.computed_effort = tensor_view(torch.zeros(1, 16))
    env.reward_manager = SimpleNamespace(
        active_terms=["tracking", "posture"],
        get_active_iterable_terms=lambda env_idx: [("tracking", [4.0]), ("posture", [-0.1])],
    )
    env.observation_manager = env.curriculum_manager = SimpleNamespace()
    env.reward_buf = torch.zeros(1)
    env.sim.visualizers = []
    obs = {"velocity_target": torch.tensor([[0.3, 0.0, 0.0]])}
    policy = SimpleNamespace(estimate_velocity=lambda obs: obs["velocity_target"] + 0.01)
    return env, term, wheel, obs, policy, ControlTelemetry(env, output)


def test_pre_action_estimate_is_copied_and_post_action_target_is_aligned():
    env, term, wheel, obs, policy, recorder = telemetry_fixture()
    action = torch.zeros(1, 16)
    recorder.begin(obs, action, policy)
    assert recorder.values == {}  # 렌더링에 미완성 행을 노출하지 않습니다.
    obs["velocity_target"].fill_(8.0)
    env.scene["robot"].data.joint_vel.torch[:, term.wheel_joint_ids] = 2.0
    wheel.base_velocity[:] = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    wheel.processed_actions[:] = wheel.base_velocity + 0.5
    env.common_step_counter += 1
    recorder.end(torch.tensor([False]))
    row = recorder.values
    assert row["time_before_s"] == 0 and row["time_after_s"] == 0.02
    assert row["body_true_vx"] == pytest.approx(0.3)
    assert row["body_estimate_vx"] == pytest.approx(0.31)
    assert row["wheel_before_fl"] == 0 and row["wheel_after_fl"] == 2
    assert row["wheel_correction_fl"] == 0.5
    assert row["reward_tracking"] == 4.0  # dt 전의 가중치 적용 값
    assert row["front_track_m"] == pytest.approx(0.36)
    recorder.begin(obs, action, policy)
    assert recorder.values is row


def test_reset_rows_cannot_be_misread_as_a_response_and_keep_csv_schema(tmp_path):
    env, _, _, obs, policy, recorder = telemetry_fixture(tmp_path / "trace")
    for reset in (True, False):
        recorder.begin(obs, torch.zeros(1, 16), policy)
        env.common_step_counter += 1
        recorder.end(torch.tensor([reset]))
    recorder.close()
    rows = list(csv.DictReader((recorder.output / "trace.csv").open()))
    assert len(rows) == 2
    for column in (
        "yaw_after",
        "wheel_target_fl",
        "wheel_after_fl",
        "torque_request_fl",
        "reward_tracking",
        "q_target_fl_hipx",
        "q_after_fl_hipx",
        "q_tracking_error_fl_hipx",
        "qd_after_fl_hipx",
        "leg_torque_request_fl_hipx",
        "leg_torque_output_fl_hipx",
    ):
        assert math.isnan(float(rows[0][column]))
        assert math.isfinite(float(rows[1][column]))
    assert math.isfinite(float(rows[0]["body_true_vx"]))
    write_control_report(recorder.output)
    summary = json.loads((recorder.output / "summary.json").read_text())
    assert summary["reset_rows"] == 1
    assert summary["directions"]["left"]["samples"] == 1
    assert summary["estimation_by_actual_body_xy_speed_mps"]["0.3..inf"]["rmse_body_mps"]["vx"] == pytest.approx(0.01)
    for image in (
        "control.png",
        "tracking.png",
        "torque.png",
        "estimation.png",
        "leg_tracking.png",
        "leg_torque.png",
        "wheel_positions.png",
    ):
        assert (recorder.output / image).stat().st_size > 100


def test_leg_targets_and_torques_follow_native_joint_order_and_copy_pre_action_state():
    env, term, _, obs, policy, recorder = telemetry_fixture()
    robot = env.scene["robot"]
    leg = env.action_manager.get_term("joint_pos")
    # native 관절은 다리마다 hipx/hipy/knee/wheel 순서입니다. 앞 12개로 자르면 바퀴가 섞입니다.
    robot.data.joint_pos.torch[:] = torch.arange(16).reshape(1, 16) * 0.1
    robot.data.joint_vel.torch[:] = torch.arange(16).reshape(1, 16) * 0.2
    leg.processed_actions[:] = torch.arange(12).reshape(1, 12) + 2.0
    recorder.begin(obs, torch.arange(16).reshape(1, 16).float(), policy)
    robot.data.joint_pos.torch.add_(0.5)
    robot.data.joint_vel.torch.add_(0.7)
    leg.processed_actions.add_(1.0)
    robot.actuators.computed_effort.torch[:] = torch.arange(16).reshape(1, 16) + 20
    robot.actuators.applied_effort.torch[:] = torch.arange(16).reshape(1, 16) + 10
    env.common_step_counter += 1
    recorder.end(torch.tensor([False]))
    row = recorder.values
    assert row["q_target_before_hr_knee"] == 13.0
    assert row["action_leg_hr_knee"] == 11.0
    assert row["q_hr_knee"] == pytest.approx(1.4)
    assert row["qd_before_hr_knee"] == pytest.approx(2.8)
    assert row["q_target_hr_knee"] == 14.0
    assert row["q_after_hr_knee"] == pytest.approx(1.9)
    assert row["qd_after_hr_knee"] == pytest.approx(3.5)
    assert row["q_tracking_error_hr_knee"] == pytest.approx(12.1)
    assert row["leg_torque_request_hr_knee"] == 34
    assert row["leg_torque_output_hr_knee"] == 24
    assert row["torque_request_hr"] == 35


def test_link_positions_forces_and_keyboard_settling_are_passive_pre_action_snapshots():
    env, term, _, obs, policy, recorder = telemetry_fixture()
    data = env.scene["robot"].data
    del term.diagnostic_settled  # 키보드 명령은 전용 진단 플래그가 없습니다.
    term.segment_age.fill_(2.0)
    data.root_link_pos_w = data.root_pos_w
    data.root_link_quat_w = data.root_quat_w
    data.body_link_pos_w = data.body_pos_w
    env.scene["contact_forces"].data.net_forces_w_history.torch[0, -1, 0] = torch.tensor([1.0, 2.0, 3.0])
    recorder.begin(obs, torch.zeros(1, 16), policy)
    data.body_link_pos_w.torch.add_(1.0)
    recorder.end(torch.tensor([False]))
    row = recorder.values
    assert row["wheel_position_body_fl_x"] == pytest.approx(0.23)
    assert row["wheel_position_body_fl_z"] == pytest.approx(0.081 - 0.4)
    assert row["contact_force_body_fl_y"] == 2.0
    assert row["diagnostic_settled"] == 1.0
    # 구식 가짜 환경에서 링크 프레임을 COM 프레임으로 대체하지 않습니다.
    _, _, _, obs, policy, recorder = telemetry_fixture()
    recorder.begin(obs, torch.zeros(1, 16), policy)
    recorder.end(torch.tensor([False]))
    assert math.isnan(recorder.values["wheel_position_body_fl_x"])


def test_live_callbacks_read_completed_snapshot_without_computing_observations():
    env, _, _, obs, policy, recorder = telemetry_fixture()
    sources = {}
    env.sim.visualizers = [SimpleNamespace(add_live_plots=lambda managers, scalars: sources.update(scalars))]
    recorder.attach_live_plots()
    assert math.isnan(sources["s10"]["vx_body_mps[0]"]())
    recorder.begin(obs, torch.zeros(1, 16), policy)
    recorder.end(torch.tensor([False]))
    assert sources["s10"]["vx_body_mps[0]"]() == pytest.approx(0.3)
    assert sources["s10"]["vx_body_mps[1]"]() == pytest.approx(0.31)
    assert sources["s10"]["vx_heading_mps[0]"]() == 0.0
    assert sources["s10"]["vz_world_mps[0]"]() == 0.0


def test_report_accepts_older_csv_without_world_vertical_velocity(tmp_path):
    _, _, _, obs, policy, recorder = telemetry_fixture(tmp_path / "new")
    recorder.begin(obs, torch.zeros(1, 16), policy)
    recorder.end(torch.tensor([False]))
    recorder.close()
    with (recorder.output / "trace.csv").open() as source:
        reader = csv.DictReader(source)
        columns = [
            name
            for name in reader.fieldnames
            if not name.startswith(("vertical_", "q_target", "q_after_", "leg_torque_", "wheel_position_body_"))
        ]
        rows = [{key: row[key] for key in columns} for row in reader]
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    with (legacy / "trace.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    write_control_report(legacy)
    assert (legacy / "tracking.png").stat().st_size > 100
    for image in ("leg_tracking.png", "leg_torque.png", "wheel_positions.png"):
        assert not (legacy / image).exists()


def test_speed_panel_registers_four_charts_with_estimation_and_rmse():
    env, term, _, obs, policy, recorder = telemetry_fixture()
    term.vel_command_b[:, 0] = 0.5
    env.scene["robot"].data.root_lin_vel_w.torch[:] = torch.tensor([[0.6, 0.1, 0.2]])
    registered = []
    env.sim.visualizers = [
        SimpleNamespace(
            cfg=SimpleNamespace(visualizer_type="newton_gl"),
            add_live_plots=lambda *args, **kwargs: None,
            register_ui_callback=lambda callback, position: registered.append((callback, position)),
        )
    ]
    recorder.attach_live_plots()
    callback, position = registered[0]
    assert position == "panel"
    for _ in range(2):
        recorder.begin(obs, torch.zeros(1, 16), policy)
        env.common_step_counter += 1
        recorder.end(torch.tensor([False]))
    opened, lines, plots = [], [], []
    imgui = SimpleNamespace(
        Cond_=SimpleNamespace(once="once"),
        set_next_item_open=lambda state, condition: opened.append((state, condition)),
        collapsing_header=lambda title: title == "S10 Speed",
        text=lambda text: None,
        ImVec2=lambda *xy: xy,
    )
    plotter = SimpleNamespace(
        AxisFlags_=SimpleNamespace(auto_fit=SimpleNamespace(value=1)),
        begin_plot=lambda title, size: plots.append(title) or True,
        setup_axes=lambda *args: None,
        setup_finish=lambda: None,
        plot_line=lambda label, times, values: lines.append((label, times.copy(), values.copy())),
        end_plot=lambda: None,
    )
    callback(imgui, plotter=plotter)
    assert opened == [(True, "once")]
    assert len(plots) == 4 and len(lines) == 11
    assert [line[0] for line in lines] == ["cmd", "act", "est"] * 2 + ["cmd", "act", "vx", "vy", "vz"]
    np.testing.assert_allclose(lines[0][1], [0, 0.02])
    np.testing.assert_allclose(lines[0][2], [0.5, 0.5])
    np.testing.assert_allclose(lines[1][2], [0.6, 0.6])
    np.testing.assert_allclose(lines[2][2], [0.31, 0.31])
    np.testing.assert_allclose(lines[4][2], [0.1, 0.1])
    np.testing.assert_allclose(lines[6][2], [0.4, 0.4])
    for line in lines[8:]:
        np.testing.assert_allclose(line[2], [0.01, 0.01], atol=1e-7)
    # UI 렌더링에서 관측/추정기를 다시 계산하지 않는지 확인합니다.
    policy.estimate_velocity = lambda obs: pytest.fail("UI에서 추론을 호출하면 안 됩니다.")
    callback(imgui, plotter=plotter)


def test_tracking_records_heading_and_world_vertical_without_mixing_body_estimator_frames():
    from isaaclab.utils.math import quat_from_euler_xyz

    env, term, _, obs, policy, recorder = telemetry_fixture()
    # yaw=90도, pitch=30도: world +y가 전진입니다. body 실제/추정 그룹과도 구분해야 합니다.
    robot = env.scene["robot"]
    robot.data.root_quat_w.torch[:] = quat_from_euler_xyz(
        torch.tensor([0.0]),
        torch.tensor([math.pi / 6]),
        torch.tensor([math.pi / 2]),
    )
    robot.data.root_lin_vel_w.torch[:] = torch.tensor([[0.0, 0.6, 0.2]])
    term.vel_command_b[:] = torch.tensor([[0.5, 0.0, 0.4]])
    recorder.begin(obs, torch.zeros(1, 16), policy)
    recorder.end(torch.tensor([False]))
    row = recorder.values
    assert row["heading_true_vx"] == pytest.approx(0.6)
    assert row["heading_true_vy"] == pytest.approx(0.0, abs=1e-6)
    assert row["vertical_true_vz"] == pytest.approx(0.2)
    assert row["vertical_reference_vz"] == 0
    assert row["command_yaw"] == pytest.approx(0.4)
    assert row["body_true_vx"] == pytest.approx(0.3)
    assert row["body_estimate_vx"] == pytest.approx(0.31)
    # 몸통 추정치를 기울어진 몸통→world→heading으로 회전해야 합니다.
    assert row["heading_estimate_vx"] == pytest.approx(0.31 * math.cos(math.pi / 6) + 0.01 * 0.5)
    assert row["heading_estimate_vy"] == pytest.approx(0.01, abs=1e-6)
    assert math.isnan(row["yaw_estimate"])  # 선속도 추정기를 각속도 추정기로 오표기하지 않습니다.


def test_estimator_rmse_uses_last_second_and_clears_after_reset():
    env, _, _, obs, policy, recorder = telemetry_fixture()
    offset = torch.tensor([[1.0, 2.0, 3.0]])
    policy.estimate_velocity = lambda obs: obs["velocity_target"] + offset
    for i in range(51):
        offset[:] = torch.tensor([[1.0, 2.0, 3.0]]) if i == 0 else 0.0
        recorder.begin(obs, torch.zeros(1, 16), policy)
        env.common_step_counter += 1
        recorder.end(torch.tensor([False]))
        if i == 1:
            assert recorder.values["estimator_rmse_vx"] == pytest.approx(math.sqrt(0.5))
            assert recorder.values["estimator_rmse_vy"] == pytest.approx(math.sqrt(2.0))
    # 50표본=1초 이후에는 첫 큰 오차가 창에서 빠집니다.
    assert recorder.values["estimator_rmse_vz"] == 0
    recorder.begin(obs, torch.zeros(1, 16), policy)
    recorder.end(torch.tensor([True]))
    assert math.isnan(recorder.values["estimator_rmse_vx"])
    offset.fill_(0.2)
    recorder.begin(obs, torch.zeros(1, 16), policy)
    recorder.end(torch.tensor([False]))
    assert recorder.values["estimator_rmse_vx"] == pytest.approx(0.2)


def test_teacher_without_estimator_never_copies_truth_into_estimated_lines():
    _, _, _, obs, _, recorder = telemetry_fixture()
    recorder.begin(obs, torch.zeros(1, 16), SimpleNamespace())
    recorder.end(torch.tensor([False]))
    assert recorder.values["estimator_available"] == 0
    for column in ("body_estimate_vx", "heading_estimate_vx", "yaw_estimate", "estimator_rmse_vx"):
        assert math.isnan(recorder.values[column])


def test_default_playback_enables_speed_ui_and_plots_without_recording():
    args, _ = parse_playback_args(["--checkpoint", "/unused/model.pt"])
    assert args.speed_ui is True
    assert args.no_control_plots is False
    assert args.telemetry_output is None
    *_, recorder = telemetry_fixture(args.telemetry_output)
    assert recorder.output is None


@pytest.mark.parametrize("plot_args", [[], ["--no_control_plots"]])
def test_playback_records_to_an_explicit_path_independently_of_plots(tmp_path, plot_args):
    explicit = tmp_path / "custom"
    argv = ["--checkpoint", "/unused/model.pt", "--telemetry-output", str(explicit), *plot_args]
    args, _ = parse_playback_args(argv)
    assert args.no_control_plots is bool(plot_args)
    *_, recorder = telemetry_fixture(args.telemetry_output)
    recorder.close()
    assert recorder.output == explicit
    assert (explicit / "trace.csv").is_file()
    with pytest.raises(SystemExit, match="2"):
        parse_playback_args(argv)


@pytest.mark.parametrize("visualizer", ("none", "newton_gl"))
def test_diagnostic_passes_actual_launcher_validation_without_launching(tmp_path, visualizer):
    from isaaclab.app.sim_launcher import validate_launch
    from isaaclab_newton.physics import NewtonCfg

    args = parse_args(["--output", str(tmp_path / "unused"), "--viz", visualizer])
    cfg = diagnostic_config(args)
    assert isinstance(cfg.sim.physics, NewtonCfg)
    original_default = S10Stage1DriveV6EnvCfg().sim.physics.default
    assert cfg.sim.physics.to_dict() == original_default.to_dict()
    scan, kit_sources = validate_launch(cfg, args)
    assert not kit_sources
    assert not scan.has_ovphysx_physics and not scan.has_kit_physics
    assert scan.resolved_physics_cfg is cfg.sim.physics


def test_diagnostic_overrides_are_local_and_preserve_training_control_and_rewards(tmp_path):
    import yaml

    from isaaclab.utils.io import dump_yaml

    args = parse_args(["--output", str(tmp_path / "unused"), "--wheel-kd", "1.6", "--wheel-speed-scale", "2"])
    cfg = diagnostic_config(args)
    fresh = S10Stage1DriveV6EnvCfg()
    assert cfg.commands.base_velocity.class_type is DiagnosticCommand
    assert cfg.actions.joint_vel.class_type is DiagnosticWheelAction
    assert cfg.scene.terrain.terrain_type == "plane" and cfg.scene.terrain.terrain_generator is None
    assert cfg.scene.robot.actuators["wheel"].damping == 1.6
    assert fresh.scene.robot.actuators["wheel"].damping == 0.8
    assert fresh.scene.robot.actuators["wheel"].max_delay == 3
    assert cfg.scene.robot.init_state.joint_pos == fresh.scene.robot.init_state.joint_pos
    assert cfg.rewards.to_dict() == fresh.rewards.to_dict()
    assert cfg.terminations.bad_orientation_2 == fresh.terminations.bad_orientation_2
    assert cfg.events.randomize_rigid_body_material is None
    assert fresh.events.randomize_rigid_body_material is not None
    assert fresh.scene.terrain.terrain_type == "generator"
    dump_yaml(str(tmp_path / "env.yaml"), cfg)
    saved = yaml.load((tmp_path / "env.yaml").read_text(), Loader=yaml.BaseLoader)
    assert saved["actions"]["joint_vel"]["reference_scale"] == "2.0"
    assert saved["actions"]["joint_vel"]["class_type"].endswith(":DiagnosticWheelAction")


def test_diagnostic_action_scales_reference_once_and_command_survives_manager_compute(tmp_path):
    args = parse_args(["--output", str(tmp_path / "unused"), "--wheel-speed-scale", "2"])
    cfg = diagnostic_config(args)
    env, _ = fake_env(count=1, advanced=True, improved=True)
    robot = env.scene["robot"]
    lookup = robot.find_joints
    robot.find_joints = lambda names, **kwargs: (
        ProxyArray(wp.from_torch(torch.tensor(lookup(names)[0], dtype=torch.int32))),
        lookup(names)[1],
    )
    robot.num_joints = 16
    command = DiagnosticCommand(cfg.commands.base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: command, get_command=lambda _: command.command)
    command.reset()
    command.vel_command_b[:, 2] = 0.4
    command.compute(0.02)  # 무한 평지에는 tile generator가 없으므로 기존 지표를 실행하면 안 됩니다.
    assert command.command[0, 2] == pytest.approx(0.4)
    action = DiagnosticWheelAction(cfg.actions.joint_vel, env)
    for _ in range(2):
        action.process_actions(torch.zeros(1, 4))
        expected = 2 * wheel_velocity_reference(command.command, cfg.actions.joint_vel.wheel_y)
        torch.testing.assert_close(action.base_velocity, expected)
        torch.testing.assert_close(action.processed_actions, expected)
    action.process_actions(torch.full((1, 4), 1000.0))
    assert action.processed_actions.eq(100).all()


def test_schedule_has_two_opposite_turns_with_stop_and_separate_settling():
    assert turn_schedule(0) == (0.0, "stop", False)
    assert turn_schedule(2.0) == (0.0, "left", False)
    assert turn_schedule(2.15)[0] == pytest.approx(0.2)
    assert turn_schedule(3.0) == (0.4, "left", True)
    assert turn_schedule(7.9)[0] == pytest.approx(0.4 / 3)
    assert turn_schedule(9.0) == (0.0, "stop", False)
    assert turn_schedule(11.0) == (-0.4, "right", True)
    assert turn_schedule(17.0) == (0.0, "stop", False)


@pytest.mark.parametrize("flag,value", [("--yaw", "nan"), ("--ramp", "0"), ("--wheel-kd", "-1"), ("--hold", "1")])
def test_invalid_diagnostic_arguments_fail_before_launch(tmp_path, flag, value):
    with pytest.raises(SystemExit):
        parse_args(["--output", str(tmp_path / "unused"), flag, value])


def test_geometry_matches_model_and_stage1_is_wider_than_deep_reference():
    geometry = stance_geometry()
    assert geometry["stage1"]["front_track_m"] == pytest.approx(0.362382)
    assert geometry["deep_original"]["front_track_m"] == pytest.approx(0.2930492157)
    for posture in geometry.values():
        points = np.array(posture["wheel_centers_body_m"])
        assert points[0, 1] > 0 and points[1, 1] < 0
        assert posture["front_track_m"] == pytest.approx(posture["rear_track_m"])
