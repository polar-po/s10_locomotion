"""v13 계산·명령 일정·호환성 CPU 검사. 물리·정책 추론은 실행하지 않습니다."""

import copy
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_stage1_v8 import passing_summary
from test_stage1_v12 import fixture as previous_fixture
from test_stage1_v12 import task_id

from isaaclab.managers import RewardManager

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.control_telemetry import summarize_posture_control
from s10_locomotion.evaluation import configure_evaluation
from s10_locomotion.stage1_gate import assess_capability_gate, gate_cases, validate_gate_report
from s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum import (
    RecoveryVelocityCommand,
    adaptive_terrain_curriculum,
    posture_episode_timeout,
    settled_gait_observation,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v12 import (
    S10Stage1DriveV12TeacherEnvCfg,
    S10Stage1WalkV12TeacherEnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v13 import (
    S10Stage1DriveV13TeacherEnvCfg,
    S10Stage1WalkV13TeacherEnvCfg,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.observations import amplitude_gait_observation
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v10 import bounded_stop_motion
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v12 import posture_recovery
from s10_locomotion.tasks.locomotion.config.s10.stage1.rewards_v12 import support_geometry as previous_geometry
from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import wheel_centers_body_velocity_xy
from s10_locomotion.tasks.locomotion.config.s10.stage1.symmetry import observation_reflection
from s10_locomotion.training import create_training_runner, curriculum_state, restore_progress


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def fixture(walking=False, count=8):
    env, _ = previous_fixture(walking, count)
    env.cfg = S10Stage1WalkV13TeacherEnvCfg() if walking else S10Stage1DriveV13TeacherEnvCfg()
    env.scene.terrain.cfg = env.cfg.scene.terrain
    data = env.scene["robot"].data
    data.root_link_lin_vel_w = data.root_lin_vel_w
    data.root_link_ang_vel_w = data.root_ang_vel_w
    term = RecoveryVelocityCommand(env.cfg.commands.base_velocity, env)
    env.command_manager = SimpleNamespace(get_term=lambda _: term, get_command=lambda _: term.command)
    adaptive_terrain_curriculum(env, None)
    term.reset()
    term.command.zero_()
    term.segment_age.fill_(2)
    return env, term


def reward_term(env, name):
    cfg = getattr(env.cfg.rewards, name)
    function = cfg.func(cfg, env) if isinstance(cfg.func, type) else cfg.func
    return function, cfg.params


@pytest.mark.parametrize("walking", (False, True))
@pytest.mark.parametrize("role", ("Teacher", "Student"))
def test_config_keeps_actions_physics_tracking_curriculum_and_observation_sizes(walking, role):
    mode = "Walk" if walking else "Drive"
    old = S10Stage1WalkV12TeacherEnvCfg() if walking else S10Stage1DriveV12TeacherEnvCfg()
    snapshot = old.to_dict()
    cfg, agent = resolve_task_config(f"Research-S10-Stage1V13-{mode}-{role}", "rsl_rl_cfg_entry_point", overrides=())
    cfg.validate()
    assert cfg.stage1_revision == 13 and cfg.episode_length_s == 20
    assert cfg.commands.base_velocity.class_type is RecoveryVelocityCommand
    assert cfg.commands.base_velocity.capability == old.commands.base_velocity.capability
    assert cfg.commands.base_velocity.transitions == old.commands.base_velocity.transitions
    assert cfg.scene.to_dict() == old.scene.to_dict()
    assert cfg.actions.to_dict() == old.actions.to_dict()
    assert cfg.events.to_dict() == old.events.to_dict()
    assert cfg.commands.base_velocity.ranges.to_dict() == old.commands.base_velocity.ranges.to_dict()
    for name in ("track_lin_vel_xy_exp", "track_ang_vel_z_exp", "wheel_rotation", "swing_clearance", "trot_contact"):
        new, previous = getattr(cfg.rewards, name), getattr(old.rewards, name)
        assert (new.to_dict() if new else None) == (previous.to_dict() if previous else None)
    for group in ("policy", "critic", "teacher"):
        clock = getattr(getattr(cfg.observations, group), "gait_phase", None)
        if clock is not None:
            assert clock.func is amplitude_gait_observation
        else:
            assert not walking
    assert agent.max_iterations == 5000 and f"v13_{role.lower()}" in agent.experiment_name
    if role == "Teacher":
        assert not agent.resume and agent.finetune_checkpoint is None and agent.algorithm.learning_rate == 0.001
    else:
        assert cfg.velocity_history_length == 10 and cfg.velocity_source == "estimated"
    assert snapshot == (S10Stage1WalkV12TeacherEnvCfg() if walking else S10Stage1DriveV12TeacherEnvCfg()).to_dict()


@pytest.mark.parametrize("amplitude", (0.0, 0.25, 0.7, 1.0))
@pytest.mark.parametrize("history", (1, 10))
def test_clock_reflection_matches_half_cycle_through_rest_and_transition(amplitude, history):
    env, term = fixture(True)
    term.phase[:] = torch.linspace(0, 0.8, env.num_envs)
    term.gait_amplitude.fill_(amplitude)
    original = amplitude_gait_observation(env)
    cfg = SimpleNamespace(history_length=history, history_order="time", flatten_history_dim=True)
    manager = SimpleNamespace(active_terms={"policy": ["gait_phase"]}, group_obs_term_dim={"policy": [(2 * history,)]})
    fake = SimpleNamespace(cfg=SimpleNamespace(observations=SimpleNamespace(policy=cfg)), observation_manager=manager)
    order, sign = observation_reflection(fake, "policy", "cpu")
    values = original.repeat(1, history)
    mirrored = values[:, order] * sign
    term.phase = (term.phase + 0.5) % 1
    torch.testing.assert_close(mirrored, amplitude_gait_observation(env).repeat(1, history), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mirrored[:, order] * sign, values)
    if amplitude == 0:
        assert original.eq(0).all()
        torch.testing.assert_close(settled_gait_observation(env), torch.tensor([[0.0, 1.0]]).repeat(8, 1))


def test_posture_cost_distinguishes_deterioration_recovery_and_static_bad_pose():
    env, term = fixture()
    data = env.scene["robot"].data
    data.joint_pos.torch[:, term.leg_ids] += 0.2
    fn, params = reward_term(env, "posture")
    static = fn(env, **params)
    data.joint_vel.torch[:, term.leg_ids] = 0.1
    env.common_step_counter += 1
    worsening = fn(env, **params)
    assert (worsening > static).all()
    frozen_filter = fn.filtered.clone()
    torch.testing.assert_close(fn(env, **params), worsening)
    torch.testing.assert_close(fn.filtered, frozen_filter)
    data.joint_vel.torch[:, term.leg_ids] = -0.1
    env.common_step_counter += 1
    recovering = fn(env, **params)
    torch.testing.assert_close(recovering, static)
    assert (static > 0).all()  # 나쁜 자세에서 그대로 정지해도 벌점이 남습니다.
    fn.reset(torch.tensor([1, 3]))
    assert fn.filtered[[1, 3]].eq(0).all()
    assert fn.filtered[[0, 2]].abs().sum() > 0


@pytest.mark.parametrize("walking", (False, True))
def test_moving_posture_and_geometry_keep_previous_behavior(walking):
    env, term = fixture(walking)
    data = env.scene["robot"].data
    data.joint_pos.torch[:, term.leg_ids] += 0.3
    data.joint_vel.torch[:, term.leg_ids] = 0.2
    data.body_link_pos_w.torch[:, 0, 0] += 0.03
    term.command[:, 0] = 0.3
    for name, old in (("posture", posture_recovery), ("support_width", previous_geometry)):
        fn, params = reward_term(env, name)
        import inspect

        legacy = {k: v for k, v in params.items() if k in inspect.signature(old).parameters}
        torch.testing.assert_close(fn(env, **params), old(env, **legacy), rtol=0, atol=0)


def test_turn_inner_geometry_signal_exists_before_outer_boundary_and_allows_lifting():
    env, term = fixture()
    term.command[:, 2] = 1
    data = env.scene["robot"].data
    fn, params = reward_term(env, "support_width")
    data.body_link_pos_w.torch[:, 0, 1] += 0.03
    inside = fn(env, **params)
    assert (inside > 0).all()
    data.body_link_pos_w.torch[:, 0, 1] += 0.08
    env.common_step_counter += 1
    assert (fn(env, **params) > inside).all()
    data.body_link_pos_w.torch[:, 0, 1] -= 0.08
    env.scene["contact_forces"].data.net_forces_w_history.torch.zero_()
    env.common_step_counter += 1
    torch.testing.assert_close(fn(env, **params), inside)
    data.body_link_pos_w.torch[:, 0, 2] += 0.05
    env.common_step_counter += 1
    torch.testing.assert_close(fn(env, **params), inside)


def test_walking_turn_retains_moving_geometry_and_stop_geometry_detects_outward_rate():
    env, term = fixture(True)
    data = env.scene["robot"].data
    data.body_link_pos_w.torch[:, 0, 1] += 0.03
    term.command[:, 2] = 0.4
    fn, params = reward_term(env, "support_width")
    import inspect

    legacy = {k: v for k, v in params.items() if k in inspect.signature(previous_geometry).parameters}
    torch.testing.assert_close(fn(env, **params), previous_geometry(env, **legacy))
    term.command.zero_()
    env.common_step_counter += 1
    static = fn(env, **params)
    data.body_link_lin_vel_w.torch[:, 0, 1] = 0.02
    env.common_step_counter += 1
    assert (fn(env, **params) > static).all()
    data.body_link_lin_vel_w.torch[:, 0, 1] = -0.02
    env.common_step_counter += 1
    torch.testing.assert_close(fn(env, **params), static)


def test_link_frame_velocity_removes_rigid_body_motion():
    env, term = fixture()
    data = env.scene["robot"].data
    data.root_link_lin_vel_w.torch[:] = torch.tensor([1.0, 0.5, 0.0])
    data.root_link_ang_vel_w.torch[:] = torch.tensor([0.0, 0.0, 1.0])
    delta = data.body_link_pos_w.torch - data.root_link_pos_w.torch[:, None]
    data.body_link_lin_vel_w.torch[:] = data.root_link_lin_vel_w.torch[:, None] + torch.cross(
        data.root_link_ang_vel_w.torch[:, None].expand_as(delta), delta, dim=-1
    )
    torch.testing.assert_close(wheel_centers_body_velocity_xy(data, term.wheel_ids), torch.zeros(8, 4, 2))


def test_low_drift_sensitivity_and_quality_change_without_altering_success_profile():
    env, term = fixture()
    data = env.scene["robot"].data
    fn, params = reward_term(env, "stop_motion")
    assert fn(env, **params).eq(0).all()
    data.root_lin_vel_w.torch[:, 0] = 0.005
    assert (fn(env, **params) > 3 * bounded_stop_motion(env)).all()
    small = fn(env, **params)
    data.root_lin_vel_w.torch[:, 0] = 0.01
    assert (fn(env, **params) > small).all()
    term.segment_age.zero_()
    torch.testing.assert_close(fn(env, **params), bounded_stop_motion(env))
    term.segment_age.fill_(2)
    data.root_lin_vel_w.torch.zero_()
    quality, qparams = reward_term(env, "standing_quality")
    nominal = quality(env, **qparams)
    data.joint_pos.torch[:, term.leg_ids] += 0.4
    data.body_link_pos_w.torch[:, 0, 1] += 0.08
    env.common_step_counter += 1
    bad = quality(env, **qparams)
    assert ((bad > 0) & (bad < nominal)).all()
    term.command[:, 0] = 0.3
    env.common_step_counter += 1
    assert fn(env, **params).eq(0).all() and quality(env, **qparams).eq(0).all()


def test_terrain_relaxes_posture_geometry_and_drift_only_on_actual_slopes():
    env, term = fixture(count=4)
    data = env.scene["robot"].data
    data.joint_pos.torch[:, term.leg_ids] += 0.2
    data.body_link_pos_w.torch[:, 0, 1] += 0.08
    data.root_lin_vel_w.torch[:, 0] = 0.01
    env.scene.terrain.terrain_types[:] = torch.arange(4)
    costs = {name: reward_term(env, name) for name in ("posture", "support_width", "stop_motion")}
    before = {name: fn(env, **params) for name, (fn, params) in costs.items()}
    env.scene["height_scanner"].data.ray_hits_w.torch[:, 0, 2] = 0.16
    env.common_step_counter += 1
    after = {name: fn(env, **params) for name, (fn, params) in costs.items()}
    assert (after["posture"] < before["posture"]).all()
    assert (after["support_width"] < before["support_width"]).all()
    torch.testing.assert_close(after["stop_motion"][:2], before["stop_motion"][:2])
    assert (after["stop_motion"][2:] < before["stop_motion"][2:]).all()


def test_recovery_schedule_preserves_scoring_slots_and_partial_reset():
    torch.manual_seed(5)
    env, term = fixture(count=128)
    term.sampler.speed_stage.fill_(5)
    term.sampler.transition_stage.fill_(4)
    term.task_ids.fill_(task_id(term.sampler))
    term.task_ids[0] = task_id(term.sampler, "stop", frontier=False)
    term._resample_command(None)
    chosen = term.recovery_episode
    assert 30 < chosen.sum() < 100 and not chosen[0]
    assert term.recovery_hold_s[chosen].min() >= 4 and term.recovery_hold_s[chosen].max() <= 8
    torch.testing.assert_close(term.sequence_ends[chosen, 3], 20 - term.recovery_hold_s[chosen])
    torch.testing.assert_close(term.sequence_ends[~chosen][1:, 3], torch.full((int((~chosen).sum()) - 1,), 18.0))
    assert term.sequence_planned[chosen].gt(0).all()
    assert (term.sequence_starts[chosen, 1:] >= term.sequence_ends[chosen, :-1]).all()
    expected = (term.sequence_ends[chosen] - term.sequence_starts[chosen] - term.cfg.score_settle_s) / env.step_dt
    torch.testing.assert_close(term.sequence_planned[chosen], expected)
    env.episode_length_buf.fill_(999)
    assert not posture_episode_timeout(env).any()
    env.episode_length_buf.fill_(1000)
    assert posture_episode_timeout(env).all()
    term.stop_anchor_valid.fill_(True)
    term.stop_path.fill_(1)
    term.reset(torch.tensor([1, 3]))
    assert not term.stop_anchor_valid[[1, 3]].any() and term.stop_anchor_valid[[0, 2]].all()
    assert term.stop_path[[1, 3]].eq(0).all() and term.stop_path[[0, 2]].eq(1).all()


def test_drift_diagnostics_capture_stop_and_restart_anchor_without_changing_mastery():
    env, term = fixture()
    data = env.scene["robot"].data
    env.episode_length_buf.fill_(100)
    term._update_metrics()
    data.root_link_pos_w.torch[:, 0] += 0.01
    term._update_metrics()
    assert term.metrics["posture_stop_position_drift_m"].eq(0.01).all()
    term.command[:, 0] = 0.3
    term._update_metrics()
    assert not term.stop_anchor_valid.any()
    term.command.zero_()
    term._update_metrics()
    assert term.stop_path.eq(0).all()
    state = curriculum_state(env)
    restore_progress(env, copy.deepcopy(state))
    assert state["revision"] == 13 and "terrain_stages" in state["task_sampler"]
    state["revision"] = 12
    with pytest.raises(ValueError):
        restore_progress(env, state)


def test_gate_and_scratch_runner_use_v13_contract(monkeypatch):
    import s10_locomotion.training as training
    import s10_locomotion.training_logging as logging

    env, _ = fixture()
    configure_evaluation(env.cfg, gate_cases(False), stage1_gate=True)
    summary = passing_summary()
    for row in summary:
        for phase in ("motion", "braking"):
            row[phase]["support_fraction"] = row[phase]["terrain_exposure_fraction"] = 1
    report = assess_capability_gate(summary, "digest", False, "teacher", revision=13)
    validate_gate_report(report, False, "teacher", revision=13)
    with pytest.raises(ValueError):
        validate_gate_report(report, False, "teacher", revision=12)
    _, agent = resolve_task_config("Research-S10-Stage1V13-Drive-Teacher", "rsl_rl_cfg_entry_point", overrides=())
    monkeypatch.setattr(training, "V8TrainingRunner", lambda *a, **kw: SimpleNamespace(logger=None))
    monkeypatch.setattr(logging, "configure_training_console", lambda *a, **kw: None)
    create_training_runner(SimpleNamespace(unwrapped=env), agent)
    agent.finetune_checkpoint = "/old.pt"
    with pytest.raises(ValueError, match="처음부터"):
        create_training_runner(SimpleNamespace(unwrapped=env), agent)


def test_reward_manager_binds_stateful_terms_and_resets_only_selected_filters():
    env, term = fixture()
    env.sim.is_playing = lambda: True  # Manager 입력 계약용 stub. 물리 엔진을 생성하지 않습니다.
    env.max_episode_length_s = 20
    data = env.scene["robot"].data
    data.joint_pos.torch[:, term.leg_ids] += 0.2
    data.joint_vel.torch[:, term.leg_ids] = 0.1
    data.body_link_lin_vel_w.torch[:, 0, 1] = 0.01
    manager = RewardManager(
        {
            name: getattr(env.cfg.rewards, name)
            for name in ("posture", "support_width", "stop_motion", "standing_quality")
        },
        env,
    )
    assert torch.isfinite(manager.compute(env.step_dt)).all()
    filters = [cfg.func.filtered for cfg in manager._class_term_cfgs]
    manager.reset(torch.tensor([1, 3]))
    assert all(f[[1, 3]].eq(0).all() and f[[0, 2]].abs().sum() > 0 for f in filters)


def test_posture_report_separates_resets_and_reports_measured_torques():
    fields = [
        "base_position_world_x",
        "base_position_world_y",
        "base_heading_rad",
        "time_before_s",
        "reset",
        "diagnostic_settled",
        "command_vx",
        "command_vy",
        "command_yaw",
        "front_track_m",
        "rear_track_m",
    ]
    for leg in ("fl", "fr", "hl", "hr"):
        fields += [f"wheel_position_body_{leg}_{axis}" for axis in "xyz"]
        fields += [f"leg_torque_output_{leg}_{joint}" for joint in ("hipx", "hipy", "knee")]
        fields += [f"contact_before_{leg}"]
    rows = np.zeros(30, dtype=[(name, float) for name in fields])
    rows["time_before_s"] = np.arange(30) * 0.02
    rows["diagnostic_settled"] = 1
    rows["base_position_world_x"] = np.arange(30) * 0.001
    rows["reset"][10] = 1
    rows["command_yaw"][20:] = 1
    rows["leg_torque_output_fl_hipx"] = 3
    summary = summarize_posture_control(rows)
    assert len(summary["stop_segments"]) == 2
    assert summary["stop_segments"][0]["net_displacement_m"] == pytest.approx(0.009)
    assert summary["stop_segments"][1]["path_m"] == pytest.approx(0.008)
    fl = summary["phases"]["left"]["legs"]["fl"]
    assert fl["torque_Nm"]["hipx"] == {"rms": 3.0, "max_abs": 3.0}
    assert fl["contact_loss_runs_ge_0p1s"] == 1
    json.dumps(summary, allow_nan=False)


def test_script_only_dispatches_5000_each_and_stops_on_failure(tmp_path):
    recorded = tmp_path / "commands.jsonl"
    fake = tmp_path / "uv"
    fake.write_text(
        "#!/usr/bin/env python3\nimport json,os,sys\n"
        'with open(os.environ["S10_TEST_COMMANDS"],"a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
        'sys.exit(int(os.environ.get("S10_TEST_EXIT","0")))\n'
    )
    fake.chmod(0o755)
    environ = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "S10_TEST_COMMANDS": str(recorded)}
    script = Path(__file__).resolve().parents[1] / "scripts/legacy/train_stage1_v13.sh"
    result = subprocess.run(["bash", str(script), "both", "teacher"], env=environ, capture_output=True)
    assert result.returncode == 0
    lines = [json.loads(line) for line in recorded.read_text().splitlines()]
    assert len(lines) == 2
    for line, mode in zip(lines, ("Drive", "Walk"), strict=True):
        assert line[line.index("--task") + 1] == f"Research-S10-Stage1V13-{mode}-Teacher"
        assert line[line.index("--max_iterations") + 1] == "5000" and "--checkpoint" not in line
    recorded.unlink()
    result = subprocess.run(
        ["bash", str(script), "both", "teacher"], env={**environ, "S10_TEST_EXIT": "7"}, capture_output=True
    )
    assert result.returncode == 7 and len(recorded.read_text().splitlines()) == 1
