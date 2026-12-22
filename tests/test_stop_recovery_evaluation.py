"""Protocol/mesh/analysis/CLI tests; no physics or trained-policy inference."""

import copy
import csv
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_stage1 import tensor_view

from s10_locomotion.baseline_runner import control_contract
from s10_locomotion.stop_recovery_analysis import (
    CRITERIA,
    analyze_case,
    settling_latency,
    wheel_torque_metrics,
    write_diagnostic_plots,
    write_report,
)
from s10_locomotion.stop_recovery_brake import BLEND_S, EvaluationWheelBrake, NominalStopLegs
from s10_locomotion.stop_recovery_cases import (
    batches,
    command_at,
    make_cases,
    profiles,
    protocol_digest,
    suite_profiles,
    surface_heights,
)
from s10_locomotion.stop_recovery_evaluation import configure_evaluation, evaluation_components, impulse_due, prepare
from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v17 import S10Stage1DriveV17EnvCfg

pytestmark = pytest.mark.unit


def test_paired_deceleration_noise_applies_only_to_the_requested_action_groups():
    from rsl_rl.modules.distribution import GaussianDistribution

    from s10_locomotion.stop_recovery_evaluation import deceleration_action_sampler

    class Policy:
        is_recurrent = False
        distribution = GaussianDistribution(4, init_std=0.2)

        def __call__(self, obs):
            return obs

    action_manager = SimpleNamespace(active_terms=["wheel", "joint_pos"], action_term_dim=[2, 2])
    state = torch.tensor([0, 1, 1, 2, 3])
    stop = torch.tensor([False, True, True, True, True])
    has_moved = torch.tensor([True, False, True, True, True])
    mean = torch.ones(5, 4)
    outputs = {}
    for preset in ("mean", "sampled", "low_leg", "low_wheel"):
        sample = deceleration_action_sampler(Policy(), action_manager, "cpu", 43, preset)
        action, active = sample(mean, state, stop, has_moved)
        assert active.tolist() == [False, False, preset != "mean", False, False]
        torch.testing.assert_close(action[[0, 1, 3, 4]], mean[[0, 1, 3, 4]])
        outputs[preset] = action[2] - mean[2]
    torch.testing.assert_close(outputs["mean"], torch.zeros(4))
    torch.testing.assert_close(outputs["low_leg"], outputs["sampled"] * torch.tensor([1.0, 1.0, 0.5, 0.5]))
    torch.testing.assert_close(outputs["low_wheel"], outputs["sampled"] * torch.tensor([0.25, 0.25, 1.0, 1.0]))


def test_short_stop_profiles_use_identical_motion_and_seven_seconds_of_stop():
    cases = make_cases(["flat"], ["forward_08_stop7", "backward_08_stop7"], repeats=1)
    for case in cases:
        assert case["duration_s"] == 15
        assert abs(command_at(case, 7.98)[0]) == 0.8
        np.testing.assert_array_equal(command_at(case, 8.0), np.zeros(3))


def test_protocol_covers_terrain_history_and_preserves_seeds_across_batch_selection():
    cases = make_cases()
    assert len(cases) == 480 and len({c["id"] for c in cases}) == 480
    assert len(profiles()) == 16
    subsets = make_cases(["rough3cm"], ["reverse_stop"], seed=42)
    for case in subsets:
        assert case == next(item for item in cases if item["id"] == case["id"])
    for chunk_size in (1, 16, 64):
        chunks = batches(cases, chunk_size)
        assert sum(map(len, chunks)) == len(cases)
        assert max(map(len, chunks)) <= chunk_size
        assert all(len({case["duration_s"] for case in chunk}) == 1 for chunk in chunks)
    assert cases == make_cases()
    assert protocol_digest(cases, 42, CRITERIA) == protocol_digest(list(reversed(cases)), 42, CRITERIA)
    assert protocol_digest(cases, 42, CRITERIA) != protocol_digest(make_cases(seed=43), 43, CRITERIA)
    with pytest.raises(ValueError):
        make_cases(["flat", "flat"])


def test_previous_speed_changes_are_real_plateaus_and_stop_has_no_ramp():
    case = make_cases(["flat"], ["speed_change"], repeats=1)[0]
    np.testing.assert_array_equal(command_at(case, 1.98), [0, 0, 0])
    np.testing.assert_allclose(command_at(case, 2), [0.3, 0, 0])
    np.testing.assert_allclose(command_at(case, 5), [1, 0, 0])
    np.testing.assert_allclose(command_at(case, 8), [0.3, 0, 0])
    np.testing.assert_array_equal(command_at(case, 10), [0, 0, 0])
    case = make_cases(["flat"], ["restart"], repeats=1)[0]
    np.testing.assert_array_equal(command_at(case, 8), [0, 0, 0])
    np.testing.assert_allclose(command_at(case, 28), [-0.3, 0, 0])
    np.testing.assert_array_equal(command_at(case, 34), [0, 0, 0])


def test_impulse_requires_actual_holding_dwell_and_deadline():
    case = make_cases(["flat"], ["push_forward"], repeats=1)[0]
    assert not impulse_due(case, 5, 3, 3, "pending")
    assert not impulse_due(case, 5, 2, 4.1, "pending")
    assert impulse_due(case, 5, 2, 4, "pending")
    assert not impulse_due(case, 20.02, 2, 4, "pending")
    assert not impulse_due(case, 5, 2, 4, "applied")
    assert not impulse_due(case, 5, 2, None, "pending")


def test_fixed_impulse_is_paired_even_when_a_candidate_has_not_entered_holding():
    assert len(suite_profiles("extended")) == 40
    cases = make_cases(["flat"], suite_profiles("diagnostic"), repeats=1)
    brake = next(c for c in cases if c["profile"] == "brake_push_side")
    assert not impulse_due(brake, 8.08, 1, None, "pending")
    assert impulse_due(brake, 8.1, 1, None, "pending")
    assert impulse_due(brake, 8.1, 3, None, "pending")
    assert not impulse_due(brake, 8.1, 2, 7.0, "applied")
    np.testing.assert_array_equal(command_at(brake, 8.1), [0, 0, 0])


def test_evaluation_configuration_does_not_change_training_or_control_contract():
    cfg = S10Stage1DriveV17EnvCfg()
    original = copy.deepcopy(cfg.to_dict())
    contract = control_contract(cfg)
    cases = make_cases(repeats=1)[:3]
    preview = copy.deepcopy(cfg)
    configure_evaluation(preview, cases, 42)
    assert control_contract(preview) == contract
    assert cfg.to_dict() == original
    assert preview.scene.num_envs == 3
    assert preview.scene.terrain.terrain_generator.size == (40.0, 8.0)
    assert preview.commands.base_velocity.fixed_cases == cases
    assert preview.terminations.time_out is None
    assert all(term is None for term in vars(preview.curriculum).values())
    assert not preview.observations.policy.enable_corruption


@pytest.mark.parametrize("terrain", ["flat", "up15", "down15", "cross_left10", "rough3cm", "waves3cm"])
def test_cpu_surface_mesh_has_correct_slopes_bounds_and_local_rng(terrain):
    case = make_cases([terrain], ["initial_stop"], repeats=1)[0]
    Terrain, _, _ = evaluation_components()
    cfg = Terrain(size=(4.0, 4.0), surface=case["surface"], sample_seed=case["sample_seed"])
    state = np.random.get_state()
    meshes, origin = cfg.function(0.123, cfg)
    after = np.random.get_state()
    np.testing.assert_array_equal(state[1], after[1])
    np.testing.assert_allclose(origin, [2, 2, 0])
    mesh = meshes[0]
    assert np.isfinite(mesh.vertices).all()
    assert mesh.is_volume
    assert (mesh.face_normals[: 2 * 40 * 40, 2] > 0).all()
    assert np.ptp(mesh.vertices[:, 0]) == pytest.approx(4)
    top = mesh.vertices[: 41 * 41]
    if terrain in ("rough3cm", "waves3cm"):
        assert abs(top[:, 2]).max() <= 0.030001
    else:
        x, y = top[:, 0] - 2, top[:, 1] - 2
        expected = surface_heights(case["surface"], np.linspace(-2, 2, 41), np.linspace(-2, 2, 41), case["sample_seed"])
        np.testing.assert_allclose(top[:, 2], expected.ravel())
        if terrain == "up15":
            np.testing.assert_allclose(top[:, 2], x * np.tan(np.deg2rad(15)))
        if terrain == "cross_left10":
            np.testing.assert_allclose(top[:, 2], y * np.tan(np.deg2rad(10)))


@pytest.mark.parametrize(("terrains", "repeats"), [(("flat",), 1), (("flat",), 3), (("up15", "rough3cm"), 1)])
def test_stop_evaluation_terrain_compiles_in_mujoco_without_simulation(terrains, repeats):
    import mujoco

    from isaaclab.terrains import TerrainGenerator

    cfg = S10Stage1DriveV17EnvCfg()
    cases = make_cases(terrains, ["initial_stop"], repeats=repeats)
    configure_evaluation(cfg, cases, 42)
    mesh = TerrainGenerator(cfg.scene.terrain.terrain_generator, device="cpu").terrain_mesh
    spec = mujoco.MjSpec()
    spec.add_mesh(name="stop_floor", uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel())
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="stop_floor")
    assert spec.compile().nmesh == 1


def test_root_reset_is_deterministic_and_above_sloped_rough_floor():
    _, _, Reset = evaluation_components()
    cases = make_cases(["up15", "cross_right10", "rough3cm"], ["initial_stop"], repeats=1)
    pose = torch.zeros(3, 7)
    pose[:, 2:4] = torch.tensor([0.33, 1.0])
    robot = SimpleNamespace(
        data=SimpleNamespace(default_root_pose=tensor_view(pose), default_root_vel=tensor_view(torch.zeros(3, 6)))
    )
    saved = {}
    robot.write_root_pose_to_sim_index = lambda **kw: saved.update(pose=kw["root_pose"].clone())
    robot.write_root_velocity_to_sim_index = lambda **kw: saved.update(velocity=kw["root_velocity"].clone())
    scene = {"robot": robot}

    class Scene(dict):
        pass

    scene = Scene(scene)
    scene.terrain = SimpleNamespace(terrain_types=torch.arange(3))
    scene.env_origins = torch.tensor([[0, 0, 0], [0, 8, 0], [0, 16, 0]])
    env = SimpleNamespace(
        scene=scene, cfg=SimpleNamespace(commands=SimpleNamespace(base_velocity=SimpleNamespace(fixed_cases=cases)))
    )
    # reset_root_state_uniform has no instance state needed by this override.
    reset = object.__new__(Reset)
    reset(env, torch.arange(3), {}, {})
    first = saved["pose"].clone()
    reset(env, torch.arange(3), {}, {})
    torch.testing.assert_close(first, saved["pose"])
    assert (first[:, 2] > 0.35).all()
    torch.testing.assert_close(first[:, 3:].norm(dim=1), torch.ones(3))
    assert saved["velocity"].eq(0).all()


def arrays(steps=100, dt=0.1):
    return {
        "valid": np.ones((steps, 1), dtype=bool),
        "reset": np.zeros((steps, 1), dtype=bool),
        "command_body": np.zeros((steps, 1, 3)),
        "velocity_body": np.zeros((steps, 1, 3)),
        "root_position": np.zeros((steps, 1, 3)),
        "mode": np.full((steps, 1, 1), 2),
        "roll_pitch": np.zeros((steps, 1, 2)),
        "diagnostic_gyro": np.zeros((steps, 1, 3)),
        "diagnostic_yaw": np.zeros((steps, 1)),
        "diagnostic_torque": np.zeros((steps, 1, 16)),
        "diagnostic_hold_error": np.zeros((steps, 1, 4)),
        "diagnostic_wheel_residual": np.zeros((steps, 1, 4)),
        "diagnostic_recovery_causes": np.zeros((steps, 1, 4), dtype=bool),
    }


def analyze(rows, profile="initial_stop", event=None, status="completed"):
    case = make_cases(["flat"], [profile], repeats=1)[0]
    return analyze_case(rows, 0, case, 0.1, event or {"status": "not_requested"}, {"status": status})


def test_physical_settling_is_independent_of_holding_and_measures_achieved_previous_speed():
    rows = arrays()
    rows["command_body"][:20, 0, 0] = 0.8
    rows["velocity_body"][:20, 0, 0] = 0.6  # commanded .8 but only achieved .6
    rows["velocity_body"][20:35, 0, 0] = 0.2
    rows["mode"][:25] = 0
    report = analyze(rows, "forward_08")
    segment = report["stop_segments"][0]
    assert segment["start_s"] == 2
    assert segment["first_holding_latency_s"] == pytest.approx(0.5)
    assert segment["settling_confirm_s"] == pytest.approx(2.5)
    assert segment["achieved_velocity_before_stop"][0] == pytest.approx(0.6)
    assert segment["command_before_stop"][0] == pytest.approx(0.8)


def test_no_holding_or_settling_is_missing_and_recovery_is_censored():
    rows = arrays()
    rows["mode"][:] = 3
    rows["velocity_body"][:, 0, 0] = 0.08
    report = analyze(rows)
    assert report["summary"]["holding_latency_max_s"] is None
    assert report["summary"]["settling_confirm_max_s"] is None
    assert report["summary"]["unsettled_segments"] == 1
    assert report["summary"]["recovery_returned_count"] == 0
    assert report["summary"]["recovery_censored_count"] == 1
    assert report["diagnostics"]["recovery_episodes"][0]["return_time_s"] is None


def test_reset_or_escape_never_connects_teleport_or_counts_later_return():
    rows = arrays()
    rows["valid"][61:] = False
    rows["reset"][60] = True
    rows["root_position"][61:, 0, 0] = 1000
    rows["mode"][55:61] = 3
    report = analyze(rows, status="reset")
    assert report["summary"]["stop_max_displacement_m"] == 0
    assert report["summary"]["observed_s"] == pytest.approx(6.1)
    assert report["summary"]["recovery_returned_count"] == 0
    assert report["stop_segments"][0]["end"] == "reset"
    rows["reset"][:] = False
    assert analyze(rows, status="escaped")["stop_segments"][0]["end"] == "escaped"


def test_impulse_does_not_use_pre_impulse_quiet_time_as_success():
    rows = arrays()
    rows["velocity_body"][51:60, 0, 0] = 0.3
    rows["mode"][52:65] = 3
    rows["diagnostic_recovery_causes"][52, 0, 2] = True
    report = analyze(rows, "push_forward", {"status": "applied", "time_s": 5.0})
    assert report["impulse"]["settling_confirm_s"] == pytest.approx(2.0)
    assert report["impulse"]["holding_reentry_s"] == pytest.approx(1.5)
    assert report["summary"]["recovery_cause_displacement_count"] == 1
    rows["mode"][:] = 1
    missing = analyze(rows, "push_forward", {"status": "not_applied_no_eligible_holding"})
    assert missing["summary"]["impulse_settling_confirm_s"] is None


def test_dwell_uses_elapsed_time_not_single_good_sample_and_yaw_unwrap():
    assert settling_latency([True, False, True, True], 0.3, 0.6) == pytest.approx(1.2)
    assert settling_latency([True], 0.02, 1) is None
    rows = arrays()
    rows["diagnostic_yaw"][:50] = 3.13
    rows["diagnostic_yaw"][50:] = -3.13
    assert analyze(rows)["stop_segments"][0]["yaw_change_rad"] == pytest.approx(2 * np.pi - 6.26)


def test_empty_failed_case_and_reports_keep_denominators_and_generate_cpu_plots(tmp_path):
    good = arrays()
    failed = arrays()
    failed["valid"][:] = False
    report = analyze(failed, status="nonfinite")
    assert report["summary"]["observed_s"] == 0
    assert report["summary"]["settling_confirm_max_s"] is None
    reports = [analyze(good), report]
    metadata = {"protocol": "test", "protocol_sha256": "abc", "policy_dt": 0.1}
    write_report(tmp_path, reports, metadata)
    with (tmp_path / "by_terrain_profile.csv").open() as stream:
        group = next(csv.DictReader(stream))
    assert group["completed_cases"] == "1" and group["failed_cases"] == "1"
    assert group["settling_confirm_max_s_cases"] == "1"
    batch = tmp_path / "batch_000"
    batch.mkdir()
    (batch / "summary.json").write_text(json.dumps([reports[0]]))
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    np.savez(batch / "trace.npz", **good)
    write_diagnostic_plots(tmp_path, [reports[0]], maximum=1)
    assert next((tmp_path / "plots").glob("*.png")).read_bytes().startswith(b"\x89PNG")


def test_installed_rsl_rl_compatibility_is_applied_without_loading_policy():
    cfg, agent = prepare(SimpleNamespace(task="Research-S10-Stage1V17-Drive", checkpoint=None))
    assert cfg.commands.base_velocity.walking is False
    assert "stochastic" not in agent.actor.to_dict()
    assert "distribution_cfg" in agent.actor.to_dict()


def test_parent_worker_cli_preserves_protocol_and_checkpoint_and_never_starts_physics(tmp_path, monkeypatch):
    import s10_locomotion.stop_recovery_evaluation as module
    import s10_locomotion.validation.training_guard as guard

    checkpoint = tmp_path / "metadata_only.pt"
    resolved, _ = prepare(SimpleNamespace(task="Research-S10-Stage1V17-Drive", checkpoint=None))
    torch.save({"infos": {"s10_control_contract": control_contract(resolved)}}, checkpoint)
    calls = []

    def fake_run_batch(args, cfg, agent, cases, output):
        calls.append((cases, agent.actor.to_dict(), args.stop_controller, args.leg_controller))
        output.mkdir()
        report = analyze(arrays())
        report["case"] = cases[0]
        (output / "summary.json").write_text(json.dumps([report]))

    monkeypatch.setattr(module, "run_batch", fake_run_batch)
    monkeypatch.setattr(module, "write_diagnostic_plots", lambda *args: None)
    monkeypatch.setattr(guard, "active_training", lambda: False)

    def fake_worker(command, *, stdout, stderr, check):
        assert stderr == subprocess.STDOUT and check
        stdout.write("synthetic worker\n")
        module.main(command[5:])

    monkeypatch.setattr(module.subprocess, "run", fake_worker)
    output = tmp_path / "evaluation"
    args = [
        "--checkpoint",
        str(checkpoint),
        "--output",
        str(output),
        "--terrains",
        "flat",
        "--profiles",
        "initial_stop",
        "--repeats",
        "1",
    ]
    module.main(args)
    assert len(calls) == 1
    assert "stochastic" not in calls[0][1]
    assert json.loads((output / "status.json").read_text())["status"] == "complete"
    assert (output / "report.md").is_file()
    assert (output / "worker_logs/batch_000.log").read_text() == "synthetic worker\n"
    with pytest.raises(FileExistsError):
        module.main(args)
    assert len(calls) == 1
    comparison = tmp_path / "comparison"
    module.main(
        [
            *args,
            "--output",
            str(comparison),
            "--stop-controller",
            "fixed_pd",
            "soft_reanchor_pd",
            "holding_blend_pd",
            "holding_blend_xy_pd",
            "holding_blend_recovery_pd",
            "--leg-controller",
            "actor",
            "nominal_pd",
        ]
    )
    with (comparison / "comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["stop_controller"], row["leg_controller"]) for row in rows] == [
        ("fixed_pd", "actor"),
        ("fixed_pd", "nominal_pd"),
        ("soft_reanchor_pd", "actor"),
        ("soft_reanchor_pd", "nominal_pd"),
        ("holding_blend_pd", "actor"),
        ("holding_blend_pd", "nominal_pd"),
        ("holding_blend_xy_pd", "actor"),
        ("holding_blend_xy_pd", "nominal_pd"),
        ("holding_blend_recovery_pd", "actor"),
        ("holding_blend_recovery_pd", "nominal_pd"),
    ]
    assert len({row["case_id"] for row in rows}) == 1
    assert all(call[0] == calls[0][0] for call in calls)
    metadata = json.loads((comparison / "holding_blend_pd/metadata.json").read_text())
    assert metadata["stop_controller"] == {"name": "holding_blend_pd", "spring_blend_s": BLEND_S}
    metadata = json.loads((comparison / "holding_blend_xy_pd/metadata.json").read_text())
    assert metadata["stop_controller"] == {
        "name": "holding_blend_xy_pd",
        "spring_blend_s": BLEND_S,
        "recovery_gyro_axes": "roll_pitch",
    }
    metadata = json.loads((comparison / "holding_blend_recovery_pd/metadata.json").read_text())
    assert metadata["stop_controller"] == {
        "name": "holding_blend_recovery_pd",
        "spring_blend_s": BLEND_S,
        "recovery_blend_s": BLEND_S,
    }
    noise = tmp_path / "deceleration_noise"
    module.main([*args, "--output", str(noise), "--deceleration-noise", "mean", "sampled", "low_leg", "low_wheel"])
    with (noise / "comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["deceleration_noise"] for row in rows] == ["mean", "sampled", "low_leg", "low_wheel"]
    assert len({row["case_id"] for row in rows}) == 1
    assert (noise / "baseline__decel_low_wheel" / "status.json").exists()


@pytest.mark.parametrize(
    ("brake_name", "native_holding"),
    [("baseline", False), ("soft_reanchor_pd", False), ("holding_blend_pd", False), ("baseline", True)],
)
def test_synthetic_loop_applies_impulse_once_after_action_and_censors_reset(
    tmp_path, monkeypatch, brake_name, native_holding
):
    import contextlib

    import gymnasium
    from test_stage1_v17 import fixture

    import isaaclab.app

    import isaaclab_rl.entrypoints.common
    import isaaclab_rl.rsl_rl

    import s10_locomotion.sensor_evaluation as sensor_eval
    import s10_locomotion.training as training
    from s10_locomotion.stop_recovery_evaluation import run_batch
    from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v18 import S10Stage1DriveV18EnvCfg

    cfg = S10Stage1DriveV18EnvCfg() if native_holding else S10Stage1DriveV17EnvCfg()
    env, term, wheel = fixture(count=2, cfg=cfg)
    env.unwrapped = env
    env.termination_manager = SimpleNamespace(
        active_terms=["synthetic_fall"],
        get_term=lambda name: torch.tensor([False, env.common_step_counter == 10]),
    )
    env.scene.terrain.terrain_types = torch.arange(2)
    term.controller.state.fill_(2)
    robot = env.scene["robot"]
    actuator = robot.actuators["wheel"]
    leg = SimpleNamespace(cfg=env.cfg.actions.joint_pos, process_actions=lambda actions: None, reset=lambda ids: None)
    env.action_manager.get_term = {"wheel": wheel, "joint_pos": leg}.__getitem__
    env._sim_step_counter = 0
    robot.data.root_vel_w = tensor_view(torch.zeros(2, 6))
    writes, action_speeds, observation_calls = [], [], []

    def write_velocity(root_velocity, env_ids):
        writes.append((env_ids.tolist(), root_velocity.clone()))
        robot.data.root_vel_w.torch[env_ids] = root_velocity
        robot.data.root_lin_vel_b.torch[env_ids] = root_velocity[:, :3]

    robot.write_root_velocity_to_sim_index = write_velocity

    class Policy:
        def __call__(self, obs):
            action_speeds.append(robot.data.root_lin_vel_b.torch[0, 0].item())
            return torch.zeros(2, 16)

        def reset(self, dones):
            pass

    policy = Policy()

    class Wrapper:
        device = "cpu"

        def __init__(self, env, **kwargs):
            self.env = env

        def get_observations(self):
            observation_calls.append(True)
            return {}

        def step(self, action):
            leg.process_actions(action[:, :12])
            wheel.process_actions(action[:, 12:])
            for _ in range(env.cfg.decimation):
                env._sim_step_counter += 1
                wheel.apply_actions()
                if hasattr(actuator, "diagnostic_callback"):
                    zeros = torch.zeros_like(wheel.reference_used)
                    actuator.diagnostic_callback(zeros, zeros, zeros, zeros, zeros, actuator.random_damping)
            env.common_step_counter += 1
            robot.data.root_lin_vel_b.torch *= 0.7
            done = torch.tensor([False, env.common_step_counter == 10])
            if done[1]:
                robot.data.root_pos_w.torch[1, 0] = 1000
            return {}, torch.zeros(2), done, {}

    runner = SimpleNamespace(load=lambda *a, **kw: None, get_inference_policy=lambda **kw: policy)
    monkeypatch.setattr(isaaclab.app, "launch_simulation", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(gymnasium, "make", lambda *a, **kw: env)
    monkeypatch.setattr(isaaclab_rl.rsl_rl, "RslRlVecEnvWrapper", Wrapper)
    monkeypatch.setattr(isaaclab_rl.entrypoints.common, "close_env", lambda env: None)
    monkeypatch.setattr(training, "create_playback_runner", lambda *a: runner)
    monkeypatch.setattr(sensor_eval, "nominal_actuators", lambda base: None)
    cases = make_cases(["flat"], ["push_forward"], repeats=2)
    for case in cases:
        case["duration_s"] = case["phases"][-1]["end_s"] = 1.0
        case["impulse"].update(earliest_s=0.2, deadline_s=0.8, holding_s=0.1)
    run_batch(
        SimpleNamespace(
            seed=42,
            task="fake",
            checkpoint=tmp_path / "unused.pt",
            physics_trace=native_holding or brake_name != "baseline",
            stop_controller=[brake_name],
            leg_controller=["nominal_pd" if brake_name == "soft_reanchor_pd" else "actor"],
            recovery_kp_scale=0.25,
            recovery_gyro_xy=0.5,
            recovery_tilt_deg=0.0,
        ),
        env.cfg,
        SimpleNamespace(clip_actions=None),
        cases,
        tmp_path / "batch",
    )
    assert len(writes) == 1 and writes[0][0] == [0]
    assert observation_calls == [True]  # no additional history computation around impulse
    assert action_speeds[10] == 0 and action_speeds[11] > 0
    reports = json.loads((tmp_path / "batch/summary.json").read_text())
    assert reports[0]["impulse"]["status"] == "applied"
    assert reports[1]["outcome"]["status"] == "reset"
    assert reports[1]["outcome"]["termination_causes"] == ["synthetic_fall"]
    assert reports[1]["summary"]["observed_s"] == pytest.approx(0.2)
    assert reports[1]["impulse"]["status"] == "not_applied_case_failed"
    assert reports[1]["summary"]["stop_max_displacement_m"] == 0
    if native_holding or brake_name != "baseline":
        with np.load(tmp_path / "batch/physics.npz") as physics:
            assert len(physics["damping_torque_requested"]) == 200
            assert physics["spring_blend_fraction"].shape == (200, 2)
    with np.load(tmp_path / "batch/trace.npz") as trace:
        if brake_name == "soft_reanchor_pd":
            assert not trace["leg_actor_weight"].any()
        else:
            assert "leg_actor_weight" not in trace


def test_worker_failure_keeps_stderr_and_returncode(tmp_path, monkeypatch):
    import s10_locomotion.stop_recovery_evaluation as module

    real_run = subprocess.run

    def fail_worker(command, **kwargs):
        return real_run([sys.executable, "-c", "import sys; sys.exit('synthetic startup error')"], **kwargs)

    monkeypatch.setattr(module.subprocess, "run", fail_worker)
    output = tmp_path / "failed"
    with pytest.raises(subprocess.CalledProcessError):
        module.run_candidate(
            output,
            {"candidate": "baseline", "stop_controller": {"name": "baseline"}, "leg_controller": "actor"},
            [],
            [[{}]],
            {},
        )
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "interrupted_or_failed"
    assert status["completed_batches"] == 0 and status["active_batch"] == 0
    assert status["worker_returncode"] == 1
    assert (output / status["worker_log"]).read_text().strip() == "synthetic startup error"
    assert "CalledProcessError" in (output / "failure.log").read_text()


def test_holding_pd_removes_only_the_holding_wheel_residual():
    from test_stage1_v17 import fixture

    env, term, wheel = fixture()
    term.controller.state[:] = torch.arange(4)
    term.controller.reference.fill_(0.6)
    EvaluationWheelBrake("holding_pd", env, wheel, term)
    actor = torch.ones_like(wheel.raw_actions)
    wheel.process_actions(actor)
    wheel.apply_actions()
    target = term.robot.position_target
    torch.testing.assert_close(target[:, 0], torch.tensor([0.8, 0.8, 0.6, 0.8]))
    assert actor.eq(1).all()
    assert term.controller.displacement_exit


@pytest.mark.parametrize("native_holding", [False, True])
def test_holding_blend_preserves_the_guards_and_blends_only_entry_per_environment(native_holding):
    from test_stage1_v17 import fixture

    from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v18 import S10Stage1DriveV18EnvCfg

    cfg = S10Stage1DriveV18EnvCfg() if native_holding else S10Stage1DriveV17EnvCfg()
    env, term, wheel = fixture(count=3, cfg=cfg)
    c = term.controller
    robot = term.robot
    ids = wheel.joint_ids
    actuator = robot.actuators["wheel"]
    q = robot.data.joint_pos.torch
    q[:, ids] = 0.6
    c.state[:] = torch.tensor([c.DECELERATION, c.DECELERATION, c.MOVING])
    c.reference.fill_(0.6)
    original_update = c.update
    original_guards = c.recovery_guard_flags
    brake = wheel.holding_handover if native_holding else EvaluationWheelBrake("holding_blend_pd", env, wheel, term)
    actor = torch.ones_like(wheel.raw_actions)

    def apply_policy():
        wheel.process_actions(actor)
        wheel.apply_actions()

    assert c.update == original_update and c.recovery_guard_flags == original_guards
    apply_policy()
    torch.testing.assert_close(brake.spring[:, 0], torch.full((3,), 2.0))
    c.state[0] = c.HOLDING
    c.state[2] = c.DECELERATION
    actor[2].fill_(0.5)
    # Holding captures the angle at entry. The incoming P torque is the last Actor effort.
    q[0, ids] = 0.65
    c.hold[0].fill_(0.65)
    c.reference[0].fill_(0.65)
    apply_policy()
    torch.testing.assert_close(brake.spring[:, 0], torch.tensor([2.0, 2.0, 1.0]))
    assert wheel.raw_actions[:, 0].tolist() == [0, 1, 0.5]
    assert wheel.reference_used[0, 0].item() == pytest.approx(0.65)
    q[0, ids] = 0.75
    robot.data.joint_vel.torch[0, ids] = -2.0
    for _ in range(round(BLEND_S / (2 * env.cfg.sim.dt))):
        wheel.apply_actions()
    qd = robot.data.joint_vel.torch[:, ids]
    request = actuator.stiffness * (robot.position_target - q[:, ids]) - actuator.random_damping * qd
    assert brake.spring[0, 0].item() == pytest.approx(0.5, abs=1e-5)
    assert request[0, 0].item() == pytest.approx(1.0, abs=1e-5)

    # A second environment enters Holding and then resets partway through its own blend.
    c.state[1] = c.HOLDING
    apply_policy()
    assert brake.age[1] == 0 and brake.age[0] > BLEND_S / 2
    age_before_reset = brake.age[0].item()
    wheel.reset(torch.tensor([1]))
    assert brake.age[0].item() == age_before_reset and brake.previous_state[1] == -1
    assert brake.spring[1].eq(0).all()
    c.state[1] = c.DECELERATION
    apply_policy()
    assert brake.spring[1, 0].item() == pytest.approx(2.0)
    for _ in range(round(BLEND_S / env.cfg.sim.dt)):
        wheel.apply_actions()
    torch.testing.assert_close(robot.position_target[0], c.hold[0])

    c.state[0] = c.RECOVERY
    c.reference[0].fill_(0.75)
    apply_policy()
    assert brake.spring[0, 0].item() == pytest.approx(2.0)
    torch.testing.assert_close(robot.position_target[0], c.reference[0] + 0.2)


def test_holding_blend_xy_only_changes_gyro_axes_and_keeps_original_dwell_and_tilt():
    from test_stage1_v17 import fixture, inputs

    env, term, wheel = fixture(count=4)
    c = term.controller
    c.state.fill_(c.HOLDING)
    c.hold.zero_()
    original_flags = c.recovery_guard_flags
    original_update = c.update
    x = inputs(c)
    x["q"].zero_()
    x["q"][2, 0] = 0.6
    x["gyro"][0, 2] = 0.8
    x["gyro"][1, :2] = torch.tensor([0.4, 0.4])
    x["roll_pitch"][3, 0] = torch.deg2rad(torch.tensor(35.0))

    def flags(fn):
        return fn(x["q"], x["wheel_velocity"], x["gyro"])

    baseline = flags(original_flags)
    assert baseline[:, 0].tolist() == [True, True, False, False]
    assert baseline[:, 2].tolist() == [False, False, True, False]
    EvaluationWheelBrake("holding_blend_xy_pd", env, wheel, term)
    current = flags(c.recovery_guard_flags)
    assert current[:, 0].tolist() == [False, True, False, False]
    torch.testing.assert_close(current[:, 1:], baseline[:, 1:])
    assert c.update == original_update

    c.update(**x)
    assert c.state.tolist() == [c.HOLDING, c.HOLDING, c.HOLDING, c.RECOVERY]
    c.update(**x)
    assert c.state.tolist() == [c.HOLDING, c.RECOVERY, c.HOLDING, c.RECOVERY]
    c.update(**x)
    assert c.state.tolist() == [c.HOLDING, c.RECOVERY, c.RECOVERY, c.RECOVERY]


def test_holding_blend_recovery_smooths_release_without_delaying_a_new_movement_command():
    from test_stage1_v17 import fixture

    env, term, wheel = fixture(count=2)
    c = term.controller
    ids = wheel.joint_ids
    robot = term.robot
    robot.data.joint_pos.torch[:, ids] = 0.6
    c.state.fill_(c.HOLDING)
    c.hold.fill_(0.5)
    c.reference.copy_(c.hold)
    original_guards = c.recovery_guard_flags
    brake = EvaluationWheelBrake("holding_blend_recovery_pd", env, wheel, term)
    assert c.recovery_guard_flags == original_guards
    action = torch.ones_like(wheel.raw_actions)
    wheel.process_actions(action)
    wheel.apply_actions()
    torch.testing.assert_close(brake.spring[:, 0], torch.tensor([-1.0, -1.0]))

    c.state[:] = torch.tensor([c.RECOVERY, c.MOVING])
    c.reference.fill_(0.6)
    wheel.process_actions(action)
    wheel.apply_actions()
    torch.testing.assert_close(wheel.raw_actions, action)
    torch.testing.assert_close(brake.spring[:, 0], torch.tensor([-1.0, 2.0]))
    assert brake.age[0].item() == 0.0
    for _ in range(round(BLEND_S / (2 * env.cfg.sim.dt))):
        wheel.apply_actions()
    torch.testing.assert_close(brake.spring[:, 0], torch.tensor([0.5, 2.0]))
    for _ in range(round(BLEND_S / (2 * env.cfg.sim.dt))):
        wheel.apply_actions()
    torch.testing.assert_close(robot.position_target, c.reference + 0.2)

    # A new Holding starts from the applied Actor effort and can be interrupted by restart.
    c.state[0] = c.HOLDING
    c.reference[0] = c.hold[0]
    wheel.process_actions(action)
    wheel.apply_actions()
    assert brake.spring[0, 0].item() == pytest.approx(2.0)
    c.state[0] = c.MOVING
    c.reference[0].fill_(0.4)
    wheel.process_actions(action)
    wheel.apply_actions()
    torch.testing.assert_close(robot.position_target[0], c.reference[0] + 0.2)


@pytest.mark.parametrize(
    ("name", "recovery_spring"), [("fixed_pd", -6.0), ("soft_pd", -1.5), ("soft_reanchor_pd", -1.5)]
)
def test_wheel_brake_blends_spring_but_damping_acts_immediately(name, recovery_spring):
    from test_stage1_v17 import fixture, inputs

    env, term, wheel = fixture()
    controller = term.controller
    robot = term.robot
    actuator = robot.actuators["wheel"]
    ids = wheel.joint_ids
    robot.data.joint_pos.torch[:, ids] = 0.6
    robot.data.joint_vel.torch[:, ids] = 2
    controller.hold.zero_()
    controller.reference.fill_(0.6)
    controller.state[:] = torch.arange(4)
    brake = EvaluationWheelBrake(name, env, wheel, term)
    actor = torch.ones_like(wheel.raw_actions)
    wheel.process_actions(actor)
    assert wheel.raw_actions[:, 0].tolist() == [1, 0, 0, 0]
    assert actor.eq(1).all()
    q = robot.data.joint_pos.torch[:, ids]
    gyro = torch.zeros(4, 3)
    gyro[3, 0] = 1
    flags = controller.recovery_guard_flags(q, robot.data.joint_vel.torch[:, ids], gyro)
    assert not flags[:, 1:].any() and flags[3, 0]

    for _ in range(32):
        wheel.apply_actions()
    spring = actuator.stiffness * (robot.position_target - q)
    torch.testing.assert_close(spring[:, 0], torch.tensor([2.0, 0.0, -6.0, recovery_spring]))
    torch.testing.assert_close(brake.reference[:, 0], torch.tensor([0.6, 0.6, 0, 0]))
    # The spring starts from the previous effort, but D changes sign immediately.
    robot.data.joint_vel.torch[2, ids] = -2
    controller.state[2] = controller.RECOVERY
    wheel.apply_actions()
    request = (
        actuator.stiffness * (robot.position_target - q) - actuator.random_damping * robot.data.joint_vel.torch[:, ids]
    )
    assert request[2, 0].item() == pytest.approx(-5.5)
    controller.ready_age[3] = controller.profile["entry_dwell_s"]
    x = inputs(controller)
    x["q"] = q
    controller.update(**x)
    assert controller.state[3] == controller.HOLDING
    expected = 0.6 if name == "soft_reanchor_pd" else 0.0
    assert controller.reference[3, 0].item() == pytest.approx(expected)
    assert brake.anchor[3, 0].item() == pytest.approx(expected)
    wheel.reset(torch.tensor([2]))
    assert brake.previous_state[2] == -1 and not brake.anchored[2]
    assert brake.anchored[3]


def test_nominal_leg_comparison_blends_only_during_stop():
    env = SimpleNamespace(num_envs=2, step_dt=0.02)
    command = SimpleNamespace(
        stop=torch.tensor([False, False]), controller=SimpleNamespace(reference=torch.zeros(2, 4))
    )
    outputs = []
    leg = SimpleNamespace(
        cfg=SimpleNamespace(use_default_offset=True),
        process_actions=lambda a: outputs.append(a.clone()),
        reset=lambda ids: None,
    )
    NominalStopLegs(env, leg, command)
    actor = torch.ones(2, 12)
    for _ in range(8):
        leg.process_actions(actor)
    assert outputs[-1].eq(1).all()
    command.stop[0] = True
    leg.process_actions(actor)
    assert 0 < outputs[-1][0, 0] < 1 and outputs[-1][1].eq(1).all()
    for _ in range(8):
        leg.process_actions(actor)
    assert outputs[-1][0].eq(0).all() and actor.eq(1).all()


def test_relative_tilt_guard_uses_the_last_settled_attitude_on_a_slope():
    from test_stage1_v17 import fixture, inputs

    env, term, wheel = fixture(count=1)
    c = term.controller
    brake = EvaluationWheelBrake("soft_reanchor_pd", env, wheel, term, tilt_deg=3.0)
    x = inputs(c)
    x["roll_pitch"][0, 0] = 0.20
    x["q"].fill_(1.0)
    brake.roll_pitch = lambda _: x["roll_pitch"]
    c.ready_age.fill_(c.profile["entry_dwell_s"])
    c.update(**x)
    torch.testing.assert_close(brake.anchor, x["q"])
    assert c.holding.all()

    x["gyro"][0, 0] = 0.7
    x["roll_pitch"][0, 0] = 0.24  # About 2.3 degrees from the captured posture.
    assert not c.recovery_guard_flags(x["q"], x["wheel_velocity"], x["gyro"]).any()
    x["roll_pitch"][0, 0] = 0.27  # About 4 degrees and growing.
    assert c.recovery_guard_flags(x["q"], x["wheel_velocity"], x["gyro"])[0, 0]
    c.update(**x)
    x["roll_pitch"][0, 0] = 0.26  # Still far enough but returning toward the reference.
    assert not c.recovery_guard_flags(x["q"], x["wheel_velocity"], x["gyro"]).any()


def test_torque_change_uses_physics_samples_and_excludes_rows_after_reset():
    waveform = {
        "torque_applied": np.repeat(np.array([0, 1, 2, 5, 4, 3, 6, 4, 50])[:, None, None], 4, axis=2),
        "mode": np.array([0, 1, 1, 1, 1, 2, 3, 3, 0])[:, None],
        "valid": np.array([True] * 8 + [False])[:, None],
    }
    assert wheel_torque_metrics(waveform, 0, 0.005, 0.02) == {
        "transition_wheel_torque_step_max_nm": 3.0,
        "holding_entry_wheel_torque_step_max_nm": 1.0,
        "holding_to_recovery_wheel_torque_step_max_nm": 3.0,
        "stop_wheel_torque_step_max_nm": 3.0,
        "stop_wheel_torque_abs_max_nm": 6.0,
    }
