"""합성 기록·실패 분기로 비교 도구를 검사합니다. 시뮬레이션·CUDA를 실행하지 않습니다."""

import copy
import json
import re
import runpy
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import numpy as np
import pytest

from s10_locomotion.validation import physics as p
from s10_locomotion.validation import physics_runner
from s10_locomotion.validation.training_guard import active_training


def record_fixture(backend="newton_mjwarp", case="stand", profile="nominal"):
    q, qd = p.targets(case)
    # 합성 기록은 정지 상태입니다. 실제 물리 검증의 결과로 사용하지 않습니다.
    actual_q = np.broadcast_to(q[0], q.shape).copy()
    root = np.array([0, 0, p.protocol(case, profile)["spawn_z"], 0, 0, 0, 1.0])
    arrays = {
        "target_q": q,
        "target_qd": qd,
        "pre_q": actual_q.copy(),
        "pre_qd": np.zeros_like(q),
        "q": actual_q.copy(),
        "qd": np.zeros_like(q),
        "time": (np.arange(p.STEPS) + 1) * p.DT,
        "root_pose": np.broadcast_to(root, (p.STEPS, 7)).copy(),
        "root_velocity": np.zeros((p.STEPS, 6)),
        "initial_q": q[0].copy(),
        "initial_qd": np.zeros(16),
        "initial_root_pose": root.copy(),
        "initial_root_velocity": np.zeros(6),
        "mass": np.array([4.0, 1.0]),
        "inertia_link": np.broadcast_to(np.diag([0.1, 0.2, 0.25]), (2, 3, 3)).copy(),
        "com_position": np.zeros((2, 3)),
        "contact_normal_force": np.zeros((p.STEPS, 2, 3)),
        "wheel_position": np.zeros((p.STEPS, 4, 3)),
        "leg_limits": np.tile([-2.0, 2.0], (12, 1)),
        "effort_limits": np.array([50.0] * 12 + [14.0] * 4),
        "velocity_limits": np.full(16, 1e7),
        "armature": np.zeros(16),
    }
    arrays["torque"] = p.expected_torque(arrays, profile)
    arrays["inertia_raw"] = arrays["inertia_link"].copy()
    arrays["com_pose"] = np.tile([0, 0, 0, 0, 0, 0, 1.0], (2, 1))
    metadata = {
        "status": "completed",
        "backend": backend,
        "contract": p.protocol(case, profile),
        "joint_names": p.JOINTS,
        "body_names": ["base_link", "fl_wheel"],
        "actual_backend_module": p.BACKEND_MODULES[backend] + "physics.test",
        "fingerprint": {"synthetic_test_only": "fixture"},
        "runtime": {"versions": {"isaaclab": "test", "torch": "test", "numpy": "test"}},
        "collision_types": {"Cylinder": 1},
    }
    return arrays, metadata


def store(path, arrays, metadata):
    path.mkdir()
    p.save_record(path, arrays, metadata)
    return path


def recording_harness(case="air", profile="nominal"):
    """실제 API 명세·CPU PD 모델에 합성 상태를 연결합니다. 물리엔진은 만들지 않습니다."""
    import torch

    from isaaclab.actuators.actuator_collection import ActuatorCollection, ActuatorTargetCommand
    from isaaclab.assets.articulation.base_articulation_data import BaseArticulationData
    from isaaclab.scene import InteractiveScene
    from isaaclab.sensors.contact_sensor.base_contact_sensor_data import BaseContactSensorData
    from isaaclab.sim import SimulationContext
    from isaaclab.utils import replace
    from isaaclab.utils.types import ArticulationActions

    from s10_locomotion.actuator.PDActuator import RandomPDActuator
    from s10_locomotion.assets.s10_cfg import DEEPROBOTICS_S10_CFG

    native_names = [
        f"{leg}_{joint}_joint" for leg in ("fl", "fr", "hl", "hr") for joint in ("hipx", "hipy", "knee", "wheel")
    ]
    ids = [native_names.index(name) for name in p.JOINTS]
    sensor_ids = list(reversed(range(17)))
    wheel_ids = [4, 8, 12, 16]
    target_q, target_qd = p.targets(case)
    q, qd = torch.zeros(1, 16), torch.zeros(1, 16)
    q[:, ids] = torch.from_numpy(target_q[:1])
    data = create_autospec(BaseArticulationData, instance=True, spec_set=True)
    data.joint_pos, data.joint_vel = SimpleNamespace(torch=q), SimpleNamespace(torch=qd)
    root = torch.tensor([[0, 0, p.protocol(case, profile)["spawn_z"], 0, 0, 0, 1.0]])
    data.root_link_pose_w = SimpleNamespace(torch=root)
    data.root_link_vel_w = SimpleNamespace(torch=torch.zeros(1, 6))
    positions = torch.arange(51, dtype=torch.float32).reshape(1, 17, 3)
    data.body_link_pos_w = SimpleNamespace(torch=positions)
    contact_data = create_autospec(BaseContactSensorData, instance=True, spec_set=True)
    normal = torch.arange(51, dtype=torch.float32).reshape(1, 17, 3)
    contact_data.net_normal_forces_w = SimpleNamespace(torch=normal)
    actuators = create_autospec(ActuatorCollection, instance=True, spec_set=True)
    command = create_autospec(ActuatorTargetCommand, instance=True, spec_set=True)
    actuators.target_command = command
    torque = torch.zeros(1, 16)
    actuators.applied_effort = SimpleNamespace(torch=torque)
    robot = SimpleNamespace(data=data, actuators=actuators)
    contacts = SimpleNamespace(data=contact_data)
    scene = create_autospec(InteractiveScene, instance=True, spec_set=True)
    sim = create_autospec(SimulationContext, instance=True, spec_set=True)
    sim.is_running.return_value = True
    events = []
    staged_q, staged_qd = torch.zeros(1, 16), torch.zeros(1, 16)

    def position(*, value, joint_ids, **kwargs):
        events.append("position")
        staged_q[:, joint_ids] = value

    def velocity(*, value, joint_ids, **kwargs):
        events.append("velocity")
        staged_qd[:, joint_ids] = value

    command.set_position_index.side_effect = position
    command.set_velocity_index.side_effect = velocity
    motor = p.PROFILES[profile]
    groups = []
    for name, columns in (("joint", ids[:12]), ("wheel", ids[12:])):
        delay = motor["leg_delay" if name == "joint" else "wheel_delay"]
        cfg = replace(
            DEEPROBOTICS_S10_CFG.actuators[name],
            motor_strength=(motor["strength"],) * 2,
            PD_random_range=(motor["pd_scale"],) * 2,
            pos_bias_range=(motor["bias"],) * 2,
            t_n_vel_range=(motor["battery"],) * 2,
            min_delay=delay,
            max_delay=delay,
        )
        actuator = RandomPDActuator(
            cfg, joint_names=[native_names[i] for i in columns], joint_ids=slice(None), num_envs=1, device="cpu"
        )
        actuator.reset(None)
        groups.append((columns, actuator))

    def write():
        events.append("write")
        for columns, actuator in groups:
            action = ArticulationActions(
                joint_positions=staged_q[:, columns],
                joint_velocities=staged_qd[:, columns],
                joint_efforts=torch.zeros(1, len(columns)),
            )
            result = actuator.compute(action, joint_pos=q[:, columns], joint_vel=qd[:, columns])
            torque[:, columns] = result.joint_efforts

    def step(*, render):
        assert render is False
        events.append("step")
        # 시간 순서·복사·매핑을 확인하는 합성 상태입니다. 운동방정식을 계산하지 않습니다.
        q.add_(torch.arange(1, 17) * 1e-5)
        qd.copy_(torch.sin(torch.arange(16).float() + len(events) * 0.01)[None] * 0.1)
        normal.add_(0.001)
        positions.add_(0.002)

    def update(dt):
        assert dt == p.DT
        events.append("update")

    scene.write_data_to_sim.side_effect = write
    sim.step.side_effect = step
    scene.update.side_effect = update
    return SimpleNamespace(
        sim=sim,
        scene=scene,
        robot=robot,
        contacts=contacts,
        ids=ids,
        sensor_ids=sensor_ids,
        wheel_ids=wheel_ids,
        target_q=target_q,
        target_qd=target_qd,
        events=events,
    )


def collect_harness(h):
    return physics_runner.collect_steps(
        h.sim, h.scene, h.robot, h.contacts, h.ids, h.sensor_ids, h.wheel_ids, h.target_q, h.target_qd
    )


@pytest.mark.parametrize("case", p.CASES)
@pytest.mark.parametrize("profile", p.PROFILES)
def test_record_loop_uses_real_api_signatures_and_records_all_steps(case, profile, tmp_path):
    h = recording_harness(case, profile)
    arrays, metadata = record_fixture(case=case, profile=profile)
    arrays.update(collect_harness(h))
    assert h.events == ["position", "velocity", "write", "step", "update"] * p.STEPS
    np.testing.assert_array_equal(arrays["pre_q"][1:], arrays["q"][:-1])
    np.testing.assert_array_equal(arrays["pre_qd"][1:], arrays["qd"][:-1])
    assert np.any(arrays["pre_q"] != arrays["q"])
    expected_normal = np.arange(51, dtype=np.float32).reshape(17, 3)[h.sensor_ids] + 0.001
    np.testing.assert_allclose(arrays["contact_normal_force"][0], expected_normal, atol=1e-5)
    expected_wheels = np.arange(51, dtype=np.float32).reshape(17, 3)[h.wheel_ids] + 0.002
    np.testing.assert_allclose(arrays["wheel_position"][0], expected_wheels, atol=1e-5)
    np.testing.assert_allclose(arrays["torque"], p.expected_torque(arrays, profile), atol=2e-5, rtol=1e-5)
    # 실제 저장·재읽기 검증까지 수행합니다. 합성 상태라는 표식을 유지합니다.
    metadata["body_names"] = ["base_link"] + [f"body_{i:02}" for i in range(16)]
    for key in ("mass", "inertia_link", "inertia_raw", "com_pose", "com_position"):
        arrays[key] = np.repeat(arrays[key][:1], 17, axis=0)
    p.load_record(store(tmp_path / "synthetic_loop", arrays, metadata))


@pytest.mark.parametrize("failure", ("stopped", "contact", "shape"))
def test_record_loop_rejects_interruptions_missing_contact_and_bad_targets(failure):
    h = recording_harness()
    if failure == "stopped":
        h.sim.is_running.side_effect = [True, False]
        error, message = RuntimeError, "중단"
    elif failure == "contact":
        h.contacts.data.net_normal_forces_w = None
        error, message = RuntimeError, "법선"
    else:
        h.target_q = h.target_q[:1]
        error, message = ValueError, "목표 명령"
    with pytest.raises(error, match=message):
        collect_harness(h)
    assert h.sim.step.call_count <= 1


@pytest.mark.parametrize("case", p.CASES)
def test_commands_have_exact_grid_control_hold_and_correct_forward_direction(case):
    q, qd = p.targets(case)
    assert q.shape == qd.shape == (p.STEPS, 16)
    for values in (q, qd):
        held = values.reshape(-1, p.DECIMATION, 16)
        np.testing.assert_array_equal(held, np.broadcast_to(held[:, :1], held.shape))
    if case in ("roll", "step"):
        assert np.all(qd[round(1.8 / p.DT), 12:] < 0)
        assert np.all(qd[round(3.1 / p.DT), 12:] == 0)


def test_quaternion_sign_and_mass_frame_rotation_are_handled():
    q = np.array([0, 0, np.sqrt(0.5), np.sqrt(0.5)])
    assert p.quaternion_distance_deg(q, -q) < 1e-5
    pose = np.r_[np.zeros(3), q]
    converted = p.inertia_in_link(np.diag([1, 2, 2.5]), pose)
    np.testing.assert_allclose(converted, np.diag([2, 1, 2.5]), atol=1e-12)


def test_link_frame_inertia_is_not_rotated_twice_for_physx_mass_frame():
    # 사용자 air 기록의 바퀴: COM 주축은 90도 회전해도 body_inertia는 이미 링크 표현입니다.
    inertia = np.diag([0.001059, 0.002003, 0.001059])
    pose = np.array([0, 0, 0, np.sqrt(0.5), 0, 0, -np.sqrt(0.5)])
    np.testing.assert_array_equal(p.inertia_in_link(inertia, pose, frame="link"), inertia)
    assert not np.allclose(p.inertia_in_link(inertia, pose, frame="com"), inertia, atol=1e-5)
    with pytest.raises(ValueError, match="좌표계"):
        p.inertia_in_link(inertia, pose, frame="unknown")


@pytest.mark.parametrize("profile", p.PROFILES)
def test_valid_records_and_repeat_comparison(tmp_path, profile):
    arrays, ma = record_fixture(profile=profile)
    mb = copy.deepcopy(ma)
    mb.update(backend="isaacsim_physx", actual_backend_module="isaaclab_physx.physics.test")
    a = store(tmp_path / "a", arrays, ma)
    b = store(tmp_path / "b", arrays, mb)
    result = p.compare_records(a, b)
    assert result["status"] == "measured_requires_review"
    assert all(value["max_abs"] == 0 for value in result["metrics"].values())
    assert p.compare_records(a, a, same_backend=True)["same_backend"]
    with pytest.raises(ValueError, match="서로 다른"):
        p.compare_records(a, a)
    with pytest.raises(ValueError, match="같은 엔진"):
        p.compare_records(a, b, same_backend=True)


@pytest.mark.parametrize(
    "change",
    [
        "nan",
        "truncated",
        "time",
        "target",
        "torque",
        "initial",
        "alignment",
        "quaternion",
        "inertia",
        "backend",
        "joint_names",
        "status",
    ],
)
def test_invalid_record_is_rejected(tmp_path, change):
    arrays, meta = record_fixture()
    if change == "nan":
        arrays["contact_normal_force"][1, 0, 0] = np.nan
    elif change == "truncated":
        arrays["q"] = arrays["q"][:-1]
    elif change == "time":
        arrays["time"][2] += p.DT
    elif change == "target":
        arrays["target_q"][1, 0] += 0.1
    elif change == "torque":
        arrays["torque"][10, 0] += 1
    elif change == "initial":
        arrays["initial_root_pose"][2] += 0.1
    elif change == "alignment":
        arrays["pre_q"][1, 0] += 0.1
    elif change == "quaternion":
        arrays["root_pose"][2, 3:] = 0
    elif change == "inertia":
        arrays["inertia_link"][0, 2, 2] = 10
    elif change == "backend":
        meta["actual_backend_module"] = "isaaclab_ov.physics.test"
    elif change == "joint_names":
        meta["joint_names"] = list(reversed(p.JOINTS))
    elif change == "status":
        meta["status"] = "running"
    with pytest.raises(ValueError):
        p.load_record(store(tmp_path / "bad", arrays, meta))


@pytest.mark.parametrize("change", ["mass", "inertia", "source", "runtime", "collision", "profile"])
def test_noncomparable_records_are_rejected(tmp_path, change):
    a, ma = record_fixture()
    b, mb = record_fixture("isaacsim_physx")
    if change == "mass":
        b["mass"][0] *= 1.1
    elif change == "inertia":
        b["inertia_link"] *= 1.1
    elif change == "source":
        mb["fingerprint"]["synthetic_test_only"] = "changed"
    elif change == "runtime":
        mb["runtime"]["versions"]["torch"] = "other"
    elif change == "collision":
        mb["collision_types"] = {"Capsule": 1}
    elif change == "profile":
        b, mb = record_fixture("isaacsim_physx", profile="delayed")
    with pytest.raises(ValueError):
        p.compare_records(store(tmp_path / "a", a, ma), store(tmp_path / "b", b, mb))


def test_zero_motion_is_not_reported_as_exercised():
    for case in p.CASES:
        arrays, _ = record_fixture(case=case)
        assert not p.evidence(arrays, case)["excitation_observed"]


def test_missing_runtime_blocks_suite_without_starting_workers(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/check_physics.py"
    namespace = runpy.run_path(str(script))
    globals_ = namespace["main"].__globals__
    monkeypatch.setitem(
        globals_, "probe_process", lambda python, backend, **kwargs: {"status": "unavailable", "backend": backend}
    )
    monkeypatch.setitem(globals_, "active_training", lambda: [])

    def forbidden(*args, **kwargs):
        pytest.fail("누락된 runtime을 대체하거나 worker를 시작하면 안 됩니다.")

    monkeypatch.setitem(globals_, "run_worker", forbidden)
    output = tmp_path / "blocked"
    monkeypatch.setattr(sys, "argv", [str(script), "--output", str(output)])
    assert namespace["main"]() == 2
    assert json.loads((output / "summary.json").read_text())["status"] == "blocked_runtime_unavailable"


def test_runtime_probe_does_not_launch_backend_when_packages_are_missing(monkeypatch):
    monkeypatch.setattr(physics_runner.importlib.util, "find_spec", lambda name: None)
    report = physics_runner.runtime_probe("isaacsim_physx")
    assert report["status"] == "unavailable"
    assert "isaacsim.simulation_app" in report["missing_modules"]
    assert not report["cuda_available"]


@pytest.mark.parametrize("backend", p.BACKENDS)
@pytest.mark.parametrize("case", ["air", "stand", "step"])
def test_real_configuration_builds_without_launching_or_mutating_base(backend, case, tmp_path, monkeypatch):
    import torch
    from pxr import Usd, UsdPhysics

    import isaaclab.app
    import isaaclab.sensors

    from s10_locomotion.assets.s10_cfg import DEEPROBOTICS_S10_CFG
    from s10_locomotion.assets.stage1_model import STAGE1_USD_PATH

    sensor_configs = []
    contact_cfg_type = isaaclab.sensors.ContactSensorCfg

    def capture_contact_cfg(**kwargs):
        cfg = contact_cfg_type(**kwargs)
        sensor_configs.append(cfg)
        return cfg

    monkeypatch.setattr(isaaclab.sensors, "ContactSensorCfg", capture_contact_cfg)

    class LaunchBoundary(Exception):
        pass

    @contextmanager
    def no_launch(sim_cfg, launcher_args):
        assert sim_cfg.dt == p.DT
        assert not sim_cfg.use_newton_actuators
        assert sim_cfg.physics.__class__.__module__.startswith(p.BACKEND_MODULES[backend])
        assert launcher_args.visualizer == []
        # 실제 USD의 중첩 링크 17개가 검사 Scene의 센서 식에 모두 잡혀야 합니다.
        stage = Usd.Stage.Open(str(STAGE1_USD_PATH))
        root = stage.GetDefaultPrim().GetPath()
        body_paths = [
            "/World/envs/env_0/Robot/" + str(prim.GetPath().MakeRelativePath(root))
            for prim in stage.Traverse()
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        # 첫 import가 공용 기본 센서 설정을 생성할 수 있습니다. 검사 Scene은 마지막에 생성됩니다.
        expression = sensor_configs[-1].prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_[^/]+")
        assert len(body_paths) == 17
        assert all(re.fullmatch(expression, path) for path in body_paths)
        raise LaunchBoundary()
        yield  # pragma: no cover

    original = DEEPROBOTICS_S10_CFG.to_dict()
    monkeypatch.setattr(isaaclab.app, "launch_simulation", no_launch)
    monkeypatch.setattr(physics_runner, "fingerprint", lambda *args: {"test": "no_sim"})
    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    with pytest.raises(LaunchBoundary):
        physics_runner.record_physics(backend, case, "delayed", tmp_path, "cuda:0")
    assert DEEPROBOTICS_S10_CFG.to_dict() == original


def test_training_detection_uses_argv_tokens_and_catches_sequential_launcher(tmp_path):
    commands = {
        10001: ["bash", "scripts/train_stage1.sh"],
        10002: ["python", "scripts/train.py", "--task", "Research-S10-Stage1-Drive"],
        10003: ["uv", "run", "isaaclab", "train"],
        10004: ["python", "-c", "print('scripts/train.py')"],
        10005: ["python", "scripts/check_physics.py"],
    }
    for pid, argv in commands.items():
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / "cmdline").write_bytes(b"\0".join(arg.encode() for arg in argv))
    assert [item["pid"] for item in active_training(tmp_path)] == [10001, 10002, 10003]


def test_active_training_stops_before_any_runtime_probe(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/check_physics.py"
    namespace = runpy.run_path(str(script))
    globals_ = namespace["main"].__globals__
    monkeypatch.setitem(globals_, "active_training", lambda: [{"pid": 123, "entrypoint": "scripts/train.py"}])

    def forbidden(*args, **kwargs):
        pytest.fail("학습 중에는 GPU probe도 시작하면 안 됩니다.")

    monkeypatch.setitem(globals_, "runtime_probe", forbidden)
    monkeypatch.setitem(globals_, "probe_process", forbidden)
    output = tmp_path / "blocked_training"
    monkeypatch.setattr(sys, "argv", [str(script), "--output", str(output)])
    assert namespace["main"]() == 2
    assert json.loads((output / "summary.json").read_text())["status"] == "blocked_training_active"


def test_ovphysx_auto_selects_existing_python_and_respects_explicit_override(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/check_physics.py"
    namespace = runpy.run_path(str(script))
    globals_ = namespace["main"].__globals__
    root = tmp_path / "s10/s10_locomotion"
    existing = tmp_path / "go2/go2_locomotion/.venv/bin/python"
    existing.parent.mkdir(parents=True)
    existing.write_text("unused fake interpreter")
    monkeypatch.setitem(globals_, "ROOT", root)
    calls = []

    def fake_probe(python, backend, **kwargs):
        calls.append(python)
        return {"status": "ready_to_attempt" if python == str(existing) else "unavailable", "backend": backend}

    monkeypatch.setitem(globals_, "probe_process", fake_probe)
    selected, probe, attempts = namespace["select_runtime"]("ovphysx", None, "cuda:0", False)
    assert selected == str(existing)
    assert probe["status"] == "ready_to_attempt"
    assert calls == [sys.executable, str(existing)]
    assert len(attempts) == 2
    calls.clear()
    selected, _, _ = namespace["select_runtime"]("ovphysx", "/explicit/python", "cuda:0", False)
    assert selected is None
    assert calls == ["/explicit/python"]


def test_runtime_pair_requires_matching_core_versions_and_source():
    script = Path(__file__).resolve().parents[1] / "scripts/check_physics.py"
    namespace = runpy.run_path(str(script))
    base = {
        "versions": {"isaaclab": "28", "torch": "2.11", "numpy": "2.5"},
        "isaaclab_source": "/shared/isaaclab/__init__.py",
    }
    probes = {name: copy.deepcopy(base) for name in p.DEFAULT_ENGINES}
    assert namespace["runtime_mismatches"](probes, p.DEFAULT_ENGINES) == []
    probes["ovphysx"]["versions"]["numpy"] = "different"
    assert any("numpy" in text for text in namespace["runtime_mismatches"](probes, p.DEFAULT_ENGINES))
    probes["ovphysx"]["isaaclab_source"] = "/other/isaaclab/__init__.py"
    assert len(namespace["runtime_mismatches"](probes, p.DEFAULT_ENGINES)) == 2


def test_automatic_suite_runs_all_32_workers_sequentially_without_simulation(tmp_path, monkeypatch):
    from argparse import Namespace

    script = Path(__file__).resolve().parents[1] / "scripts/check_physics.py"
    namespace = runpy.run_path(str(script))
    globals_ = namespace["main"].__globals__
    calls, comparisons, plots = [], [], []

    def fake_worker(python, backend, case, profile, destination, *args):
        calls.append((backend, case, profile))
        return destination

    def fake_compare(*args, **kwargs):
        comparisons.append(kwargs.get("same_backend", False))
        return {"status": "measured_requires_review"}

    monkeypatch.setitem(globals_, "run_worker", fake_worker)
    monkeypatch.setitem(globals_, "load_record", lambda path: record_fixture())
    monkeypatch.setitem(globals_, "compare_records", fake_compare)
    monkeypatch.setitem(globals_, "plot_comparison", lambda *args: plots.append(args))
    args = Namespace(
        engines=list(p.DEFAULT_ENGINES),
        profiles=list(p.PROFILES),
        cases=list(p.CASES),
        repeats=2,
        device="cuda:0",
        worker_timeout=600,
        allow_concurrent_training=False,
    )
    interpreters = dict.fromkeys(p.DEFAULT_ENGINES, "unused/fake/python")
    assert namespace["run_suite"](args, tmp_path, {}, interpreters) == 0
    assert len(calls) == 32
    assert calls[:4] == [("newton_mjwarp", "air", "nominal")] * 2 + [("ovphysx", "air", "nominal")] * 2
    assert sum(comparisons) == 16
    assert len(comparisons) == 32
    assert len(plots) == 8
    assert json.loads((tmp_path / "summary.json").read_text())["status"] == "partial_requires_review"
