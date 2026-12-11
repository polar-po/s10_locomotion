"""물리 비교 프로토콜과 기록 검사. 이 모듈은 시뮬레이터를 시작하지 않습니다."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

PROTOCOL = "s10-physics-v3"
BACKEND_MODULES = {
    "newton_mjwarp": "isaaclab_newton.",
    "ovphysx": "isaaclab_ov.",
    "isaacsim_physx": "isaaclab_physx.",
}
BACKENDS = tuple(BACKEND_MODULES)
DEFAULT_ENGINES = ("newton_mjwarp", "ovphysx")
CASES = ("air", "stand", "roll", "step")
LEGS = [f"{leg}_{joint}_joint" for leg in ("fl", "fr", "hl", "hr") for joint in ("hipx", "hipy", "knee")]
WHEELS = [f"{leg}_wheel_joint" for leg in ("fl", "fr", "hl", "hr")]
JOINTS = LEGS + WHEELS
DT = 0.005
DECIMATION = 4
SECONDS = 4.0
STEPS = round(SECONDS / DT)
PROFILES = {
    "nominal": dict(pd_scale=1.0, strength=1.0, bias=0.0, battery=0.35, leg_delay=0, wheel_delay=0),
    "delayed": dict(pd_scale=0.85, strength=1.1, bias=0.04, battery=0.45, leg_delay=5, wheel_delay=3),
}


def protocol(case, profile):
    if case not in CASES or profile not in PROFILES:
        raise ValueError("알 수 없는 검사 조건입니다.")
    return {
        "version": PROTOCOL,
        "case": case,
        "profile": profile,
        "motor": PROFILES[profile],
        "base_motor": {
            "leg_kp": 80.0,
            "leg_kd": 2.0,
            "leg_limit_nm": 50.0,
            "leg_velocity_rad_s": 25.76,
            "wheel_kp": 0.0,
            "wheel_kd": 0.8,
            "wheel_limit_nm": 14.0,
            "wheel_velocity_rad_s": 65.5,
        },
        "dt": DT,
        "control_decimation": DECIMATION,
        "steps": STEPS,
        "seed": 0,
        "gravity": [0.0, 0.0, 0.0 if case == "air" else -9.81],
        "spawn_z": 1.2 if case == "air" else 0.43,
        "floor": None if case == "air" else {"size": [8.0, 8.0, 0.2], "pos": [0.0, 0.0, -0.1]},
        "obstacle": {"size": [0.6, 2.0, 0.04], "pos": [0.85, 0.0, 0.02]} if case == "step" else None,
        "material": {"static_friction": 0.8, "dynamic_friction": 0.8, "restitution": 0.0},
        "self_collision": True,
        "native_actuators": False,
        "root_fixed": False,
        "joint_names": JOINTS,
        "quaternion": "xyzw",
        "inertia_frame": "link",
        "contact_quantity": "net_normal_forces_w; includes all contacts on each body",
    }


def targets(case):
    """정책 없이 동일한 50Hz 목표를 200Hz 기록 그리드에 유지합니다."""
    if case not in CASES:
        raise ValueError(case)
    nominal = np.array([0.0, -0.5, 1.0] * 2 + [0.0, 0.5, -1.0] * 2 + [0.0] * 4, dtype=np.float32)
    q = np.broadcast_to(nominal, (STEPS, 16)).copy()
    qd = np.zeros_like(q)
    for step in range(STEPS):
        t = (step // DECIMATION) * DECIMATION * DT
        if case == "air":
            if 1.0 <= t < 2.0:
                q[step, [1, 4, 7, 10]] += 0.04
                qd[step, 12:] = 5.0
            elif 2.0 <= t < 3.0:
                q[step, [2, 5, 8, 11]] += 0.04
                qd[step, 12:] = -5.0
        elif case in ("roll", "step"):
            speed = 5.0 * np.clip((t - 1.0) / 0.5, 0.0, 1.0) if t < 3.0 else 0.0
            # 원본 URDF의 네 바퀴 축은 모두 -Y입니다. +X 주행에는 음의 회전 명령을 줍니다.
            qd[step, 12:] = -speed
            if case == "roll" and 2.0 <= t < 2.5:
                qd[step, [13, 15]] = -speed * 0.4
    return q, qd


def expected_torque(arrays, profile):
    """각 엔진이 보고한 직전 상태에 대한 독립 수식 검사입니다. 리셋은 없습니다."""
    motor = PROFILES[profile]
    kp = np.array([80.0] * 12 + [0.0] * 4, dtype=np.float32) * motor["pd_scale"]
    kd = np.array([2.0] * 12 + [0.8] * 4, dtype=np.float32) * motor["pd_scale"]
    limit = np.array([50.0] * 12 + [14.0] * 4, dtype=np.float32)
    vmax = np.array([25.76] * 12 + [65.5] * 4, dtype=np.float32)
    delay = np.array([motor["leg_delay"]] * 12 + [motor["wheel_delay"]] * 4)
    indexes = np.maximum(np.arange(STEPS)[:, None] - delay, 0)
    columns = np.arange(16)[None, :]
    raw = kp * (arrays["target_q"][indexes, columns] - arrays["pre_q"] - motor["bias"])
    raw += kd * (arrays["target_qd"][indexes, columns] - arrays["pre_qd"])
    saturation = limit / (1 - motor["battery"])
    lower = np.clip(saturation * (-1 - arrays["pre_qd"] / vmax), -limit, 0)
    upper = np.clip(saturation * (1 - arrays["pre_qd"] / vmax), 0, limit)
    return np.clip(raw, lower, upper) * motor["strength"]


def rotation_matrix(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(q).all() or np.any(norm < 1e-10):
        raise ValueError("유효하지 않은 quaternion입니다.")
    x, y, z, w = np.moveaxis(q / norm, -1, 0)
    rows = [
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
    ]
    return np.stack(rows, axis=-1).reshape(*q.shape[:-1], 3, 3)


def inertia_in_link(inertia, com_pose, frame="com"):
    """입력의 좌표계를 명시합니다. Lab body_inertia는 이미 링크 좌표계입니다."""
    if frame == "link":
        return np.asarray(inertia).reshape(*np.shape(com_pose)[:-1], 3, 3).copy()
    if frame != "com":
        raise ValueError(f"알 수 없는 관성 좌표계입니다: {frame}")
    rotation = rotation_matrix(np.asarray(com_pose)[..., 3:7])
    matrix = np.asarray(inertia).reshape(*rotation.shape[:-2], 3, 3)
    return rotation @ matrix @ np.swapaxes(rotation, -1, -2)


def quaternion_distance_deg(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.rad2deg(2 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=-1)), 0, 1)))


def stats(error):
    error = np.asarray(error, dtype=np.float64)
    return {"rmse": float(np.sqrt(np.mean(error**2))), "max_abs": float(np.abs(error).max())}


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def save_record(output, arrays, metadata):
    output = Path(output)
    with (output / "trace.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays, metadata=np.array(json.dumps(metadata, ensure_ascii=False)))
    write_json(output / "record.json", metadata)


def load_record(path):
    path = Path(path)
    with np.load(path / "trace.npz", allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"].item()))
        arrays = {key: data[key].copy() for key in data.files if key != "metadata"}
    if metadata.get("status") != "completed" or metadata.get("contract", {}).get("version") != PROTOCOL:
        raise ValueError("완료된 현재 프로토콜의 기록이 아닙니다.")
    contract = metadata["contract"]
    if contract != protocol(contract["case"], contract["profile"]):
        raise ValueError("기록된 검사 조건이 표준 프로토콜과 다릅니다.")
    body_count = len(metadata["body_names"])
    shapes = {key: (STEPS, 16) for key in ("target_q", "target_qd", "pre_q", "pre_qd", "q", "qd", "torque")}
    shapes.update(
        time=(STEPS,),
        root_pose=(STEPS, 7),
        root_velocity=(STEPS, 6),
        contact_normal_force=(STEPS, body_count, 3),
        initial_root_pose=(7,),
        initial_root_velocity=(6,),
        initial_q=(16,),
        initial_qd=(16,),
        mass=(body_count,),
        inertia_link=(body_count, 3, 3),
        com_position=(body_count, 3),
        com_pose=(body_count, 7),
        inertia_raw=(body_count, 3, 3),
        wheel_position=(STEPS, 4, 3),
        leg_limits=(12, 2),
        effort_limits=(16,),
        velocity_limits=(16,),
        armature=(16,),
    )
    if set(arrays) != set(shapes):
        raise ValueError("필수 기록 항목이 누락되었거나 알 수 없는 항목이 있습니다.")
    for key, shape in shapes.items():
        if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError(f"기록 shape 또는 유한 값 검사 실패: {key}")
    if not np.allclose(arrays["time"], (np.arange(STEPS) + 1) * DT, atol=1e-10, rtol=0):
        raise ValueError("시간 그리드가 다르거나 기록이 중단됐습니다.")
    if metadata.get("joint_names") != JOINTS or metadata.get("backend") not in BACKENDS:
        raise ValueError("관절 순서 또는 backend가 잘못됐습니다.")
    prefix = BACKEND_MODULES[metadata["backend"]]
    if not metadata.get("actual_backend_module", "").startswith(prefix):
        raise ValueError("요청 backend와 실제 backend가 다릅니다.")
    if len(set(metadata["body_names"])) != body_count or body_count == 0:
        raise ValueError("몸체 목록이 유효하지 않습니다.")
    if metadata["body_names"] != sorted(metadata["body_names"]):
        raise ValueError("몸체·접촉력의 기록 순서가 표준 순서와 다릅니다.")
    q, qd = targets(contract["case"])
    if not np.array_equal(arrays["target_q"], q) or not np.array_equal(arrays["target_qd"], qd):
        raise ValueError("목표 명령이 표준 입력과 다릅니다.")
    for key in ("root_pose", "initial_root_pose"):
        if not np.allclose(np.linalg.norm(arrays[key][..., 3:7], axis=-1), 1, atol=1e-4):
            raise ValueError("단위 quaternion이 아닙니다.")
    if not np.allclose(arrays["initial_q"], q[0], atol=1e-5, rtol=0):
        raise ValueError("실제 초기 관절 자세가 프로토콜과 다릅니다.")
    if not np.allclose(arrays["initial_qd"], 0, atol=1e-6) or not np.allclose(
        arrays["initial_root_velocity"], 0, atol=1e-6
    ):
        raise ValueError("실제 초기 속도가 0이 아닙니다.")
    if not np.allclose(arrays["initial_root_pose"][:3], [0, 0, contract["spawn_z"]], atol=1e-5, rtol=0):
        raise ValueError("실제 초기 몸통 위치가 프로토콜과 다릅니다.")
    if quaternion_distance_deg(arrays["initial_root_pose"][3:], [0, 0, 0, 1]) > 0.01:
        raise ValueError("실제 초기 몸통 방향이 프로토콜과 다릅니다.")
    if not np.allclose(arrays["pre_q"][0], arrays["initial_q"], atol=1e-6, rtol=0):
        raise ValueError("첫 토크 계산 상태가 초기 자세와 다릅니다.")
    if not np.allclose(arrays["pre_qd"][0], arrays["initial_qd"], atol=1e-6, rtol=0):
        raise ValueError("첫 토크 계산 상태가 초기 관절 속도와 다릅니다.")
    for key in ("q", "qd"):
        if not np.allclose(arrays[f"pre_{key}"][1:], arrays[key][:-1], atol=1e-6, rtol=0):
            raise ValueError("토크 직전 상태와 직전 물리 스텝의 상태가 연결되지 않습니다.")
    if np.any(arrays["mass"] <= 0) or np.any(np.linalg.eigvalsh(arrays["inertia_link"]) <= 0):
        raise ValueError("질량 또는 관성이 유효하지 않습니다.")
    inertia = arrays["inertia_link"]
    normalized = inertia_in_link(arrays["inertia_raw"], arrays["com_pose"], frame=contract["inertia_frame"])
    if not np.allclose(inertia, normalized, atol=1e-8, rtol=1e-5):
        raise ValueError("관성 좌표계 변환 기록이 일치하지 않습니다.")
    if not np.allclose(inertia, np.swapaxes(inertia, -1, -2), atol=1e-8):
        raise ValueError("관성 행렬이 대칭이 아닙니다.")
    eigenvalues = np.linalg.eigvalsh(inertia)
    if np.any(eigenvalues[:, 2] > eigenvalues[:, :2].sum(axis=1) + 1e-6):
        raise ValueError("관성이 삼각 부등식을 만족하지 않습니다.")
    if np.any(arrays["effort_limits"] <= 0) or np.any(arrays["velocity_limits"] <= 0) or np.any(arrays["armature"] < 0):
        raise ValueError("관절 물성·제한이 유효하지 않습니다.")
    predicted = expected_torque(arrays, contract["profile"])
    if not np.allclose(arrays["torque"], predicted, atol=2e-5, rtol=1e-5):
        raise ValueError(f"실제 실행 경로의 토크 수식 검사 실패: {stats(arrays['torque'] - predicted)}")
    return arrays, metadata


def compare_records(left, right, same_backend=False):
    a, ma = load_record(left)
    b, mb = load_record(right)
    if ma["contract"] != mb["contract"] or ma["body_names"] != mb["body_names"]:
        raise ValueError("검사 조건 또는 몸체 목록이 다릅니다.")
    if ma["fingerprint"] != mb["fingerprint"]:
        raise ValueError("모델·설정·검사 코드·공용 Isaac Lab 소스가 다릅니다.")
    for package in ("isaaclab", "torch", "numpy"):
        if (
            ma["runtime"]["versions"][package] is None
            or ma["runtime"]["versions"][package] != mb["runtime"]["versions"][package]
        ):
            raise ValueError(f"공통 런타임 버전이 다릅니다: {package}")
    if ma["collision_types"] != mb["collision_types"]:
        raise ValueError("스폰된 USD의 충돌 형상 구성이 다릅니다.")
    if ma["backend"] == mb["backend"] and not same_backend:
        raise ValueError("서로 다른 두 엔진의 기록이 필요합니다.")
    if ma["backend"] != mb["backend"] and same_backend:
        raise ValueError("반복성 검사는 같은 엔진의 기록이어야 합니다.")
    for key in (
        "mass",
        "inertia_link",
        "com_position",
        "initial_q",
        "initial_qd",
        "initial_root_velocity",
        "leg_limits",
        "effort_limits",
        "velocity_limits",
        "armature",
    ):
        if not np.allclose(a[key], b[key], atol=1e-5, rtol=1e-4):
            raise ValueError(f"실제 import된 모델 또는 초기 상태가 다릅니다: {key}")
    if not np.allclose(a["initial_root_pose"][:3], b["initial_root_pose"][:3], atol=1e-5, rtol=0):
        raise ValueError("초기 몸통 위치가 다릅니다.")
    if quaternion_distance_deg(a["initial_root_pose"][3:], b["initial_root_pose"][3:]) > 0.01:
        raise ValueError("초기 몸통 방향이 다릅니다.")
    metrics = {
        "leg_position_rad": stats(a["q"][:, :12] - b["q"][:, :12]),
        "wheel_rotation_rad": stats(np.unwrap(a["q"][:, 12:], axis=0) - np.unwrap(b["q"][:, 12:], axis=0)),
        "joint_velocity_rad_s": stats(a["qd"] - b["qd"]),
        "actuator_torque_nm": stats(a["torque"] - b["torque"]),
        "root_position_m": stats(np.linalg.norm(a["root_pose"][:, :3] - b["root_pose"][:, :3], axis=1)),
        "root_orientation_deg": stats(quaternion_distance_deg(a["root_pose"][:, 3:], b["root_pose"][:, 3:])),
        "root_linear_velocity_m_s": stats(a["root_velocity"][:, :3] - b["root_velocity"][:, :3]),
        "root_angular_velocity_rad_s": stats(a["root_velocity"][:, 3:] - b["root_velocity"][:, 3:]),
        "normal_contact_force_n": stats(a["contact_normal_force"] - b["contact_normal_force"]),
    }
    return {
        "status": "measured_requires_review",
        "same_backend": same_backend,
        "left": str(Path(left).resolve()),
        "right": str(Path(right).resolve()),
        "metrics": metrics,
        "note": "데이터 유효성·조건 일치를 통과했습니다. 운동 일치나 실물 정확성의 합격 판정은 아닙니다. "
        "토크 차이는 서로 달라진 관절 상태의 피드백 영향도 포함합니다.",
    }


def evidence(arrays, case):
    """입력이 실제 움직임·접촉을 일으켰는지 기록합니다. 정책 성공 기준은 아닙니다."""
    force = np.linalg.norm(arrays["contact_normal_force"], axis=-1)
    moved = np.linalg.norm(arrays["root_pose"][:, :2] - arrays["initial_root_pose"][:2], axis=1)
    rotation = rotation_matrix(arrays["root_pose"][:, 3:])
    tilt = np.rad2deg(np.arccos(np.clip(rotation[:, 2, 2], -1, 1)))
    exercised = {
        "air": bool(
            np.max(np.abs(arrays["q"][:, :12] - arrays["initial_q"][:12])) > 0.005
            and np.max(np.abs(arrays["qd"][:, 12:])) > 1
        ),
        "stand": bool(force.max() > 3),
        "roll": bool(moved.max() > 0.05),
        # 바퀴 하단이 단차 앞면에 도달했는지 보는 기하학적 증거입니다. 특정 물체 접촉 확정은 아닙니다.
        "step": bool(np.max(arrays["wheel_position"][:, :, 0]) + 0.081 >= 0.55),
    }[case]
    return {
        "excitation_observed": exercised,
        "min_root_z_m": float(arrays["root_pose"][:, 2].min()),
        "max_tilt_deg": float(tilt.max()),
        "max_planar_displacement_m": float(moved.max()),
        "peak_normal_force_n": float(force.max()),
        "posture_failure_observed": bool(tilt.max() > 60 or arrays["root_pose"][:, 2].min() < 0.15),
        "step_evidence": "geometric_reach_only" if case == "step" else None,
    }


def plot_comparison(left, right, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a, ma = load_record(left)
    b, mb = load_record(right)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    for data, meta in ((a, ma), (b, mb)):
        t = data["time"]
        label = meta["backend"]
        axes[0, 0].plot(t, data["root_pose"][:, 0], label=label)
        axes[0, 1].plot(t, data["root_pose"][:, 2], label=label)
        axes[1, 0].plot(t, data["q"][:, 1], label=label)
        axes[1, 1].plot(t, data["qd"][:, 12], label=label)
        axes[2, 0].plot(t, data["torque"][:, 1], label=label)
        axes[2, 1].plot(t, data["contact_normal_force"][:, :, 2].sum(axis=1), label=label)
    labels = (
        "Root x [m]",
        "Root z [m]",
        "FL hip-y [rad]",
        "FL wheel velocity [rad/s]",
        "FL hip-y actuator torque [Nm]",
        "Sum normal contact force z [N]",
    )
    for axis, label in zip(axes.flat, labels, strict=True):
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
        axis.legend()
    for axis in axes[-1]:
        axis.set_xlabel("Time [s]")
    fig.suptitle(f"{ma['contract']['case']} / {ma['contract']['profile']} — diagnostic comparison")
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def fingerprint(project_root, model, isaaclab_root):
    """소스 변경·다른 USD·다른 공용 checkout을 섞지 않습니다."""
    root = Path(project_root)
    paths = [
        root / name
        for name in (
            "src/s10_locomotion/assets/s10_cfg.py",
            "src/s10_locomotion/assets/stage1_model.py",
            "src/s10_locomotion/actuator/PDActuator.py",
            "src/s10_locomotion/validation/physics.py",
            "src/s10_locomotion/validation/physics_runner.py",
            "src/s10_locomotion/validation/training_guard.py",
            "scripts/check_physics.py",
        )
    ]
    values = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    model = Path(model)
    values["model"] = hashlib.sha256(model.read_bytes()).hexdigest()
    # 실제 import되는 프레임워크 경로와 핵심 인터페이스·backend 파일도 고정합니다.
    shared = Path(isaaclab_root)
    git_root = shared.parent
    head = subprocess.run(
        ["git", "-C", str(git_root), "rev-parse", "HEAD"], capture_output=True, check=True
    ).stdout.strip()
    diff = subprocess.run(
        ["git", "-C", str(git_root), "diff", "--binary", "HEAD", "--", "source"], capture_output=True, check=True
    ).stdout
    values["isaaclab_git_head"] = head.decode()
    values["isaaclab_tracked_source_diff_sha256"] = hashlib.sha256(diff).hexdigest()
    for name in (
        "isaaclab/isaaclab/sim/simulation_cfg.py",
        "isaaclab/isaaclab/actuators/actuator_collection.py",
        "isaaclab/isaaclab/assets/articulation/base_articulation.py",
        "isaaclab/isaaclab/assets/articulation/base_articulation_data.py",
        "isaaclab/isaaclab/sensors/contact_sensor/base_contact_sensor_data.py",
        "isaaclab_newton/isaaclab_newton/physics/newton_manager.py",
        "isaaclab_physx/isaaclab_physx/physics/physx_manager.py",
        "isaaclab_ov/isaaclab_ov/physics/ovphysx_manager.py",
        "isaaclab_ov/isaaclab_ov/assets/articulation/articulation_data.py",
    ):
        values[name] = hashlib.sha256((shared / name).read_bytes()).hexdigest()
    return values
