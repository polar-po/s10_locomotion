"""정책·물리 시뮬레이션 없이 S10 액추에이터 토크를 검사하고 비교 기록을 저장합니다.

기본 실행은 현재 구현과 독립 NumPy 수식을 비교합니다. --upstream-file은
원본 Isaac Lab 환경에서 수정하지 않은 Deep 파일을 읽어 기준 기록을 만듭니다.
현재 환경에서 --reference로 그 기록을 읽어야 원본 출력 비교가 수행됩니다.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from s10_locomotion.validation.training_guard import active_training

PROTOCOL = "s10-actuator-v1"
UPSTREAM_SHA256 = "d13f5b4865e510403452b77e83ad052f4d47a39617dafa3b8c9e4006f14e6fe3"
NUM_ENVS = 4
STEPS = 24
RESET_STEP = 18
RESET_IDS = [1, 3]
PROFILES = {
    "nominal": {"pd_scale": 1.0, "strength": 1.0, "bias": 0.0, "battery": 0.35},
    "delayed": {"pd_scale": 1.0, "strength": 1.0, "bias": 0.0, "battery": 0.35},
    "biased": {"pd_scale": 0.85, "strength": 1.1, "bias": 0.04, "battery": 0.45},
}
GROUPS = {
    "legs": {"joints": 12, "kp": 80.0, "kd": 2.0, "effort": 50.0, "velocity": 25.76, "delay": 5},
    "wheels": {"joints": 4, "kp": 0.0, "kd": 0.8, "effort": 14.0, "velocity": 65.50, "delay": 3},
}


def make_inputs(joints, velocity):
    """난수 없이 영오차·PD·포화·제동·시간 변화 입력을 만듭니다."""
    index = np.arange(STEPS * NUM_ENVS * joints).reshape(STEPS, NUM_ENVS, joints)
    q = ((index % 17 - 8) / 32).astype(np.float32)
    qd = ((index % 9 - 4) / 4 * velocity).astype(np.float32)
    target_q = q + ((index % 7 - 3) / 64).astype(np.float32)
    target_qd = ((index % 11 - 5) / 8).astype(np.float32)
    for value in (q, qd, target_q, target_qd):
        value[:4] = 0
    q[4:12] = qd[4:12] = 0
    target_qd[4:8] = 0.5
    target_q[8:12] = 100
    target_qd[8:12] = 1000
    return {"q": q, "qd": qd, "target_q": target_q, "target_qd": target_qd, "effort": np.full_like(q, 123.0)}


def formula_torque(inputs, group, profile, delay):
    """NumPy로 별도 계산합니다. 리셋 이후에는 가장 오래된 유효 명령까지만 지연합니다."""
    output = np.empty_like(inputs["q"])
    episode_start = np.zeros(NUM_ENVS, dtype=int)
    rows = np.arange(NUM_ENVS)
    limit, velocity = group["effort"], group["velocity"]
    saturation = limit / np.clip(1 - profile["battery"], 0.01, 1)
    for step in range(STEPS):
        if step == RESET_STEP:
            episode_start[RESET_IDS] = step
        delayed = np.maximum(step - delay, episode_start)
        position_error = inputs["target_q"][delayed, rows] - (inputs["q"][step] + profile["bias"])
        velocity_error = inputs["target_qd"][delayed, rows] - inputs["qd"][step]
        raw = group["kp"] * profile["pd_scale"] * position_error
        raw += group["kd"] * profile["pd_scale"] * velocity_error
        upper = np.clip(saturation * (1 - inputs["qd"][step] / velocity), 0, limit)
        lower = np.clip(saturation * (-1 - inputs["qd"][step] / velocity), -limit, 0)
        output[step] = np.clip(raw, lower, upper) * profile["strength"]
    return output


def compare_arrays(actual, expected, atol, rtol):
    if actual.shape != expected.shape:
        raise ValueError(f"배열 shape 불일치: {actual.shape} / {expected.shape}")
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    if not finite:
        return {"passed": False, "max_abs_error_nm": None, "rmse_nm": None, "finite": False}
    error = actual.astype(np.float64) - expected.astype(np.float64)
    return {
        "passed": bool(np.allclose(actual, expected, atol=atol, rtol=rtol)),
        "max_abs_error_nm": float(np.abs(error).max()),
        "rmse_nm": float(np.sqrt(np.mean(error**2))),
        "finite": True,
    }


def load_implementation(upstream_file):
    if upstream_file is None:
        from s10_locomotion.actuator.PDActuator import RandomPDActuator, RandomPDActuatorCfg

        return RandomPDActuator, RandomPDActuatorCfg, Path(inspect.getfile(RandomPDActuator))
    path = upstream_file.resolve(strict=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != UPSTREAM_SHA256:
        raise ValueError("고정한 Deep 원본 파일의 SHA256과 다릅니다. docs/source_map.json을 확인하세요.")
    spec = importlib.util.spec_from_file_location("s10_actuator_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.RandomPDActuator, module.RandomPDActuatorCfg, path


def run_cases(model_type, cfg_type, device):
    import torch

    from isaaclab.utils.types import ArticulationActions

    arrays, checks = {}, {}
    for group_name, group in GROUPS.items():
        inputs = make_inputs(group["joints"], group["velocity"])
        for profile_name, profile in PROFILES.items():
            delay = group["delay"] if profile_name == "delayed" else (2 if profile_name == "biased" else 0)
            kwargs = dict(
                joint_names_expr=[".*"],
                stiffness=group["kp"],
                damping=group["kd"],
                min_delay=delay,
                max_delay=delay,
                motor_strength=(profile["strength"],) * 2,
                PD_random_range=(profile["pd_scale"],) * 2,
                pos_bias_range=(profile["bias"],) * 2,
                t_n_vel_range=(profile["battery"],) * 2,
            )
            # Isaac Lab 2.3.2와 3.0의 설정 필드 이름만 구분합니다. 원본 수식은 수정하지 않습니다.
            current_api = "actuator_effort_limit" in cfg_type.__dataclass_fields__
            kwargs["actuator_effort_limit" if current_api else "effort_limit"] = group["effort"]
            kwargs["actuator_velocity_limit" if current_api else "velocity_limit"] = group["velocity"]
            model = model_type(
                cfg_type(**kwargs),
                joint_names=[f"joint_{i}" for i in range(group["joints"])],
                joint_ids=slice(None),
                num_envs=NUM_ENVS,
                device=device,
            )
            model.reset(slice(None))
            tensors = {key: torch.as_tensor(value, device=device) for key, value in inputs.items()}
            torque = []
            with torch.inference_mode():
                for step in range(STEPS):
                    if step == RESET_STEP:
                        model.reset(RESET_IDS)
                    action = ArticulationActions(
                        joint_positions=tensors["target_q"][step].clone(),
                        joint_velocities=tensors["target_qd"][step].clone(),
                        joint_efforts=tensors["effort"][step].clone(),
                    )
                    output = model.compute(action, tensors["q"][step], tensors["qd"][step])
                    torque.append(output.joint_efforts.detach().clone())
            key = f"{group_name}/{profile_name}"
            for name, value in inputs.items():
                arrays[f"{key}/{name}"] = value
            arrays[f"{key}/torque"] = torch.stack(torque).cpu().numpy()
            checks[key] = formula_torque(inputs, group, profile, delay)
    return arrays, checks


def compare_reference(arrays, path, contract, atol, rtol):
    with np.load(path, allow_pickle=False) as reference:
        metadata = json.loads(str(reference["metadata"].item()))
        if metadata.get("implementation") != "deep-original" or metadata.get("source_sha256") != UPSTREAM_SHA256:
            raise ValueError("기준 기록은 --upstream-file로 얻은 고정된 Deep 원본의 기록이어야 합니다.")
        if metadata.get("contract") != contract:
            raise ValueError("비교 프로토콜·파라미터가 일치하지 않습니다.")
        if set(reference.files) != {*arrays, "metadata"}:
            raise ValueError("비교 기록의 배열 목록이 일치하지 않습니다.")
        result = {}
        for key, value in arrays.items():
            if not key.endswith("/torque"):
                if value.shape != reference[key].shape or not np.array_equal(value, reference[key]):
                    raise ValueError(f"비교 입력이 일치하지 않습니다: {key}")
                continue
            result[key.removesuffix("/torque")] = compare_arrays(value, reference[key], atol, rtol)
    return result, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="기본값 cuda. CPU가 필요하면 명시적으로 지정합니다.")
    parser.add_argument("--output", type=Path, help="새 결과 디렉터리. 기존 디렉터리는 사용하지 않습니다.")
    parser.add_argument("--reference", type=Path, help="원본 환경에서 저장한 traces.npz")
    parser.add_argument("--upstream-file", type=Path, help="원본 환경에서만 지정하는 Deep PDActuator.py 경로")
    parser.add_argument("--atol", type=float, default=2e-5, help="토크 절대 허용 오차, Nm")
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument(
        "--allow-concurrent-training",
        action="store_true",
        help="학습 중 GPU 점검을 명시적으로 허용합니다. 기본은 중단합니다.",
    )
    args = parser.parse_args()
    if any(not math.isfinite(x) or x < 0 for x in (args.atol, args.rtol)):
        parser.error("허용 오차는 0 이상의 유한한 값이어야 합니다.")
    if args.upstream_file and args.reference:
        parser.error("원본 기록 생성과 현재 구현 비교는 별도 실행으로 진행하세요.")
    if args.reference and not args.reference.is_file():
        parser.error("기준 기록을 찾을 수 없습니다.")
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or Path(__file__).resolve().parents[1] / "results" / f"actuator_check_{timestamp}"
    if output.exists():
        parser.error("결과 경로가 이미 존재합니다. 새 경로를 지정하세요.")
    training = [] if args.allow_concurrent_training else active_training()
    if training:
        report = {
            "status": "blocked_training_active",
            "training": training,
            "note": "GPU 토크 점검을 시작하지 않았습니다. 학습 종료 후 다시 실행하세요.",
        }
        output.mkdir(parents=True, exist_ok=False)
        with (output / "report.json").open("x") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(2)

    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA를 사용할 수 없습니다. CPU로 자동 전환하지 않습니다.")
    model_type, cfg_type, source = load_implementation(args.upstream_file)
    arrays, expected = run_cases(model_type, cfg_type, args.device)
    contract = dict(
        protocol=PROTOCOL,
        groups=GROUPS,
        profiles=PROFILES,
        steps=STEPS,
        num_envs=NUM_ENVS,
        reset_step=RESET_STEP,
        reset_ids=RESET_IDS,
    )
    metadata = {
        "contract": contract,
        "implementation": "deep-original" if args.upstream_file else "project-current",
        "source_path": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(torch.device(args.device)),
        "created_utc": timestamp,
    }
    formula = {
        key: compare_arrays(arrays[f"{key}/torque"], value, args.atol, args.rtol) for key, value in expected.items()
    }
    original, reference_metadata = None, None
    if args.reference:
        original, reference_metadata = compare_reference(arrays, args.reference, contract, args.atol, args.rtol)
    passed = all(item["passed"] for item in formula.values())
    if original is not None:
        passed = passed and all(item["passed"] for item in original.values())
    report = {
        "passed": passed,
        "metadata": metadata,
        "atol_nm": args.atol,
        "rtol": args.rtol,
        "formula_checks": formula,
        "original_comparison": original,
        "reference_metadata": reference_metadata,
        "note": "수식·고정 입력 토크 검사입니다. 원본 비교는 original_comparison이 있을 때만 수행됩니다. "
        "물리엔진·접촉·실물 모터·학습 정책의 검증이 아닙니다.",
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "traces.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays, metadata=np.array(json.dumps(metadata, ensure_ascii=False)))
    with (output / "report.json").open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"저장 위치: {output}")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
