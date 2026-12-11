"""한 번 실행으로 S10의 Newton·OVPhysX 전체 조건을 순차 기록하고 비교합니다."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path

# 다른 Isaac Lab 3.0 실행 환경에서도 같은 프로젝트 소스를 사용합니다.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from s10_locomotion.validation.physics import (
    BACKENDS,
    CASES,
    DEFAULT_ENGINES,
    PROFILES,
    compare_records,
    evidence,
    load_record,
    plot_comparison,
    write_json,
)
from s10_locomotion.validation.physics_runner import record_physics, runtime_probe
from s10_locomotion.validation.training_guard import active_training


def child_env():
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def probe_process(python, backend, device="cuda:0", allow_concurrent=False):
    command = [python, str(Path(__file__).resolve()), "--probe", "--backend", backend, "--device", device]
    if allow_concurrent:
        command.append("--allow-concurrent-training")
    process = None
    try:
        process = subprocess.run(
            command, env=child_env(), cwd=ROOT, capture_output=True, text=True, timeout=60, check=False
        )
        value = json.loads(process.stdout)
        if process.returncode != 0 or value.get("backend") != backend:
            raise ValueError(f"probe 종료 코드 {process.returncode}, backend={value.get('backend')}")
        value["stderr"] = process.stderr
        return value
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {
            "status": "probe_failed",
            "backend": backend,
            "python": python,
            "error": str(exc),
            "command": command,
            "stdout": process.stdout if process is not None else None,
            "stderr": process.stderr if process is not None else None,
        }


def select_runtime(backend, requested, device, allow_concurrent):
    """현재 Python을 우선 사용하고, OVPhysX만 기존 Go2 Python을 읽기 전용 후보로 확인합니다."""
    candidates = [requested] if requested else [sys.executable]
    if requested is None and backend == "ovphysx":
        existing = ROOT.parents[1] / "go2/go2_locomotion/.venv/bin/python"
        if existing.is_file() and str(existing) not in candidates:
            candidates.append(str(existing))
    attempts = []
    for python in candidates:
        probe = probe_process(python, backend, device=device, allow_concurrent=allow_concurrent)
        attempts.append({"python": python, "probe": probe})
        if probe["status"] == "ready_to_attempt":
            return python, probe, attempts
    return None, attempts[-1]["probe"], attempts


def runtime_mismatches(probes, engines):
    left, right = (probes[name] for name in engines)
    differences = []
    for name in ("isaaclab", "torch", "numpy"):
        a, b = left.get("versions", {}).get(name), right.get("versions", {}).get(name)
        if a is None or a != b:
            differences.append(f"{name}: {a!r} / {b!r}")
    if not left.get("isaaclab_source") or left.get("isaaclab_source") != right.get("isaaclab_source"):
        differences.append("isaaclab 실제 소스 경로 불일치")
    return differences


def run_worker(python, backend, case, profile, destination, device, timeout, allow_concurrent=False):
    destination.mkdir(parents=True, exist_ok=False)
    command = [
        python,
        str(Path(__file__).resolve()),
        "--record",
        "--backend",
        backend,
        "--case",
        case,
        "--profile",
        profile,
        "--device",
        device,
        "--output",
        str(destination / "data"),
    ]
    if allow_concurrent:
        command.append("--allow-concurrent-training")
    write_json(destination / "command.json", command)
    with (destination / "process.log").open("x") as stream:
        process = subprocess.run(
            command, env=child_env(), cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False, timeout=timeout
        )
    if process.returncode != 0:
        raise RuntimeError(f"{backend}/{case}/{profile} 실행 실패({process.returncode}): {destination / 'process.log'}")
    load_record(destination / "data")
    return destination / "data"


def run_suite(args, output, probes, interpreters):
    results, repeats, observations = [], [], []
    summary = {
        "status": "running",
        "probes": probes,
        "cases": args.cases,
        "profiles": args.profiles,
        "repeat_count": args.repeats,
        "engines": args.engines,
        "interpreters": interpreters,
        "cross_backend": results,
        "within_backend_repeatability": repeats,
        "observations": observations,
        "scope": "현재 Isaac Lab 3.0의 동일 모델·동일 명령 비교. Deep 원본 전체 환경의 재현이 아님.",
    }
    try:
        for profile in args.profiles:
            for case in args.cases:
                records = {}
                for backend in args.engines:
                    records[backend] = []
                    for index in range(args.repeats):
                        destination = output / profile / case / f"{backend}_repeat_{index}"
                        print(f"기록: {profile}/{case}/{backend}/{index}", flush=True)
                        record = run_worker(
                            interpreters[backend],
                            backend,
                            case,
                            profile,
                            destination,
                            args.device,
                            args.worker_timeout,
                            args.allow_concurrent_training,
                        )
                        arrays, _ = load_record(record)
                        observation = evidence(arrays, case)
                        observations.append(
                            {"backend": backend, "case": case, "profile": profile, "repeat": index, **observation}
                        )
                        records[backend].append(record)
                        if index > 0:
                            repeats.append(compare_records(records[backend][0], record, same_backend=True))
                for index in range(args.repeats):
                    results.append(compare_records(records[args.engines[0]][index], records[args.engines[1]][index]))
                plot_comparison(
                    records[args.engines[0]][0], records[args.engines[1]][0], output / profile / case / "comparison.png"
                )
        full = set(args.cases) == set(CASES) and set(args.profiles) == set(PROFILES)
        exercised = all(item["excitation_observed"] for item in observations)
        summary["status"] = "measured_requires_review" if full and exercised else "partial_requires_review"
        summary["note"] = (
            "반복 오차와 엔진 간 오차를 함께 검토하세요. 임의의 허용치로 물리 일치 합격을 선언하지 않습니다."
        )
        write_json(output / "summary.json", summary)
        print(f"{summary['status']}: {output / 'summary.json'}", flush=True)
        return 0
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        summary["traceback"] = traceback.format_exc()
        write_json(output / "summary.json", summary)
        print(f"실패: {exc}\n기록: {output / 'summary.json'}", file=sys.stderr)
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true", help="두 실행 환경의 가용성만 점검합니다.")
    modes.add_argument("--compare", type=Path, nargs=2, metavar=("NEWTON_RECORD", "PHYSX_RECORD"))
    modes.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    modes.add_argument("--record", action="store_true", help="단일 backend의 실제 시뮬레이션을 기록합니다.")
    parser.add_argument("--backend", choices=BACKENDS)
    parser.add_argument(
        "--engines",
        choices=BACKENDS,
        nargs=2,
        default=list(DEFAULT_ENGINES),
        help="suite에서 비교할 두 엔진. 기본 Newton + OVPhysX",
    )
    parser.add_argument("--case", choices=CASES, default="stand")
    parser.add_argument("--profile", choices=PROFILES, default="nominal")
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--profiles", choices=PROFILES, nargs="+", default=list(PROFILES))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--worker-timeout", type=float, default=600, help="개별 기록 프로세스 제한 시간, 초")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--python-newton", default=sys.executable)
    parser.add_argument("--python-ovphysx", help="미지정 시 현재 환경, 기존 Go2 환경 순서로 확인합니다.")
    parser.add_argument(
        "--python-physx", default=sys.executable, help="Isaac Sim PhysX를 실행할 수 있는 Isaac Lab 3.0 Python 경로"
    )
    parser.add_argument("--output", type=Path, help="새 결과 디렉터리")
    parser.add_argument(
        "--allow-concurrent-training",
        action="store_true",
        help="학습 중 GPU 검사를 명시적으로 허용합니다. 기본은 학습 감지 시 중단합니다.",
    )
    args = parser.parse_args()
    if not args.device.startswith("cuda"):
        parser.error("이 비교는 CUDA 장치만 사용합니다. CPU로 대체하지 않습니다.")
    if args.repeats < 2:
        parser.error("suite는 엔진별 반복성을 확인하기 위해 --repeats 2 이상이 필요합니다.")
    if not math.isfinite(args.worker_timeout) or args.worker_timeout <= 0:
        parser.error("--worker-timeout은 양의 유한한 값이어야 합니다.")
    if len(set(args.cases)) != len(args.cases) or len(set(args.profiles)) != len(args.profiles):
        parser.error("검사 조건에 중복 항목이 있습니다.")
    if args.engines[0] == args.engines[1]:
        parser.error("서로 다른 두 엔진을 선택하세요.")
    if (args.probe or args.record) and args.backend is None:
        parser.error("--backend를 명시하세요.")
    if args.probe:
        training = [] if args.allow_concurrent_training else active_training()
        value = (
            {"status": "blocked_training_active", "backend": args.backend, "training": training}
            if training
            else runtime_probe(args.backend, args.device)
        )
        print(json.dumps(value, ensure_ascii=False))
        return 0
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output or ROOT / "results" / f"physics_check_{timestamp}").resolve()
    if output.exists():
        parser.error("결과 경로가 이미 존재합니다. 새 경로를 지정하세요.")
    output.mkdir(parents=True, exist_ok=False)
    if not args.compare and not args.allow_concurrent_training:
        training = active_training()
        if training:
            report = {
                "status": "blocked_training_active",
                "training": training,
                "note": "GPU 점검·시뮬레이션을 시작하지 않았습니다. 학습 종료 후 다시 실행하세요.",
            }
            write_json(output / "summary.json", report)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 2
    if args.record:
        probe = runtime_probe(args.backend, args.device)
        write_json(output / "preflight.json", probe)
        if probe["status"] != "ready_to_attempt":
            print(json.dumps(probe, ensure_ascii=False, indent=2))
            return 2
        try:
            record_physics(args.backend, args.case, args.profile, output, args.device)
            return 0
        except Exception as exc:
            write_json(
                output / "failure.json", {"status": "failed", "error": str(exc), "traceback": traceback.format_exc()}
            )
            raise
    if args.compare:
        try:
            report = compare_records(*args.compare)
            write_json(output / "comparison.json", report)
            plot_comparison(*args.compare, output / "comparison.png")
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0
        except Exception as exc:
            write_json(output / "failure.json", {"status": "failed", "error": str(exc)})
            raise
    requested = {
        "newton_mjwarp": args.python_newton,
        "ovphysx": args.python_ovphysx,
        "isaacsim_physx": args.python_physx,
    }
    probes, interpreters, attempts = {}, {}, {}
    for backend in args.engines:
        interpreters[backend], probes[backend], attempts[backend] = select_runtime(
            backend,
            requested[backend],
            args.device,
            args.allow_concurrent_training,
        )
    write_json(output / "preflight.json", {"selected": probes, "interpreters": interpreters, "attempts": attempts})
    if any(value["status"] != "ready_to_attempt" for value in probes.values()):
        write_json(output / "summary.json", {"status": "blocked_runtime_unavailable", "probes": probes})
        print(json.dumps(probes, ensure_ascii=False, indent=2))
        print(f"실행 환경 미충족. 시뮬레이션을 시작하지 않았습니다: {output}")
        return 2
    differences = runtime_mismatches(probes, args.engines)
    if differences:
        write_json(
            output / "summary.json",
            {"status": "blocked_runtime_mismatch", "differences": differences, "probes": probes},
        )
        print(f"두 실행 환경이 다릅니다. 시뮬레이션 미실행: {differences}")
        return 2
    if args.preflight:
        print(json.dumps(probes, ensure_ascii=False, indent=2))
        print(f"사전 점검 완료. 실제 시뮬레이션은 미실행입니다: {output}")
        return 0
    return run_suite(args, output, probes, interpreters)


if __name__ == "__main__":
    raise SystemExit(main())
