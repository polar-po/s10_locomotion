"""Compare completed Walk torque traces without loading Isaac Lab or the policy."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np

LABELS = {"A": "학습 조건", "B": "평균 행동", "D": "다리 PD 게인 고정"}
GAIN_LABELS = {"A": "둘 다 랜덤", "KD": "Kd만 고정", "KP": "Kp만 고정", "D": "둘 다 고정"}
V28_LABELS = {"A": "V28 학습 조건", "STRESS": "V27 게인 무작위화"}
NOMINAL = {"kp": 80.0, "kd": 1.5}
MATCH = (
    "checkpoint",
    "iteration",
    "seed",
    "num_envs",
    "policy_steps",
    "leg_order",
    "terrain_sha256",
    "events_sha256",
    "checkpoint_events_sha256",
)


def read_runs(paths, *, revision=27):
    runs = {}
    for key, folder in paths.items():
        run = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if (
            run["condition"] != key
            or run["task"] != f"Research-S10-Stage1V{revision}-Walk"
            or run["policy_updates"] != 0
            or run["physics_dt_s"] != 0.005
            or run["policy_dt_s"] != 0.02
            or run["threshold_nm"] != 20
            or run["ticks"] != 4 * run["policy_steps"]
            or run.get("startup_ticks") != 20
            or run.get("skip_nonintegrated_leg_write") is not True
            or run.get("steady", {}).get("valid_pairs_per_axis", 0) <= 0
        ):
            raise ValueError(f"{key}의 V{revision} 진단 조건 또는 초기 100 ms 제외 집계를 확인하세요.")
        axes = run["steady"]["by_joint"]
        if len(axes) != 12 or set(axes) != set(run["leg_order"]):
            raise ValueError(f"{key}에 다리 12축 집계가 필요합니다.")
        runs[key] = run
        for field in MATCH:
            if run[field] != runs["A"][field]:
                raise ValueError(f"A와 {key}의 {field} 값이 다릅니다.")
    return runs


def check_gains(paths, runs, *, v28=False):
    """The original A and D predate full gain ranges. Use their counters and saved PD samples."""
    with np.load(paths["A"] / "dynamics.npz") as data:
        reference = dict(data)
    for key, run in runs.items():
        if run["events_sha256"] != run["checkpoint_events_sha256"] or run["max_events"] != runs["A"]["max_events"]:
            raise ValueError(f"{key}의 이벤트 또는 저장 설정이 기준과 다릅니다.")
        if run["first_target"]["initial"]["samples"] != run["num_envs"] or any(
            group["mismatch"] for group in run["first_target"].values()
        ):
            raise ValueError(f"{key}의 초기화 후 첫 다리 목표를 확인하세요.")
        if key != "A":
            with np.load(paths[key] / "dynamics.npz") as data:
                if set(data.files) != set(reference) or any(
                    not np.array_equal(data[name], value) for name, value in reference.items()
                ):
                    raise ValueError(f"A와 {key}의 초기 질량·관성·COM·armature 또는 순서가 다릅니다.")
        if v28:
            if not run.get("checkpoint_sha256") or run["checkpoint_sha256"] != runs["A"]["checkpoint_sha256"]:
                raise ValueError("두 V28 진단이 같은 체크포인트를 사용했는지 확인하세요.")
            fixed = {"kp": None, "kd": NOMINAL["kd"] if key == "A" else None}
        else:
            fixed = {gain: value if key in (gain.upper(), "D") else None for gain, value in NOMINAL.items()}
        for gain, target in fixed.items():
            # V27 native counters assign equality to "high".
            low, high = (run["native"][f"exposure_{gain}_{side}"] for side in ("low", "high"))
            if low + high != run["ticks"] * run["num_envs"] * 12 or (target is not None and low):
                raise ValueError(f"{key}의 {gain} 계측 수가 설정과 다릅니다.")
            if target is None and (key == "A" or v28) and not (low and high):
                raise ValueError(f"{key}의 {gain} 무작위 설정을 확인할 수 없습니다.")
        if not v28 and key in ("A", "D") and "leg_gain_ranges" not in run:
            # No waveform is guaranteed when there are no events.
            for idx in range(run["windows"] if key == "D" else 0):
                with np.load(paths[key] / "windows" / f"event_{idx:04d}.npz") as data:
                    if any(
                        not np.all(data[gain][data["valid"]] == value)
                        for gain, value in fixed.items()
                        if value is not None
                    ):
                        raise ValueError(f"{key}의 저장 파형에 잘못된 고정 게인이 있습니다.")
            continue
        if run["fixed_leg_gains"] != fixed or run["action_mode"] != "sampled" or not run.get("leg_gain_ranges"):
            raise ValueError(f"{key}의 고정 게인 또는 탐색 설정이 잘못됐습니다.")
        for gain, value in {**fixed, "strength": None}.items():
            bounds = run["leg_gain_ranges"][gain]
            low, high = bounds["min"], bounds["max"]
            if value is None:
                ok = 0 < low < high and bounds["varying_axes"] == 12
                if v28 and gain in NOMINAL:
                    ok = ok and low < NOMINAL[gain] <= high
            else:
                ok = low == high == value and bounds["varying_axes"] == 0
            if not ok:
                raise ValueError(f"{key}의 실제 {gain} 범위가 잘못됐습니다. {bounds}")


def gain_contrasts(runs):
    def rates(run):
        steady = run["steady"]
        n = steady["valid_pairs_per_axis"]
        move = run["steady_by_mode"]["move"]
        ticks = move["valid_pairs_per_axis"]
        return (
            steady["hits"] * 1e6 / (12 * n),
            move["by_joint"]["hl_knee"] * 1e6 / ticks if ticks else None,
            run["bursts"]["qualifying"] * 1e6 / (12 * n),
        )

    lines = [
        "## 한 게인만 고정했을 때의 변화",
        "",
        "각 칸은 조건 변경 전후 100만 유효 쌍당 빈도의 차이다. 음수면 감소다.",
        "HL은 이동 중 왼쪽 뒷무릎, 나머지는 100 ms 이후 모든 상태의 12축을 합산했다.",
        "",
        "| 고정한 게인 | 비교 | 전체 반전 | 이동 HL 반전 | 4연속 이상 구간 |",
        "|---|---|---:|---:|---:|",
    ]
    for gain, before, after in (("Kd", "A", "KD"), ("Kd", "KP", "D"), ("Kp", "A", "KP"), ("Kp", "KD", "D")):
        changes = [
            f"{b - a:+.3f}" if a is not None and b is not None else "—"
            for a, b in zip(rates(runs[before]), rates(runs[after]), strict=True)
        ]
        lines.append(f"| {gain} | {before} → {after} | " + " | ".join(changes) + " |")
    lines += [
        "",
        "같은 게인을 고정해도 다른 게인 조건에 따라 변화량이 다를 수 있다. 두 변화량을 단순 합산하지 않는다.",
        "고정은 게인의 평균과 산포를 함께 바꿀 수 있다. 모터 강도는 네 조건 모두 무작위다.",
        "",
        "## 신규 조건의 전체 200 Hz 표본에서 측정한 범위",
        "",
        "| 조건 | Kp | Kd | 모터 강도 |",
        "|---|---:|---:|---:|",
    ]
    for key in ("KD", "KP"):
        bounds = runs[key]["leg_gain_ranges"]
        cells = [f"{bounds[g]['min']:.4f}~{bounds[g]['max']:.4f}" for g in ("kp", "kd", "strength")]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    return lines


def compare(root: Path, baseline: Path | None = None, *, v28=False) -> str:
    if v28 and baseline:
        raise ValueError("V28 진단에는 V27의 기존 결과를 사용할 수 없습니다.")
    labels = V28_LABELS if v28 else GAIN_LABELS if baseline else LABELS
    revision = 28 if v28 else 27
    paths = {key: (baseline if baseline and key in ("A", "D") else root) / key for key in labels}
    runs = read_runs(paths, revision=revision)
    if v28:
        check_gains(paths, runs, v28=True)
    elif baseline:
        if root.resolve() == baseline.resolve():
            raise ValueError("기존 A·D 결과와 새 결과는 서로 다른 폴더에 보관하세요.")
        check_gains(paths, runs)

    a = runs["A"]
    lines = [
        f"# V{revision} 보행 토크 반전 비교",
        "",
        f"모델 {a['iteration']} · 시드 {a['seed']} · 환경 {a['num_envs']:,}개 · 정책 {a['policy_steps']:,}스텝",
        "",
        "각 에피소드의 첫 100 ms를 제외했다. 5 ms 간격으로 양쪽 토크가 모두 절댓값 20 N·m를 넘고 부호가 바뀌면 센다.",
        "빈도는 유효한 같은 관절 표본 100만 쌍당 횟수다. 전체 빈도는 12축을 합산하고 HL·HR은 각 뒷무릎만 센다.",
        "",
        "| 조건별 보고서 | 축당 유효 쌍 | 전체 건수 | 전체 빈도 | HL 빈도 | HR 빈도 | HL 연속 구간 수 | HL 최장 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, run in runs.items():
        steady = run["steady"]
        n = steady["valid_pairs_per_axis"]
        axes = steady["by_joint"]
        hits = sum(axis["hits"] for axis in axes.values())
        hl, hr = axes["hl_knee"], axes["hr_knee"]
        link = quote(os.path.relpath(paths[key] / "report.md", root))
        lines.append(
            f"| [{key} {labels[key]}]({link}) | {n:,} | {hits:,} | {hits * 1e6 / (12 * n):.2f} | "
            f"{hl['hits'] * 1e6 / n:.2f} | {hr['hits'] * 1e6 / n:.2f} | {hl['starts']:,} | "
            f"{hl['longest_run_ticks'] * 5} |"
        )

    if v28:
        lines += [
            "",
            "## 같은 V28 정책의 게인 민감도",
            "",
            "두 조건 모두 학습 중의 확률적 행동을 사용했다. 초기 질량·관성·COM과 저장된 지형 배치를 맞췄다.",
            "A에서는 다리 12축 Kd를 1.5로 유지했다. STRESS에서는 V27처럼 Kd도 매 에피소드에 뽑았다.",
            "고정한 값은 모터 강도를 곱하기 전의 Kd다. 두 조건 모두 모터 강도와 Kp를 무작위로 적용했다.",
            "",
            "| 조건 | 실제 Kp 범위 | 실제 Kd 범위 | Kd 변화 축 수 | 모터 강도 범위 |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, run in runs.items():
            bounds = run["leg_gain_ranges"]
            kp, kd, strength = [f"{bounds[g]['min']:.4f}~{bounds[g]['max']:.4f}" for g in ("kp", "kd", "strength")]
            lines.append(f"| {key} | {kp} | {kd} | {bounds['kd']['varying_axes']} | {strength} |")
    elif baseline:
        lines.extend(["", *gain_contrasts(runs)])
    lines += [
        "",
        "## 이동과 연속 반전",
        "",
        "이동은 move 상태만 집계했다. 연속 반전은 100 ms 이후 모든 상태에서 같은 축에 4회 이상 이어진 구간이다.",
        "",
        "| 조건 | 이동 축당 쌍 | 이동 중 반전 | 이동 HL 빈도 | 이동 HR 빈도 | 연속 반전 구간 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, run in runs.items():
        move = run["steady_by_mode"]["move"]
        n = move["valid_pairs_per_axis"]
        rates = [f"{move['by_joint'][axis] * 1e6 / n:.2f}" if n else "—" for axis in ("hl_knee", "hr_knee")]
        lines.append(f"| {key} | {n:,} | {move['hits']:,} | {rates[0]} | {rates[1]} | {run['bursts']['qualifying']} |")

    lines += [
        "",
        "리셋 뒤 첫 물리 스텝에서 지연 전 요청과 PD 목표를 비교했다. 불일치가 남으면 초기 파형부터 확인한다.",
        "",
        "| 조건 | 최초 100 ms 반전 | 자동 리셋 100 ms 반전 | 최초 불일치 / 시작 | 자동 불일치 / 시작 |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, run in runs.items():
        rows = [run["first_target"][group] for group in ("initial", "auto")]
        cells = [f"{row['mismatch']:,} / {row['samples']:,}" if row["samples"] else "—" for row in rows]
        lines.append(f"| {key} | {run['initial']['hits']:,} | {run['auto']['hits']:,} | {cells[0]} | {cells[1]} |")
    lines += [
        "",
        "아래 추종 오차는 전체 이동 구간, 무릎각은 각 방향의 직진 표본에서 구한 절댓값 평균이다.",
        "같은 시드여도 조건에 따라 궤적과 리셋 시점이 달라질 수 있다.",
        "",
        "| 조건 | vx RMSE m/s | yaw RMSE rad/s | 전진 HL / HR ° | 후진 HL / HR ° |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, run in runs.items():
        motion = run["motion"]
        cells = [f"{motion[k]:.4f}" if k in motion else "—" for k in ("vx_rmse", "yaw_rmse")]
        for direction in ("forward", "backward"):
            names = [f"{direction}_{leg}_knee_abs_deg" for leg in ("hl", "hr")]
            cells.append(" / ".join(f"{motion[k]:.1f}" if k in motion else "—" for k in names))
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="비교할 진단 결과 경로")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", type=Path, help="A·D를 재사용할 기존 결과 경로")
    mode.add_argument("--check-gains-baseline", action="store_true", help="기존 A·D 호환성만 검사")
    mode.add_argument("--v28", action="store_true", help="같은 V28 체크포인트에서 A와 STRESS를 비교")
    args = parser.parse_args(argv)
    try:
        if args.check_gains_baseline:
            paths = {key: args.root / key for key in ("A", "D")}
            runs = read_runs(paths)
            check_gains(paths, runs)
            print(f"A·D 기준 결과 확인 완료 {args.root}")
            return
        report = compare(args.root, args.baseline, v28=args.v28)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    path = args.root / "comparison.md"
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"비교 결과 {path}")


if __name__ == "__main__":
    main()
