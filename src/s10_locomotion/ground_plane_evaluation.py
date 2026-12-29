"""Score the independent estimator from saved 50 Hz stop tests. No simulator imports."""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .ground_plane import confidence_score, estimate_plane, unit, wheel_geometry
from .stop_recovery_cases import surface_heights

LEGS = ("fl", "fr", "hl", "hr")
TRACE_FIELDS = (
    "valid",
    "reset",
    "roll_pitch",
    "leg_error",
    "diagnostic_gyro",
    "diagnostic_joint_velocity",
    "diagnostic_yaw",
    "diagnostic_wheel_center_body_m",
    "diagnostic_contact",
    "root_position",
    "mode",
    "diagnostic_full_holding",
)


def mesh_heights(case, xy):
    """Interpolate the same two triangles per 10 cm grid cell as fixed_surface."""
    x, y = np.linspace(-20, 20, 401), np.linspace(-4, 4, 81)
    grid = surface_heights(case["surface"], x, y, case["sample_seed"])
    index = (np.asarray(xy) + (20, 4)) * 10
    ok = np.isfinite(index).all(-1) & ((index >= 0) & (index <= (400, 80))).all(-1)
    index = np.where(ok[..., None], index, 0)
    ij = np.minimum(index.astype(int), (399, 79))
    i, j = ij[..., 0], ij[..., 1]
    u, v = np.moveaxis(index - ij, -1, 0)
    a, b, c, d = grid[i, j], grid[i + 1, j], grid[i, j + 1], grid[i + 1, j + 1]
    z = np.where(u + v <= 1, (1 - u - v) * a + u * b + v * c, (u + v - 1) * d + (1 - u) * c + (1 - v) * b)
    return np.where(ok, z, np.nan)


def reference_normal(case, trace, rot):
    """World reference for scoring only. Rough ground uses a four-point footprint, not a contact normal."""
    surface = case["surface"]
    if not (surface.get("rough_m") or surface.get("wave_m")):
        gradient = np.tan(np.deg2rad([surface.get(f"slope_{axis}_deg", 0) for axis in "xy"]))
        return np.broadcast_to(unit(np.r_[-gradient, 1]), (len(rot), 3))
    xy = trace["root_position"][:, :2]
    root = xy - xy[0] + np.asarray(case["initial_offset"][:2])
    offset = trace["diagnostic_wheel_center_body_m"] @ rot.as_matrix().transpose(0, 2, 1)
    wheel_xy = root[:, None, :] + offset[:, :, :2]
    z = mesh_heights(case, wheel_xy)
    delta = wheel_xy - wheel_xy.mean(1, keepdims=True)
    a, b = delta[..., 0], delta[..., 1]
    c = z - z.mean(1, keepdims=True)
    xx, yy, xy = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
    xz, yz = (a * c).sum(1), (b * c).sum(1)
    det = xx * yy - xy**2
    normal = unit(np.stack([xy * yz - yy * xz, xy * xz - xx * yz, det], -1))
    return np.where((det > 1e-9)[:, None], normal, np.nan)


def angle(a, b):
    return np.rad2deg(np.arccos((a * b).sum(-1).clip(-1, 1)))


def sensor_inputs(trace, nominal, noise, seed):
    roll, pitch = trace["roll_pitch"].T
    gravity = np.stack((np.sin(pitch), -np.sin(roll) * np.cos(pitch), -np.cos(roll) * np.cos(pitch)), axis=-1)
    q = trace["leg_error"] + nominal
    rng = np.random.default_rng(seed)

    def sensed(value, amplitude):
        return value + rng.uniform(-noise * amplitude, noise * amplitude, value.shape)

    return (
        sensed(q, 0.01),
        sensed(gravity, 0.05),
        sensed(trace["diagnostic_gyro"], 0.2),
        sensed(trace["diagnostic_joint_velocity"][:, :12], 1.5),
    )


def first_settled(error, trusted, supported, dt, tolerance=3.0):
    """Delay after first >=3-wheel support until a confirmed 0.20 s of accurate estimates."""
    start = np.flatnonzero(supported)
    n = max(1, math.ceil(0.2 / dt - 1e-8))
    if not len(start) or len(error) < n:
        return None
    ok = supported & trusted & (error <= tolerance)
    windows = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(ok, n).all(1))
    return float((windows[0] - start[0] + n) * dt) if len(windows) else None


def scoring_reference(case, trace):
    # Only the evaluator sees absolute yaw, world coordinates, terrain parameters and contact labels.
    yaw = trace["diagnostic_yaw"].reshape(-1)
    rot = Rotation.from_euler("xyz", np.column_stack((trace["roll_pitch"], yaw)))
    return rot, reference_normal(case, trace, rot)


def score_inputs(sensors, rot, reference):
    q, g, gyro, qd = sensors
    estimate = estimate_plane(q, g, gyro_b=gyro, qd=qd)
    normal_error = angle(rot.apply(estimate.normal_b), reference)
    slope_error = np.abs(estimate.slope_deg - np.rad2deg(np.arccos(reference[:, 2].clip(-1, 1))))
    return estimate, normal_error, slope_error


def phase_masks(trace):
    mode = trace["mode"].reshape(-1)
    full = trace["diagnostic_full_holding"].reshape(-1).astype(bool)
    return {
        "전체": np.ones_like(full),
        "주행": mode == 0,
        "감속": mode == 1,
        "바퀴 고정": (mode == 2) & ~full,
        "전체 고정": full,
        "회복": mode == 3,
    }


def score_case(case, trace, nominal, dt, noise, threshold):
    sensors = sensor_inputs(trace, nominal, noise, case["sample_seed"])
    rot, reference = scoring_reference(case, trace)
    estimate, normal_error, slope_error = score_inputs(sensors, rot, reference)
    truth_ok = np.isfinite(reference).all(1)
    trust = estimate.valid & (estimate.confidence >= threshold)
    supported = trace["diagnostic_contact"].sum(1) >= 3
    latency = first_settled(normal_error, trust, supported, dt)
    fk = wheel_geometry(trace["leg_error"] + nominal)[0]
    fk_error = np.linalg.norm(fk - trace["diagnostic_wheel_center_body_m"], axis=2)
    for phase, chosen in phase_masks(trace).items():
        if not chosen.any():
            continue
        yield dict(
            case=case["id"],
            terrain=case["terrain"],
            phase=phase,
            count=int(chosen.sum()),
            delay=latency if phase == "전체" else None,
            fk_max_mm=float(np.max(fk_error[chosen]) * 1000),
            normal=normal_error[chosen & truth_ok & estimate.valid],
            high=normal_error[chosen & truth_ok & trust],
            slope=slope_error[chosen & truth_ok & estimate.valid],
            trusted=int((chosen & trust).sum()),
            valid=int((chosen & estimate.valid).sum()),
            poor_support=int((chosen & trust & ~supported).sum()),
        )


def iter_traces(folder):
    meta = json.loads((folder / "metadata.json").read_text())
    pose = meta["control_contract"]["nominal_joint_positions"]
    nominal = np.array([pose[f"{leg}_{joint}_joint"] for leg in LEGS for joint in ("hipx", "hipy", "knee")])
    seen = set()
    for batch in sorted(folder.glob("batch_*")):
        cases = json.loads((batch / "summary.json").read_text())
        with np.load(batch / "trace.npz", allow_pickle=False) as data:
            values = {key: data[key] for key in TRACE_FIELDS}
        if values["valid"].shape[1] != len(cases):
            raise ValueError(f"Batch column mismatch in {batch}")
        for i, row in enumerate(cases):
            case = row["case"]
            if case["id"] in seen:
                raise ValueError("Duplicate trace case")
            seen.add(case["id"])
            valid = values["valid"][:, i].astype(bool)
            n = int(valid.sum())
            if not n or not valid[:n].all() or values["reset"][: n - 1, i].any():
                raise ValueError(f"Empty or discontinuous trace in {batch}, {case['id']}")
            trace = {key: v[:n, i] for key, v in values.items()}
            yield case, trace, nominal, meta["policy_dt"]
    if seen != {case["id"] for case in meta["cases"]}:
        raise ValueError(f"Missing or unexpected cases in {folder}")


def load_trials(folder, noise, threshold):
    for case, trace, nominal, dt in iter_traces(folder):
        yield from score_case(case, trace, nominal, dt, noise, threshold)


def render(folder, rows, threshold):
    lines = [
        f"## {folder.name}",
        "",
        "| 지형 | 모드 | 샘플 | 유효 % | 신뢰 % | 법선 MAE·P95 ° | 신뢰 MAE ° | 경사 MAE ° | 신뢰 중 3점 미만 % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for terrain, phase in dict.fromkeys((r["terrain"], r["phase"]) for r in rows):
        group = [r for r in rows if (r["terrain"], r["phase"]) == (terrain, phase)]
        count, valid, trusted, poor = (sum(r[k] for r in group) for k in ("count", "valid", "trusted", "poor_support"))
        normal, high, slope = (np.concatenate([r[k] for r in group]) for k in ("normal", "high", "slope"))
        weak = f"{100 * poor / trusted:.1f}" if trusted else "—"
        lines.append(
            f"| {terrain} | {phase} | {count} | {100 * valid / count:.1f} | {100 * trusted / count:.1f} | "
            f"{statistic(normal)} / {p95(normal)} | {statistic(high)} | {statistic(slope)} | {weak} |"
        )
    all_rows = [r for r in rows if r["phase"] == "전체"]
    delays = [r["delay"] for r in all_rows if r["delay"] is not None]
    lines += [
        "",
        f"첫 3점 이상 지지 후 신뢰도 ≥ {threshold:g}, 법선 오차 ≤ 3°를 0.20초 연속 확인한 경우 "
        f"{len(delays)}/{len(all_rows)}, 확인 시간 중앙값 {statistic(delays, np.median)} s.",
        f"무교란 FK와 기록된 바퀴 중심의 최대 차이 {max(r['fk_max_mm'] for r in all_rows):.4f} mm.",
        "",
    ]
    return lines


SENSOR_NAMES = ("관절각", "중력 방향", "자이로", "관절속도")
ALL_NOISE = "전체 교란"
GATES = ("기존", "잔차 제외", "속도 제외", "둘 다 제외")


def paired_inputs(trace, nominal, noise, seed):
    """Keep exactly the original four random draws, including when a channel is disabled."""
    clean = sensor_inputs(trace, nominal, 0.0, seed)
    noisy = sensor_inputs(trace, nominal, noise, seed)
    yield "무교란", clean
    for i, name in enumerate(SENSOR_NAMES):
        yield name + "만", clean[:i] + (noisy[i],) + clean[i + 1 :]
    yield ALL_NOISE, noisy
    for i, name in enumerate(SENSOR_NAMES):
        yield "전체 중 " + name + " 제외", noisy[:i] + (clean[i],) + noisy[i + 1 :]


def confidence_masks(estimate, threshold):
    """Ablate score penalties only. Keep the fit, spread factor and validity fixed."""
    spread, residual, speed = estimate.spread_m, estimate.residual_m, estimate.normal_speed_std_mps
    scores = (
        estimate.confidence,
        confidence_score(spread, 0.0, speed),
        confidence_score(spread, residual),
        confidence_score(spread, 0.0),
    )
    return {name: estimate.valid & (score >= threshold) for name, score in zip(GATES, scores, strict=True)}


def percent(count, total):
    return f"{100 * count / total:.2f}" if total else "—"


def statistic(values, fn=np.mean):
    return f"{fn(values):.3f}" if len(values) else "—"


def p95(values):
    return statistic(values, lambda x: np.percentile(x, 95))


@dataclass
class GateStats:
    total: int = 0
    trusted: int = 0
    unsupported: int = 0
    scored: int = 0
    inaccurate: int = 0
    cases: int = 0
    delays: list[float] = field(default_factory=list)
    hold_counts: dict[str, tuple[int, int]] = field(default_factory=dict)

    def record_holds(self, mask, phases):
        for phase in ("바퀴 고정", "전체 고정"):
            hit, total = self.hold_counts.get(phase, (0, 0))
            chosen = phases[phase]
            self.hold_counts[phase] = hit + int((mask & chosen).sum()), total + int(chosen.sum())

    def add(self, mask, error, supported, dt):
        self.total += len(mask)
        self.trusted += int(mask.sum())
        self.unsupported += int((mask & ~supported).sum())
        scored = mask & np.isfinite(error)
        self.scored += int(scored.sum())
        self.inaccurate += int((scored & (error > 3.0)).sum())
        self.cases += 1
        # Windows must never span two cases or jump between disjoint phases.
        delay = first_settled(error, mask, supported, dt)
        if delay is not None:
            self.delays.append(delay)

    @property
    def rate(self):
        return percent(self.trusted, self.total)

    @property
    def confirmation(self):
        return f"{len(self.delays)}/{self.cases}"


def diagnose(folder, noise, threshold):
    """Score all variants on the same trace, reading each NPZ only once."""
    gates = defaultdict(lambda: {name: GateStats() for name in GATES})
    samples = defaultdict(list)
    breakdown = defaultdict(lambda: np.zeros(1 + len(GATES), dtype=np.int64))
    for case, trace, nominal, dt in iter_traces(folder):
        rot, reference = scoring_reference(case, trace)
        supported = trace["diagnostic_contact"].sum(1) >= 3
        phases = phase_masks(trace)
        for label, sensors in paired_inputs(trace, nominal, noise, case["sample_seed"]):
            estimate, error, slope = score_inputs(sensors, rot, reference)
            masks = confidence_masks(estimate, threshold)
            for name, mask in masks.items():
                gates[label][name].add(mask, error, supported, dt)
            gates[label]["기존"].record_holds(masks["기존"], phases)
            ok = estimate.valid
            samples[label].append((error[ok], slope[ok], estimate.residual_m[ok], estimate.normal_speed_std_mps[ok]))
            if label == ALL_NOISE:
                for phase, chosen in phases.items():
                    if chosen.any():
                        breakdown[(case["terrain"], phase)] += [
                            chosen.sum(),
                            *((chosen & masks[g]).sum() for g in GATES),
                        ]
    if not samples:
        raise ValueError(f"No trials found in {folder}")
    return gates, samples, breakdown


def render_diagnostics(folder, noise, threshold):
    gates, samples, breakdown = diagnose(folder, noise, threshold)
    lines = [
        f"## {folder.name}",
        "",
        "### 센서별 오차와 연속 확인",
        "",
        "| 잡음 | 유효 % | 법선 MAE·P95 ° | 경사 MAE ° | 신뢰 % | 바퀴·전체 고정 신뢰 % | 연속 확인 | 중앙값 s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    factors = [
        "",
        "### 신뢰도에서 항을 하나씩 제외한 효과",
        "",
        "| 추가 잡음 | 잔차 P95 mm | 속도 편차 P95 m/s | 기존 % | 잔차 제외 % | 속도 제외 % | 둘 다 제외 % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, chunks in samples.items():
        error, slope, residual, speed = (np.concatenate(c) for c in zip(*chunks, strict=True))
        valid = len(error)
        error = error[np.isfinite(error)]
        slope = slope[np.isfinite(slope)]
        base = gates[label]["기존"]
        holds = " / ".join(percent(*base.hold_counts[key]) for key in ("바퀴 고정", "전체 고정"))
        lines.append(
            f"| {label} | {percent(valid, base.total)} | {statistic(error)} / {p95(error)} | {statistic(slope)} | "
            f"{base.rate} | {holds} | {base.confirmation} | {statistic(base.delays, np.median)} |"
        )
        rates = " | ".join(gates[label][name].rate for name in GATES)
        factors.append(f"| {label} | {p95(residual * 1000)} | {p95(speed)} | {rates} |")
    lines.extend(factors)
    lines.extend(
        [
            "",
            "### 전체 교란에서 통과한 표본의 품질",
            "",
            "| 조건 | 신뢰 % | 통과 중 3점 미만 % | 통과 중 법선 오차 >3° % | 연속 확인 | 중앙값 s |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, stats in gates[ALL_NOISE].items():
        lines.append(
            f"| {name} | {stats.rate} | {percent(stats.unsupported, stats.trusted)} | "
            f"{percent(stats.inaccurate, stats.scored)} | {stats.confirmation} | {statistic(stats.delays, np.median)} |"
        )
    lines.extend(
        [
            "",
            "### 전체 교란에서 지형과 모드별 신뢰율",
            "",
            "| 지형 | 모드 | 표본 | 기존 % | 잔차 제외 % | 속도 제외 % | 둘 다 제외 % |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for (terrain, phase), counts in breakdown.items():
        rates = " | ".join(percent(count, counts[0]) for count in counts[1:])
        lines.append(f"| {terrain} | {phase} | {counts[0]} | {rates} |")
    return [*lines, ""]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="One candidate folder or the parent of multiple candidates")
    parser.add_argument("--sensor-noise", type=float, help="Replay noise multiplier (default 0, or 1 with --diagnose)")
    parser.add_argument(
        "--diagnose", action="store_true", help="Compare paired sensor noise and confidence terms on saved traces"
    )
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--output", type=Path, help="Optional new markdown file, defaults to stdout")
    args = parser.parse_args(argv)
    if args.sensor_noise is None:
        args.sensor_noise = 1.0 if args.diagnose else 0.0
    if not (0 <= args.threshold <= 1 and math.isfinite(args.sensor_noise) and args.sensor_noise >= 0):
        parser.error("Invalid threshold or noise multiplier.")
    folders = (
        [args.results]
        if any(args.results.glob("batch_*"))
        else sorted(p.parent for p in args.results.glob("*/metadata.json") if any(p.parent.glob("batch_*")))
    )
    if not folders:
        parser.error("No saved stop batches found.")
    lines = [
        "# S10 공통 지면 추정 센서·신뢰도 진단" if args.diagnose else "# S10 공통 지면 추정 평가",
        "",
        f"입력은 기록된 자세와 엔코더에서 복원한 센서값이며 별도 교란 배율은 {args.sensor_noise:g}이다.",
        "평면은 설정 경사, 요철은 생성된 삼각망의 바퀴 중심 아래 4개 높이로 구한 공통 평면과 비교한다. "
        "개별 접촉 법선은 측정하지 않는다. 오차는 유효 참조와 추정이 있는 샘플만 집계한다. "
        "지지 수는 채점에만 사용한다. 확인 시간에는 착지 후 안정화 시간도 포함된다.",
        "",
    ]
    if args.diagnose:
        lines.extend(
            [
                "각 기록에서 센서별 교란값을 한 번 뽑아 모든 조건에 공통으로 쓴다. "
                "무교란과 전체 교란은 저장된 궤적에 추가하는 잡음만 구분한다.",
                "",
                f"신뢰율은 전체 표본 중 추정이 유효하고 신뢰도가 {args.threshold:g} 이상인 비율이다. "
                "연속 확인은 3점 이상 지지·법선 오차 3° 이하·신뢰 판정을 0.20초 연속 충족한 사례 수다. "
                "중앙값은 성공 사례에서 첫 3점 이상 지지 후 확인까지 걸린 시간이다.",
                "",
                "잔차는 네 바퀴의 평면 거리 표준편차, 속도 편차는 바퀴 중심의 법선 방향 속도 표준편차다. "
                "제외 비교에서도 바퀴 배치와 유효성 검사는 유지한다. 오차 비율은 정답이 있는 통과 표본 기준이다.",
                "",
            ]
        )
    for folder in folders:
        if args.diagnose:
            lines.extend(render_diagnostics(folder, args.sensor_noise, args.threshold))
        else:
            lines.extend(render(folder, list(load_trials(folder, args.sensor_noise, args.threshold)), args.threshold))
    report = "\n".join(lines)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(report)
    else:
        print(report)
