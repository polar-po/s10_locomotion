"""학습 종료 후 공유할 작은 보고서. 원본 로그·체크포인트와 학습 계산은 유지합니다."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
import warnings
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

PROVENANCE_FILE = "s10_report_provenance.json"
SUMMARY_TAGS = (
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Metrics/base_velocity/forward_tracking_pass",
    "Metrics/base_velocity/backward_tracking_pass",
    "Metrics/base_velocity/turn_tracking_pass",
    "Metrics/base_velocity/combined_tracking_pass",
    "Metrics/base_velocity/sideways_tracking_pass",
    "Metrics/base_velocity/standing_pass",
    "Metrics/base_velocity/walking_pass",
    "Metrics/base_velocity/standing_contacts",
    "Metrics/base_velocity/error_vel_xy",
    "Metrics/base_velocity/error_vel_yaw",
    "Episode_Termination/time_out",
    "Metrics/base_velocity/posture_stop_geometry_x_error_m",
    "Metrics/base_velocity/posture_stop_geometry_y_error_m",
    "Metrics/base_velocity/posture_stop_stance_length_m",
    "Metrics/base_velocity/posture_stop_front_width_m",
    "Metrics/base_velocity/posture_stop_rear_width_m",
    "Metrics/base_velocity/posture_stop_geometry_pass",
    "Metrics/base_velocity/posture_stop_posture_pass",
    "Metrics/base_velocity/posture_stop_wheel_pass",
    "Metrics/base_velocity/posture_move_geometry_x_error_m",
    "Metrics/base_velocity/posture_move_stance_length_m",
    "Metrics/base_velocity/posture_cycle_tracking_pass",
    "Metrics/base_velocity/Overview/Tracking/vx_rmse_mps",
    "Metrics/base_velocity/Overview/Tracking/yaw_rmse_radps",
    "Metrics/base_velocity/Overview/Stop/holding_speed_mps",
    "Metrics/base_velocity/Overview/Stop/segment_final_displacement_m",
    "Metrics/base_velocity/Overview/Transition/first_holding_latency_s",
    "Metrics/base_velocity/Overview/Transition/recovery_per_stop_minute",
    "Metrics/base_velocity/Overview/Posture/tilt_peak_deg",
)


def project_directory():
    return Path(__file__).resolve().parents[2]


def _json(path, value, *, exclusive=False):
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_provenance(root):
    """현재 소스를 기록합니다. 과거 학습 시점의 commit으로 대신 쓰지 않습니다."""

    def git(*args):
        try:
            result = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
        except OSError:
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    files = [p for folder in ("src", "scripts") for p in (root / folder).rglob("*.py")]
    files += list((root / "scripts").rglob("*.sh"))
    files += [root / "pyproject.toml", root / "uv.lock"]
    hashes = {p.relative_to(root).as_posix(): _sha256(p) for p in sorted(files) if p.is_file()}
    versions = {}
    for name in ("s10_locomotion", "isaaclab", "rsl-rl-lib", "torch", "newton", "mujoco-warp"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--short"),
        "source_sha256": hashes,
        "packages": versions,
    }


def _config(path):
    # Isaac Lab YAML에는 Python 태그가 있습니다. BaseLoader는 객체를 생성하지 않습니다.
    import yaml

    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader) or {}


def _load_scalars(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    events.Reload()
    result = {}
    for tag in sorted(events.Tags()["scalars"]):
        if tag.endswith("/time"):
            continue  # 이 태그의 step은 iteration이 아니라 경과 초입니다.
        # resume으로 같은 step이 있으면 마지막에 기록된 실제 값을 사용합니다.
        by_step = {v.step: (v.value, v.wall_time) for v in events.Scalars(tag)}
        if by_step:
            result[tag] = [(step, *by_step[step]) for step in sorted(by_step)]
    if not result:
        raise ValueError(f"TensorBoard scalar가 없습니다: {run_dir}")
    return result


def _finite(value):
    return float(value) if math.isfinite(value) else None


def _metrics(scalars, final_iteration, tail_size):
    lower = max(0, final_iteration - tail_size + 1)
    result = {}
    for tag, samples in scalars.items():
        step, value, _ = samples[-1]
        tail = [v for s, v, _ in samples if lower <= s <= final_iteration and math.isfinite(v)]
        result[tag] = {
            "last_iteration": step,
            "last_value": _finite(value),
            "tail_mean": statistics.mean(tail) if tail else None,
            "tail_samples": len(tail),
            "nonfinite_samples": sum(not math.isfinite(v) for _, v, _ in samples),
        }
    return {
        "final_iteration": final_iteration,
        "tail_iteration_range": [lower, final_iteration],
        "aggregation": "mean of recorded scalar samples; not an episode-count-weighted mean; missing != zero",
        "metrics": result,
    }


def _curve(scalars, final_iteration, interval):
    independent_terrain = any(tag.endswith("/instant_pass") for tag in scalars)
    tags = [
        tag
        for tag in scalars
        if tag.startswith(("Train/", "Episode_Reward/", "Metrics/", "Loss/", "Policy/"))
        or (tag.startswith("Curriculum/") and tag.endswith(("_stage", "/disturbance_progress")))
        or (
            independent_terrain
            and tag.startswith("Curriculum/")
            and tag.endswith(
                ("/instant_pass", "/cycle_pass", "/gait_pass", "/progress", "/terrain_exposure", "/survival")
            )
        )
    ]
    rows = [
        {"iteration_start": i, "iteration_end": min(i + interval - 1, final_iteration)}
        for i in range(0, final_iteration + 1, interval)
    ]
    for tag in tags:
        buckets = {}
        for step, value, _ in scalars[tag]:
            if math.isfinite(value) and 0 <= step <= final_iteration:
                buckets.setdefault(step // interval, []).append(value)
        for index, row in enumerate(rows):
            values = buckets.get(index, [])
            row[tag] = (values[-1] if tag.startswith("Curriculum/") else statistics.mean(values)) if values else None
    return tags, rows


def _plot(path, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (
        ("Mean episode reward", ("Train/mean_reward",)),
        (
            "Velocity tracking pass fraction",
            tuple(f"Metrics/base_velocity/{g}_tracking_pass" for g in ("forward", "backward", "turn", "combined")),
        ),
        (
            "Standing / walking pass fraction",
            ("Metrics/base_velocity/standing_pass", "Metrics/base_velocity/walking_pass"),
        ),
        ("Mean episode length [control steps]", ("Train/mean_episode_length",)),
        ("Planar velocity error [m/s]", ("Metrics/base_velocity/error_vel_xy",)),
        ("Yaw rate error [rad/s]", ("Metrics/base_velocity/error_vel_yaw",)),
    )
    if any("Metrics/base_velocity/Overview/" in key for row in rows for key in row):
        prefix = "Metrics/base_velocity/Overview/"
        panels = (
            ("Mean episode reward", ("Train/mean_reward",)),
            ("Moving vx RMSE [m/s]", (prefix + "Tracking/vx_rmse_mps",)),
            ("Moving yaw RMSE [rad/s]", (prefix + "Tracking/yaw_rmse_radps",)),
            ("Holding body speed [m/s]", (prefix + "Stop/holding_speed_mps",)),
            ("First Holding latency [s]", (prefix + "Transition/first_holding_latency_s",)),
            ("Recovery events per stopped minute", (prefix + "Transition/recovery_per_stop_minute",)),
        )
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), constrained_layout=True)
    x = [r["iteration_end"] for r in rows]
    for ax, (title, tags) in zip(axes.flat, panels, strict=True):
        for tag in tags:
            y = [r.get(tag) if r.get(tag) is not None else math.nan for r in rows]
            if any(math.isfinite(v) for v in y):
                ax.plot(x, y, label=tag.rsplit("/", 1)[-1])
        ax.set(title=title, xlabel="Learning iteration (zero based)")
        ax.grid(alpha=0.25)
        if ax.lines:
            ax.legend(fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _sensor_metric_tables(dest, metrics, run_dir):
    """Additional grouped tables only for new passive-metrics runs."""
    prefix = "Metrics/base_velocity/"
    groups = (
        "Overview",
        "Tracking",
        "State",
        "Stop",
        "Posture",
        "Actuation",
        "Transition",
        "Contact",
        "Terrain",
        "Exposure",
        "Failure",
    )
    entries = metrics["metrics"]
    if not any(tag.startswith(prefix + "Overview/") for tag in entries):
        return
    folder = dest / "metrics"
    folder.mkdir()
    for group in groups:
        records = []
        for tag, value in sorted(entries.items()):
            if tag.startswith(prefix + group + "/"):
                sample = entries.get(prefix + "Samples/" + tag.removeprefix(prefix), {})
                records.append(
                    {
                        "metric": tag.removeprefix(prefix),
                        **value,
                        "last_sample_count": sample.get("last_value"),
                        "sample_count_iteration": sample.get("last_iteration"),
                    }
                )
        if records:
            with (folder / f"{group.lower()}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    schema = run_dir / "sensor_metrics_schema.json"
    if schema.is_file():
        shutil.copyfile(schema, folder / schema.name)
    (folder / "README.md").write_text(
        "# 센서 이력 정책 진단 지표\n\n"
        "overview.csv부터 확인하고 tracking/stop/posture/actuation/contact/terrain을 구분해서 봅니다.\n\n"
        "각 iteration 값은 그 iteration에 수집된 종료 에피소드들의 조건별 표본·사건을 합쳐 계산합니다. "
        "tail_mean은 iteration scalar의 산술평균입니다. 최고값 지표의 tail_mean은 구간 최고값이 아닙니다.\n\n"
        "last_sample_count는 sample_count_iteration의 조건별 표본/사건 수입니다. "
        "지표가 마지막으로 기록된 시점과 표본 수 시점이 다르면 현재 값으로 해석하지 않습니다. "
        "표본 0은 해당 없음이며 0초·0오차로 대체하지 않습니다.\n\n"
        "주기 지표는 정책 주기로 계측하며 종료 직전 리셋 구간을 제외합니다. "
        "접촉점 속도·지면 평면 관련 approx 지표는 근사값입니다. 자세한 정의: docs/sensor_metrics.md\n"
    )


def _event_revision(scalars):
    return next((v for v in range(28, 19, -1) if f"V{v}/Events/recovery" in scalars), 19)


def _v19_progress(scalars, *, stable=False):
    """Only counts from the current rollout, including events in episodes that have not ended."""
    revision = _event_revision(scalars)
    version = f"V{revision}"
    events = version + "/Events/"
    ppo = version + "/PPO/"
    series = {
        k: {i: v for i, v, _ in rows if math.isfinite(v)} for k, rows in scalars.items() if k.startswith((events, ppo))
    }
    steps = sorted(series.get(events + "recovery", {}))
    if not steps:
        return []
    windows = [(i, min(i + 499, steps[-1])) for i in range(steps[0], steps[-1] + 1, 500)]
    rows = [
        "",
        f"## {version} 실제 발생 시점 기준",
        "",
        "진행 중인 에피소드도 포함한다. 정지와 진입, 회복과 복귀가 서로 다른 구간에 걸칠 수 있다. "
        "구간별 건수로 성공률을 계산하지 않는다. 자세 종료는 비정상 종료와 중복될 수 있다.",
        "",
        "| iter | 초기 정지 / 진입 | 이동 후 정지 / 진입 | 준비 진입 | Holding s | 회복 / 복귀 / 0.5초 유지 | "
        "리셋 / 비정상 종료 / 시간 초과 | 자세 종료 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def group(names, first, last, reduce=sum, fmt=",.0f", prefix=events):
        cells = []
        for name in names.split():
            values = [v for i, v in sorted(series.get(prefix + name, {}).items()) if first <= i <= last]
            cells.append(format(reduce(values), fmt) if values else "—")
        return " / ".join(cells)

    for first, last in windows:
        cells = [f"{first}–{last}"]
        for names in (
            "initial_natural_stop initial_natural_hold",
            "after_motion_natural_stop after_motion_natural_hold",
            "prepared_hold",
            "holding_seconds",
            "recovery returned returned_stable",
            "reset_count terminated_count timeout_count",
            "bad_orientation_count",
        ):
            cells.append(group(names, first, last, fmt=",.1f" if names == "holding_seconds" else ",.0f"))
        rows.append("| " + " | ".join(cells) + " |")
    rows += [
        "",
        "### PPO 업데이트",
        "",
        "실제 optimizer 스텝의 학습률과 상태별 KL 및 행동 표준편차를 표시한다. "
        "각 상태의 구간 평균은 기록된 iteration별 평균이다. Holding의 바퀴 행동은 제외한다.",
        "",
        "| iter | LR 첫 값 / 최저 / 최고 / 마지막 | 상태 | KL | 표준편차 다리 / 바퀴 |",
        "|---|---:|---|---:|---:|",
    ]
    for first, last in windows:
        rate = " / ".join(
            group(name, first, last, func, ".3g", ppo)
            for name, func in (
                ("lr_first", lambda v: v[0]),
                ("lr_min", min),
                ("lr_max", max),
                ("lr_last", lambda v: v[-1]),
            )
        )
        for state in ("Moving", "Deceleration", "Holding", "Recovery"):
            prefix = ppo + state + "/"
            kl = group("kl", first, last, statistics.fmean, ".4g", prefix)
            noise = group("leg_std wheel_std", first, last, statistics.fmean, ".4g", prefix)
            rows.append(f"| {first}–{last} | {rate} | {state} | {kl} | {noise} |")
            rate = ""
    if revision >= 21:
        rows += [
            "",
            "### " + ("바퀴 잠금 후 자세 조정과 안정 유지" if stable else "바퀴와 다리 Holding 분리"),
            "",
            (
                "시간과 횟수는 해당 구간의 합계다. 안정 중에도 다리 12축은 Actor와 Critic 학습에 포함한다."
                if stable
                else "시간과 횟수는 해당 구간의 합계다. 다리까지 고정된 표본은 Critic과 GAE에만 포함한다."
            ),
            "",
            "| iter | "
            + (
                "조정 s | 안정 s | 진입 | 재조정 | 안정 후 Recovery | 안정 중 외란"
                if stable
                else "조정 s | 고정 s | 진입 | 다리 해제 | 고정 후 Recovery | 고정 중 외란"
            )
            + " | "
            "형상 대기 s | Actor / Critic 표본 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for first, last in windows:

            def total(name, prefix=events, first=first, last=last):
                return sum(v for i, v in series.get(prefix + name, {}).items() if first <= i <= last)

            full = total("full_seconds")
            rows.append(
                f"| {first}–{last} | {total('holding_seconds') - full:.1f} | {full:.1f} | "
                f"{total('full_entries'):.0f} | {total('leg_releases'):.0f} | {total('full_recoveries'):.0f} | "
                f"{total('full_pushes'):.0f} | {total('blocked_seconds'):.1f} | "
                f"{total('actor_rows', ppo):,.0f} / {total('critic_rows', ppo):,.0f} |"
            )
        rows += [
            "",
            "### " + ("자세 안정 대기 원인" if stable else "다리 고정 대기 원인"),
            "",
            "최소 대기 시간이 지난 조정 표본 중 각 조건이 실패한 비율이다. 여러 조건이 함께 실패할 수 있다. "
            "형상 대기 시간은 움직임 조건이 모두 충족됐을 때만 센다.",
            "",
            "| iter | 판정 s | 몸통 | 다리 | 부하 RMS | 순간 부하 | 부하 변동 | 바퀴각 |"
            if revision >= 23
            else "| iter | 판정 s | 관절속도·IMU | 관절각 | 평균 목표 | 적용 목표 | 두 목표 차이 | 바퀴각 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for first, last in windows:
            seconds = sum(v for i, v in series.get(events + "guard_seconds", {}).items() if first <= i <= last)
            cells = [f"{first}–{last}", f"{seconds:.1f}"]
            guards = ("quiet", "joints", "mean", "applied", "alignment", "wheels")
            if revision >= 23:
                guards = ("body", "joints", "load_rms", "load_peak", "load_std", "wheels")
            for guard in guards:
                failures = [
                    v for i, v in series.get(events + "fail_" + guard + "_seconds", {}).items() if first <= i <= last
                ]
                cells.append(f"{100 * sum(failures) / seconds:.1f}%" if seconds and failures else "—")
            rows.append("| " + " | ".join(cells) + " |")
    if revision >= 22:
        rows += [
            "",
            "### " + ("잡음 조건별 자세 안정 시간과 부하" if stable else "잡음 조건별 다리 고정 시간과 부하"),
            "",
            (
                "각 칸은 자세 안정 시간 / 바퀴가 고정된 전체 시간"
                if stable
                else "각 칸은 다리까지 고정된 시간 / 바퀴가 고정된 전체 시간"
            )
            + "(초)이다. 부하는 매 순간 다리 12축 중 "
            "절댓값이 가장 큰 토크의 시간 평균(N·m)이다. 이 표만으로 인과관계를 판정하지 않는다.",
            "",
            "| iter | 기존 | 행동 축소 | 센서 축소 | 둘 다 축소 | "
            + ("저속 이탈 / 재조정 | 조정 / 안정 부하" if stable else "완만한 해제 / 다리 해제 | 조정 / 고정 부하")
            + " |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for first, last in windows:
            totals = {
                k.removeprefix(events): sum(v for i, v in data.items() if first <= i <= last)
                for k, data in series.items()
                if k.startswith(events)
            }
            cells = [f"{first}–{last}"]
            for name in ("usual", "action", "sensor", "both"):
                duration = totals.get(name + "_holding_seconds", 0)
                full = totals.get(name + "_full_seconds", 0)
                cells.append(f"{full:.1f} / {duration:.1f}" if duration else "—")
            cells.append(group("slow_releases leg_releases", first, last))
            full = totals.get("full_seconds", 0)
            lengths = (totals.get("holding_seconds", 0) - full, full)
            loads = []
            for label, length in zip(("adjust", "full"), lengths, strict=True):
                value = totals.get(label + "_peak_integral")
                loads.append(f"{value / length:.2f}" if length > 0 and value is not None else "—")
            rows.append("| " + " | ".join(cells + [" / ".join(loads)]) + " |")
    if revision >= 23:
        rows += [
            "",
            "### 종료된 자연 정지 구간",
            "",
            "주행 후 정지와 초기 자연 정지만 포함한다. 리셋도 종료로 처리하며 아직 진행 중이면 제외한다. "
            "진입은 정지별 최초 한 번, 시간은 진입한 정지에서 명령부터 잰 평균이다. "
            + ("재진입은 바퀴 잠금을 유지한 경우만 센다." if stable else "재고정은 바퀴를 유지한 경우만 센다."),
            "",
            "| iter | 잡음 축소 | 정지 | "
            + ("바퀴 / 안정 진입 | 바퀴 / 안정 대기" if stable else "바퀴 / 전체 진입 | 바퀴 / 전체 대기")
            + " s | yaw 차단 누적 s | "
            "다리 조정 대기 누적 s | " + ("재조정 / 재진입" if stable else "해제 / 재고정") + " |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for first, last in windows:
            totals = {
                k.removeprefix(events): sum(v for i, v in data.items() if first <= i <= last)
                for k, data in series.items()
                if k.startswith(events)
            }
            for key, label in (("usual", "없음"), ("action", "행동"), ("sensor", "관측"), ("both", "둘 다")):

                def count(k, prefix=key, source=totals):
                    return source.get(prefix + "_" + k, 0)

                waits = []
                for stage in ("wheel", "full"):
                    hits = count(stage + "_hits")
                    waits.append(f"{count(stage + '_wait_s') / hits:.2f}" if hits else "—")
                rows.append(
                    f"| {first}–{last} | {label} | {count('stops'):.0f} | "
                    f"{count('wheel_hits'):.0f} / {count('full_hits'):.0f} | {' / '.join(waits)} | "
                    f"{count('yaw_block_s'):.2f} | {count('full_wait_block_s'):.2f} | "
                    f"{count('reblocks'):.0f} / {count('relatches'):.0f} |"
                )
        rows += [
            "",
            "### " + ("안정 자세와 다리 토크" if stable else "고정 자세와 다리 토크"),
            "",
            ("안정 중 최대 축 토크" if stable else "고정 중 최대 축 토크")
            + "의 진입 대비 증감과 최대 관절각 변화는 시간 평균이다. "
            "반전은 모든 모드의 200 Hz 인접 표본에서 동일 축 양쪽 모두 20 Nm를 넘으며 부호가 바뀐 횟수다.",
            "",
            "| iter | 최대 축 토크 증감 Nm | 관절각 변화 rad | 큰 토크 반전 |",
            "|---|---:|---:|---:|",
        ]
        for first, last in windows:

            def accumulated(name, start=first, end=last):
                return sum(v for i, v in series.get(events + name, {}).items() if start <= i <= end)

            duration = accumulated("full_seconds")
            averages = [
                f"{accumulated(k) / duration:.5f}" if duration else "—"
                for k in ("full_peak_delta_integral", "full_pose_integral")
            ]
            rows.append(f"| {first}–{last} | {' | '.join(averages)} | {accumulated('large_torque_flips'):.0f} |")
    if revision >= 20 and any(tag.endswith("/mirror_samples") for tag in series):
        rows += [
            "",
            "### 액터 좌우 대칭 오차",
            "",
            "실제 PPO 미니배치에서 관측한 행동 평균 간 MSE다. 상태별 표본 수로 가중하며 Holding은 다리만 포함한다.",
            "",
            "| iter | Moving | Deceleration | Holding | Recovery |",
            "|---|---:|---:|---:|---:|",
        ]
        for first, last in windows:
            cells = [f"{first}–{last}"]
            for state in ("Moving", "Deceleration", "Holding", "Recovery"):
                prefix = ppo + state + "/"
                weights = series.get(prefix + "mirror_samples", {})
                pairs = [
                    (v, weights[i])
                    for i, v in series.get(prefix + "mirror_mse", {}).items()
                    if first <= i <= last and i in weights
                ]
                count = sum(n for _, n in pairs)
                cells.append(f"{sum(v * n for v, n in pairs) / count:.4g}" if count else "미관측")
            rows.append("| " + " | ".join(cells) + " |")
    if revision >= 24:
        rows.extend(_settling_progress(series, windows, version, stable=stable))
    if revision >= 25:
        rows.extend(_motion_progress(series, windows, version, stable=stable))
    return rows


def _settling_progress(series, windows, version="V24", *, stable=False):
    """Use closed segments for timing and exposure-weighted sums for guard diagnostics."""
    stops, policy, turns = [], [], []
    blockers = []
    for first, last in windows:
        label = f"{first}–{last}"
        totals = {
            k.removeprefix(version + "/Events/"): sum(v for i, v in points.items() if first <= i <= last)
            for k, points in series.items()
            if k.startswith(version + "/Events/")
        }

        def ratio(key, denominator, *, root=False, factor=1.0, data=totals):
            if not data.get(denominator) or key not in data:
                return "—"
            value = data[key] / data[denominator]
            return f"{factor * (math.sqrt(max(0, value)) if root else value):.3f}"

        def combined(name, data=totals):
            return sum(data.get(g + "_" + name, 0) for g in ("usual", "action", "sensor", "both"))

        hits = combined("full_hits")
        if "capture_detail_yaw_rms" in totals:

            def failures(keys, ratio=ratio):
                return " / ".join(ratio("capture_detail_" + k, "capture_n", factor=100) for k in keys.split())

            blockers.append(
                f"| {label} | {totals.get('capture_n', 0):.0f} | {failures('yaw_rms yaw_mean yaw_only')} | "
                f"{failures('joint_range joint_speed both')} |"
            )
        delay = f"{combined('wheel_to_full_s') / hits:.2f}" if hits else "—"
        yaw = " / ".join(ratio(k + "_yaw_sq", k + "_n", root=True) for k in ("brake", "adjust", "latched"))
        guards = []
        for mode, keys in (("brake", "yaw xy joint"), ("capture", "yaw xy joint wheel load span")):
            guards.append(" / ".join(ratio(mode + "_" + k + "_fail", mode + "_n", factor=100) for k in keys.split()))
        stops.append(
            f"| {label} | {combined('full_by_5s'):.0f}/{combined('stops'):.0f} | {delay} | {yaw} | "
            f"{guards[0]} | {guards[1]} | {totals.get('long_n', 0):.0f} | "
            f"{ratio('long_first_rms', 'long_n')} / {ratio('long_last_rms', 'long_n')} |"
        )
        for state in ("Moving", "Deceleration", "Holding", "Recovery"):
            prefix = version + "/PPO/" + state + "/"

            def weighted(key, weight, root=False, prefix=prefix, first=first, last=last):
                counts = series.get(prefix + weight, {})
                pairs = [
                    (v, counts[i])
                    for i, v in series.get(prefix + key, {}).items()
                    if first <= i <= last and i in counts
                ]
                count = sum(w for _, w in pairs)
                if not count:
                    return "—"
                mean = sum(v * w for v, w in pairs) / count
                return f"{math.sqrt(mean) if root else mean:.4g}"

            def mean_kl(key, prefix=prefix, first=first, last=last):
                items = [v for i, v in series.get(prefix + key, {}).items() if first <= i <= last]
                return f"{statistics.fmean(items):.4g}" if items else "—"

            count = sum(v for i, v in series.get(prefix + "smooth_samples", {}).items() if first <= i <= last)
            policy.append(
                f"| {label} | {state} | {count:.0f} | {weighted('smooth_mse', 'smooth_samples')} | "
                f"{weighted('smooth_weighted', 'smooth_samples')} | {weighted('mean_delta_sq', 'mean_pairs', True)} | "
                f"{mean_kl('leg_kl')} / {mean_kl('wheel_kl')} |"
            )
        for key in ("pivot_left", "pivot_right", "rolling_left", "rolling_right"):
            n = key + "_n"
            angles = " / ".join(ratio(key + "_" + k, n, factor=180 / math.pi) for k in ("roll", "fl", "fr", "hl", "hr"))
            turns.append(
                f"| {label} | {key} | {totals.get(n, 0):.0f} | {angles} | {ratio(key + '_yaw_sq', n, root=True)} |"
            )
    return [
        "",
        f"### {version} 정지 지연과 진동",
        "",
        "5초 기준은 종료된 자연 정지 전체, 시간은 양쪽에 진입한 구간만 집계한다. "
        "차단율은 각 단계 표본 중 중복 가능한 조건 위반 비율이다. 바퀴는 감속 중 판정값, "
        "다리는 최소 대기 후 윈도우 판정값이다. 부하는 "
        + ("연속으로 안정된 구간의" if stable else "동일한 연속 전체 고정의")
        + " 첫 0.5초와 4.5~5초 최대 축 RMS다.",
        "",
        "| iter | "
        + (
            "5초 내 안정/정지 | 바퀴→안정 s | 감속/조정/안정"
            if stable
            else "5초 내 전체/정지 | 바퀴→전체 s | 감속/조정/전체"
        )
        + " yaw RMS rad/s | 바퀴 yaw/xy/관절 % | "
        "다리 yaw/xy/관절/바퀴/부하/간격 % | 5초 유지 건수 | 초기/후기 Nm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *stops,
        *(
            [
                "",
                "최소 대기를 마친 바퀴 잠금 중 조정 표본에 대한 비율이다. 조건이 겹칠 수 있다. "
                "yaw 단독은 순간 각속도와 기울기를 포함한 나머지 조건을 모두 통과한 경우다.",
                "",
                "| iter | 조정 표본 | yaw RMS / 평균의 절댓값 / yaw 단독 % | 관절 범위 / 속도 / 관절과 yaw 동시 % |",
                "|---|---:|---:|---:|",
                *blockers,
            ]
            if blockers
            else []
        ),
        "",
        f"### {version} 액터 민감도",
        "",
        "보조 손실 표본은 PPO epoch 반복을 포함한다. 가중 MSE는 계수 적용 전이다. "
        "평균 행동 변화는 같은 상태·제어권의 롤아웃 내 인접 스텝만, KL은 활성 축당 평균을 표시한다.",
        "",
        "| iter | 상태 | 표본 | 교란 MSE | 가중 MSE | 평균 행동 변화 RMS | KL 다리/바퀴 |",
        "|---|---|---:|---:|---:|---:|---:|",
        *policy,
        "",
        f"### {version} 방향별 회전",
        "",
        "명령 방향별 시간 평균이며 지형·속도 분포를 맞춘 대칭 검사는 별도 평가한다.",
        "",
        "| iter | 회전 | 표본 | Roll / HipX FL·FR·HL·HR 각도 ° | yaw RMSE rad/s |",
        "|---|---|---:|---:|---:|",
        *turns,
    ]


def _stop_progress(scalars, final_iteration):
    """Summarize exact 500-iteration event counts and sample-weighted stop quality."""
    prefix = "Metrics/base_velocity/"
    directions = (
        ("PureYawLeft", "YawLeft", "제자리 좌"),
        ("PureYawRight", "YawRight", "제자리 우"),
        ("CombinedLeft", "CombinedLeft", "주행 좌"),
        ("CombinedRight", "CombinedRight", "주행 우"),
    )
    geometry_fields = ("left_span_m", "right_span_m", "front_skew_m", "rear_skew_m")
    fraction_fields = ("outside_fraction", "four_contact_fraction")
    turn_fields = (*geometry_fields, *fraction_fields, "yaw_rmse_radps")
    quality_tags = (
        *(f"Posture/ByCommand/{cmd}/{key}" for cmd, _, _ in directions for key in turn_fields),
        *(f"Stop/Training/Origin/{origin}/first_latency_s" for _, origin, _ in directions),
        "Stop/Holding/speed_rms_mps",
        "Tracking/Turning/yaw_rmse_radps",
        "Tracking/Turning/four_contact_fraction",
        "Tracking/Turning/min_vertical_load_n",
        "Stop/WholeSegment/final_displacement_m",
        "Stop/Entry/blocked_leg_fraction",
        "Stop/Entry/blocked_gyro_xy_fraction",
        "Stop/Entry/blocked_gyro_z_fraction",
    )
    selected = {
        "Exposure/stop_seconds",
        "State/Holding/seconds",
        *(f"Stop/Recovery/cause_{name}_count" for name in ("gyro", "displacement", "tilt")),
        *quality_tags,
        *(f"Samples/{tag}" for tag in quality_tags),
    }
    raw = {
        name: {step: value for step, value, _ in series if math.isfinite(value)}
        for tag, series in scalars.items()
        if tag.startswith(prefix)
        and ((name := tag.removeprefix(prefix)) in selected or name.startswith(("Stop/Events/", "Stop/Training/")))
    }
    if "Exposure/stop_seconds" not in raw:
        return []

    def aggregate(tag, first, last, kind="sum"):
        samples = [(step, v) for step, v in raw.get(tag, {}).items() if first <= step <= last]
        if not samples:
            return None
        if kind == "sum":
            return sum(v for _, v in samples)
        counts = raw.get(f"Samples/{tag}", {})
        weighted = [(v, counts.get(step, 0)) for step, v in samples]
        n = sum(count for _, count in weighted)
        if not n:
            return None
        if kind == "rms":
            return math.sqrt(sum(v * v * count for v, count in weighted) / n)
        return sum(v * count for v, count in weighted) / n

    def cell(value, precision=0):
        return "미관측" if value is None else f"{value:,.{precision}f}"

    def value(tag, first, last, kind="sum", precision=0):
        return cell(aggregate(tag, first, last, kind), precision)

    lines = [
        "## 500회 단위 정지·회전 추이",
        "",
        "아래 표는 종료된 에피소드만 종료 시점에 합산한다. 초반에는 조기 종료 사례가 주로 반영된다. "
        "RMS와 접촉률은 해당 지표의 표본 수를 사용한다.",
        "",
        "| iter | 정지 s | Holding s | Holding 진입 | Recovery 진입 / 복귀 |"
        " Holding 속도 RMS m/s | 회전 yaw RMS rad/s | 회전 네 바퀴 접촉 % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    start = min(raw["Exposure/stop_seconds"], default=0)
    windows = [
        (first, min(first + 499, final_iteration)) for first in range(start - start % 500, final_iteration + 1, 500)
    ]
    for first, last in windows:
        contact = aggregate("Tracking/Turning/four_contact_fraction", first, last, "mean")
        lines.append(
            "| "
            + " | ".join(
                (
                    f"{first}–{last}",
                    value("Exposure/stop_seconds", first, last, precision=1),
                    value("State/Holding/seconds", first, last, precision=1),
                    value("Stop/Events/holding_entries", first, last),
                    value("Stop/Events/recovery_entries", first, last)
                    + " / "
                    + value("Stop/Events/recovery_returned", first, last),
                    value("Stop/Holding/speed_rms_mps", first, last, "rms", 3),
                    value("Tracking/Turning/yaw_rmse_radps", first, last, "rms", 3),
                    cell(None if contact is None else 100 * contact, 1),
                )
            )
            + " |"
        )

    if "Stop/Entry/blocked_leg_fraction" in raw:
        lines += [
            "",
            "| iter | 진입 차단 다리 / gyro XY / yaw % | Recovery 원인 gyro / 각변위 / 기울기 |"
            " 정지 순변위 m | 회전 최소 위쪽 하중 N |",
            "|---|---:|---:|---:|---:|",
        ]
        for first, last in windows:
            blocked = [
                aggregate(f"Stop/Entry/blocked_{guard}_fraction", first, last, "mean")
                for guard in ("leg", "gyro_xy", "gyro_z")
            ]
            causes = [value(f"Stop/Recovery/cause_{k}_count", first, last) for k in ("gyro", "displacement", "tilt")]
            fields = (
                f"{first}–{last}",
                " / ".join(cell(None if v is None else v * 100, 1) for v in blocked),
                " / ".join(causes),
                value("Stop/WholeSegment/final_displacement_m", first, last, "mean", 3),
                value("Tracking/Turning/min_vertical_load_n", first, last, "mean", 1),
            )
            lines.append("| " + " | ".join(fields) + " |")

    if "Stop/Training/prepared_selected" in raw:
        lines += [
            "",
            "| iter | 준비 선택 / 진입 / 시간 초과 | 자연 진입 초기 / 이동 뒤 |"
            " 외란 약 / 강 | 외란 후 Recovery 약 / 강 | Holding / Recovery 중 재출발 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        training = "Stop/Training/"
        for first, last in windows:
            groups = (
                ("prepared_selected", "prepared_entered", "preparation_timeout"),
                ("natural_initial_entered", "natural_after_motion_entered"),
                ("weak_applied", "strong_applied"),
                ("weak_recovery", "strong_recovery"),
            )
            fields = [" / ".join(cell(aggregate(training + tag, first, last)) for tag in group) for group in groups]
            fields.append(
                " / ".join(
                    cell(aggregate("Stop/Events/" + tag, first, last))
                    for tag in ("holding_exits_move", "recovery_interrupted_move")
                )
            )
            lines.append(f"| {first}–{last} | " + " | ".join(fields) + " |")
        lines += [
            "",
            "### 정지 이력·지형별 전체 경험량",
            "",
            "| 조건 | 정지 s | Holding s | Recovery s |",
            "|---|---:|---:|---:|",
        ]
        for tag in raw:
            if tag.startswith((training + "Origin/", training + "Terrain/")) and tag.endswith("/stop_seconds"):
                group = tag.removesuffix("/stop_seconds")
                durations = [
                    value(f"{group}/{duration}_seconds", 0, final_iteration, precision=1)
                    for duration in ("stop", "holding", "recovery")
                ]
                lines.append(f"| `{group.removeprefix(training)}` | " + " | ".join(durations) + " |")
    if any(key.endswith("/outside_fraction") for key in raw):
        lines += [
            "",
            f"### V{max(20, _event_revision(scalars))} 회전 자세와 이후 정지",
            "",
            "간격과 어긋남은 몸통 x축에서 측정한 평균값이다. 경계 이탈은 네 조건 중 하나라도 벗어난 표본의 비율이다. "
            "정지 건수는 직전 명령으로 분류한다. 최초 진입 시간은 진입한 경우에 한한다. 초기 이탈은 Holding 진입 후 "
            "0.5초 이내 Recovery로 전환한 횟수이며 재진입 후 반복도 센다.",
            "",
            "| iter | 명령 | 간격 좌 / 우 m | 어긋남 앞 / 뒤 m | 이탈 % | 네 바퀴 접촉 % | yaw RMS rad/s |"
            " 정지 / 첫 진입 | 첫 진입 s | 회복 / 초기 이탈 / 복귀 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for first, last in windows:
            for cmd, origin, label in directions:
                posture = f"Posture/ByCommand/{cmd}/"
                stop = f"Stop/Training/Origin/{origin}/"
                geometry = [value(posture + k, first, last, "mean", 3) for k in geometry_fields]
                fractions = [aggregate(posture + k, first, last, "mean") for k in fraction_fields]
                counts = [
                    value(stop + k, first, last)
                    for k in ("stops", "first_entries", "recoveries", "early_recoveries", "returns")
                ]
                fields = [
                    f"{first}–{last}",
                    label,
                    " / ".join(geometry[:2]),
                    " / ".join(geometry[2:]),
                    *(cell(100 * v if v is not None else None, 1) for v in fractions),
                    value(posture + "yaw_rmse_radps", first, last, "rms", 3),
                    " / ".join(counts[:2]),
                    value(stop + "first_latency_s", first, last, "mean", 3),
                    " / ".join(counts[2:]),
                ]
                lines.append("| " + " | ".join(fields) + " |")
    return ["", *lines]


def _summary(metadata, metrics, curve, scalars, coverage=None):
    entries = metrics["metrics"]
    window = (metadata.get("training_provenance") or {}).get("diagnostic_window_iterations", 1)
    fmt = lambda v: "미기록" if v is None else f"{v:.6g}"  # noqa: E731
    lines = [
        f"# {metadata['experiment']} / {metadata['run']}",
        "",
        f"- Task: `{metadata['task']}`",
        *(
            [f"- 다리 12축의 고정 Kd는 {metadata['fixed_leg_kd']:g}이며 모터 강도 배율은 별도 설정이다."]
            if metadata.get("fixed_leg_kd") is not None
            else []
        ),
        *(
            [
                f"- {'보행' if metadata.get('stage2_revision') else '이동'} 중 무릎 굽힘이 "
                f"{metadata['knee_onset_deg']:g}° 미만이면 자세 비용이 증가한다."
            ]
            if metadata.get("knee_onset_deg") is not None
            else []
        ),
        f"- 상태: **{metadata['status']}** ({metadata['status_evidence']})",
        f"- seed: {metadata['seed']}; 최종 iteration: {metrics['final_iteration']} (0부터 시작)",
        "- 범위: 학습 로그 요약. 고정 조건 평가와 수동 재생 관찰은 이 보고서에서 수행하지 않았습니다.",
        "- 원본 TensorBoard·체크포인트·조작 CSV·영상은 포함하지 않습니다.",
        "",
        "## 집계 기준",
        "",
        "최종 값에는 실제 기록 iteration을 함께 표시합니다. 마지막 500회 평균은 해당 구간에 기록된 scalar의",
        "산술평균이며 에피소드 수 가중 평균이 아닙니다. 누락은 0으로 채우지 않습니다.",
        "추종 통과율은 정밀 추종 능력이고, 보행 품질 지표만으로 이동 추종 성공을 판정하지 않습니다.",
        "`Episode_Reward/*`는 가중 누적 보상을 최대 에피소드 시간으로 나눈 값입니다.",
        "`Train/mean_reward`는 최근 종료 에피소드의 누적 보상 통계입니다.",
        "`Episode_Termination/*`는 환경별 마지막 종료 원인의 평균입니다. 구간의 실제 종료 건수는 별도로 집계합니다.",
        *(
            [
                f"상세 센서 지표와 보행·형상 카운터는 최대 {window}회씩 묶어 마지막 회차에 기록합니다. "
                "Overview와 PPO, 반전 사례는 매회 기록합니다. 상세 지표의 구간별 비교에는 아래 표를 사용하세요."
            ]
            if window > 1
            else []
        ),
        "",
        "## 주요 결과",
        "",
        "| 지표 | 최종 기록 iter | 최종 값 | 마지막 500회 평균 | 표본 수 |",
        "|---|---:|---:|---:|---:|",
    ]
    for tag in SUMMARY_TAGS:
        if tag in entries:
            e = entries[tag]
            lines.append(
                f"| `{tag}` | {e['last_iteration']} | {fmt(e['last_value'])} | "
                f"{fmt(e['tail_mean'])} | {e['tail_samples']} |"
            )
    lines += [
        "",
        "## 최종 커리큘럼",
        "",
        "단계는 허용 명령·지형 범위의 기록이며 실제 속도나 지형 주파 보장이 아닙니다.",
        "",
        "| 항목 | 마지막 값 | 기록 iter |",
        "|---|---:|---:|",
    ]
    for tag, e in entries.items():
        if tag.startswith("Curriculum/") and tag.endswith("_stage"):
            lines.append(f"| `{tag}` | {fmt(e['last_value'])} | {e['last_iteration']} |")
    lines += ["", "## 과정에서 확인할 점", ""]
    for tag in ("Metrics/base_velocity/forward_tracking_pass", "Metrics/base_velocity/backward_tracking_pass"):
        values = [(r["iteration_start"], r["iteration_end"], r.get(tag)) for r in curve if r.get(tag) is not None]
        if values:
            best = max(values, key=lambda row: row[2])
            lines.append(
                f"- `{tag}`의 최고 구간 평균: {best[0]}~{best[1]}회 {best[2]:.4f}. "
                "표본 분포가 다른 학습 중 통계이므로 최적 체크포인트 판정은 아닙니다."
            )
    if (e := entries.get("Metrics/base_velocity/standing_pass")) and e["tail_mean"] is not None:
        lines.append(f"- 정지 성공률의 마지막 구간 평균: {e['tail_mean']:.6g}. 접촉률과 별도로 확인해야 합니다.")
    provenance = metadata.get("training_provenance") or {}
    init = provenance.get("resume") or provenance.get("policy_initialization")
    if init and "initial_learning_rate" in init:
        source = "이어서 학습" if provenance.get("resume") else "가중치 초기화"
        lines.append(f"- {source} 원본 `{init['checkpoint']}`")
        lines.append(
            f"- optimizer 복원 `{init['optimizer_restored']}`, 시작 학습률 `{init['initial_learning_rate']:.6g}`"
        )
    if metadata.get("stage2_revision"):
        from .stage2_report import progress

        stable = metadata["stage2_revision"] == 3
        lines += progress(scalars, metadata["stage2_revision"])
        # Reuse the existing V28 event report without renaming TensorBoard tags.
        legacy = {key.replace("Stage2/", "V28/", 1): rows for key, rows in scalars.items()}
        common = _v19_progress(legacy, stable=stable) + _stop_progress(legacy, metrics["final_iteration"])
        lines += [line.replace("V28 ", "Stage2 ") for line in common]
    else:
        lines += _v19_progress(scalars)
        lines += _stop_progress(scalars, metrics["final_iteration"])
    if coverage is not None:
        if metadata.get("stage2_revision"):
            coverage = [
                line.replace("V28 ", "Stage2 ")
                .replace("주행 전용", "이동 전용")
                .replace("주행 후 정지", "이동 후 정지")
                for line in coverage
            ]
        return "\n".join([*lines, *coverage, ""])
    lines += [
        "",
        "## 설정·출처·미검증 범위",
        "",
        "- 실제 실행 설정: [env.yaml](env.yaml), [agent.yaml](agent.yaml)",
        "- 전체 최종 지표: [final_metrics.json](final_metrics.json)",
        "- 50회 구간별 추이: [learning_curve.csv](learning_curve.csv)",
        "- 실행·소스 출처 및 집계 방법: [metadata.json](metadata.json)",
        "- 소스 변경 내용은 기록된 commit·dirty 상태와 해당 버전 설계 문서를 확인하세요.",
        "- 학습 시점 소스 출처가 없으면 미기록으로 남깁니다. 보고서 생성 시점의 commit으로 대체하지 않습니다.",
        "- 고정 평가: 미실행/이 보고서에 미첨부. 수동 재생: 이 보고서에 미첨부.",
        "",
        "![학습 추이](learning_curve.png)",
        "",
    ]
    return "\n".join(lines)


def export_training_report(run_dir, *, root=None, output=None, status=None, expected_final=None, coverage=None):
    """기존 로그를 읽어 새 디렉터리에만 저장합니다. 기존 보고서는 덮어쓰지 않습니다."""
    root = Path(root or project_directory()).resolve()
    run_dir = Path(run_dir).resolve()
    env_path, agent_path = run_dir / "params/env.yaml", run_dir / "params/agent.yaml"
    env_cfg, agent_cfg = _config(env_path), _config(agent_path)
    scalars = _load_scalars(run_dir)
    final_iteration = max(v[-1][0] for k, v in scalars.items() if k.startswith(("Loss/", "Train/", "Perf/")))
    provenance_path = run_dir / PROVENANCE_FILE
    provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else None
    if expected_final is None:
        expected_final = provenance["expected_final_iteration"] if provenance else int(agent_cfg["max_iterations"]) - 1
    final_checkpoint = run_dir / f"model_{expected_final}.pt"
    inferred_complete = final_iteration >= expected_final and final_checkpoint.is_file()
    if status is None:
        status = "completed" if inferred_complete else "incomplete"
    elif status == "completed" and not inferred_complete:
        status = "incomplete"
    manifest_path = run_dir / "run.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    wall_times = [w for values in scalars.values() for _, _, w in values]
    metadata = {
        "schema_version": 1,
        "task": manifest.get("task", "미기록"),
        "experiment": run_dir.parent.name,
        "run": run_dir.name,
        "revision": env_cfg.get("stage1_revision"),
        "learning_role": env_cfg.get("learning_role"),
        "seed": agent_cfg.get("seed"),
        "num_envs": env_cfg.get("scene", {}).get("num_envs"),
        "status": status,
        "status_evidence": "expected iteration and checkpoint observed"
        if inferred_complete
        else "completion not verified",
        "expected_final_iteration": expected_final,
        "observed_final_iteration": final_iteration,
        "source_run": str(run_dir.relative_to(root)) if run_dir.is_relative_to(root) else str(run_dir),
        "run_manifest": manifest,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "observed_logging_seconds": max(wall_times) - min(wall_times),
        "training_provenance": provenance,
        "training_provenance_note": "recorded at learn entry" if provenance else "학습 시점 소스 commit·버전은 미기록",
        "report_generator_source": source_provenance(root),
        "config_sha256": {"env.yaml": _sha256(env_path), "agent.yaml": _sha256(agent_path)},
        "curve_interval": 50,
        "curve_aggregation": "recorded-sample mean; Curriculum values use last sample; missing cells are empty",
        "fixed_evaluation": "not included; not executed by report generation",
        "manual_playback": "not included",
        "units": {
            "Episode_Reward/*": "weighted reward / maximum episode seconds",
            "Train/mean_reward": "episode return",
            "*_tracking_pass, standing_pass, walking_pass": "fraction [0,1]",
            "error_vel_xy": "m/s",
            "error_vel_yaw": "rad/s",
            "mean_episode_length": "control steps",
            "contact_wheel_speed": "radius * relative wheel joint speed; not measured contact slip",
        },
    }
    if env_cfg.get("stage2_revision"):
        metadata["stage2_revision"] = env_cfg["stage2_revision"]
        metadata["revision"] = f"Stage2V{env_cfg['stage2_revision']}"
    if env_cfg.get("stage1_revision") == "28":
        metadata["fixed_leg_kd"] = float(env_cfg["fixed_leg_kd"])
        posture = env_cfg.get("rewards", {}).get("posture", {}).get("params", {})
        if "knee_onset_rad" in posture:
            metadata["knee_onset_deg"] = math.degrees(float(posture["knee_onset_rad"]))
    metrics = _metrics(scalars, final_iteration, 500)
    tags, rows = _curve(scalars, final_iteration, 50)
    output = Path(output) if output else root / "docs/experiments" / run_dir.parent.name / run_dir.name
    if output.exists():
        raise FileExistsError(f"기존 보고서를 보존합니다: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".report-", dir=output.parent) as temporary:
        dest = Path(temporary) / "report"
        dest.mkdir()
        if coverage is None:
            shutil.copyfile(env_path, dest / "env.yaml")
            shutil.copyfile(agent_path, dest / "agent.yaml")
            _json(dest / "metadata.json", metadata)
            _json(dest / "final_metrics.json", metrics)
            with (dest / "learning_curve.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["iteration_start", "iteration_end", *tags])
                writer.writeheader()
                writer.writerows(rows)
            _plot(dest / "learning_curve.png", rows)
            _sensor_metric_tables(dest, metrics, run_dir)
        (dest / "summary.md").write_text(_summary(metadata, metrics, rows, scalars, coverage), encoding="utf-8")
        dest.rename(output)
    return output


@contextmanager
def training_report_session(runner, num_learning_iterations):
    """실제 learn 호출만 감쌉니다. 예외를 보존하고 보고서 오류는 학습 오류로 바꾸지 않습니다."""
    logger = runner.logger
    if not logger.log_dir or logger.disable_logs:
        yield
        return
    run_dir = Path(logger.log_dir)
    root = project_directory()
    expected_final = runner.current_learning_iteration + num_learning_iterations - 1
    coverage = None
    env = runner.env.unwrapped if hasattr(runner, "env") else None
    if getattr(getattr(env, "cfg", None), "balanced_training", False):
        coverage = env.command_manager.get_term("base_velocity").coverage
        coverage.start(num_learning_iterations * runner.cfg["num_steps_per_env"])
    try:
        provenance = {
            "captured_at_utc": datetime.now(UTC).isoformat(),
            "source": source_provenance(root),
            "argv": sys.argv,
            "start_iteration": runner.current_learning_iteration,
            "diagnostic_window_iterations": getattr(logger, "detail_period", 1),
            "expected_final_iteration": expected_final,
            "policy_initialization": getattr(runner, "actor_initialization", None),
            "resume": getattr(runner, "resume_info", None),
        }
        _json(run_dir / PROVENANCE_FILE, provenance, exclusive=True)
    except Exception as error:
        warnings.warn(f"학습 출처 기록 실패: {error}", RuntimeWarning, stacklevel=2)
    status = "completed"
    try:
        yield
    except BaseException as error:
        status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        raise
    finally:
        try:
            if callable(drain := getattr(logger, "flush_diagnostics", None)):
                drain()
            if callable(flush := getattr(logger.writer, "flush", None)):
                flush()
            arguments = {} if coverage is None else {"coverage": coverage.report()}
            output = export_training_report(
                run_dir, root=root, status=status, expected_final=expected_final, **arguments
            )
            print(f"공유용 학습 요약 저장: {output}")
        except Exception as error:
            warnings.warn(f"학습 요약 저장 실패(원본 로그는 유지): {error}", RuntimeWarning, stacklevel=2)


def _motion_progress(series, windows, version="V25", *, stable=False):
    from .drive_diagnostics import JOINTS, MODES, TURN_GROUPS

    flips, turns, walks, axes = [], [], [], []
    contexts, examples, strides, hips, supports, lateral = [], [], [], [], [], []
    exposures, restarts = [], []
    gait_legs, knee_bins, knee_extension = [], [], []
    for first, last in windows:
        label = f"{first}–{last}"
        values = {
            k.split("/")[-1]: sum(x for i, x in points.items() if first <= i <= last)
            for k, points in series.items()
            if k.startswith(version + "/Events/")
        }

        def ratio(key, n, scale=1, root=False, data=values):
            if not data.get(n) or key not in data:
                return "—"
            x = data[key] / data[n]
            return f"{(math.sqrt(max(0, x)) if root else x) * scale:.4g}"

        if version == "V28" and "V28/Events/knee_move_frames" in series:
            frames = "knee_move_frames"
            count = f"{values[frames]:,.0f}" if frames in values else "—"
            fractions = [ratio(f"knee_below_{leg}", frames, 100) for leg in ("fl", "fr", "hl", "hr")]
            cost = ratio("knee_extra_sum", frames)
            knee_extension.append(f"| {label} | {count} | " + " | ".join([*fractions, cost]) + " |")

        for direction in ("forward", "backward"):
            base = f"gait_leg_{direction}_"
            if base + "fl_frames" not in values:
                continue

            def legs(key, divisor=None, scale=1, root=False, base=base, data=values, ratio=ratio):
                cells = []
                for leg in ("fl", "fr", "hl", "hr"):
                    p = base + leg + "_"
                    if divisor is None:
                        cells.append(f"{data[p + key]:.0f}" if p + key in data else "—")
                    else:
                        cells.append(ratio(p + key, p + divisor, scale, root))
                return " / ".join(cells)

            gait_legs.append(
                f"| {label} | {direction} | {legs('cycles')} | {legs('valid')} | {legs('peak', 'valid', 100)} | "
                f"{legs('low', 'valid', 100)} | {legs('free', 'swing', 100)} | {legs('outward', 'frames', 100)} | "
                f"{legs('hipx', 'frames', 180 / math.pi)} | {legs('knee_abs', 'frames', 180 / math.pi)} | "
                f"{legs('hipx_sq', 'frames', root=True)} |"
            )

        if "knee_bin_hl_high_open_ticks" in values:
            for leg in ("hl", "hr"):
                cells = []
                for name in ("low_bent", "low_open", "high_bent", "high_open"):
                    p = f"knee_bin_{leg}_{name}_"
                    if p + "ticks" not in values or p + "hits" not in values:
                        cells.append("—")
                        continue
                    cells.append(
                        f"{values[p + 'hits']:.0f}/{values[p + 'ticks']:.0f} ({ratio(p + 'hits', p + 'ticks', 1e6)})"
                    )
                knee_bins.append(f"| {label} | {leg.upper()} | " + " | ".join(cells) + " |")

        if "exposure_reset" in values:

            def rates_for(names):
                return " / ".join(ratio("reversals_" + k, "exposure_" + k, 1e6) for k in names.split())

            exposures.append(
                f"| {label} | {rates_for('reset running')} | {rates_for('touchdown liftoff')} | "
                f"{rates_for('swing swing_free')} | {rates_for('kp_low kp_high')} | {rates_for('kd_low kd_high')} | "
                f"{rates_for('lag0 lag5 lag10 lag15 lag20 lag25')} |"
            )
            restarts.append(
                f"| {label} | {values['reset_zero_leg_target']:.0f} | "
                f"{values['reversals_reset']:.0f} / {values['reversals_running']:.0f} | "
                f"{values['restart_wheel_count']:.0f} / {ratio('restart_wheel_jump_sum', 'restart_wheel_count')} | "
                f"{values['restart_full_count']:.0f} / {ratio('restart_full_jump_sum', 'restart_full_count')} |"
            )
        if "flip_fixed" in values:
            rates = " / ".join(ratio("flip_" + k, "ticks_" + k, 1e6 / 12) for k in MODES)
            names = ("fixed", "repeat", "transition", "contact")
            totals = " / ".join(str(round(values["flip_" + k])) for k in names)
            flips.append(f"| {label} | {rates} | {totals} |")
            by_axis = [str(round(values["flip_" + key])) for key in JOINTS]
            axes.append(f"| {label} | " + " | ".join(" / ".join(by_axis[j : j + 3]) for j in range(0, 12, 3)) + " |")
            if "flip_context_p_abs" in values:
                n = "large_torque_flips"

                def context(keys, scale=1):
                    return " / ".join(ratio("flip_context_" + k, "large_torque_flips", scale) for k in keys.split())

                contexts.append(
                    f"| {label} | {values.get(n, 0):.0f} | {context('p_abs d_abs qd_abs')} | "
                    f"{context('d_larger clipped loaded', 100)} | {context('delay_ms kp kd strength')} | "
                    f"{context('flat rough slope mixed unknown', 100)} |"
                )
                prefix = version + "/Events/flip_example_"
                jumps = series.get(prefix + "jump", {})
                it = max((i for i in jumps if first <= i <= last), key=jumps.get, default=None)
                if it is not None:

                    def sample(keys, prefix=prefix, it=it):
                        return " / ".join(f"{series.get(prefix + k, {}).get(it, math.nan):.4g}" for k in keys.split())

                    idx = series.get(prefix + "axis", {}).get(it)
                    axis = JOINTS[int(idx)] if idx is not None and 0 <= idx < len(JOINTS) else "—"
                    examples.append(
                        f"| {it} | {axis} | {sample('before after')} | {sample('p d qd target_delta')} | "
                        f"{sample('delay_ms kp kd strength')} | {sample('surface loaded clipped mode')} |"
                    )
        for turn in TURN_GROUPS:
            prefix = "shape_" + turn + "_"
            n = prefix + "frames"
            if not values.get(n):
                continue
            sizes = " / ".join(ratio(prefix + name, n, 100) for name in ("front", "rear"))
            rates = " / ".join(ratio(prefix + name, n, 100) for name in ("span", "skew", "width", "three_or_fewer"))
            errors = " / ".join(ratio(prefix + name, n, root=True) for name in ("vx_sq", "yaw_sq", "hipx_sq"))
            turns.append(
                f"| {label} | {turn} | {values[n]:.0f} | {sizes} | {rates} | {errors} | "
                f"{ratio(prefix + 'roll_sq', n, 180 / math.pi, True)} |"
            )
            if prefix + "fl_sq" in values:
                cols = " / ".join(ratio(prefix + k + "_sq", n, root=True) for k in ("fl", "fr", "hl", "hr"))
                hips.append(f"| {label} | {turn} | {cols} |")
            buckets = [prefix + key + i for key in ("contact", "loaded") for i in ("4", "3", "_le2")]
            if all(key in values for key in buckets):
                counts = [values[key] for key in buckets]
                total = sum(counts[:3])
                if total == sum(counts[3:]):
                    shares = [f"{100 * x / total:.2f}" if total else "—" for x in counts]
                    supports.append(
                        f"| {label} | {turn} | {total:.0f} | {' / '.join(shares[:3])} | {' / '.join(shares[3:])} |"
                    )
        for direction in ("forward", "backward"):
            prefix = f"stride_{direction}_"
            n = prefix + "frames"
            if not values.get(n):
                continue
            legs = " / ".join(ratio(prefix + k + "_sweep", prefix + k + "_n", 100) for k in ("fl", "fr", "hl", "hr"))
            strides.append(
                f"| {label} | {direction} | {ratio(prefix + 'cmd', n)} / {ratio(prefix + 'actual', n)} | "
                f"{ratio(prefix + 'pitch_sq', n, 180 / math.pi, True)} | {legs} | "
                f"{ratio(prefix + 'absolute', prefix + 'loaded')} / {ratio(prefix + 'slip', prefix + 'slip_n')} | "
                f"{ratio(prefix + 'slip_n', prefix + 'loaded', 100)} |"
            )
        for side in ("left", "right"):
            prefix = f"lateral_{side}_"
            n = prefix + "frames"
            if values.get(n):
                lateral.append(
                    f"| {label} | {side} | {values[n]:.0f} | {ratio(prefix + 'command', n)} / "
                    f"{ratio(prefix + 'actual', n)} | {ratio(prefix + 'error_sq', n, root=True)} | "
                    f"{ratio(prefix + 'vx_sq', n, root=True)} | {ratio(prefix + 'yaw_sq', n, root=True)} | "
                    f"{ratio(prefix + 'hipx_sq', n, root=True)} |"
                )
        if "walk_frames" in values:
            cells = [
                ratio("walk_" + a, "walk_" + b, scale)
                for a, b, scale in (
                    ("loaded", "support", 100),
                    ("free", "swing", 100),
                    ("diagonal_match", "diagonal", 100),
                    ("spin", "loaded", 1),
                    ("speed", "loaded", 1),
                    ("clearance", "clearance_n", 100),
                    ("stopping_swing", "stopping", 100),
                )
            ]
            walks.append(f"| {label} | " + " | ".join(cells) + f" | {ratio('walk_vy_sq', 'walk_frames', root=True)} |")
    lines = []
    if gait_legs:
        lines += [
            "",
            f"### {version} 직선 보행 다리별 비교",
            "",
            "FL / FR / HL / HR 순서. 전후진별 보행 진폭 0.999 이상에서 집계한다. "
            "계획 스윙의 처음과 끝을 모두 관측하고 전후진 명령이 일정할 때만 한 주기로 센다. "
            "스윙 내내 지면 근사값이 유효한 주기만 최고 높이 평균과 3 cm 미만 비율에 포함한다. "
            "비접촉은 전체 계획 스윙 표본 기준이다. 자세와 토크는 지지·스윙 전체, 바깥 변위는 기본 자세 대비다.",
            "",
            "| iter | 방향 | 주기 | 높이 유효 주기 | 최고 높이 cm | 낮은 주기 % | 비접촉 % | "
            "바깥 변위 cm | HipX ° | 무릎 절댓값 ° | HipX RMS Nm |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
            *gait_legs,
        ]
    if knee_extension:
        lines += [
            "",
            f"### {version} 이동 중 무릎 굽힘과 자세 비용",
            "",
            "50 Hz 이동 표본에서 다리별 굽힘이 설정 문턱보다 작은 비율을 계산했다. "
            "추가 비용은 기존 posture에 포함된 네 다리의 비용 합계를 이동 표본 수로 나눈 양수 값이다. "
            "별도 보상 항으로 합산하지 않는다.",
            "",
            "| iter | 이동 표본 수 | FL % | FR % | HL % | HR % | 표본당 추가 자세 비용 |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *knee_extension,
        ]
    if knee_bins:
        lines += [
            "",
            f"### {version} 이동 중 비접촉 스윙의 뒷무릎 반전",
            "",
            "반전 수/200 Hz 표본 수 (100만 표본당 반전 수). 리셋 첫 정책 주기는 제외한다. "
            "스윙과 비접촉은 직전 50 Hz 관측 기준이다. Kd 1.70 이상과 무릎각 절댓값 45° 미만을 "
            "각각 높은 감쇠와 편 무릎으로 분류한다. 두 경계는 진단용이며 원인을 확정하지 않는다.",
            "",
            "| iter | 다리 | 낮은 Kd·굽힘 | 낮은 Kd·펴짐 | 높은 Kd·굽힘 | 높은 Kd·펴짐 |",
            "|---|---|---|---|---|---|",
            *knee_bins,
        ]
    if flips:
        lines += [
            "",
            f"### {version} 다리 토크 반전",
            "",
            "각 축 양쪽 표본이 모두 20 Nm를 넘는 부호 반전을 200 Hz에서 센다. "
            "모드별 100만 축 표본당 횟수와 중복 가능한 상황별 건수다. "
            "목표 유지 기준은 전달된 각 변화 1e-5 rad 이하다. "
            "연속은 바로 다음 틱의 반복이며 전환과 같은 다리 접촉 시작은 감지 후 20 ms 구간이다.",
            "",
            "| iter | 이동 / 감속 / "
            + ("바퀴 / 회복 / 안정 |" if stable else "바퀴 / 회복 / 전체 |")
            + " 목표 유지 / 연속 / 전환 / 접촉 |",
            "|---|---|---|",
            *flips,
            "",
            "| iter | FL HipX / HipY / Knee | FR | HL | HR |",
            "|---|---|---|---|---|",
            *axes,
        ]
    if exposures:
        lines += [
            "",
            f"### {version} 반전 빈도와 재출발",
            "",
            "각 조건에서 관측한 다리 관절 100만 표본당 반전 수다. 표본이 없으면 —로 표시한다. "
            "리셋 직후는 첫 정책 주기 20 ms다. 접촉 전환은 직전 50 Hz 표본을 기준으로 하며 스윙은 보행 위상 기준이다. "
            "각 조건은 중복될 수 있다. 게인은 해당 관절의 명목값과 비교한다.",
            "",
            "| iter | 리셋 직후 / 이후 | 접촉 시작 / 끝 | 스윙 전체 / 비접촉 | Kp 미만 / 이상 | Kd 미만 / 이상 | "
            "지연 0 / 5 / 10 / 15 / 20 / 25 ms |",
            "|---|---|---|---|---|---|---|",
            *exposures,
            "",
            "첫 목표 0은 리셋 후 첫 PD 목표 12축이 모두 0인 환경 수다. 재출발은 잠금에서 이동 명령으로 바뀐 "
            "첫 20 ms 안에 12축에서 발생한 최대 인접 토크 변화량의 사건별 평균이다.",
            "",
            "| iter | 첫 목표 0 | 반전 직후 / 이후 건수 | 바퀴 잠금 출발 수 / Nm | "
            + ("안정 상태 출발 수" if stable else "전체 잠금 출발 수")
            + " / Nm |",
            "|---|---:|---:|---:|---:|",
            *restarts,
        ]
    if contexts:
        lines += [
            "",
            f"### {version} 큰 반전 발생 시점",
            "",
            "반전된 축 표본만 집계한다. P·D는 제한 전, 전후 토크는 적용값이다. 지지와 지면은 직전 50 Hz 관측이다.",
            "",
            "| iter | 건수 | 평균 절댓값 P / D Nm / 속도 rad/s | D 우세 / 포화 / 지지 % | "
            "평균 지연 ms / Kp / Kd / 강도 | 평탄 / 요철 / 경사 / 혼합 / 미판정 % |",
            "|---|---|---|---|---|---|",
            *contexts,
        ]
    if examples:
        lines += [
            "",
            "구간별 적용 토크 변화가 가장 컸던 한 사례다. "
            "지면 0~4는 위 표 순서, 모드 0~4는 이동·감속·"
            + ("바퀴·회복·안정 순서다." if stable else "바퀴·회복·전체 순서다."),
            "",
            "| iter | 관절 | 전 / 후 Nm | P / D / 속도 rad/s / 목표각 증분 rad | "
            "지연 ms / Kp / Kd / 강도 | 지면 / 지지 / 포화 / 모드 |",
            "|---|---|---|---|---|---|",
            *examples,
        ]
    if hips:
        lines += [
            "",
            f"### {version} 회전 관절 부하",
            "",
            "| iter | 방향 | HipX RMS Nm FL / FR / HL / HR |",
            "|---|---|---|",
            *hips,
        ]
    if supports:
        lines += [
            "",
            f"### {version} Drive 회전 지지",
            "",
            "접촉은 힘의 크기 3 N 초과, 하중은 수직력 기준 이상인 바퀴 수다. "
            "기본 하중 기준은 8 N이며 보상은 그 아래에서도 연속적으로 변한다.",
            "",
            "| iter | 방향 | 유효 표본 | 접촉 4 / 3 / 2점 이하 % | 하중 4 / 3 / 2점 이하 % |",
            "|---|---|---|---|---|",
            *supports,
        ]
    if strides:
        lines += [
            "",
            f"### {version} 직진 보행",
            "",
            "진폭이 정착한 직진에서 연속된 지지 위상의 첫 표본과 마지막 표본 사이 이동을 센다. "
            "추진 방향이 양수다. 미끄러짐은 평면 근사가 유효한 지지 접촉만 쓴다.",
            "",
            "| iter | 방향 | 명령 / 실제 m/s | Pitch RMS ° | 상대 이동 cm FL / FR / HL / HR | "
            "절대 축 구름 / 근사 미끄러짐 m/s | 미끄러짐 평가 비율 % |",
            "|---|---|---|---|---|---|---|",
            *strides,
        ]
    if lateral:
        lines += [
            "",
            f"### {version} 순수 횡이동",
            "",
            "전후진과 회전 명령이 모두 0인 횡이동 구간이다. 출발을 포함하고 정지 명령 이후는 제외한다.",
            "",
            "| iter | 방향 | 표본 | vy 명령 / 실제 m/s | vy RMSE m/s | vx RMS m/s | yaw RMS rad/s | HipX RMS Nm |",
            "|---|---|---|---|---|---|---|---|",
            *lateral,
        ]
    if turns:
        lines += [
            "",
            f"### {version} 방향별 형상",
            "",
            "몸통 좌표계에서 전후 간격 36 cm 미만, 어긋남 8 cm 초과와 폭 경계 이탈을 개별 집계한다. "
            "보행의 접촉 수는 트롯 위상과 함께 해석한다.",
            "",
            "| iter | 명령 | 표본 | 앞 / 뒤 폭 cm | 간격 / 어긋남 / 폭 이탈 / 3점 이하 % | "
            "vx / yaw 오차 및 HipX 토크 RMS | Roll RMS ° |",
            "|---|---|---|---|---|---|---|",
            *turns,
        ]
    if walks:
        lines += [
            "",
            f"### {version} 트롯",
            "",
            "지지 중 구름은 종아리 기준 바퀴 관절속도에 반지름을 곱한 값이다. 바퀴 중심 속도와 함께 본다. "
            "대각 일치는 스윙이 있는 표본에서 네 다리 접촉이 모두 위상과 맞는 비율이다.",
            "",
            "| iter | 지지 접촉 % | 스윙 비접촉 % | 대각 일치 % | 지지 구름 m/s | "
            "지지 중심 m/s | 스윙 간극 cm | 정지 이행 중 스윙 % | vy RMSE m/s |",
            "|---|---|---|---|---|---|---|---|---|",
            *walks,
        ]
    return lines
