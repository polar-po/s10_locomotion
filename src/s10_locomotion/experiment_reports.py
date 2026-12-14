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


def _summary(metadata, metrics, curve):
    entries = metrics["metrics"]
    fmt = lambda v: "미기록" if v is None else f"{v:.6g}"  # noqa: E731
    lines = [
        f"# {metadata['experiment']} / {metadata['run']}",
        "",
        f"- Task: `{metadata['task']}`",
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


def export_training_report(run_dir, *, root=None, output=None, status=None, expected_final=None):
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
    metrics = _metrics(scalars, final_iteration, 500)
    tags, rows = _curve(scalars, final_iteration, 50)
    output = Path(output) if output else root / "docs/experiments" / run_dir.parent.name / run_dir.name
    if output.exists():
        raise FileExistsError(f"기존 보고서를 보존합니다: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".report-", dir=output.parent) as temporary:
        dest = Path(temporary) / "report"
        dest.mkdir()
        shutil.copyfile(env_path, dest / "env.yaml")
        shutil.copyfile(agent_path, dest / "agent.yaml")
        _json(dest / "metadata.json", metadata)
        _json(dest / "final_metrics.json", metrics)
        with (dest / "learning_curve.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["iteration_start", "iteration_end", *tags])
            writer.writeheader()
            writer.writerows(rows)
        _plot(dest / "learning_curve.png", rows)
        (dest / "summary.md").write_text(_summary(metadata, metrics, rows), encoding="utf-8")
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
    try:
        provenance = {
            "captured_at_utc": datetime.now(UTC).isoformat(),
            "source": source_provenance(root),
            "argv": sys.argv,
            "start_iteration": runner.current_learning_iteration,
            "expected_final_iteration": expected_final,
            "policy_initialization": getattr(runner, "actor_initialization", None),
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
            if callable(flush := getattr(logger.writer, "flush", None)):
                flush()
            output = export_training_report(run_dir, root=root, status=status, expected_final=expected_final)
            print(f"공유용 학습 요약 저장: {output}")
        except Exception as error:
            warnings.warn(f"학습 요약 저장 실패(원본 로그는 유지): {error}", RuntimeWarning, stacklevel=2)
