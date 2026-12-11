"""동일 조건의 저장된 평가를 비교합니다. 시뮬레이션·정책·학습은 실행하지 않습니다."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np


def locomotion_mode(task):
    """기존/Oracle 및 Teacher/Student Task의 이동 모드를 읽습니다."""
    name = task
    for suffix in ("-Oracle", "-Teacher", "-Student"):
        name = name.removesuffix(suffix)
    mode = name.rsplit("-", 1)[-1]
    if mode not in ("Drive", "Walk"):
        raise ValueError(f"주행과 보행 모드를 확인할 수 없는 Task입니다: {task}")
    return mode


def comparison_conditions(conditions):
    # 동일 평가를 쓰는 v10/v10_1/v11의 버전 표기만 맞추고 실제 조건 차이는 거부합니다.
    return re.sub(r"^v(?:10|101|10_1|11) gate:", "v10 gate:", conditions)


def load_pair(baseline, candidate):
    metadata, summaries = [], []
    for directory in (baseline, candidate):
        directory = Path(directory)
        meta = json.loads((directory / "metadata.json").read_text())
        if meta.get("status") != "completed":
            raise ValueError(f"완료된 평가가 아닙니다: {directory}")
        metadata.append(meta)
        summaries.append(json.loads((directory / "summary.json").read_text()))
    for field in ("cases", "seed", "randomized", "dt", "conditions"):
        values = [meta[field] for meta in metadata]
        if field == "conditions":
            values = [comparison_conditions(value) for value in values]
        if values[0] != values[1]:
            raise ValueError(f"비교 조건이 다릅니다: {field}")
    modes = [locomotion_mode(meta["task"]) for meta in metadata]
    if modes[0] != modes[1]:
        raise ValueError("주행과 보행 평가는 서로 비교할 수 없습니다.")
    keys = [(row["angle"], row["name"], row["repeat"]) for row in summaries[0]]
    if keys != [(row["angle"], row["name"], row["repeat"]) for row in summaries[1]]:
        raise ValueError("평가 요약의 조건 순서가 다릅니다.")
    rows = []
    for original, updated in zip(*summaries, strict=True):
        for phase in ("motion", "braking"):
            row = {key: original[key] for key in ("angle", "name", "repeat")}
            row["phase"] = phase
            for label, trial in (("baseline", original), ("candidate", updated)):
                score = trial[phase]
                row[f"{label}_reset_s"] = trial["first_reset_s"]
                for key in (
                    "tracking_fraction",
                    "quiet_fraction",
                    "valid_samples",
                    "hipx_abs_mean",
                    "gait_contact_match",
                ):
                    row[f"{label}_{key}"] = score.get(key)
                for key, names in (
                    ("velocity_mean", ("vx", "vy", "yaw")),
                    ("front_rear_width_mean", ("front_width", "rear_width")),
                ):
                    for name, value in zip(names, score.get(key, [None] * len(names)), strict=True):
                        row[f"{label}_{name}"] = value
            rows.append(row)
    return metadata, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    metadata, rows = load_pair(args.baseline, args.candidate)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "comparison.json").write_text(json.dumps(dict(metadata=metadata, rows=rows), indent=2))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    angles = [0, 3, 5, 8]

    def mean(label, name, key, angle):
        values = [
            r[f"{label}_{key}"] for r in rows if r["name"] == name and r["angle"] == angle and r["phase"] == "motion"
        ]
        values = [v for v in values if v is not None]
        return np.mean(values) if values else np.nan

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for label, color in (("baseline", "tab:gray"), ("candidate", "tab:blue")):
        for ax, name, key, title in (
            (axes[0, 0], "forward", "vx", "Forward command 0.3 m/s"),
            (axes[1, 0], "stop", "vx", "Zero command: actual forward velocity"),
        ):
            ax.plot(angles, [mean(label, name, key, a) for a in angles], "o-", color=color, label=label)
            ax.set_title(title)
            ax.set_ylabel("m/s")
        for name, style in (("left_turn", "-"), ("right_turn", "--")):
            axes[0, 1].plot(
                angles,
                [mean(label, name, "yaw", a) for a in angles],
                "o" + style,
                color=color,
                label=f"{label}: {name}",
            )
        for key, style in (("front_width", "-"), ("rear_width", "--")):
            axes[1, 1].plot(
                angles,
                [mean(label, "forward", key, a) for a in angles],
                "o" + style,
                color=color,
                label=f"{label}: {key}",
            )
    yaw = 0.3 if locomotion_mode(metadata[0]["task"]) == "Walk" else 0.4
    axes[0, 0].axhline(0.3, color="red", ls=":")
    axes[0, 1].axhline(yaw, color="red", ls=":")
    axes[0, 1].axhline(-yaw, color="red", ls=":")
    axes[0, 1].set(title="In-place yaw commands", ylabel="rad/s")
    axes[1, 1].axhline(0.362382, color="red", ls=":")
    axes[1, 1].set(title="Body-frame wheel-center support width", ylabel="m")
    for ax in axes.flat:
        ax.set_xlabel("Slope angle [deg]")
        ax.set_xticks(angles)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Same-condition S10 evaluation; mean of valid samples; failures retained in scores")
    fig.savefig(args.output / "comparison.png", dpi=160)
    plt.close(fig)
    print(args.output.resolve())
