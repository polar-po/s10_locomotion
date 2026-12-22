#!/usr/bin/env python3
"""Summarize existing V17 NPZ/keyboard CSV traces; never starts simulation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from s10_locomotion.sensor_metric_analysis import analyze_sensor_trace


def load_trace(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as trace:
            return dict(trace)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty trace.")
    groups = {}
    for name in rows[0]:
        prefix, _, suffix = name.rpartition("_")
        if suffix.isdigit():
            groups.setdefault(prefix, []).append((int(suffix), name))
    arrays = {}
    for key, fields in groups.items():
        fields.sort()
        values = np.array([[float(row[name]) for _, name in fields] for row in rows])
        arrays[key] = values[:, None] if len(fields) > 1 or key == "mode" else values
    arrays["reset"] = np.array([int(row["reset"]) for row in rows])[:, None]
    return arrays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--dt", type=float, required=True, help="Policy sample period, e.g. 0.02 seconds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.dt <= 0 or not np.isfinite(args.dt) or args.output.exists():
        parser.error("Use positive finite --dt and a new output directory.")
    rows = load_trace(args.trace)
    result = [analyze_sensor_trace(rows, i, args.dt) for i in range(rows["command_body"].shape[1])]
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metrics.json").write_text(payload)
    for key in ("stop_segments", "transitions", "recovery_episodes", "fixed_command_responses"):
        records = [{"environment": i, **record} for i, report in enumerate(result) for record in report[key]]
        if records:
            fields = list(dict.fromkeys(k for row in records for k in row))
            with (args.output / f"{key}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
    print(f"Sensor metrics: {args.output}")


if __name__ == "__main__":
    main()
