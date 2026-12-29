"""User-invoked ground estimator study. Only 'collect' launches Isaac Lab."""

import argparse
import sys
from pathlib import Path

from s10_locomotion.ground_study.collect import DEFAULT_CHECKPOINT, run_collection, worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    filters = sub.add_parser("filter", help="Compare A/B on saved stop traces")
    filters.add_argument("traces", type=Path)
    collect = sub.add_parser("collect", help="Check contacts and collect fixed policy data")
    collect.add_argument("--batches", type=int, default=10)
    collect.add_argument("--probe-only", action="store_true")
    internal = sub.add_parser("_worker")
    internal.add_argument("--index", type=int, required=True)
    for p in (collect, internal):
        p.add_argument("--task", default="Research-S10-Stage1V23-Drive")
        p.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--seed", type=int, default=42)
    if sys.argv[1:2] == ["_worker"]:
        from isaaclab.app import add_launcher_args

        add_launcher_args(internal)
    train = sub.add_parser("train", help="Offline CPU training on a completed collection")
    train.add_argument("data", type=Path)
    train.add_argument("--epochs", type=int, default=25)
    train.add_argument("--threads", type=int, default=3)
    train.add_argument("--history", type=int, default=20)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "collect":
        run_collection(args)
    elif args.command == "_worker":
        worker(args)
    elif args.command == "filter":
        from s10_locomotion.ground_study.features import compare_filters

        compare_filters(args.traces)
    else:
        from s10_locomotion.ground_study.learn import train_all

        train_all(args)


if __name__ == "__main__":
    main()
