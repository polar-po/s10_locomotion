"""Run V15 control variants sequentially; never trains or overwrites output."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from s10_locomotion.physics_diagnostics import VARIANTS, FIXED_PD_VARIANTS, FIXED_PD_SUBSTEPS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("Research-S10-Stage1V15-Drive", "Research-S10-Stage1V15-Walk"),
                        default="Research-S10-Stage1V15-Drive")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS | FIXED_PD_VARIANTS), default=list(VARIANTS))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--randomized", action="store_true")
    parser.add_argument("--all-joint-trace", action="store_true", help="Use full joint trace also for original A-E variants")
    parser.add_argument("--no-physics-trace", action="store_true", help="Separate timing pass without GPU synchronization for trace")
    args = parser.parse_args()
    if args.repeats < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("positive repeats and distinct variants required")
    checkpoint = args.checkpoint.resolve(strict=True)
    if not checkpoint.is_file():
        parser.error("checkpoint must be a file")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    evaluator = Path(__file__).with_name("evaluate.py")
    manifest = []
    for name in args.variants:
        fixed = name in FIXED_PD_VARIANTS
        dt, damping = (VARIANTS | FIXED_PD_VARIANTS)[name]
        pd_dt = 0.005 if fixed else dt
        dest = root / name
        command = [sys.executable, str(evaluator), "--task", args.task, "--checkpoint", str(checkpoint),
                   "--output", str(dest), "--seed", str(args.seed), "--repeats", str(args.repeats),
                   "--physics-dt", str(dt), "--wheel-damping", str(damping),
                   "--control-sweep", "--transition-benchmark"]
        if args.randomized:
            command.append("--randomized")
        if fixed:
            command.extend(["--pd-dt", str(pd_dt), "--solver-substeps", str(FIXED_PD_SUBSTEPS[name])])
        if not args.no_physics_trace:
            command.append("--joint-physics-trace" if fixed or args.all_joint_trace else "--physics-trace")
        row = dict(variant=name, dt=dt, pd_dt=pd_dt, damping=damping,
                   solver_substeps=FIXED_PD_SUBSTEPS.get(name), command=command, status="running")
        manifest.append(row)
        (root / "matrix.json").write_text(json.dumps(manifest, indent=2))
        with (root / (name + ".log")).open("x") as log:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        row.update(status="completed" if proc.returncode == 0 else "failed", returncode=proc.returncode)
        (root / "matrix.json").write_text(json.dumps(manifest, indent=2))
        if proc.returncode:
            log_path = root / (name + ".log")
            print("\n".join(log_path.read_text(errors="replace").splitlines()[-60:]), file=sys.stderr)
            raise SystemExit(f"Variant {name} failed. See {log_path}")
    print(f"Completed: {root}")


if __name__ == "__main__":
    main()
