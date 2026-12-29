"""학습이 끝난 Drive 정책으로 매번 새 경험을 수집해 독립 지면 추정기들을 학습합니다."""

import argparse
from datetime import datetime
from pathlib import Path


def main():
    from isaaclab.app import add_launcher_args

    from s10_locomotion.ground_study.collect import DEFAULT_CHECKPOINT

    parser = argparse.ArgumentParser(description=__doc__)
    tasks = [f"Research-S10-Stage1V{v}-Drive" for v in (23, 24, 25, 26)] + [
        f"Research-S10-Stage1V{v}-Walk" for v in (25, 26)
    ]
    parser.add_argument("--task", choices=tasks, default=tasks[0])
    parser.add_argument("--checkpoint", type=Path, help="Frozen actor. Default is V23 model_4999.")
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument(
        "--evaluate-from", type=Path, help="Evaluate frozen online estimators without optimizer updates"
    )
    parser.add_argument(
        "--stairs", action="store_true", help="Replace test bevels by three vertical risers in evaluation only"
    )
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--expanded", action="store_true", help="Compare C/D/E/F/G/H/I/R on a shared stream")
    models.add_argument("--local", action="store_true", help="Compare G/I and shared per-wheel J with filtered B")
    parser.add_argument("--iterations", type=int, default=5000, help="Additional 24-step rollouts")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7123)
    parser.add_argument("--resume", type=Path, help="Continue supervised optimizers from an online last.pt")
    parser.add_argument("--benchmark", type=Path, help="Optional offline data folder with ready.json")
    parser.add_argument("--reference", type=Path, help="Optional offline C.pt, D.pt and E.pt folder")
    parser.add_argument(
        "--output", type=Path, default=Path("results") / datetime.now().strftime("ground_online_%Y%m%d_%H%M%S")
    )
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.evaluate_from and args.resume:
        parser.error("Select either evaluation or supervised resume")
    if (args.stairs or args.task not in tasks[:2]) and not args.evaluate_from:
        parser.error("Stairs and V25/V26 transfer require --evaluate-from")
    if args.checkpoint is None:
        if args.task != tasks[0]:
            parser.error("This task requires an explicit matching --checkpoint")
        args.checkpoint = Path(DEFAULT_CHECKPOINT)

    from s10_locomotion.ground_study.online import run

    run(args)


if __name__ == "__main__":
    main()
