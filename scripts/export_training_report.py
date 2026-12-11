"""기존 학습 로그를 작은 공유용 보고서로 내보냅니다. 시뮬레이션은 실행하지 않습니다."""

import argparse
from pathlib import Path

from s10_locomotion.experiment_reports import export_training_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="params/와 TensorBoard 이벤트가 있는 실행 폴더")
    parser.add_argument("--output", type=Path, help="새 출력 폴더. 기본: docs/experiments/실험명/실행명")
    args = parser.parse_args()
    output = export_training_report(args.run_dir, output=args.output)
    print(f"공유용 학습 요약 저장: {output}")


if __name__ == "__main__":
    main()
