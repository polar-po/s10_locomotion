"""저장된 주행·보행 학생 완료 보고서를 확인합니다. 시뮬레이션/정책을 실행하지 않습니다."""

import argparse
import json
from pathlib import Path

from s10_locomotion.stage1_gate import validate_gate_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True, help="Drive Student의 gate.json")
    parser.add_argument("--walk", type=Path, required=True, help="Walk Student의 gate.json")
    args = parser.parse_args()
    for walking, path in ((False, args.drive), (True, args.walk)):
        validate_gate_report(json.loads(path.read_text()), walking, "student")
    print("Stage1 v8: PASS. 주행·보행 학생 모두 고정 완료 표 통과. 다음 작업은 Stage2 통합·전환입니다.")


if __name__ == "__main__":
    main()
