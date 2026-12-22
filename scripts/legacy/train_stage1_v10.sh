#!/usr/bin/env bash
# 교사/학생을 자동으로 연달아 학습하지 않습니다. 교사 완료 평가 후 학생을 시작합니다.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
task_mode="${1:-drive}"
learning_role="${2:-teacher}"
if (($# > 0)); then shift; fi
if (($# > 0)); then shift; fi
case "$task_mode" in
  drive) modes=(Drive) ;;
  walk) modes=(Walk) ;;
  both) modes=(Drive Walk) ;;
  *) echo '사용법: bash scripts/legacy/train_stage1_v10.sh [drive|walk|both] [teacher|student] [인자...]' >&2; exit 2 ;;
esac
extra=()
case "$learning_role" in
  teacher) role_name=Teacher ;;
  student)
    role_name=Student
    if [[ "$task_mode" == both || $# -lt 2 ]]; then
      echo '학생 사용법: bash scripts/legacy/train_stage1_v10.sh drive|walk student /교사.pt /gate.json [학습 인자...]' >&2
      exit 2
    fi
    teacher_checkpoint="$1"
    teacher_gate="$2"
    shift 2
    if [[ ! -f "$teacher_checkpoint" || ! -f "$teacher_gate" ]]; then
      echo '교사 체크포인트와 gate.json 파일이 필요합니다.' >&2; exit 2
    fi
    extra=(--checkpoint "$teacher_checkpoint" "agent.teacher_gate=$teacher_gate")
    ;;
  *) echo '학습 역할은 teacher 또는 student입니다.' >&2; exit 2 ;;
esac
for robot_mode in "${modes[@]}"; do
  env -u PYTHONPATH uv run --locked python scripts/train.py \
    --task "Research-S10-Stage1V10-${robot_mode}-${role_name}" \
    --viz none --num_envs 4096 --max_iterations 5000 "${extra[@]}" "$@"
done
