#!/usr/bin/env bash
# v12 교사를 랜덤 초기화해 처음부터 학습합니다. 기존 모델을 자동으로 선택하지 않습니다.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
task_mode="${1:-both}"
learning_role="${2:-teacher}"
if (($# > 0)); then shift; fi
if (($# > 0)); then shift; fi
case "$task_mode" in
  drive) modes=(Drive) ;;
  walk) modes=(Walk) ;;
  both) modes=(Drive Walk) ;;
  *) echo '사용법: bash scripts/legacy/train_stage1_v12.sh [drive|walk|both] teacher [학습 인자...]' >&2; exit 2 ;;
esac
if [[ "$learning_role" != teacher ]]; then
  echo '이번 스크립트는 v12 교사 학습 전용입니다. 학생 학습은 교사 평가 후 별도로 시작합니다.' >&2
  exit 2
fi
for robot_mode in "${modes[@]}"; do
  env -u PYTHONPATH uv run --locked python scripts/train.py \
    --task "Research-S10-Stage1V12-${robot_mode}-Teacher" \
    --viz none --num_envs 4096 --max_iterations 5000 "$@"
done
