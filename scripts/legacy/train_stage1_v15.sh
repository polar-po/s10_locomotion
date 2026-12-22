#!/usr/bin/env bash
# v15 직접 PPO. 학습 실행은 사용자가 명시적으로 수행합니다.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
task_mode="${1:-both}"
if (($# > 0)); then shift; fi
case "$task_mode" in
  drive) modes=(Drive) ;;
  walk) modes=(Walk) ;;
  both) modes=(Drive Walk) ;;
  *) echo '사용법: bash scripts/legacy/train_stage1_v15.sh [drive|walk|both] [학습 인자...]' >&2; exit 2 ;;
esac
if [[ "${1:-}" == teacher || "${1:-}" == student ]]; then
  echo 'v15는 직접 PPO입니다. teacher/student 인자를 제거하세요.' >&2
  exit 2
fi
for robot_mode in "${modes[@]}"; do
  env -u PYTHONPATH uv run --locked python scripts/train.py \
    --task "Research-S10-Stage1V15-${robot_mode}" \
    --viz none --num_envs 4096 --max_iterations 5000 "$@"
done
