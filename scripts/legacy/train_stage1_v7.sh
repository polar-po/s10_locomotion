#!/usr/bin/env bash
# 학습을 실행하는 명령입니다. 기존 v5/v6 결과는 덮어쓰지 않습니다.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
task_mode="${1:-both}"
variant="${2:-estimated}"
if (($# > 0)); then shift; fi
if (($# > 0)); then shift; fi
case "$task_mode" in
  drive) modes=(Drive) ;;
  walk) modes=(Walk) ;;
  both) modes=(Drive Walk) ;;
  *) echo '사용법: bash scripts/legacy/train_stage1_v7.sh [drive|walk|both] [estimated|oracle] [학습 CLI 인자...]' >&2; exit 2 ;;
esac
case "$variant" in
  estimated) task_suffix='' ;;
  oracle) task_suffix='-Oracle' ;;
  *) echo 'variant는 estimated 또는 oracle이어야 합니다.' >&2; exit 2 ;;
esac
for robot_mode in "${modes[@]}"; do
  env -u PYTHONPATH uv run --locked python scripts/train.py \
    --task "Research-S10-Stage1V7-${robot_mode}${task_suffix}" \
    --viz none --num_envs 4096 --max_iterations 5000 "$@"
done
