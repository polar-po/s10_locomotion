#!/usr/bin/env bash
# Independent V17 Drive/Walk PPO. No training runs until this script is invoked.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
task_mode="${1:-both}"
if (($# > 0)); then shift; fi
case "$task_mode" in
  drive) modes=(Drive) ;;
  walk) modes=(Walk) ;;
  both) modes=(Drive Walk) ;;
  *) echo '사용법: bash scripts/train_stage1_v17.sh [drive|walk|both] [학습 인자...]' >&2; exit 2 ;;
esac
for robot_mode in "${modes[@]}"; do
  env -u PYTHONPATH uv run --locked python scripts/train.py \
    --task "Research-S10-Stage1V17-${robot_mode}" \
    --viz none --num_envs 4096 --max_iterations 5000 "$@"
done
