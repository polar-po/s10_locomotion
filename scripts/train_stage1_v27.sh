#!/usr/bin/env bash
# Foreground, Walk only. Keep Drive on its V26 checkpoint.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
iterations="${2:-5000}"
if (( $# > 2 )) || [[ "${1:-walk}" != walk || ! "$iterations" =~ ^[1-9][0-9]*$ ]]; then
    echo '사용법  bash scripts/train_stage1_v27.sh walk [반복 횟수]' >&2
    exit 2
fi
mkdir -p logs
exec 9>>logs/s10_stage1_v27.lock
flock -n 9 || { echo 'V27 보행 학습이 이미 실행 중입니다.' >&2; exit 1; }
log=logs/s10_stage1_v27.log
printf '\n[%s] 시작  V27 Walk %s iter\n' "$(date -Is)" "$iterations" | tee -a "$log"
status=0
env -u PYTHONPATH PYTHONUNBUFFERED=1 uv run --locked python -u scripts/train.py \
    --rl_library rsl_rl --task Research-S10-Stage1V27-Walk --viz none --num_envs 4096 \
    --max_iterations "$iterations" --run_name walk_hold_lateral_scratch 2>&1 | tee -a "$log" || status=$?
printf '[%s] 종료  V27 Walk  exit=%s\n' "$(date -Is)" "$status" | tee -a "$log"
exit "$status"
