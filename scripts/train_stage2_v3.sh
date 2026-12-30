#!/usr/bin/env bash
# Foreground only. Do not share the Stage1 lock, log or checkpoint directories.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
iterations="${1:-5000}"
if (( $# > 1 )) || [[ ! "$iterations" =~ ^[1-9][0-9]*$ ]]; then
    echo '사용법  bash scripts/train_stage2_v3.sh [반복 횟수]' >&2
    exit 2
fi
mkdir -p logs
exec 9>>logs/s10_stage2_v3.lock
flock -n 9 || { echo 'Stage2 V3 학습이 이미 실행 중입니다.' >&2; exit 1; }
log=logs/s10_stage2_v3.log
printf '\n[%s] 시작  Stage2 V3 Unified %s iter\n' "$(date -Is)" "$iterations" | tee -a "$log"
status=0
env -u PYTHONPATH PYTHONUNBUFFERED=1 uv run --locked python -u scripts/train.py \
    --rl_library rsl_rl --task Research-S10-Stage2V3-Unified --viz none --num_envs 4096 \
    --max_iterations "$iterations" --run_name active_hold_scratch 2>&1 | tee -a "$log" || status=$?
printf '[%s] 종료  Stage2 V3 Unified  exit=%s\n' "$(date -Is)" "$status" | tee -a "$log"
exit "$status"
