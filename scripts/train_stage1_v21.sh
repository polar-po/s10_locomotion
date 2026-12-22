#!/usr/bin/env bash
# Start one fresh V21 Drive run in a detached screen, only when explicitly invoked.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
iterations="${1-5000}"
if (( $# > 1 )) || [[ ! "$iterations" =~ ^[1-9][0-9]*$ ]]; then
    echo '사용법  bash scripts/train_stage1_v21.sh [양의 정수 반복 횟수]' >&2
    exit 2
fi
session=s10_v21_drive
log="$PWD/logs/s10_stage1_drive_v21.log"
for tool in screen uv flock; do
    if ! command -v "$tool" >/dev/null; then
        echo "$tool 명령을 찾을 수 없습니다." >&2
        exit 1
    fi
done
if screen -ls 2>/dev/null | grep -Eq "[[:digit:]]+\\.$session[[:space:]]"; then
    echo "$session 세션이 이미 있습니다." >&2
    exit 1
fi
mkdir -p logs
# Append across invocations so a tail started in advance stays connected.
screen -dmS "$session" bash -c '
    exec >>"$1" 2>&1
    if ! flock -n 1; then
        echo "다른 V21 학습이 이미 이 로그를 사용 중입니다."
        exit 1
    fi
    printf "\n[%s] V21 Drive 시작  %s iter\n" "$(date -Is)" "$2"
    env -u PYTHONPATH PYTHONUNBUFFERED=1 uv run --locked python -u scripts/train.py \
        --rl_library rsl_rl --task Research-S10-Stage1V21-Drive --viz none \
        --num_envs 4096 --max_iterations "$2" --run_name full_holding_scratch
    status=$?
    printf "[%s] V21 Drive 종료  exit=%s\n" "$(date -Is)" "$status"
    exit "$status"
' bash "$log" "$iterations"
printf 'screen 세션 요청 완료  %s\n로그 확인  tail -n 80 -F %q\n' "$session" "$log"
