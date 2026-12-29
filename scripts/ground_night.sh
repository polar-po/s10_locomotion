#!/usr/bin/env bash
# User-invoked. Only the explicit "night" mode schedules a fresh V24 PPO run.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mode=${1:-help}
data=results/ground_v23_01
traces=results/v23_comprehensive_20261223_174253
runner=(env -u PYTHONPATH uv run --locked python -u scripts/ground_study.py)
case "$mode" in
    prepare|cpu|night) ;;
    *) printf '사용법  bash scripts/ground_night.sh prepare|cpu|night\n'; exit 2 ;;
esac
mkdir -p logs
exec 9>logs/ground_study.lock
if ! flock -n 9; then
    echo '이미 지면 추정 작업을 진행 중입니다.'
    exit 1
fi
exec > >(tee -a logs/ground_study.log) 2>&1
printf '\n[%s] ground study %s\n' "$(date -Is)" "$mode"
trap 'printf "[%s] ground study exit=%s\n" "$(date -Is)" "$?"' EXIT
if [[ "$mode" == night ]]; then
    command -v screen >/dev/null
    if screen -ls 2>/dev/null | grep -Eq '[[:digit:]]+\.s10_v24_drive[[:space:]]'; then
        echo '이미 V24 학습 세션이 있습니다.'
        exit 1
    fi
fi
if [[ "$mode" != cpu ]]; then
    "${runner[@]}" filter "$traces"
    "${runner[@]}" collect --output "$data"
    if [[ "$mode" == prepare ]]; then
        exit 0
    fi
fi
if [[ ! -s "$data/ready.json" ]]; then
    echo '수집 미완료. prepare를 먼저 진행하세요.'
    exit 1
fi
if [[ "$mode" == night ]]; then
    # Do not leak the collector lock to the GPU screen session.
    bash scripts/train_stage1_v24.sh 5000 9>&-
fi
out="results/ground_compare_$(date +%Y%m%d_%H%M%S)"
echo "CPU 학습 결과  $out"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 \
    "${runner[@]}" train "$data" --threads 3 --output "$out"
