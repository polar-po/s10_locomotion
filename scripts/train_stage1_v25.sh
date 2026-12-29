#!/usr/bin/env bash
# Explicit foreground jobs. Never start the following stage after an error.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mode="${1:-}"
iterations="${2:-5000}"
if (( $# > 2 )) || [[ ! "$iterations" =~ ^[1-9][0-9]*$ || ! "$mode" =~ ^(compare|ground|drive|walk|both|all)$ ]] || { [[ "$mode" == compare ]] && (( $# != 1 )); }; then
    echo '사용법  bash scripts/train_stage1_v25.sh compare | ground | drive | walk | both | all [반복 횟수]' >&2
    exit 2
fi
mkdir -p logs
exec 9>>logs/s10_stage1_v25.lock
flock -n 9 || { echo 'V25 실행기가 이미 동작 중입니다.' >&2; exit 1; }
stamp="$(date +%Y%m%d_%H%M%S)_$$"
log=logs/s10_stage1_v25.log
source_dir=logs/rsl_rl/s10_stage1_drive_v24/2026-12-23_23-27-11_smooth_stop_scratch
ground_out="results/ground_v25_${stamp}"
runtime=(env -u PYTHONPATH PYTHONUNBUFFERED=1 uv run --locked python -u)

run_stage() {
    local title="$1" status=0
    shift
    printf '\n[%s] 시작  %s\n' "$(date -Is)" "$title" | tee -a "$log"
    "$@" 2>&1 | tee -a "$log" || status=$?
    printf '[%s] 종료  %s  exit=%s\n' "$(date -Is)" "$title" "$status" | tee -a "$log"
    return "$status"
}

compare_v24() {
    local model
    local common=(scripts/evaluate_stop_recovery.py --task Research-S10-Stage1V24-Drive
        --viz none --terrains flat up8 cross_right10 rough3cm --repeats 1 --batch-size 8 --seed 42)
    for model in 5000 7999; do
        run_stage "V24 회전 $model" "${runtime[@]}" "${common[@]}" \
            --checkpoint "$source_dir/model_${model}.pt" --holding-trial obs \
            --profiles turn_left turn_right combined_left combined_right fast_left fast_right \
            --output "results/v24_turn_${model}_${stamp}"
    done
    run_stage 'V24 정지 관측 비교' "${runtime[@]}" "${common[@]}" \
        --checkpoint "$source_dir/model_7999.pt" --holding-trial obs obs_gyro obs_velocity obs_rate20 obs_rate40 \
        --profiles forward_08_stop7 restart push_side --output "results/v24_rates_${stamp}"
}

ground_study() {
    local common=(env -u PYTHONPATH OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 uv run --locked python -u
        scripts/train_ground_online.py --viz none --num-envs 512 --task Research-S10-Stage1V24-Drive
        --checkpoint "$source_dir/model_7999.pt")
    local benchmark=()
    if [[ -f results/ground_v23_01/ready.json ]]; then
        benchmark+=(--benchmark results/ground_v23_01)
        if [[ -f results/ground_compare_20261223_232715/E.pt ]]; then
            benchmark+=(--reference results/ground_compare_20261223_232715)
        fi
    fi
    run_stage "독립 지면 추정기 $iterations iter" "${common[@]}" --iterations "$iterations" --expanded \
        "${benchmark[@]}" --output "$ground_out"
    run_stage '지면 추정기 재평가' "${common[@]}" --evaluate-from "$ground_out" \
        --seed 7124 --output "${ground_out}_fresh"
    run_stage '지면 추정기 수직 계단 평가' "${common[@]}" --evaluate-from "$ground_out" \
        --seed 7124 --stairs --output "${ground_out}_stairs"
}

train_policy() {
    run_stage "V25 $1 $iterations iter" "${runtime[@]}" scripts/train.py --rl_library rsl_rl \
        --task "Research-S10-Stage1V25-$1" --viz none --num_envs 4096 \
        --max_iterations "$iterations" --run_name "$2"
}

case "$mode" in
    compare) compare_v24 ;;
    ground|all) ground_study ;;
esac
case "$mode" in
    drive|both|all) train_policy Drive turn_shape_scratch ;;
esac
case "$mode" in
    walk|both|all) train_policy Walk trot_hold_scratch ;;
esac
