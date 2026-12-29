#!/usr/bin/env bash
# Foreground only. Preserve the original Walk + ground queue for "all".
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mode="${1:-}"
iterations="${2:-5000}"
if (( $# > 2 )) || [[ ! "$iterations" =~ ^[1-9][0-9]*$ || ! "$mode" =~ ^(walk|walk_window|walk_lateral|drive|drive_relaxed|both|ground|all)$ ]]; then
    echo '사용법  bash scripts/train_stage1_v26.sh walk | walk_window | walk_lateral | drive | drive_relaxed | both | ground | all [반복 횟수]' >&2
    exit 2
fi
mkdir -p logs
exec 9>>logs/s10_stage1_v26.lock
flock -n 9 || { echo 'V26 실행기가 이미 동작 중입니다.' >&2; exit 1; }
log=logs/s10_stage1_v26.log
runtime=(env -u PYTHONPATH PYTHONUNBUFFERED=1 uv run --locked python -u)

run_stage() {
    local title="$1" status=0
    shift
    printf '\n[%s] 시작  %s\n' "$(date -Is)" "$title" | tee -a "$log"
    "$@" 2>&1 | tee -a "$log" || status=$?
    printf '[%s] 종료  %s  exit=%s\n' "$(date -Is)" "$title" "$status" | tee -a "$log"
    return "$status"
}

train_policy() {
    run_stage "V26 $1 $2 $iterations iter" "${runtime[@]}" scripts/train.py --rl_library rsl_rl \
        --task "Research-S10-Stage1V26-$1" --viz none --num_envs 4096 \
        --max_iterations "$iterations" --run_name "$2" "${@:3}"
}

ground_study() {
    local root="results/ground_v26_$(date +%Y%m%d_%H%M%S)_$$"
    local base=logs/rsl_rl/s10_stage1_drive_v24/2026-12-23_23-27-11_smooth_stop_scratch/model_7999.pt
    local common=(env -u PYTHONPATH OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 uv run --locked python -u
        scripts/train_ground_online.py --viz none --num-envs 512)
    local fixed=(--task Research-S10-Stage1V24-Drive --checkpoint "$base")
    local held=(--evaluate-from "$root" --seed 7124)
    run_stage "독립 지면 G/I/J $iterations iter" "${common[@]}" "${fixed[@]}" --iterations "$iterations" \
        --local --output "$root"
    run_stage '새 시드' "${common[@]}" "${fixed[@]}" "${held[@]}" --output "${root}_fresh"
    run_stage '수직 단차' "${common[@]}" "${fixed[@]}" "${held[@]}" --stairs --output "${root}_stairs"
    run_stage 'V25 주행 정책 교체' "${common[@]}" "${held[@]}" --task Research-S10-Stage1V25-Drive \
        --checkpoint logs/rsl_rl/s10_stage1_drive_v25/2026-12-25_01-50-49_turn_shape_scratch/model_4999.pt \
        --output "${root}_drive"
    run_stage 'V25 보행 정책 교체' "${common[@]}" "${held[@]}" --task Research-S10-Stage1V25-Walk \
        --checkpoint logs/rsl_rl/s10_stage1_walk_v25/2026-12-25_09-28-00_trot_hold_scratch/model_4999.pt \
        --output "${root}_walk"
}

case "$mode" in
    drive|both) train_policy Drive turn_support_scratch ;;
    drive_relaxed) train_policy Drive turn_support_relaxed env.rewards.turn_geometry.params.forward_relief_m=0.01 ;;
esac
case "$mode" in
    walk|both|all) train_policy Walk stride_scratch ;;
    walk_window) train_policy Walk window_scratch env.walk_entry_window=true ;;
    walk_lateral) train_policy Walk lateral_scratch env.rewards.track_lin_vel_xy_exp.params.lateral_error_scale=1.8 ;;
esac
case "$mode" in
    ground|all) ground_study ;;
esac
