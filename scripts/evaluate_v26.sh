#!/usr/bin/env bash
# Single GPU, one worker at a time. Run from a terminal after training has exited.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-all}
case "$stage" in all|hold|torque|command|stress|isolate|early|drive_torque|verify) ;; *) echo "Usage: bash scripts/evaluate_v26.sh [all|hold|torque|command|stress|isolate|early|drive_torque|verify]" >&2; exit 2;; esac
root="results/v26_studies_$(date +%Y%m%d_%H%M%S)_$$"
walk="logs/rsl_rl/s10_stage1_walk_v26/2026-12-27_00-14-56_stride_scratch/model_4999.pt"
drive="logs/rsl_rl/s10_stage1_drive_v26/2026-12-26_16-43-47_turn_support_scratch/model_4999.pt"
mkdir -p "$root"
echo "결과 폴더 $root"
evaluate_study() {
    local kind=$1 label=$2 model=$walk
    shift 2
    if [[ "$kind" == Drive ]]; then model=$drive; fi
    env -u PYTHONPATH uv run --locked python -u scripts/evaluate_stop_recovery.py \
        --task "Research-S10-Stage1V26-$kind" --checkpoint "$model" --viz none \
        --repeats 1 --seed 42 --batch-size 16 --compact --output "$root/$label" "$@"
}
if [[ "$stage" == all || "$stage" == hold ]]; then
    evaluate_study Walk hold --v26-trial original window window_after1 --holding-trial baseline obs \
        --terrains flat up8 rough3cm --profiles forward_08_stop7 backward_08_stop7 lateral_left lateral_right
fi
stress_cases=(--terrains flat down8 up15 rough3cm --profiles change_speed change_reverse change_turn change_lateral)
if [[ "$stage" == verify ]]; then
    # Same random draws as the original torque comparison, now starting with empty delay history.
    evaluate_study Walk torque_varied --v26-trial original kd125 kd175 pd200x4 pd400x2 \
        --holding-trial obs --leg-domain varied "${stress_cases[@]}"
    evaluate_study Walk full_yaw --v26-trial window window_full045 --holding-trial baseline obs \
        --terrains flat up8 rough3cm up15 --profiles forward_08_stop7 backward_08_stop7 lateral_left lateral_right change_restart
fi
if [[ "$stage" == all || "$stage" == torque ]]; then
    for domain in nominal varied; do
        evaluate_study Walk "torque_$domain" --v26-trial original kd125 kd175 pd200x4 pd400x2 \
            --holding-trial obs --leg-domain "$domain" "${stress_cases[@]}"
    done
fi
if [[ "$stage" == all || "$stage" == command ]]; then
    for kind in Drive Walk; do
        extra=change_fast
        if [[ "$kind" == Walk ]]; then extra=change_lateral; fi
        evaluate_study "$kind" "command_$kind" --v26-trial step ramp scurve --holding-trial obs \
            --terrains flat rough3cm --profiles change_speed change_reverse change_turn change_yaw \
            change_interrupt change_restart "$extra"
    done
fi
if [[ "$stage" == drive_torque ]]; then
    for domain in nominal varied; do
        evaluate_study Drive "drive_torque_$domain" --v26-trial original kd125 kd175 pd200x4 pd400x2 \
            --holding-trial obs --leg-domain "$domain" --terrains flat down8 up15 rough3cm \
            --profiles change_speed change_reverse change_turn change_fast
    done
fi
if [[ "$stage" == early ]]; then
    walk=${walk%/*}/model_1500.pt
    evaluate_study Walk torque_1500 --v26-trial original kd125 kd175 pd200x4 pd400x2 \
        --holding-trial obs --leg-domain varied "${stress_cases[@]}"
fi
if [[ "$stage" == isolate ]]; then
    for domain in nominal gains delay varied; do
        evaluate_study Walk "isolate_$domain" --v26-trial original --holding-trial obs \
            --leg-domain "$domain" "${stress_cases[@]}"
    done
fi
if [[ "$stage" == stress ]]; then
    evaluate_study Walk stress --v26-trial original window --holding-trial obs --terrains up15 down15 cross_right10 rough3cm \
        --profiles full_push_side full_push_roll change_restart change_yaw --repeats 3
fi
echo "평가 완료 $root"
