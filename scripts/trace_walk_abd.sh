#!/usr/bin/env bash
# One process per condition, sequentially on the same GPU.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

checkpoint=logs/rsl_rl/s10_stage1_walk_v27/2026-12-27_22-52-11_walk_hold_lateral_scratch/model_6999.pt
steps=1200
max_events=96
seed=42
root="results/v27_torque_abd_$(date +%Y%m%d_%H%M%S)_$$"
usage='bash scripts/trace_walk_abd.sh [--steps N] [--max-events N] [--seed N] [--checkpoint PATH] [--output DIR]'
while (( $# )); do
    case "$1" in
        -h|--help) echo "$usage"; exit 0 ;;
        --steps) steps=${2:?} ;;
        --max-events) max_events=${2:?} ;;
        --seed) seed=${2:?} ;;
        --checkpoint) checkpoint=${2:?} ;;
        --output) root=${2:?} ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
    shift 2
done
if [[ ! "$steps" =~ ^[1-9][0-9]*$ || ! "$max_events" =~ ^[1-9][0-9]*$ || ! "$seed" =~ ^[0-9]+$ ]] || (( steps < 6 )); then
    echo "정책 스텝은 6 이상, 저장 개수는 양수, 시드는 0 이상의 정수여야 합니다." >&2
    exit 2
fi
[[ -f "$checkpoint" ]] || { echo "체크포인트를 찾을 수 없습니다. $checkpoint" >&2; exit 1; }
mkdir -p -- "$(dirname -- "$root")"
mkdir -- "$root"
echo "결과 폴더 $root"
python_cmd=(env -u PYTHONPATH uv run --locked python -u)
for condition in A B D; do
    echo "[$(date -Is)] $condition 시작"
    "${python_cmd[@]}" scripts/trace_walk_torque.py --viz none --condition "$condition" \
        --checkpoint "$checkpoint" --steps "$steps" --max-events "$max_events" --seed "$seed" \
        --output "$root/$condition" 2>&1 | tee "$root/$condition.log"
done
"${python_cmd[@]}" -m s10_locomotion.torque_comparison "$root"
