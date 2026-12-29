#!/usr/bin/env bash
# Run the same V28 policy twice in separate processes. Only leg damping changes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

checkpoint=
root="results/v28_torque_$(date +%Y%m%d_%H%M%S)_$$"
steps=1200
max_events=96
seed=42
plan=0
usage='bash scripts/trace_walk_v28.sh --checkpoint PATH [--steps N] [--max-events N] [--seed N] [--output DIR] [--plan]'
while (( $# )); do
    case "$1" in
        -h|--help) echo "$usage"; exit 0 ;;
        --plan) plan=1; shift ;;
        --checkpoint|--output|--steps|--max-events|--seed)
            [[ -n "${2:-}" && "$2" != --* ]] || { echo "$usage" >&2; exit 2; }
            case "$1" in
                --checkpoint) checkpoint=$2 ;;
                --output) root=$2 ;;
                --steps) steps=$2 ;;
                --max-events) max_events=$2 ;;
                --seed) seed=$2 ;;
            esac
            shift 2 ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done
[[ -f "$checkpoint" ]] || { echo "V28 체크포인트를 확인하세요. $usage" >&2; exit 2; }
[[ "$steps" =~ ^[1-9][0-9]*$ && "$steps" -ge 6 && "$max_events" =~ ^[1-9][0-9]*$ && "$seed" =~ ^[0-9]+$ ]] || {
    echo "steps ≥ 6, max-events ≥ 1, seed ≥ 0인 정수를 사용하세요." >&2; exit 2
}

python_cmd=(env -u PYTHONPATH uv run --locked python)
common=(--viz none --task Research-S10-Stage1V28-Walk --checkpoint "$checkpoint"
        --seed "$seed" --steps "$steps" --max-events "$max_events")
if (( ! plan )); then
    mkdir -p -- "$(dirname -- "$root")"
    mkdir -- "$root"
    echo "결과 폴더 $root"
fi
for condition in A STRESS; do
    echo "[$(date -Is)] V28 $condition 시작"
    trace=("${python_cmd[@]}" -u scripts/trace_walk_torque.py --condition "$condition" "${common[@]}")
    if (( plan )); then
        "${trace[@]}" --plan
    else
        "${trace[@]}" --output "$root/$condition" 2>&1 | tee -- "$root/$condition.log"
    fi
done
if (( ! plan )); then
    "${python_cmd[@]}" -m s10_locomotion.torque_comparison "$root" --v28
fi
