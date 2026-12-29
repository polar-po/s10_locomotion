#!/usr/bin/env bash
# Reuse A and D. Run the two single-gain conditions in separate processes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

baseline=results/v27_torque_abd_20261228_161236_40619
root="results/v27_torque_gains_$(date +%Y%m%d_%H%M%S)_$$"
plan=0
usage='bash scripts/trace_walk_gains.sh [--baseline DIR] [--output DIR] [--plan]'
while (( $# )); do
    case "$1" in
        -h|--help) echo "$usage"; exit 0 ;;
        --plan) plan=1; shift ;;
        --baseline|--output)
            [[ -n "${2:-}" && "$2" != --* ]] || { echo "$usage" >&2; exit 2; }
            if [[ "$1" == --baseline ]]; then baseline=$2; else root=$2; fi
            shift 2 ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
done

python_cmd=(env -u PYTHONPATH uv run --locked python)
"${python_cmd[@]}" -m s10_locomotion.torque_comparison "$baseline" --check-gains-baseline
settings=$(python3 -I - "$baseline/A/summary.json" <<'PY'
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
checkpoint = data["checkpoint"]
if "\n" in checkpoint or not Path(checkpoint).is_file():
    sys.exit(f"체크포인트 경로를 확인하세요. {checkpoint!r}")
print(checkpoint)
for key, minimum in (("seed", 0), ("policy_steps", 6), ("max_events", 1)):
    if type(data[key]) is not int or data[key] < minimum:
        sys.exit(f"A의 {key} 값을 확인하세요.")
    print(data[key])
PY
)
mapfile -t cfg <<< "$settings"
common=(--viz none --checkpoint "${cfg[0]}" --seed "${cfg[1]}" --steps "${cfg[2]}" --max-events "${cfg[3]}")
if (( ! plan )); then
    mkdir -p -- "$(dirname -- "$root")"
    mkdir -- "$root"
    echo "결과 폴더 $root"
fi
for condition in KD KP; do
    echo "[$(date -Is)] $condition 시작"
    trace=("${python_cmd[@]}" -u scripts/trace_walk_torque.py --condition "$condition" "${common[@]}")
    if (( plan )); then
        "${trace[@]}" --plan
    else
        "${trace[@]}" --output "$root/$condition" 2>&1 | tee -- "$root/$condition.log"
    fi
done
if (( ! plan )); then
    "${python_cmd[@]}" -m s10_locomotion.torque_comparison "$root" --baseline "$baseline"
fi
