#!/usr/bin/env bash
# 주행이 정상 종료된 뒤 보행을 독립적인 새 정책으로 시작합니다.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
env -u PYTHONPATH uv run --locked python scripts/train.py --task Research-S10-Stage1-Drive --viz none
env -u PYTHONPATH uv run --locked python scripts/train.py --task Research-S10-Stage1-Walk --viz none
