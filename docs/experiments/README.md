# 공유용 학습 기록

S10 학습이 정상 종료되면 `docs/experiments/<실험명>/<실행명>/`에 보고서를 자동 저장합니다.
중단·오류 종료도 가능한 범위에서 저장하고 상태를 구분합니다. 보고서 생성 오류는 경고로 표시하며
학습 예외와 원본 기록을 보존합니다. 강제 종료·전원 차단 시에는 자동 저장되지 않을 수 있습니다.

## Stage2 자료 위치

[통합 V1](s10_stage2_v1_unified/2026-12-29_01-17-03_unified_scratch/summary.md)과 [통합 V3](s10_stage2_v3_unified/2026-12-30_03-28-59_active_hold_scratch/summary.md)의 Git 보고서는 각각 `summary.md` 한 파일이다. 설정 원본은 `logs/rsl_rl/<실험명>/<실행명>/params/`, TensorBoard와 체크포인트는 그 상위 실행 폴더에 있다. 직접 조작과 고정 평가 자료는 `results/`에 별도로 보관한다.

V3의 이전 보고서에서 다리 고정 여부와 Actor 표본 열을 해석할 때 [인수인계](../CODEX_HANDOFF_KO.md)의 표시 오류를 먼저 확인한다. 자동 보고서 생성 시점의 기록은 보존한다.

## 버전별로 생성되는 항목

아래 파일 중 부가 산출물은 `experiment_reports.py`의 `coverage is None` 경로에서만 생성된다.

| 파일 | 내용 |
|---|---|
| `summary.md` | 주요 결과, 커리큘럼, 집계 기준과 출처 |
| `final_metrics.json` | 모든 scalar의 최종 실제 기록과 마지막 500 iteration 평균·표본 수 |
| `learning_curve.csv` | 50 iteration 단위 추이. 커리큘럼은 구간 마지막 값, 나머지는 기록 표본 평균 |
| `learning_curve.png` | 보상, 추종, 정지·보행, 에피소드 길이, 속도 오차의 추이 |
| `env.yaml`, `agent.yaml` | 해당 실행이 저장한 실제 설정 원본 |
| `metadata.json` | Task, seed, 완료 근거, 설정 해시, 소스 출처, 집계 방식 |

누락 값은 0으로 채우지 않습니다. 평균은 기록된 scalar 표본의 평균이며 에피소드 수로 가중하지 않습니다.
최종 기록 iteration이 항목마다 다를 수 있습니다. 학습 통계와 고정 조건 평가는 구분합니다.
보고서 생성은 시뮬레이션이나 정책 평가를 실행하지 않습니다.

새 학습부터 실행 시작 시점의 commit, 수정 상태, 소스 해시, 패키지 버전을 기록합니다.
과거 실행에 이 기록이 없으면 학습 시점 출처는 미기록으로 표시합니다.
보고서 생성기의 소스 출처는 별도로 저장하며 학습 소스 출처로 대신 쓰지 않습니다.
설정 YAML에는 Python 태그가 있어 내용을 확인할 때 객체를 실행하는 YAML loader를 사용하지 마세요.

기존 보고서를 보존하면서 V1 로그를 별도 경로에 내보내는 예시다. 다른 실행은 `run`을 바꾼다. 원본 로그와 가상환경을 복원한 뒤에 사용한다.

```bash
cd "$HOME/s10/s10_locomotion" &&
run="logs/rsl_rl/s10_stage2_v1_unified/2026-12-29_01-17-03_unified_scratch" &&
env -u PYTHONPATH uv run --locked python scripts/export_training_report.py "$run" \
  --output "results/report_$(basename "$run")_$(date +%Y%m%d_%H%M%S)"
```

이 폴더의 공유할 보고서만 명시적으로 Git에 추가한다. 작업 폴더에 미추적 실험 압축본도 있으므로 일괄 추가하지 않는다. 원본과 대조할 때 실험명과 실행 폴더까지 일치시킨다.

## 완료된 v10 교사

- [주행](s10_stage1_drive_v10_teacher/2026-12-10_23-08-36/summary.md)
- [보행](s10_stage1_walk_v10_teacher/2026-12-11_05-37-59/summary.md)
- [v10 설계](../stage1_v10.md)
