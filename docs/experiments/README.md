# 공유용 학습 기록

S10 학습이 정상 종료되면 `docs/experiments/<실험명>/<실행명>/`에 보고서를 자동 저장합니다.
중단·오류 종료도 가능한 범위에서 저장하고 상태를 구분합니다. 보고서 생성 오류는 경고로 표시하며
학습 예외와 원본 기록을 보존합니다. 강제 종료·전원 차단 시에는 자동 저장되지 않을 수 있습니다.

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

기존 로그를 수동으로 내보내려면 다음 명령을 사용합니다. 기존 보고서는 덮어쓰지 않으며,
다른 위치가 필요하면 `--output <새 폴더>`를 지정합니다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH .venv/bin/python scripts/export_training_report.py logs/rsl_rl/<실험명>/<실행명>
```

이 폴더는 일반 Git 추적 대상입니다. 아래 명령으로 소스와 보고서를 함께 올립니다.
학습 종료 시 자동 commit·push는 하지 않습니다.

```bash
git add .
git diff --cached --stat
git commit -m "Save training reports and source changes"
git push
```

원본 TensorBoard 이벤트·체크포인트·조작 CSV·영상은 기존 `.gitignore`에 따라 제외됩니다.
대화에 결과를 전달할 때는 `summary.md`와 `learning_curve.png`를 먼저 보고,
수치 검토에는 JSON·CSV, 설계 검토에는 실행 설정과 해당 버전 설계 문서를 함께 사용합니다.

## 완료된 v10 교사

- [주행](s10_stage1_drive_v10_teacher/2026-12-10_23-08-36/summary.md)
- [보행](s10_stage1_walk_v10_teacher/2026-12-11_05-37-59/summary.md)
- [v10 설계](../stage1_v10.md)
