# Stage2 V3 통합 정책과 정지 자세 유지

Task 이름은 `Research-S10-Stage2V3-Unified`다. V1의 주행·보행 모드와 정지 제어를 바탕으로 바퀴를 잡은 뒤에도 다리 12축의 자세 유지를 정책이 학습하게 한다. V1 체크포인트는 기존 Task로 재생한다. 두 버전의 관측 크기는 같지만 상태 표현과 제어 대상이 달라 서로의 체크포인트를 불러오지 않는다.

## 2026-12-30 학습 결과

[본 학습 요약](experiments/s10_stage2_v3_unified/2026-12-30_03-28-59_active_hold_scratch/summary.md)에서 7,000회 실행은 완료됐지만 마지막 500회 리셋 112,737건 중 90,435건이 비정상 종료였다. **V1이 비교 기준이다.** 최종 V3는 실패 분석에 사용한다.

보존된 요약에 V1의 다리 고정 문구가 남아 있고 안정 중 Actor 표본과 기울기 표가 누락됐다. `Stage2/PPO/{Drive,Walk}/stable_actor_rows`와 `Stage2/Stable` 원본을 본다. [실험별 해석과 후속 후보](CODEX_HANDOFF_KO.md)에 근거를 정리했다.

## 무엇을 학습하는가

| 관측 마지막 프레임의 57~59번 채널 | 제어 상태 | 액터에 학습 신호가 있는 축 |
|---|---|---|
| 1 0 0 | 이동, 감속, 회복 | 다리 12축과 바퀴 4축 |
| 0 1 0 | 바퀴 잠금 후 자세 조정 | 다리 12축 |
| 0 0 1 | 안정 유지 또는 Stable Holding | 다리 12축 |

- 0부터 센 채널 순서다. Actor는 71차원 5프레임을 받는다. Drive와 Walk 선택용 2차원 입력은 별도다. 전환은 외부 명령을 따른다. 정지 중 바꾼 모드는 다음 이동 때 반영한다.
- 정지 여부를 원래 유효 명령의 XY 크기 0.05 m/s 미만, yaw 절댓값 0.10 rad/s 미만으로 판정한다. 바퀴 고정과 회복은 기존 상태 기계가 결정한다. 안정 진입과 재조정은 기존 IMU, 관절 상태와 PD 부하 추정값으로 분류한다.
- 안정 진입 후에도 실제 다리 목표는 액터가 계속 갱신한다. 바퀴 잠금 다음 표본부터 다리 목표에 기존 시정수 0.10초 필터를 이어 쓴다. 안정 진입 직전의 이득 축소와 진입 때의 목표 고정은 제거했다. 바퀴는 기존 진입 각도를 유지한다. 바퀴가 풀리거나 환경이 리셋되면 이전 안정 자세의 기준도 지운다.
- 기존 `hold_leg_motion` 항 안에 첫 안정 자세에서의 장기 변화를 억제하는 비용을 포함했다. 연속 바퀴 잠금 중 처음으로 안정 판정을 받은 다리 엔코더 각도를 저장한다. 자세 재조정과 재진입 때에도 그 기준을 유지한다. 안정 판정 기준 자체는 가장 최근 진입 자세를 쓴다.
- 12축 중 최대 편차를 d rad라 하면 x = max(d − 0.03, 0) / 0.05 이다. 추가 비용은 0.5 x² / (1 + x²)이며 기존 가중치 −0.15를 적용하면 절댓값 상한은 시간 적분 전 0.075다. 0.03과 0.05는 기존 안정 창 허용폭과 재조정 각도를 참고했다. 0.5는 첫 실험용 상대 가중치다. 기울기나 접촉 변화로 새 자세가 필요할 때의 부담을 고정 평가로 확인한다.
- 보상 항 개수, 학습 지형과 시나리오 분포, 관측 잡음, 다리 Kd 1.5, 50 Hz 정책, 200 Hz PD와 400 Hz 적분은 V1과 같다. 안정 중 다리의 탐색은 조정 단계의 시간별 축소를 그대로 이어간다. 스크립트로 준비한 초기 구간은 기존처럼 학습에서 제외한다. 나머지는 바퀴 제어권이 없는 구간의 바퀴만 PPO, 미러와 부드러움 손실에서 제외한다.
- 부드러움 손실은 안정 중에도 기존 저속·저각속도·무외란 조건에 따라 다리 축에 적용한다. 첫 미니배치에서 25회마다 가중 부드러움 손실과 PPO 대리 손실의 Actor 기울기 크기와 코사인 유사도를 기록한다. PPO 비율 클리핑은 보조 손실을 직접 제한하지 않는다. 이 값은 두 기울기의 방향을 비교하는 진단치다.

## 속도 명령 비교

V1의 `model_6999.pt`에서 관측 잡음을 켜고 Drive 6개 명령 이력과 4개 지형을 비교했다. 각 조건은 1회씩이다. [원본 요약](../results/stage2_command_20261229_233320/study.md)은 로컬 결과 폴더에 있다. 아래 두 지표는 케이스별 최댓값의 중앙값이다.

| 방식 | 완료 | XY 가속도 m/s² | 정지 변위 m |
|---|---:|---:|---:|
| Step | 24/24 | 7.943 | 0.081 |
| Ramp | 24/24 | 4.145 | 0.214 |
| S-curve | 24/24 | 4.559 | 0.218 |
| 가속만 Ramp | 24/24 | 5.846 | 0.080 |

V3는 가속만 21표본에 걸쳐 선형으로 올린다. 첫 표본에서 마지막 표본까지 0.40초다. 감속과 정지는 즉시 전달한다. 부호가 바뀌면 반대 방향으로 0에서부터 올리므로 제동 입력에는 여전히 단차가 있다. 모드 전환 동안 감속이나 작업 범위 제한이 우선할 때는 해당 축의 가속 시작값을 실제 전달 명령에 맞춘다. 정지 중의 자세 보정 필터와 독립적으로 동작한다.

두 대칭 보간 방식은 짧은 정지까지 지연시켜 정지 구간 수가 52개였고 Step과 가속 전용은 56개였다. 네 방식 모두 52개 구간에서 바퀴와 다리가 고정됐다. 이 결과는 V1의 명령 처리 비교에만 해당한다. V3의 보행이나 장시간 안정 성능은 새 학습 결과로 판정한다. [토크 반전의 기록 기반 실험](torque_replay.md)은 제어기와 분리했다.

## 실행 순서

합성 센서와 CPU에서 상태 전환, 제어 축, PPO 업데이트 및 체크포인트 계약을 확인한다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python -m pytest -q tests/test_stage2_v3*.py tests/test_torque_replay.py
```

GPU에서 짧게 확인하려면 모드 전환 일정을 앞당긴 다음 명령을 쓴다. 본 학습은 별개로 처음부터 실행한다.

```bash
env -u PYTHONPATH uv run --locked python -u scripts/train.py \
  --rl_library rsl_rl --task Research-S10-Stage2V3-Unified \
  --viz none --num_envs 256 --max_iterations 80 --run_name active_hold_smoke \
  'env.mode_schedule=[0,1,2]'
```

본 학습은 4096개 환경에서 기본 5000회다. 반복 수는 `bash scripts/train_stage2_v3.sh 7000`처럼 지정한다.

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/train_stage2_v3.sh
```

별도 터미널에서 `tail -n 80 -F /home/noh/s10/s10_locomotion/logs/s10_stage2_v3.log`로 확인한다. 학습 요약은 `docs/experiments/s10_stage2_v3_unified/<실행명>/summary.md`에 저장한다. 기존 대시보드 호환용 `full_*`와 `leg_releases`는 각각 안정 상태와 자세 재조정 기록이다. `Stage2/PPO/{Drive,Walk}/stable_actor_rows`로 학습된 안정 표본 수를 보고 `Stage2/Stable`에서 다리 각속도, 토크, 목표 변화와 첫 안정 자세 대비 편차를 함께 확인한다.

## 재생 및 고정 평가

아래는 보존된 7,000회 모델을 재생하는 명령이다. 새 5,000회 실행은 해당 폴더의 `model_4999.pt`를 쓴다. M 키로 모드를 전환한다. 파란 구 하나는 바퀴 잠금 후 조정, 파란 구 두 개는 안정 유지다.

```bash
cd /home/noh/s10/s10_locomotion
checkpoint=logs/rsl_rl/s10_stage2_v3_unified/2026-12-30_03-28-59_active_hold_scratch/model_6999.pt
test -f "$checkpoint" && env -u PYTHONPATH uv run --locked python scripts/play.py \
  --keyboard --task Research-S10-Stage2V3-Unified --checkpoint "$checkpoint"
```

아래 명령은 후속 평가 예시다. 두 방향 모드 전환과 별도로 120초 정지, 급반전, 재출발, 외란을 검사한다. V1과 비교할 때는 두 버전의 지형 목록과 명령 이력을 일치시킨다. 각 명령에 `--plan`을 붙이면 체크포인트 없이도 설정을 확인할 수 있다. 이때 `--checkpoint "$checkpoint"`를 뺀다.

```bash
(
  cd /home/noh/s10/s10_locomotion || exit 1
  test -f "$checkpoint" || exit 1
  stamp=$(date +%Y%m%d_%H%M%S)
  v3_evaluate_stop() {
    env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
      --task Research-S10-Stage2V3-Unified --checkpoint "$checkpoint" \
      --terrains flat up8 down15 rough3cm --holding-trial baseline obs \
      --command-shape accel_ramp --compact --repeats 1 --batch-size 8 --seed 42 --viz none "$@"
  }
  for mode in drive walk; do
    v3_evaluate_stop --mode "$mode" --switch-at 4 6 --profiles forward_08_stop7 \
      --output "results/stage2_v3_switch_${mode}_${stamp}" || exit 1
  done
  v3_evaluate_stop --mode drive --profiles initial_stop change_fast restart push_roll \
    --output "results/stage2_v3_stop_${stamp}"
)
```

장기 자세 편차는 연속된 바퀴 잠금 안에서 첫 안정 자세를 기준으로 5·30·60초 및 관측된 최댓값을 본다. 시간이 부족한 구간은 결측으로 남긴다. `ownership_mismatch_steps`는 0이어야 하며 `stable_checked_steps`가 양수인지 확인한다. 명령 반전 지연과 피크는 `command_changes.csv`, 20 Nm를 양쪽에서 넘은 다리 토크 반전은 `torque_events.csv`에서 따로 본다.
