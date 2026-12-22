# Stage1 V21 Drive

독립 주행 Task는 `Research-S10-Stage1V21-Drive`이며 학습 결과는 `logs/rsl_rl/s10_stage1_drive_v21`에 저장한다. [V20](stage1_v20.md)을 보존한다. 5프레임에 다리 고정 여부를 한 값씩 추가해 Actor 입력이 315개에서 320개로 바뀐다. V21은 처음부터 학습한다. 재개에는 제어 설정과 학습 분포가 일치하는 V21 체크포인트를 사용한다.

## 정지와 재출발

정지 명령 기준은 선속도 명령 크기 0.05 m/s 미만 및 yaw 명령 절댓값 0.10 rad/s 미만이다. 기존 모드 코드 2는 두 Holding 구간을 모두 포함한다. `diagnostic_full_holding`과 재생 UI에서 세부 상태를 구분한다.

| 구간 | 바퀴 | 다리 | Actor 유효 차원 |
|---|---|---|---:|
| Moving / Deceleration | 기존 지연 기준각과 Actor 잔차 | Actor | 16 |
| Wheel Holding | 진입 시점의 고정 기준각 PD | Actor 미세조정 | 12 |
| Full Holding | 같은 기준각 PD | 마지막으로 실제 전달된 목표각 PD | 0 |
| Recovery | 기존 지연 기준각과 Actor 잔차 | Actor | 16 |

- 바퀴 Holding 최초 진입과 재진입은 기존 센서 판정을 사용한다. 4개 기준각을 함께 저장하고 0.15초 동안 P 토크를 보간한다. 게인은 Kp 10, Kd 0.25다. 다리가 고정돼도 바퀴 기준각은 유지한다.
- Wheel Holding 동안만 다리 목표각과 정책 평균 목표각에 시정수 0.10초의 1차 필터를 적용한다. 계수는 `1 − exp(−dt / 0.10)`이다. 첫 표본으로 초기화하고 다리를 풀 때는 이전 필터 이력을 사용하지 않는다. 이전 행동 관측에는 필터와 고정을 반영한다.
- Full Holding 진입 순간 다리 PD가 지연 버퍼를 거쳐 마지막 물리 스텝에서 사용한 목표각을 저장한다. 지연 중인 이전 명령은 고정 중에 모터에 전달되지 않는다. 버퍼에는 고정 목표를 계속 보내고 풀 때는 기존 지연을 따른다. 실제 관절각과 바퀴각도 별도로 저장해 변화량을 감시한다.
- 액터 입력과 제어 판정에는 몸통 선속도, 지면 정답, 접촉력 또는 위치 추정기를 추가하지 않았다. 등속으로 함께 미끄러지면 IMU와 엔코더만으로 감지할 수 없는 경우가 있다. Full Holding은 위치 보장이 아니다.

### 최초 실험용 임계값

[환경 설정](../src/s10_locomotion/tasks/locomotion/config/s10/stage1/env_cfg_v21.py)과 [다리 제어](../src/s10_locomotion/tasks/locomotion/config/s10/stage1/full_holding.py)에 정의한다. 합성 검사와 기존 로그 검토에 기반한 값이며 물리 검증은 남아 있다.

다리 조정 시작 후 최소 1초를 기다린다. 직전 0.50초 동안 양 끝을 포함한 26개 표본으로 다음 조건을 모두 확인한다.

- 다리 최대 속도 0.10 rad/s, IMU XY 각속도 크기 0.05 rad/s, Z 각속도 절댓값 0.03 rad/s 이하, roll과 pitch 절댓값 20도 이하
- 각 관절 엔코더, 평균 목표각, 지연 후 실제 목표각의 개별 변동 폭이 각각 0.010 rad 이하
- 각 바퀴의 각도 변동 폭 0.040 rad 이하
- 판정 순간 평균 목표와 적용 목표 차이 최대 0.010 rad 이하, 좌우 중 더 짧은 앞뒤 바퀴 중심 간격 0.30 m 이상. 간격은 관절 엔코더와 S10 기구학으로 계산한다.

시간이 지나도 조건을 충족하지 않으면 다리 제어권을 유지한다. Full Holding 진입 후 아래 조건 중 하나 이상이 연속 0.10초 관측되면 바퀴를 유지한 채 다리만 다시 조정한다. 재고정에는 새 안정 구간이 필요하다.

- 고정 때보다 roll 또는 pitch가 3도 이상 변화
- 실제 관절각 변화 0.05 rad 이상 또는 바퀴각 변화 0.15 rad 이상
- 몸통 각속도 크기 0.20 rad/s 이상 또는 앞뒤 최소 간격 0.28 m 미만

이동 명령과 원래의 Recovery 조건을 먼저 처리한다. 기울기 30도 초과, 몸통 각속도 0.50 rad/s 초과 0.04초, 원래 바퀴 기준각으로부터 편차 0.50 rad 초과 0.06초가 각각 Recovery 사유다. 다리 고정 시점의 감시용 값으로 이 기준을 덮어쓰지 않는다.

## 학습 설계

- 기존 20초 에피소드와 주행 전용 40%, 주행 후 정지 30%, 초기 자연 정지 5%, 준비 후 유지 10%, 외란 12%, 외란 후 재출발 3%를 유지한다. 준비 구간이 끝나면 바퀴 Holding부터 시작한다. 다리는 공통 조건으로만 고정한다.
- 외란 배정 중 절반은 기존 바퀴 Holding 0.90초 이후에 적용한다. 나머지는 Full Holding 0.40초 유지까지 기다린다. 고정이 지연되면 바퀴 Holding 3.50초 이후 외란 기회를 준다. 관측 시간이 남아 있는 경우에만 적용한다. 실제 고정 여부와 외란 횟수를 기록한다.
- Wheel Holding 중 다리 탐색 표준편차 배율을 0.15~0.50초에 걸쳐 0.25에서 0.05로 줄인다. PPO는 필터 전 행동과 실제 샘플링 배율을 저장한다. 바퀴를 잡은 구간은 바퀴 출력을 마스킹한다.
- [PPO 업데이트](../src/s10_locomotion/holding_ppo.py)는 Full Holding의 보상을 GAE와 Critic에 포함한다. Actor의 손실, 미러 손실, 표준편차, 정규화와 adaptive KL에는 제어권이 있는 표본만 사용한다. Actor 표본이 없는 경우 Critic만 갱신한다. 스폰 직후 스크립트 준비 구간은 양쪽에서 제외한다.
- 주행 속도 추종 보상은 유지한다. 정지 명령 후 감속 중에는 기존 자세 비용을 사용한다. 바퀴만 잡았을 때 기본 자세 가중치 0.35, 다리까지 고정하면 0, Recovery에서는 0.20을 적용한다.
- 바퀴 고정 0.20초 후부터 0.80초간 수평 이동 비용과 다리 속도 비용을 점차 키운다. 각각 `−0.35 v²/(v²+0.03²)`, `−0.15 u²/(u²+0.10²)`이다. v는 시뮬레이터 세계 수평 속력, u는 12개 관절 속도의 RMS다. Full Holding에서도 결과에 반영한다. 진입 보너스와 Recovery 진입 벌점은 없다.
- [회전 형상 비용](../src/s10_locomotion/tasks/locomotion/config/s10/stage1/rewards_v21.py)은 좌우 중 짧은 쪽이 36 cm 미만이면 시작되고 30 cm 미만에서 추가 비용이 발생한다. 앞축 또는 뒤축의 좌우 어긋남 8 cm 초과도 반영한다. 전체 가중치는 −0.60, 네 바퀴 지지 유도는 −0.15다. 형상 비용은 감속과 두 Holding 상태에서도 유지하고 Recovery에서는 끈다.

## 학습 전 인계 검사

물리 시뮬레이션에서 V21의 제어기와 고정 판정을 그대로 사용한다. 체크포인트 없이 미리 정한 행동을 넣는다. 실제 정책의 균형 유지와 외란 복구 성능은 학습 후에 평가한다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --holding-check --viz none \
  --output "results/v21_holding_check_$(date +%Y%m%d_%H%M%S)"
```

기본은 8개 지형 × 4개 동작 이력으로 총 32조건이다. 한 번에 8조건씩 실행한다. 각 조건은 15초이며 최초 리셋이나 지형 이탈 이후를 제외한다. `--terrains flat`을 추가하면 평지 4조건만 검사한다. `--plan`으로 물리를 시작하기 전에 배치를 확인할 수 있다.

평지, 종경사 ±8°와 ±15°, 횡경사 좌우 10°, 높이 3cm 요철에서 같은 초기값으로 비교한다. 계측 기준은 기본 물성, 배터리 중간값, 관측 잡음과 액추에이터 목표 전달 지연 0이다. 바퀴의 기준각 측정 지연은 유지한다.

| 이력 | 입력 |
|---|---|
| steady | 정지 명령과 기본 관절 목표를 유지한다. |
| adjust | Wheel Holding 중 네 HipY의 목표를 0.5초에 걸쳐 최대 0.010 rad 조정한다. Full Holding에서 입력을 0으로 되돌려 고정 목표가 유지되는지 검사한다. |
| restart | adjust와 같은 다리 조정 중 7초부터 9초까지 전진 명령을 보내고 다시 정지한다. 전진 시 바퀴 잔차는 −0.20으로 정했다. 실제 속도는 명령 0.3 m/s와 다를 수 있다. |
| push_roll | adjust와 같은 동작에서 5초에서 8초 사이에 Full Holding이 연속 0.5초 이상 유지되면 몸통 roll 각속도에 0.7 rad/s를 한 번 더한다. 미진입 시 외란을 건너뛴다. |

먼저 `report.md`의 **V21 학습 전 인계 검사**와 **미세조정 중 부하** 표를 본다. 실제 적용된 토크는 200Hz로 기록한다.

- 고정 상태와 모터 제어권이 일치하면 불일치 수가 0이다. 비유한 값은 없어야 한다. 바퀴 기준각이 연속 고정 중 바뀌거나 저장한 다리 목표와 실제 PD 적용 목표가 달라지면 구현을 확인한다. 고정 중 실제 관절각은 하중에 따라 달라질 수 있다.
- steady와 adjust의 최초 바퀴 고정 1초간 다리와 바퀴의 토크 RMS, 바퀴 오차를 비교한다. 전체 고정 진입 직후 20ms 동안 물리 스텝 간 최대 토크 변화량도 본다. 허용 토크 변화량은 이 실험 결과로 검토한다.
- 외란 결과는 고정 유지(maintained), 풀린 뒤 재고정(returned), 풀린 뒤 재고정 미관측(released), 관측 불충분(incomplete)을 구분한다. 종료 상태와 미실시 여부도 함께 본다.
- 재출발 첫 물리 스텝의 토크 변화량은 `overview.csv`의 `restart_leg_step_nm`, `restart_wheel_step_nm`에 남는다. 고정 및 재출발 시점은 각 배치의 `trace.npz`와 `physics.npz`에서 확인한다. 미관측 수치는 빈칸으로 둔다.

## 실행

프로젝트 루트에서 직접 시작한다. 아래 두 학습 방법 중 하나만 선택한다. 기본값은 4096 환경과 5000회다.

```bash
env -u PYTHONPATH uv run --locked python scripts/train.py \
  --rl_library rsl_rl --task Research-S10-Stage1V21-Drive --viz none \
  --num_envs 4096 --max_iterations 5000 --run_name full_holding_scratch
```

백그라운드에서 진행할 때는 다음을 사용한다.

```bash
bash scripts/train_stage1_v21.sh
tail -n 80 -F logs/s10_stage1_drive_v21.log
```

학습 중에는 `V21/Events/full_entries`, `full_seconds`, `leg_releases`를 본다. 종료 후 `docs/experiments/s10_stage1_drive_v21/<run>/summary.md`에 500회 단위 표본 수, 진입과 해제, 다리 고정 대기 원인, 지지면별 이동·토크·접촉점 속도가 남는다. 진입이 적으면 판정 가능 시간과 실패 원인을 함께 확인한다. 고정 후 토크 상승, 경사 아래 변위, 반복 해제, 외란 후 복귀와 재출발도 확인한다.

학습 후 확인할 체크포인트를 지정한다. 아래 예시는 마지막까지 완료한 첫 학습을 가정한다.

```bash
ckpt="logs/rsl_rl/s10_stage1_drive_v21/<run>/model_4999.pt"
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard \
  --task Research-S10-Stage1V21-Drive --checkpoint "$ckpt"
```

V21 키보드 Play의 기본 명령 크기와 한계는 전후진 1.5 m/s, 회전 1.0 rad/s다. 키에서 손을 떼거나 X를 누르면 정지한다. 기본 지도는 4m 타일 5행 × 5열이다. 평지, 요철, 파도, 오르막, 내리막을 한 열씩 배치하고 각 열에 난도 0%, 25%, 50%, 75%, 100%를 둔다. 외곽을 제외한 크기는 20m × 20m다.

Newton 뷰어의 S10 Keyboard Control 창에서 **Body + legs**로 몸통과 다리 색을 바꾼다. **Reset color**는 Play의 기본 청회색으로 되돌린다. 바퀴와 원본 USD는 유지한다. 몸통 중심보다 월드 Z 방향으로 25cm 위에 반지름 4cm의 표시용 구가 따라다닌다. 파랑은 Moving, 노랑은 Deceleration, 주황은 Wheel Holding, 초록은 Full Holding, 빨강은 Recovery다. `--no-speed-ui`로 패널을 꺼도 상태 구는 유지된다.

기본 120초 정지와 회전 후 정지, 재출발, 외란을 함께 평가하는 명령이다. 600초 정지는 별도 선택 항목이며 기존 표준 평가에는 추가하지 않았다.

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --task Research-S10-Stage1V21-Drive --checkpoint "$ckpt" \
  --terrains flat down8 down15 up15 cross_left10 cross_right10 rough3cm \
  --profiles initial_stop restart turn_left turn_right combined_left combined_right push_roll push_side \
  --repeats 1 --batch-size 8 --physics-trace --viz none \
  --output "results/v21_stop_$(date +%Y%m%d_%H%M%S)"

env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --task Research-S10-Stage1V21-Drive --checkpoint "$ckpt" \
  --terrains flat up15 down15 rough3cm --profiles initial_stop_600 \
  --repeats 1 --batch-size 2 --viz none \
  --output "results/v21_long_$(date +%Y%m%d_%H%M%S)"
```

`holding_intervals.csv`는 기존 전체 Holding, `wheelholding_intervals.csv`와 `fullholding_intervals.csv`는 각 세부 구간이다. 관측된 구간만 파일이 생성된다. `latch_error_peak_rad`는 고정 중 저장 목표와 실제 PD 적용 목표의 최대 차이다. 미끄러짐은 근사 접촉점 속도이며 실제 접촉면을 직접 측정한 값은 아니다.
