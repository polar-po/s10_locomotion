# Stage1 V22 Drive

Task는 `Research-S10-Stage1V22-Drive`다. [V21](stage1_v21.md)의 정책과 체크포인트는 별도로 보존한다. V22는 새로 학습하며 재개에는 같은 버전과 학습 설정의 체크포인트가 필요하다. 아래 수치는 첫 비교에 쓸 설정이다. V22의 물리 성능은 아직 확인하지 않았다.

## 변경 범위

- 직진·후진 추종, 지형과 명령 범위, 기본 자세, PD 게인, 바퀴 기준각, 정지·회복·다리 고정 판정, 20초 에피소드, 5프레임 320차원 Actor, 직접 PPO, 대칭 손실 계수 0.01을 유지한다. 지면 정답이나 몸통 선속도는 Actor와 모드 판정 입력에 추가하지 않는다.
- 주행만 40%, 주행 후 정지 30%, 초기 정지 5%, 준비 후 정지 유지 10%, 외란 후 정지 12%, 외란과 재출발 3%를 목표로 샘플링한다. 각 비율은 에피소드 추출 확률이다. 실제 관측 시간 비율은 정지 도달 시점과 조기 종료에 따라 달라진다.
- 바퀴만 고정한 동안 다리 12축은 Actor가 조정한다. 전체 고정 시 마지막으로 전달된 다리 PD 목표각과 기존 바퀴 기준각을 유지한다. 전체 고정 구간의 보상은 Critic과 GAE에 반영된다. 해당 구간에는 Actor가 선택할 유효 행동이 없다.

## 다리 고정 해제

[FullHolding과 HoldingLegAction](../src/s10_locomotion/tasks/locomotion/config/s10/stage1/full_holding.py)은 다리만 풀리는 순간을 구분한다. 기존 해제 기준을 유지하고 **첫 다리 명령**을 바꾼다.

1. 고정할 때 측정한 관절각에서 어느 한 다리 축의 변화량이 0.05 rad 이상인 상태가 0.10초 이어져야 한다. 이 시간 내내 기존 정숙 조건을 만족하고, 기울기 변화·바퀴 변위·각속도·전후 간격에 의한 해제 조건은 모두 꺼져 있어야 완만하게 넘긴다.
2. 이때 마지막 고정 목표에서 새 목표 쪽으로 기존 필터를 즉시 적용한다. 시정수 0.10초, 제어 주기 0.02초이므로 첫 명령에 차이의 약 18.1%를 반영한다. 정책 평균 목표에도 같은 처리를 한다. 바퀴 기준각은 그대로다.
3. 다른 사유가 섞이면 V21처럼 첫 명령을 바로 전달한다. 이동 명령과 Recovery가 우선한다. 기존 액추에이터 지연은 유지한다.
4. 다리만 풀려도 바퀴가 연속으로 고정된 시간은 누적한다. 다리 재고정 대기 시간은 다시 센다. 바퀴 고정이 풀리거나 에피소드가 끝나면 두 시간 모두 초기화한다.

기존 `results/v21_compare_20261221_230508/model_6000`의 유효한 다리 단독 해제 20건을 기록상 다시 분류했다. 20건 모두 완만한 인계 조건에 해당했다. 이 20건의 몸통 각속도 크기 중앙값은 해제 직전 0.00168 rad/s에서 한 제어 주기 뒤 0.53660 rad/s로 바뀌었다. 첫 주기 다리 목표 변화의 축별 절댓값 중 최댓값은 중앙값 0.04772 rad였다. 제어기가 바뀌면 이후 궤적과 해제 횟수도 달라질 수 있으므로 실제 효과는 별도로 비교한다.

## 학습 잡음과 보상

[환경 설정](../src/s10_locomotion/tasks/locomotion/config/s10/stage1/env_cfg_v22.py)에서 에피소드마다 한 그룹을 뽑는다. 주행 전용은 항상 기존 조건이다. 바퀴 고정 후 0.15초부터 0.50초까지 선형으로 변경한다. 기본 다리 탐색 배율은 진입 시 0.25다. 표의 값은 학습된 표준편차에 곱하는 계수다.

| 정지 포함 에피소드 | 추출 확률 | 다리 탐색 최종 배율 | 새 센서 표본 잡음 배율 |
|---|---:|---:|---:|
| 기존 | 50% | 0.05 | 1 |
| 행동 축소 | 12.5% | 0.025 | 1 |
| 센서 축소 | 12.5% | 0.05 | 0.1 |
| 둘 다 축소 | 25% | 0.025 | 0.1 |

신규 프레임의 각속도·중력 방향·관절각·관절속도에만 관측 잡음을 한 번 적용한다. 과거 프레임은 다시 쓰지 않는다. 주행, 감속, Recovery에서는 기존 잡음 설정을 쓴다. 바퀴 고정 시 바퀴 탐색은 꺼지고 전체 고정 시 모든 탐색이 꺼진다. PPO는 수집 때 저장한 실제 행동별 배율과 제어권 마스크로 확률, KL, 엔트로피를 계산한다. 기본 Play는 평균 행동과 깨끗한 관측을 쓴다.

[보상식](../src/s10_locomotion/tasks/locomotion/config/s10/stage1/rewards_v22.py)은 기존 두 항 안에서 조정한다. 학습 회차에 따른 일괄 가중치 변경과 별도 고정 진입 보너스는 없다.

- `joint_torques_l2`에서 다리 12축 토크 제곱합을 S, 가장 큰 토크 제곱을 P로 놓으면 비용은 `S + r × (S + 3P)`다. 가중치는 −0.00002다. 바퀴 고정 후 0.20초까지 r은 0이고 이후 0.80초에 걸쳐 1로 올라간다. 전체 고정 중에는 1이다. 모터 연속 허용 토크와 열 모델을 검증하기 전에는 부하만으로 고정을 풀지 않는다.
- `turn_geometry`는 회전 명령이 커지는 구간에서 좌우 바퀴의 앞뒤 위치 차이가 0.08 m를 초과하면 기존 계수 0.35를 0.70으로, 오차 스케일을 0.10 m에서 0.06 m로 조정한다. 더 짧은 쪽 전후 간격이 0.30 m 아래로 내려가는 비용은 1.5배다. 0.36 m부터 작동하는 기존 완만한 비용과 정지 중 형상 비용은 유지한다. Recovery에서는 형상 비용을 끈다. 네 바퀴 지지 유도는 기존 강도를 유지하고 발 들기를 금지하지 않는다.

## 실행 순서

프로젝트 폴더에서 실행한다. 물리 평가와 학습은 동시에 실행하지 않는다. 아래 평가 명령에 `--plan`을 추가하면 시뮬레이션 없이 조건을 확인할 수 있다.

### V21에서 해제 방식만 비교

기존 모델에 두 조건을 적용한다. 평지·오르막·내리막·요철에서 여섯 이력을 각각 한 번 실행한다. `baseline`은 원래 제어기다. `smooth`는 체크포인트 검증 후 평가 인스턴스에서만 완만한 해제를 켠다. 두 조건은 같은 초기 오프셋과 지형 시드를 사용한다.

```bash
cd /home/noh/s10/s10_locomotion
ckpt21=logs/rsl_rl/s10_stage1_drive_v21/2026-12-21_13-57-20_full_holding_scratch/model_6000.pt
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --task Research-S10-Stage1V21-Drive --checkpoint "$ckpt21" \
  --holding-trial baseline smooth \
  --terrains flat up15 down15 rough3cm \
  --profiles initial_stop restart turn_left turn_right combined_left combined_right \
  --repeats 1 --batch-size 8 --seed 42 --physics-trace --viz none \
  --output "results/v21_release_$(date +%Y%m%d_%H%M%S)"
```

잡음도 분리하려면 위 명령의 조건 목록을 `--holding-trial baseline smooth obs action both`로 바꾼다. `obs`는 전체 이력에서 기존 Actor 센서 잡음을 적용한다. `action`은 바퀴만 고정한 구간의 다리에 저장된 기본 탐색 배율을 적용한다. `both`는 두 잡음을 함께 사용한다. 세 조건은 원래 해제 방식을 쓴다. 학습 때의 물성 무작위화나 준비 과정을 모두 재현하지는 않는다. V22에서는 `smooth`가 기본 제어에 포함되므로 별도 비교 옵션에서 제외한다.

### V22 학습 전 제어권 검사

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --task Research-S10-Stage1V22-Drive --holding-check --viz none \
  --output "results/v22_holding_check_$(date +%Y%m%d_%H%M%S)"
```

체크포인트 없이 8개 지형과 4개 명령 이력을 사용한다. 제어권 불일치, 비유한 값, 기준각 변경, 재출발 실패를 확인한다. 고정에 진입하지 못한 경우는 고정 유지 성공으로 세지 않는다.

### V22 새 학습과 재생

```bash
bash scripts/train_stage1_v22.sh
tail -n 80 -F logs/s10_stage1_drive_v22.log
```

기본 4096개 환경에서 5000회 학습한다. 백그라운드 screen 세션은 `s10_v22_drive`다. tail만 종료할 때는 Ctrl+C를 누른다. 기존 TensorBoard와 `docs/experiments/s10_stage1_drive_v22/<run>/summary.md`에 500회 단위로 잡음별 고정 시간, 해제, 다리 부하를 남긴다. 각 그룹의 실제 바퀴 고정 시간을 분모로 삼는다.

학습이 끝나면 실제 실행 폴더의 체크포인트를 선택한다.

```bash
ckpt22="logs/rsl_rl/s10_stage1_drive_v22/<run>/model_4999.pt"
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard \
  --task Research-S10-Stage1V22-Drive --checkpoint "$ckpt22"
```

지도와 표시 구, 색상 선택, 기본 속도 UI는 V21과 같다. 고정 비교는 첫 명령의 Task와 체크포인트를 V22로 바꾸고 `--holding-trial` 줄을 제거한다. 장시간 정지와 외란은 아래처럼 추가로 평가할 수 있다.

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --task Research-S10-Stage1V22-Drive --checkpoint "$ckpt22" \
  --terrains flat up15 down15 rough3cm --profiles initial_stop_600 full_push_side full_push_roll \
  --repeats 1 --batch-size 4 --seed 42 --viz none \
  --output "results/v22_long_$(date +%Y%m%d_%H%M%S)"
```

## 판단 기준

1. 여러 후보는 `comparison.csv`에서 같은 case_id끼리 비교한다. 해제 횟수와 관측 가능한 해제 수를 먼저 본다. 해제 없이 고정에 실패한 케이스가 좋아 보이지 않도록 진입·고정 시간·변위·종료도 함께 확인한다.
2. `fullholding_intervals.csv`에 해제 원인, 다음 제어 주기의 적용 목표각·토크 변화, 몸통 각속도, 같은 정지 내 재고정 시간을 기록한다. 1초 이상 고정한 구간은 처음과 마지막 0.5초의 부하를 비교한다. 최악 축 번호는 FL, FR, HL, HR 순서로 각 HipX, HipY, Knee를 나열한 0부터의 인덱스다. `--physics-trace` 사용 시 물리 스텝별 다리와 바퀴 정보도 저장한다.
3. 정지는 경사 아래 이동, 고정 시간, 부하, 해제 직후 각속도, 회복과 재출발을 함께 본다. `full_push_*`는 5~20초 사이에 전체 고정이 0.5초 이상 유지될 때만 외란을 준다. 외란 미실시와 회복 미진입을 성공으로 합산하지 않는다.
4. 제자리·전진 회전을 좌우로 나눠 전후 간격 하위 5%, 좌우 어긋남 상위 5% 경계, yaw RMSE, 다리 최대 토크와 접촉을 본다. 형상이 나아져도 추종이나 험지 생존성이 악화되면 회전 비용을 재검토한다.
