# Stage2 V1 통합 주행·보행

`Research-S10-Stage2V1-Unified`는 하나의 Actor와 하나의 Critic을 처음부터 학습한다. 외부에서 Drive 또는 Walk를 지정한다. Stage1의 독립 정책은 비교용으로 남겨 둔다. 주행 중 트롯을 섞는 제3의 모드, 지형에 따른 자동 선택과 지면 추정기 입력은 이번 범위에서 제외했다.

## 현재 기준 실행

[2026-12-29 본 학습](experiments/s10_stage2_v1_unified/2026-12-29_01-17-03_unified_scratch/summary.md)은 7,000회를 완료했다. V1은 전체 잠금이 있는 통합 비교군이다. [V3와의 비교 및 남은 과제](CODEX_HANDOFF_KO.md)를 함께 본다. 아래 새 학습 예시는 재생의 선행 조건이 아니다.

## 실행

기존 Stage1 학습과 출력 디렉터리와 잠금 파일이 다르다. 두 작업은 같은 GPU를 사용할 수 있으므로 먼저 진행 중인 실행을 확인한다.

### 짧은 동작 확인

처음부터 전환 경로도 검사하려면 아래 명령으로 256개 환경에서 80회를 실행한다. 전환 비율을 올리는 시점만 0·1·2회로 앞당긴다. 에피소드가 새로 시작할 때 다음 경로를 뽑으므로 전환 표본이 쌓일 시간을 둔다. 표준 학습의 성능을 판단하거나 이 체크포인트에서 본 학습을 재개하지 않는다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python -u scripts/train.py \
  --rl_library rsl_rl --task Research-S10-Stage2V1-Unified \
  --viz none --num_envs 256 --max_iterations 80 --run_name unified_smoke \
  'env.mode_schedule=[0,1,2]'
```

확인할 항목은 학습 손실과 학습률이 유한한지, 두 모드 모두 Actor에 유효한 표본이 있는지, 양방향 전환 시작 건수가 기록되는지다. 초기 정책이 일찍 넘어지면 완료 건수가 적을 수 있다.

### 기본 학습

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/train_stage2_v1.sh
```

기본 4096개 환경, 5000회, 제어 50 Hz, PD 200 Hz, 에피소드 20초다. 첫 인자로 반복 횟수를 지정할 수 있다. 실행한 터미널에 로그가 표시되며 다른 터미널에서는 아래 명령으로 볼 수 있다.

```bash
cd /home/noh/s10/s10_locomotion
tail -n 80 -F logs/s10_stage2_v1.log
```

- 체크포인트는 `logs/rsl_rl/s10_stage2_v1_unified/<실행명>/`에 저장한다.
- 학습 요약은 `docs/experiments/s10_stage2_v1_unified/<실행명>/summary.md`에 저장한다.
- 이어서 학습할 때는 동일한 Stage2 V1 설정과 환경 수를 사용한다. 제어 계약과 학습 설정을 대조하고 두 모드의 지형 난도와 학습 회차를 복원한다. 물리 에피소드와 센서 이력은 새로 시작한다.

### 키보드 재생

보존된 7,000회 실행의 마지막 모델을 사용한다. 새로 5,000회 학습한 경우에는 그 실행의 `model_4999.pt`를 지정한다.

```bash
cd /home/noh/s10/s10_locomotion
checkpoint=logs/rsl_rl/s10_stage2_v1_unified/2026-12-29_01-17-03_unified_scratch/model_6999.pt
printf '%s\n' "$checkpoint"
test -f "$checkpoint" && env -u PYTHONPATH uv run --locked python scripts/play.py \
  --keyboard --task Research-S10-Stage2V1-Unified --checkpoint "$checkpoint"
```

- Drive로 시작한다. `M` 또는 화면 버튼으로 전환한다. 속도 설정은 모드별로 유지한다.
- `I/K`는 전후진, `J/L`은 Walk 횡이동, `U/O`는 회전이다. 이동 키를 놓거나 `X`로 정지한다.
- 화면의 Target은 사용자의 요청, Actor는 정책에 들어가는 모드, Gait는 보행 진폭이다. 정지 중 새 모드는 이동을 시작할 때 반영한다. 모드 변경만으로 잠금을 풀지 않는다.
- 속도 슬라이더는 기본으로 학습 상한에 맞춰지고 최대 2배까지 조절할 수 있다. 확장 범위에서는 Walk의 복합 명령도 작업 범위를 넘을 수 있다. 학습 범위 밖의 결과는 따로 해석한다.

### 동일 명령 고정 평가

위에서 지정한 `checkpoint`를 사용한다. 2초에 전진 0.8 m/s를 시작하고 4초와 6초에 모드를 바꾼다. 8초에 정지한 뒤 15초까지 본다. 두 출발 모드, 관측 잡음 유무, 네 지형을 조합해 16건을 평가한다.

```bash
(
  cd /home/noh/s10/s10_locomotion || exit 1
  test -f "$checkpoint" || exit 1
  stamp=$(date +%Y%m%d_%H%M%S)
  for mode in drive walk; do
    env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
      --task Research-S10-Stage2V1-Unified --checkpoint "$checkpoint" \
      --mode "$mode" --switch-at 4 6 \
      --terrains flat up8 rough3cm up15 --profiles forward_08_stop7 \
      --holding-trial baseline obs --command-shape step --compact \
      --repeats 1 --batch-size 8 --seed 42 --viz none \
      --output "results/stage2_${mode}_${stamp}" || exit 1
  done
)
```

`--switch-at`을 빼면 단일 모드 대조군이다. `--profiles change_restart --switch-at 10`으로 바꾸면 정지 중 전환 예약과 재출발을 볼 수 있다. 케이스마다 `mode_switches.csv`에서 요청 관측 여부, 이동 시작, Actor 모드 변경, 진폭 도달과 첫 1초 오차를 확인한다. `report.md`의 정지·회복, 실패 건수도 함께 본다. 반복 1회는 동작 확인용이다.

## 정책과 제어

| 항목 | Drive | Walk |
|---|---|---|
| 모드 입력 | [1, 0] | [0, 1] |
| 전후진 상한 | ±1.5 m/s | ±1.0 m/s |
| 횡이동 상한 | 0 | ±0.25 m/s |
| 회전 상한 | ±1.0 rad/s | ±0.8 rad/s |
| 이동 보상 기준 | V26 회전 지지·형상과 접촉 | V28 트롯·작업 범위·무릎 펴짐 |

- Actor 관측은 71개 값의 5프레임 이력이다. 모드와 보행 진폭을 분리해 현재 인계 상태를 알린다. 대칭 변환 시 좌우와 대각 위상을 교환하고 모드와 진폭은 유지한다. Critic도 같은 모드와 진폭을 받는다.
- 출력은 다리 12축과 바퀴 4축이다. 다리 Kd 1.5와 정지 제어는 양쪽 모두 V28 설정을 사용한다. 이 선택이 주행 토크와 보행 안정성에 미치는 영향은 물리 비교가 필요하다.
- 보행 진폭에 따라 두 모드의 이동 보상을 섞는다. 이미 진폭이 반영된 보행 항은 중복 가중하지 않는다. 정지 중 주행 접촉 보너스는 끈다. 전환 완료 자체에 추가 보상을 주지 않는다.
- 바퀴 잠금 중에는 다리만 Actor 학습에 사용한다. 전체 잠금 중에는 Critic이 유효한 결과를 학습한다. 준비 구간은 제외하고 적용된 행동을 이력에 넣는다. 정책의 대칭·정지 평활화 손실과 유효 행동 기준 KL 계산을 유지한다.
- Drive에서 Walk로 바꿀 때 기존 명령이 보행 한계를 벗어나면 약 0.30초 동안 먼저 명령을 줄인다. 몸통 실측 속도를 기다리는 조건은 없다. 가변 주파수와 듀티를 유지하며 진폭을 올린다.
- Walk에서 Drive로 바꿀 때 횡방향 명령을 줄이고 클락상 마지막 스윙을 마친 뒤 진폭을 내린다. 순수 횡이동만 남으면 정지한다. 현재 위상에서 착지가 예정되었다는 사실은 실제 접촉을 보장하지 않는다.
- 명시적 정지가 두 전환보다 우선한다. 정지 중 모드 요청을 예약하면 다음 출발 시 반영하고, 기존 바퀴 잠금·전체 잠금·회복 조건은 계속 적용한다.

## 학습 배분과 해석

| 학습 회차 | 새 에피소드의 모드 배정 |
|---|---|
| 0–499 | Drive 단독 50%, Walk 단독 50% |
| 500–1499 | 전환 배정 확률을 선형으로 0%에서 30%까지 올린다. 전환은 공통 속도 범위에서 시작한다. |
| 1500–2999 | Drive 35%, Walk 35%, Drive→Walk 12.5%, Walk→Drive 12.5%, 왕복 후보 5%다. 왕복 후보도 이 구간에서는 한 번만 전환한다. |
| 3000 이후 | 같은 비율에 왕복, 모드 고유 속도, 정지 중 예약, 인계 중 정지를 추가한다. |

배정은 절대 학습 회차에 따른다. 숙달도 자동 판정은 없다. 별도로 이동 전용 40%, 이동 후 정지 30%, 초기 자연 정지 5%, 잠금 유지 10%, 외란 후 정지 12%, 외란 후 재출발 3%를 뽑는다. 잠금 전용은 이동 전환을 발생시키지 않는다. 외란 전용에서도 실제로 이동한 시간만큼 전환 타이머를 진행한다. 배정 비율과 실측 이동 시간·완료 건수는 다르다.

지형 난도는 단일 모드 에피소드의 명령 방향 이동량과 종료 원인을 기준으로 각자 갱신한다. 전환 에피소드는 둘 중 낮은 난도에서 시작하며 승급에 사용하지 않는다.

- `Stage2/Drive`와 `Stage2/Walk`의 추종, 접촉 일치, HipX RMS, 200 Hz 토크 반전 빈도를 각 Stage1 대조군과 비교한다.
- `Stage2/DriveToWalk`와 `Stage2/WalkToDrive`에서 시작·완료·중단·실패·관측 종료, 인계 중 최대 오차와 완료 후 2초 생존 건수를 함께 본다. 학습 마지막에 미결 상태가 남을 수 있다. 인계 완료는 명령과 진폭 기준이다.
- `Stage2/Events`와 정지 직전 모드별 표로 자연 잠금과 준비된 잠금, 회복 및 재출발을 구분한다. `Stage2/PPO`는 정책이 본 모드별 유효 표본 수와 KL, advantage, Critic 오차를 담는다.
- 12월 29일의 고정 평가에서 두 출발 모드별 8건씩 관측 종료까지 생존했다. 원본은 `results/stage2_drive_20261229_150128/study.md`와 `results/stage2_walk_20261229_150128/study.md`다. 이 범위에서 실제 모드 변경 여부는 개별 전환 기록으로 확인한다. 실물 성능은 미확인이다.
