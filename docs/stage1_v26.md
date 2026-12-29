# S10 Stage1 V26 주행·보행과 독립 지면 추정

V26은 [V25](stage1_v25.md)의 독립 주행·보행 정책, PPO, 5프레임 이력, 센서 잡음, 제어 주기, PD, 정지·잠금·회복 전환을 유지한다. Drive의 기본 변경은 회전 중 지지 보상이다. 두 정책에 지면 추정기 출력을 입력하지 않는다.

## 실행 순서

아래 명령은 Drive와 Walk를 차례로 처음부터 학습한다. 각 학습은 기본 5,000회다. 앞 단계가 실패하면 다음 실행을 시작하지 않는다.

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/train_stage1_v26.sh both
```

| 실행 인자 | 수행 작업 |
|---|---|
| `drive` | 기본 V26 Drive를 4,096개 환경에서 학습한다. 실행 이름은 `turn_support_scratch`다. |
| `drive_relaxed` | 전진 회전의 전후 간격 규제까지 완화한 별도 비교 학습이다. 실행 이름은 `turn_support_relaxed`다. |
| `both` | `drive` 다음 `walk`를 실행한다. |
| `walk` | V26 Walk만 새로 학습한다. 4,096개 환경을 쓴다. |
| `walk_window` | 보행의 첫 바퀴 잠금에 [10표본 자이로 판정](v26_control_studies.md)을 곧바로 적용한다. 실행 이름은 `window_scratch`다. |
| `walk_lateral` | V26 Walk의 순수 횡이동 추종 보상을 바꿔 별도로 학습한다. 실행 이름은 `lateral_scratch`다. |
| `ground` | 512개 환경에서 G·I·J를 따로 학습하고 네 조건에서 재평가한다. |
| `all` | 기존 호출과 동일하게 `walk` 다음 `ground`만 실행한다. 주행까지 돌릴 때는 `both` 다음 `ground`를 쓴다. |

두 번째 인자는 선택한 각 학습의 반복 횟수다. 예를 들어 `bash scripts/train_stage1_v26.sh walk 20`은 실제 20회 학습을 실행한다. 이어서 `all`을 호출하면 Walk도 처음부터 다시 학습한다. 실행기는 현재 터미널에서 동작하며 중복 실행을 막는다. 다른 터미널에서는 다음 명령으로 로그를 본다.

```bash
cd /home/noh/s10/s10_locomotion
tail -n 80 -F logs/s10_stage1_v26.log
```

### 이어서 학습하기

모델은 `logs/rsl_rl/s10_stage1_walk_v26/`, 구간별 요약은 `docs/experiments/s10_stage1_walk_v26/`에 저장된다. `WALK_CKPT`를 원하는 V26 Walk 체크포인트 경로로 설정한다. 아래 예시는 저장한 회차 다음부터 2,000회를 추가한다. 옵티마이저와 학습률, 보상 강도 계산에 쓰는 회차를 이어받고 시뮬레이터와 관측 이력은 초기화한다. 이전 버전과 체크포인트를 섞지 않는다.

```bash
env -u PYTHONPATH uv run --locked python -u scripts/train.py \
  --rl_library rsl_rl --task Research-S10-Stage1V26-Walk --viz none \
  --num_envs 4096 --max_iterations 2000 --checkpoint "${WALK_CKPT:?V26 Walk .pt 경로 필요}" \
  --run_name stride_more
```

## Drive 회전 지지와 전진 회전 비교

기본 학습에서는 17개 활성 보상 중 `turning_support`의 계산만 바꾼다. 각 바퀴의 수직 하중을 8 N으로 나눠 0~1로 제한한다. 가장 작은 두 값을 순서대로 a, b라고 하면 비용은 `(1 - b) + 0.20 × (1 - a)`다. 기존과 같이 yaw 명령 절댓값 0.10 rad/s 이하에서는 꺼지고, 0.30 rad/s까지 선형으로 증가하며, 정지 명령에서는 적용하지 않는다.

아래는 지지 바퀴의 수직력이 8 N 이상이고 나머지는 0 N일 때의 예다. 회전 명령이 0.30 rad/s 이상일 때 가중치 −0.15를 곱한 값이며, 환경 스텝 시간은 곱하기 전이다.

| 지지 바퀴 | V25 회전 지지 항 | V26 회전 지지 항 |
|---|---:|---:|
| 4개 | 0 | 0 |
| 3개 | −0.15 | −0.03 |
| 2개 이하 | −0.15 | −0.18 |

하중이 0~8 N 사이일 때 비용은 연속적으로 변한다. 0.20은 첫 실험값이다. 기존 `drive_contact`는 접촉 비율에 따라 별도로 보상하므로 3점 지지의 총비용은 위 표와 다르다. 지지 삼각형의 안정성은 이 항만으로 판단할 수 없다.

기본 `drive`에서는 V25의 간격·어긋남·폭 기준을 유지한다. `drive_relaxed`에서만 전진 명령이 0.05 m/s 이상인 회전 중 전후 간격 비용이 시작되는 지점을 38.5 cm에서 37.5 cm로 낮춘다. 제자리·후진·정지 및 심한 붕괴에 대한 규제는 그대로다. 비교용 체크포인트는 Play와 평가에서 설정을 복원한다. 비교 학습을 재개할 때는 학습 명령 끝에 `env.rewards.turn_geometry.params.forward_relief_m=0.01`을 붙여야 한다.

학습 요약은 `docs/experiments/s10_stage1_drive_v26/`에 저장된다. 500회 단위로 제자리·전진·후진과 좌우를 분리해 4점, 3점, 2점 이하 비율을 본다. 접촉 기준은 합력 크기 3 N 초과, 하중 기준은 수직력 8 N 이상이다. 3점이 늘 때 2점 이하도 늘었는지, vx·yaw 오차, Roll RMS, HipX 부하, 회전 후 고정이 함께 개선되는지 확인한다.

`DRIVE_CKPT`에 V26 Drive 모델 경로를 넣은 뒤 같은 명령과 시드로 비교한다. V25 대조군은 Task와 모델을 함께 바꾼다. 고속 회전이 평가 영역을 벗어나면 `escaped`로 분류되며 이후 정지 평가 표본이 없을 수 있다.

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --task Research-S10-Stage1V26-Drive --checkpoint "${DRIVE_CKPT:?V26 Drive .pt 경로 필요}" \
  --profiles turn_left turn_right combined_left combined_right fast_left fast_right forward_08_stop7 backward_08_stop7 \
  --terrains flat up8 cross_right10 rough3cm --repeats 1 --batch-size 8 --seed 42 \
  --holding-trial baseline --viz none --output "results/v26_drive_turn_$(date +%Y%m%d_%H%M%S)"
```

## Walk 변경 의도와 확인 기준

아래 수치는 검증 전 실험 초기값이다. 보상 항목 수와 기존 바깥 가중치를 유지한다. 보행의 추종, 다리 교대, 정지 인계를 같은 조건의 V25와 함께 확인한다.

- 명령과 회전으로 각 다리에 필요한 속도를 구한다. 기존 가변 주파수 2~3 Hz, 듀티 0.55~0.70, 최소 스윙 0.14초, 간극 목표 5 cm를 유지한다. Actor는 위상과 주파수, 듀티를 계속 관측한다.
- 이동 중 선속도 추종에 기존 지수 보상 70%와 표준편차 0.70 m/s인 넓은 지수 보상 30%를 섞는다. 정지에서는 기존 추종식을 그대로 쓴다.
- `turn_geometry`는 Walk 이동 시 각 바퀴 중심이 몸통 기준 허용 영역을 넘는 양을 평가한다. 기본 위치에서 각 축의 예상 지지 이동량 절반과 전후 10 cm, 좌우 7 cm의 여유를 합한다. 지면 높이 차이에 따라 최대 6 cm를 더 허용한다. 이 범위 안에서는 보폭이나 착지점을 강제하지 않는다. 정지에서는 마지막 스윙과 회복을 포함해 V25 규칙을 사용한다.
- 이동 중 평지의 피치 허용각은 8°다. 근사 경사각을 더해 최대 15°까지 허용한다. 평면이 불확실하거나 정지 명령이면 15°를 쓴다. 롤 허용각은 5°다.
- `contact_motion`은 접촉한 바퀴의 링크 원점 수평 속도를, `passive_wheel`은 접촉점의 근사 접선 속도를 평가한다. 구름만으로 이동해도 첫 비용이 생긴다. 접촉은 현재 힘의 크기 3 N 초과로 판정한다. 스캐너로 근사한 평면이 유효하지 않으면 해당 미끄러짐 표본은 제외한다. 공중에서는 기존 헛돌기 비용을 유지한다.
- 이동 형상, 접촉 중 중심 속도와 미끄러짐 비용은 500회차까지 50%를 적용한 뒤 1,500회차까지 선형으로 100%까지 올린다. 지형 승급이나 제어기 임계값은 이 강도에 연동하지 않는다.

### 학습 요약에서 볼 값

- 직진 전후진을 나눠 명령과 실제 속도, 피치 RMS, 네 다리별 지지 위상 중 몸통 기준 이동량, 절대 바퀴 축 회전의 선속도 환산값, 근사 미끄러짐과 측정 가능 비율을 본다. 위상 기준 이동량과 실제 접촉률은 함께 확인한다. 상대 관절속도에는 종아리 움직임이 반영된다.
- 제자리·전진·후진 회전을 좌우로 나눠 각 다리 HipX 토크 RMS와 폭, 전후 간격, 비대칭, 접촉 수, 속도 오차를 비교한다.
- 다리 토크 반전은 200 Hz에서 연속 두 표본 모두 절댓값 20 Nm를 넘고 부호가 바뀐 경우다. 구간별로 전후 적용 토크 변화가 가장 큰 사례와 P·D, 속도, 목표각 변화, 지연, 모터 강도, 포화, 모드, 지면, 직전 접촉을 본다. 반전과 접촉이 가까웠다는 사실만으로 원인을 확정할 수 없다. 제어기에 반전 차단이나 추가 필터를 넣지 않았다.
- 정지 평가는 이동 후 첫 바퀴 잠금, 전체 잠금 도달과 유지, 회복 후 복귀, 재출발로 구분한다. 첫 비교용 명령은 아래와 같다. 조건당 1회는 경향 파악용이다.

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --task Research-S10-Stage1V26-Walk --checkpoint "${WALK_CKPT:?V26 Walk .pt 경로 필요}" \
  --profiles forward_08_stop7 backward_08_stop7 lateral_left lateral_right turn_left turn_right restart \
  --terrains flat up8 cross_right10 rough3cm --repeats 1 --batch-size 8 --seed 42 \
  --holding-trial baseline obs --viz none --output "results/v26_walk_stop_$(date +%Y%m%d_%H%M%S)"
```

## 보행 횡이동 비교

`bash scripts/train_stage1_v26.sh walk_lateral`은 같은 V26 Walk Task에서 5,000회 새로 학습한다. `walk`, `both`, `all`은 기존 보상을 사용한다. 이 비교에는 새로운 보상 항목이 없다.

- 전후진과 회전 명령이 모두 0이고 횡이동 명령의 절댓값이 0.05 m/s 이상일 때만 정밀 추종 항에서 횡속도 오차를 1.8배로 계산한다. 넓은 추종 항, 보행 주기, 정지 제어와 명령 분포는 유지한다. 1.8은 비교용 초기값이다.
- 기존 요약 파일에 좌우별 명령·실제 횡속도, 횡속도 오차, 전후 속도와 회전 속도, HipX 부하를 500회 단위로 표시한다. 출발부터 정지 명령 직전까지 집계한다.
- Play와 정지 평가는 체크포인트의 배율을 복원한다. 비교 학습을 이어갈 때는 기존 이어 학습 명령에 `env.rewards.track_lin_vel_xy_exp.params.lateral_error_scale=1.8`을 추가한다. 기본 보상으로 학습한 체크포인트와 교차 재개할 수 없다.

## Play 속도 패널

```bash
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard \
  --task Research-S10-Stage1V26-Walk --checkpoint "${WALK_CKPT:?V26 Walk .pt 경로 필요}"
```

키보드 패널은 전체 잠금을 지원하는 V21~V26 작업에서 각 축을 학습 상한으로 시작한다. `Reset speeds`는 초기값을 복원하고, 누른 키를 모두 놓을 때까지 정지한다.

| 작업 | 전후 m/s | 좌우 m/s | 회전 rad/s |
|---|---|---|---|
| Drive 기본 → 최대 | 1.5 → 3.0 | 비활성 | 1.0 → 2.0 |
| Walk 기본 → 최대 | 1.0 → 2.0 | 0.25 → 0.50 | 0.8 → 1.6 |

속도 패널에서 방향 키를 누른 채 슬라이더를 드래그하면 값이 바로 반영된다. Walk도 작업 범위를 넘는 단일·복합 명령을 패널 상한까지 그대로 전달한다. 키 해제, X, 정지 버튼과 정지 데드밴드는 유지한다. `Requested`와 `Policy command`는 각각 입력과 정책 명령이다. 주파수·듀티 제약을 만족하지 못하면 경고를 표시한다. 실제 속도는 그래프의 `act`에서 확인한다. 학습과 고정 평가는 기존 명령 제한을 유지한다.

## 독립 지면 추정 실험

고정한 V24 Drive `model_7999.pt`로 경험을 모은다. 동일한 센서 이력과 순서로 B 기반 G·I·J를 비교하고, A와 B를 기준으로 함께 채점한다. G는 불확실도, I는 불확실도와 접촉을 이용해 보정량을 조절한다. [기존 지면 실험](ground_study.md)의 데이터 분리와 유효 표본 검사를 유지한다.

J는 네 바퀴에 같은 소형 신경망을 적용한다. 각 바퀴마다 20프레임 × 23개 입력으로 국소 보정량과 접촉 여부, 보정의 이득을 예측한다. 유효한 접촉 법선에서 각도 오차가 B보다 0.25° 넘게 작아지면 이득 학습의 양성 표본이다. 접촉과 이득 예측이 모두 0.5를 넘어야 해당 바퀴의 B 추정치를 보정한다. 나머지는 B를 유지한다.

전체 잠금 중에도 접촉 변화와 부분 지지 표본을 보존한다. 리셋이나 센서 잡음 조건을 넘긴 이력은 사용하지 않는다. 모델은 검증 MAE로 고르고 J가 동점일 때만 항상 보정한 검증 MAE를 사용한다. `J-raw`는 같은 모델의 보정을 항상 적용한 대조군이다.

결과는 `results/ground_v26_*/report.md`에 남는다. 기본 시험과 새 시드, 수직 단차, V25 Drive·Walk로 정책을 바꾼 시험을 비교한다. 보정 비율과 악화 횟수, 착지 직후와 이륙 직전의 표본 수, MAE와 P95를 함께 본다. V26 Walk로 추가 평가하려면 `GROUND_RUN`을 G·I·J 체크포인트와 `plan.json`이 있는 원본 실험 폴더로 지정한다.

```bash
env -u PYTHONPATH OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 uv run --locked python -u \
  scripts/train_ground_online.py --viz none --num-envs 512 --seed 7124 \
  --evaluate-from "${GROUND_RUN:?지면 실험 폴더 필요}" --task Research-S10-Stage1V26-Walk \
  --checkpoint "${WALK_CKPT:?V26 Walk .pt 경로 필요}" \
  --output "results/v26_walk_ground_$(date +%Y%m%d_%H%M%S)"
```
