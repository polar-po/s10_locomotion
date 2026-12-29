# Stage1 V24 Drive

`Research-S10-Stage1V24-Drive`는 [V23](stage1_v23.md)에서 파생한 별도 주행 작업이다. 4096개 환경, 20초 에피소드, 5프레임 관측, 16개 행동, 기존 탐색·센서 잡음 분포와 17개 보상 항을 유지한다. 새 학습의 기본값은 5000회다. 지면 추정은 저장된 기록을 읽는 별도 도구에서만 수행한다.

## 학습에서 바뀐 부분

| 항목 | V23 | V24 초깃값 |
|---|---|---|
| 정지 시 관측 교란에 대한 평균 행동 일관성 손실 | 없음 | 계수 0.05, 채널별 관측 잡음 진폭의 50%로 추가 교란 |
| 주행 중 회전 명령의 거울 손실 배율 | 2 | 3 |
| 바퀴 고정 중 기본 자세로 당기는 가중치 | 0.20 | 0.15 |
| 다리 토크 제곱합 추가 계수 | 1.00 | 1.25 |
| 토크 비용의 대기·증가 시간 | 0.20초·0.80초 | 0.15초·0.60초 |

- 정지 명령 후 0.30초를 넘으면 보조 손실을 0.40초에 걸쳐 키운다. 학습 중 수평 속도 0.05~0.20 m/s, 몸통 각속도 크기 0.10~0.30 rad/s 구간에서 각각 선형으로 낮춘다. 두 비율과 시간 가중치를 곱한다. 실제 속도는 이 학습 가중치 계산에만 쓰며 액터 입력이나 잠금 조건에는 추가하지 않는다.
- 감속 중에는 16축, 바퀴 고정 중에는 다리 12축만 비교한다. 주행, 준비, 예약 외란 대기, 회복, 전체 고정, 다리 해제 순간은 제외한다. 급격한 움직임은 속도 기준으로도 제외한다. 작은 외란을 별도로 판별하는 기능은 없다.
- 5프레임 복사본의 각속도·중력 방향·관절각·관절속도만 독립적으로 교란한다. 원본 평균 행동의 기울기는 끊고, 교란한 관측의 평균 행동에만 오차를 역전파한다. 명령, 상태 비트, 행동 이력과 원래 PPO 표본은 유지한다. 적용 축의 평균제곱오차에 가중치를 곱한 뒤 대상 행 수로 나눈다. 단일 장치 재개 시 보조 손실 전용 난수 상태도 복원한다.
- 회전 대칭은 좌회전과 우회전의 반사 관계에 적용한다. 앞·뒷다리의 각도나 지지 발 개수는 강제하지 않는다. 다리 부하 비용은 기존 개별 축 최대 제곱 추가 계수 4를 유지한다. 전체 고정 중에는 자세 비용이 계속 꺼져 있다.
- 정지 제어기, 바퀴 기준각, 다리 목표각 인계, 잠금과 회복 기준, PD 게인, Play에서의 필터는 V23과 같다. 성능 개선 여부는 동일 조건의 정책 평가로 확인한다.

## 독립 지면 추정기

`ground_plane.py`는 IMU의 중력 방향과 다리 엔코더 12축으로 바퀴 중심과 축을 구하고 원통의 반지름과 폭을 반영해 공통 평면을 맞춘다. 자이로와 관절속도를 함께 주면 바퀴 중심 사이의 법선 방향 속도 차이도 신뢰도에 반영한다. 출력은 몸통 좌표계의 법선, 경사각, 내리막 방향, 평면까지 거리, 잔차, 신뢰도와 유효 여부다. 0.5° 미만에서는 내리막 방향을 비워 둔다.

저장된 V23 평가 폴더 전체 또는 하위 후보 하나를 입력한다. 시뮬레이터나 체크포인트 없이 실행할 수 있다. 기본 출력은 터미널이며 `--output`은 새 파일만 생성한다.

```bash
cd /home/noh/s10/s10_locomotion
s10_traces=results/v23_comprehensive_20261223_174253
env -u PYTHONPATH uv run --locked python scripts/evaluate_ground_plane.py "$s10_traces"
env -u PYTHONPATH uv run --locked python scripts/evaluate_ground_plane.py "$s10_traces" --sensor-noise 1
```

- `holding_baseline`과 `holding_obs`는 기록할 때 정책에 준 관측 잡음의 차이다. 두 기록 모두 기본 추정 입력은 저장된 무교란 자세·관절 정보에서 복원한다. `--sensor-noise 1`은 추정 입력에만 각속도 ±0.2 rad/s, 중력 성분 ±0.05, 각도 ±0.01 rad, 속도 ±1.5 rad/s의 독립 균등 잡음을 더한다. 저장된 로봇 궤적은 그대로다.
- 지형 정답, 절대 위치와 yaw, 시뮬레이터의 바퀴 중심과 접촉은 채점에만 사용한다. 평지와 경사는 설정 법선, 요철은 실제 바퀴 중심 바로 아래 삼각망 높이 4개에 맞춘 공통 평면을 기준으로 삼는다. 바퀴별 국소 접촉 법선, 마찰계수, 하중, 미끄럼량은 추정하지 않는다.
- 지형·모드별 법선 오차 평균과 95백분위, 경사각 평균 절대오차, 유효율, 신뢰 구간 비율, 해당 구간에서 3점 미만 지지 비율을 함께 본다. 신뢰도는 기하학적 일관성 점수다. 공중에서도 네 다리가 정렬될 수 있다. 신뢰도 기본 경계 0.7은 `--threshold`로 바꿀 수 있다.
- 첫 3점 이상 지지부터 신뢰도 경계와 법선 오차 3° 이내, 3점 이상 지지가 0.20초 연속 유지되기까지의 시간을 집계한다. 착지와 자세 안정화 시간이 포함된다. 성공 건수와 중앙값을 함께 확인한다. FK 최대 차이는 추가 잡음이 없는 상태에서 계산한다.

### 센서와 신뢰도 항별 원인 진단

한 번의 실행으로 저장된 후보마다 같은 궤적에서 10가지 입력 조건을 비교한다. 시뮬레이션과 정책 재생이 필요 없다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/evaluate_ground_plane.py \
  results/v23_comprehensive_20261223_174253 --diagnose
```

- `--diagnose`의 기본 교란 배율은 1이다. `--sensor-noise 0.5`처럼 지정하면 이 배율을 바꿀 수 있다. 기존 단일 평가의 기본 배율은 계속 0이다. 결과는 기본으로 터미널에 표시하며 `--output`으로 새 Markdown 파일에 저장할 수 있다.
- 무교란과 전체 교란을 기준으로 관절각·중력 방향·자이로·관절속도를 하나만 교란한 경우와 하나만 제외한 경우를 비교한다. 각 센서의 교란값은 동일 기록의 모든 조합에서 같게 유지한다. 같은 지형과 반복 번호는 기존 평가와 동일한 시드를 사용하므로 이력별 결과가 통계적으로 독립이라고 가정하지 않는다.
- 먼저 전체 교란에서 특정 센서의 잡음을 제거했을 때 법선·경사 오차와 신뢰율이 얼마나 달라지는지 본다. 해당 센서만 교란한 행에서 같은 현상이 나타나는지 확인한다. 바퀴 고정과 전체 고정은 서로 겹치지 않게 집계한다. 신뢰율은 각 범위의 전체 프레임 수를 분모로 하며, 연속 확인은 사례별로 한 번만 센다.
- 신뢰도 비교에서는 이미 구한 법선, 바퀴 배치와 유효성 조건을 그대로 두고 평면 잔차와 바퀴 사이 법선 속도 편차에 대한 감점을 따로 또는 동시에 제거한다. 속도 제외는 자이로와 관절속도 **잡음**만 빼는 실험과 다르다. 실제 동작으로 생긴 속도 차이의 감점도 함께 사라진다.
- 전체 교란에서 통과율이 오르면 통과한 표본 중 3점 미만 지지 비율과 법선 오차 3° 초과 비율도 확인한다. 후자는 유효한 지형 정답이 있는 통과 표본만 사용한다. 표본이나 성공 사례가 없을 때는 해당 비율이나 시간을 ‘—’로 표기한다.

## 학습과 Play

일반 터미널에서 새로 시작할 때 다음 명령을 쓴다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python -u scripts/train.py \
  --rl_library rsl_rl --task Research-S10-Stage1V24-Drive --viz none \
  --num_envs 4096 --max_iterations 5000 --run_name smooth_stop_scratch
```

백그라운드로 시작할 경우 위 명령 대신 다음 두 줄을 쓴다. 이미 실행 중이면 마지막 줄만 쓴다.

```bash
bash scripts/train_stage1_v24.sh
tail -n 80 -F logs/s10_stage1_drive_v24.log
```

기존 학습 요약에 500회 구간별 표가 추가된다. 자연 정지 5초 이내 전체 고정 비율과 성공 사례의 바퀴→전체 고정 소요시간을 함께 본다. 감속·바퀴 고정·전체 고정의 yaw RMS, 진입 조건별 미충족률, 5초 연속 전체 고정의 처음과 마지막 0.5초 다리 부하, 좌우 제자리·복합 회전의 roll과 HipX, 다리·바퀴 KL, 유효 행동 평균의 변화와 교란 민감도를 구분한다. 미충족 조건은 서로 겹칠 수 있다.

다음 명령은 가장 최근에 생성된 기본 이름의 5000회 완료 체크포인트를 경로명 순으로 고른다. 이어 학습한 모델이나 다른 실행을 볼 때는 `s10_checkpoint`를 해당 파일로 직접 지정한다.

```bash
cd /home/noh/s10/s10_locomotion
s10_checkpoint=$(find logs/rsl_rl/s10_stage1_drive_v24 -path '*_smooth_stop_scratch/model_4999.pt' | sort | tail -n 1)
printf '%s\n' "$s10_checkpoint"
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard \
  --task Research-S10-Stage1V24-Drive --checkpoint "$s10_checkpoint"
```

관측 잡음을 켜려면 `--train_env_cfg`를 붙인다. 속도 UI는 기본으로 켜진다. 제어 기록 저장은 `--telemetry-output`에 새 폴더 경로를 전달할 때만 수행한다.

## 학습 후 비교

위에서 설정한 체크포인트를 같은 Bash 터미널에서 사용한다. 평가할 작업과 체크포인트 버전을 일치시킨다. 각 명령에 `--plan`을 붙이면 시뮬레이터 실행 없이 조합을 확인할 수 있다. 첫 비교는 V23의 `results/v23_comprehensive_20261223_174253`과 동일한 순서로 4개 지형 × 10개 이력 × 관측 잡음 2조건을 구성한다.

```bash
s10_eval=(env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py
  --task Research-S10-Stage1V24-Drive --checkpoint "$s10_checkpoint"
  --repeats 1 --batch-size 8 --seed 42 --physics-trace --viz none)

"${s10_eval[@]}" --holding-trial baseline obs \
  --terrains flat up15 down15 rough3cm \
  --profiles initial_stop forward_15 restart turn_left turn_right combined_left combined_right \
    full_push_side full_push_roll fixed_right_weak \
  --output "results/v24_comprehensive_$(date +%Y%m%d_%H%M%S)"
```

센서별 비교에서는 평균 행동을 사용한다. `obs_position`은 바퀴 위치 4축을 0으로 채운 뒤 16축에 잡음을 주며, `obs_velocity`는 바퀴 속도를 포함한 16축에 잡음을 준다. 전환 판정용 오차는 별도 `--guard-noise` 옵션이며 기본 0이다.

```bash
"${s10_eval[@]}" --holding-trial baseline obs obs_gyro obs_gravity obs_position obs_velocity \
  --terrains flat up15 down15 rough3cm --profiles initial_stop restart \
  --output "results/v24_sensors_$(date +%Y%m%d_%H%M%S)"
```

마찰계수는 네 바퀴 형상에 지정한다. Newton에서 읽은 값은 배치별 `wheel_friction.json`에 남기며 요청값과 다르면 평가를 중단한다. 지면 재질과 결합된 유효 마찰계수는 달라질 수 있다. 강한 외란은 5~25초 사이에 전체 고정이 0.5초 이상 지속됐을 때 한 번 적용한다. 측면은 0.60 m/s, roll과 yaw는 각각 1.40 rad/s의 속도 변화다. 적용되지 않은 사례와 회복 성공을 구분한다.

```bash
"${s10_eval[@]}" --holding-trial obs --wheel-friction 0.3 0.6 0.9 \
  --terrains flat up15 down15 rough3cm \
  --profiles initial_stop full_push_side_strong full_push_roll_strong full_push_yaw_strong \
  --output "results/v24_friction_push_$(date +%Y%m%d_%H%M%S)"
```
