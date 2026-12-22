# V17·V18 진단 지표 사용법

계측은 V17 Drive/Walk와 V18 Drive의 새 프로세스에서 자동 적용한다. 지표 계산은 학습 보상, 정책 관측, 전환 판정과 독립적이다.

## 어디서 보는가

V17·V18 키보드 재생의 Newton GL 화면에는 `S10 Speed` 패널이 기본으로 펼쳐진다. 최근 10초의 몸통 좌표계 vx·vy·yaw 명령(`cmd`)/실제(`act`)와 현재 정지 제어 상태를 표시한다. `act`는 시뮬레이터 정답을 읽은 진단값이며 Actor 입력이나 학습된 추정값이 아니다. Holding에서는 고정 바퀴각 대비 최대 오차도 표시한다. 리셋을 가로질러 그래프를 연결하지 않으며 `--no_control_plots`로 끌 수 있다. 상세 바퀴각·목표·토크·상태 그래프는 기존 Live Plots에 남긴다.

TensorBoard에서 `Metrics/base_velocity/` 아래를 펼친다. 콘솔은 기존 지표와 `Overview`만 출력한다. 상세 항목은 TensorBoard와 종료 보고서에 저장한다. 새 학습 옵션은 필요하지 않다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH .venv/bin/tensorboard --logdir logs/rsl_rl --port 6006
```

학습 종료 보고서의 `metrics/overview.csv`부터 보고 다음 파일을 구분해 읽는다.

| 묶음/CSV | 내용 |
|---|---|
| Overview / overview.csv | 이동 vx/yaw RMSE, Holding 실제 속도, 정지 변위, Holding 지연, Recovery 빈도, 최대 기울기, 토크 부담·포화, 종료 비율 |
| Tracking / tracking.csv | 이동/전진/후진/제자리 회전/결합 이동, 속도 구간별 세 축 명령·실제·편향·MAE·RMSE |
| State / state.csv | Moving, Deceleration, Holding, Recovery의 관측 시간과 점유율 |
| Stop / stop.csv | 진입·유지·Recovery·정지 구간 전체·전환 사건 |
| Posture / posture.csv | 전체/이동/정지/Holding/Recovery의 자세·폭·관절별 편차 |
| Actuation / actuation.csv | 다리 12관절·바퀴 4개 각각의 토크 RMS/최대, 속도, 포화, 행동/목표 변화 |
| Transition / transition.csv | 모드 전환 횟수와 전환 뒤 첫 정책 구간의 목표/토크 변화 |
| Contact / contact.csv | 지지 바퀴 수·접촉력·하중 분포·근사 지면/접촉점 속도 |
| Terrain / terrain.csv | 할당 지형 종류별 경험 시간·이동 추종·Holding 실제 속도, 평균 레벨 |
| Exposure / exposure.csv | 관측 시간과 정지 명령 경험 시간 |
| Failure / failure.csv | 종료·시간 제한·리셋 횟수, 비유한 실제 상태 표본 수 |
| Samples | 각 원시 지표의 유효 정책 표본 수 또는 완료 사건 수. TensorBoard 및 learning_curve.csv에 저장 |

## V18 Drive 학습과 발 위치·관절 자세

`Research-S10-Stage1V18-Drive`에서 다리는 계속 Actor가 제어한다. Holding에서는 진입 시의 바퀴각을 PD 목표로 사용하고, 직전 위치제어 토크를 0.15초 동안 보간한다. Recovery·재출발 시 바퀴 Actor가 즉시 복귀한다. V17의 XYZ 자이로, 기울기, 바퀴각 변위 판정과 센서 관측, 보상, PD 게인, PPO, 지형 승급 규칙을 사용한다. 자세 보상의 `hipx_weight=4.0`도 적용된다.

학습의 기본 에피소드는 20초다. 약 20%는 정지로 시작하고, 나머지는 직진·제자리 회전·복합 회전 중 하나로 시작해서 다음 명령에서 정지한다. 한 에피소드에 5–9초 정지 명령 구간 하나를 배치하고 그 뒤 이동 명령을 준다. 이동 명령 주기는 기존 4–8초이며, 4–8초 이동 뒤 5–9초 정지를 거친 경우에도 최대 17초에 재출발 명령이 들어온다. 정지와 회복은 기존 센서 판정을 따르고, 첫 학습에는 주기적 밀침을 적용하지 않는다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/train.py \
  --task Research-S10-Stage1V18-Drive \
  --viz none --num_envs 4096 --max_iterations 5000
```

학습 로그는 `logs/rsl_rl/s10_stage1_drive_v18/`에 저장된다. V18 학습·키보드 재생·정지 평가는 같은 바퀴 행동 클래스와 제어 계약을 사용한다. V17과 예전 V18 진단 설정은 별도 계약이다.

학습 중 TensorBoard에서 `Metrics/base_velocity/Posture/` 아래를 보면 된다. 학습 종료 후에는 `metrics/posture.csv`에 함께 저장된다.

| 묶음 | 비교할 값 |
|---|---|
| `ByCommand` | 직선·정지, 제자리 좌·우 회전, 전후진을 섞은 좌·우 회전의 다리별 값 |
| `ByTerrain` | 학습에 배정된 지형 종류별 제자리 회전·복합 회전의 다리별 좌우 편차, 힙 편차, 접촉 비율 |
| `wheel_center_body_{x,y,z}_m` | 각 바퀴 중심의 몸통 기준 평균 위치. +X는 앞, +Y는 왼쪽, +Z는 위 |
| `lateral_{inward,outward}_peak_m` | 다리별 설정 기준 위치 `nominal_xy`에서 안쪽·바깥쪽으로 최대로 벗어난 거리 |
| `{hipx,hipy,knee}_error_{abs,peak}_deg` | 각 관절이 기본각에서 벗어난 절대 편차의 평균과 최대 |
| `hipx_torque_rms_nm` | 각 다리의 적용 힙 외전축 토크 RMS |
| `contact_fraction`, `four_contact_fraction` | 기존 3 N 접촉력 판정 기준의 다리별 접촉 비율과 네 바퀴 동시 접촉 비율 |
| `clearance_when_unloaded_peak_approx_m` | 접촉력이 3 N 이하일 때 근사 지면과 바퀴 사이의 최대 간격. 평면 적합이 유효하고 바퀴 주변에 스캔 표본이 있을 때만 집계 |

각 묶음에서 몸통 roll·pitch 절대각, roll·pitch 합성 각속도 RMS, 관측 시간과 평균 배정 지형 레벨을 같이 본다. 먼저 `ByCommand/CombinedLeft`와 `CombinedRight`의 각 다리를 비교한 뒤, `ByTerrain`에서 평지와 경사의 차이를 확인한다. 접촉력과 근사 지면 간격의 표본 수를 같이 보면 부하가 잠깐 빠진 상황과 실제로 바퀴가 들렸을 가능성을 구분하는 데 도움이 된다. 집계는 정책 주기의 완료 에피소드 표본을 사용한다.

구체적인 원시 지표 이름과 `mean/rms/max/sum` 집계 방식은 실행 폴더의 `sensor_metrics_schema.json`에도 저장한다. 보고서에 `metrics/sensor_metrics_schema.json`으로 복사한다. 이전 학습 로그에는 새 상세 표를 만들지 않는다.

## 집계 기준

- 주기 계측은 정책 주기 50Hz다. 통계는 장치 메모리의 합·표본 수·최댓값으로 축적한다. 매 스텝 전체 환경 데이터를 CPU로 복사하지 않는다.
- 한 PPO logging iteration에 수집한 **종료 에피소드**들의 통계를 합친 후 계산한다. 예를 들어 RMSE는 `sqrt(sum(error²)/count)`다. 환경별 RMSE를 단순 평균하지 않는다.
- Isaac Lab이 리셋 사이에도 이전 `extras['log']`를 유지하므로, 같은 reset batch의 원시 통계를 반복 집계하지 않는다. iteration을 넘어 남은 이전 통계도 다시 세지 않는다.
- 해당 조건을 경험하지 않았으면 `Samples/...=0`이다. 평균·RMS·최댓값은 해당 iteration에 기록하지 않고, 누적 관측 시간과 사건 수는 0으로 기록한다. TensorBoard가 이전 점을 선으로 이어 보일 수 있으므로 Samples도 확인한다.
- `seconds`와 `*_count`는 해당 logging iteration에 합친 시간·횟수다. 부분 reset 수가 다르면 절댓값도 달라지므로 경험량과 함께 읽는다. Recovery 빈도는 정지 관측 시간 1분당 횟수도 제공한다.
- Moving 점유율의 분모는 전체 관측 시간이고, Deceleration/Holding/Recovery 점유율의 분모는 정지 명령 관측 시간이다.
- 보고서의 `tail_mean`은 마지막 500 iteration에 기록된 scalar의 산술평균이다. iteration 사이 표본 수까지 합쳐 재계산한 전역 RMSE나 전역 최고값이 아니다. `last_sample_count`의 기록 iteration도 별도로 표시한다.
- 리셋된 환경은 command metrics가 실행되기 전에 물리 상태와 action manager가 초기화된다. 따라서 종료 직전 마지막 물리 구간은 주기 계측에서 제외한다. 리셋 전후 위치/각도/행동을 이어 붙이지 않는다. 종료 횟수 자체는 별도로 기록하며 기존 `Episode_Termination/*`의 상세 원인도 유지한다.
- 여러 GPU를 사용할 경우 진단 통계는 rank 0의 로컬 환경 기준이며 rank 간 전체 표본 집계는 하지 않는다.

## 정지 상태별로 읽기

정지 명령과 Holding 상태는 다르다. 정지 명령은 기존 명령 deadband로만 정하며, 지표가 판정에 개입하지 않는다.

### Stop/Entry

- `first_holding_latency_s`: 정지 구간 시작부터 **첫** Holding 진입까지. Recovery 뒤 재진입은 이 지연에 중복 집계하지 않는다.
- `blocked_{gait,wheel,leg,gyro_xy,gyro_z,tilt}_fraction`: 정지 명령 중 Holding 밖에 있을 때 해당 활성 조건이 충족되지 않은 표본 비율. 여러 조건이 동시에 막을 수 있어 합이 1이 아닐 수 있다. Recovery 재진입 대기도 포함한다.
- `dwell_progress_fraction`: 진입 안정 조건의 연속 유지 시간 / 요구 유지 시간. 안정 조건이 끊기면 제어기의 기존 방식대로 진행도가 초기화된다.
- `entry_speed_mps`, `entry_wheel_speed_abs_radps`, `entry_tilt_deg`: 진입 순간 실제 몸통 속도, 바퀴 최대 절댓값 속도, 최대 roll/pitch 절댓값.
- 현재 `posture_no_wheel_exit`에서는 바퀴 진입 조건이 비활성이므로 `blocked_wheel_fraction=0`이 정상이다. 바퀴가 안 돈다는 의미가 아니다.

### Stop/Holding

- 실제 몸통 XY 속도·yaw 각속도, Holding 진입점 기준 XY 변위와 최고 변위, yaw 순변화 절댓값.
- 바퀴별 `reference_error_abs_rad=|q_hold-q|`와 정책 잔차. 고정 기준각과 정책이 더하는 목표를 구분한다.
- `dwell_completed_s`: Holding에서 실제로 나온 구간의 유지 시간. 아직 유지 중인 구간을 짧은 완료 시간으로 넣지 않는다.
- Holding에서도 Actor 잔차는 유지된다. 목표각 변화가 있으면 정책 잔차 때문인지, 상태 전환으로 기준각이 바뀌었는지 함께 본다.
- Holding 점유율이 높아도 바퀴가 잠긴 채 지면에서 미끄러지면 정지 성능이 좋다고 판단할 수 없다.

### Stop/Recovery

- `cause_{gyro,wheel,displacement,tilt}_count`: 실제 Holding→Recovery 전환 순간의 활성 원인. dwell 시간까지 충족한 원인만 센다. 동시에 발생하면 모두 기록한다.
- 현재 규칙에서 바퀴 속도 단독 원인은 비활성이다. `displacement`는 몸통 이동 거리가 아니라 **바퀴 고정각 오차**다.
- `duration_s`, `max_tilt_deg`, `max_displacement_m`: Holding에 복귀한 Recovery 사건만 집계한다. 미완료 사건은 별도 count로 남긴다.
- `holding_dwell_before_recovery_s`: Recovery 직전 Holding 체류 시간. 매우 짧은 체류가 반복되면 왕복 전환을 의심할 수 있다.
- `returned_fraction_of_entries`: 관측한 진입 중 Holding 복귀 비율이다. 이동 명령으로 중단되거나 리셋으로 관측이 끝난 사건도 진입 수에는 포함되므로 성공/실패율로 해석하지 않는다.

### Stop/WholeSegment 및 Stop/Events

- 하나의 정지 구간은 정지 명령의 연속 구간이다. Holding/Recovery를 반복해도 원점을 다시 잡지 않는다.
- 정지 시작점 대비 최종 변위, 최대 변위, XY 누적 이동 거리, 관측 지속 시간, yaw 순변화 절댓값을 기록한다. yaw는 quaternion Euler yaw의 연속 차이를 누적하며 body yaw 각속도를 적분한 값과 구분한다.
- `WholeSegment` 완료 통계는 이동 명령으로 끝난 정지 구간만 집계한다. 리셋으로 끝난 구간은 `segments_censored_reset`이며 진입 실패로 단정하지 않는다.
- `segments_without_holding`은 이동 명령으로 끝날 때까지 첫 Holding이 없었던 완료 구간 수다.
- 이동 명령에 의한 Holding 이탈은 `holding_exits_move`, Recovery 중 이동 재개는 `recovery_interrupted_move`로 분리한다.
- 정지 구간 시작 시점과 각 Holding 재진입 시점의 원점을 분리해, 재진입마다 기준각을 새로 잡으며 전체 위치가 흐르는 경우도 확인한다.

## 이동·자세·구동

- 모든 추종 오차는 보상과 같은 몸통 좌표계의 실제 속도−유효 명령이다. 편향이 음수이면 양의 명령에서 지속적으로 느릴 가능성이 있다. 후진에서는 부호와 명령을 함께 읽는다.
- 선속도 구간은 `[0,.05)`, `[.05,.3)`, `[.3,.6)`, `[.6,1)`, `[1,∞)`m/s다. 정지 명령은 제외하며 첫 구간에는 제자리 회전이 들어갈 수 있다.
- `Posture`의 절댓값 roll/pitch는 세계 수평 기준이다. 경사에서 0을 목표로 해석하지 않는다. `body_ground_normal_angle_approx_deg`는 근사 지면 법선과 몸통 위쪽 축의 각도다.
- 관절 편차는 현재 기본각 기준, 좌우 대칭 차이는 hipx 부호를 반전한 좌우 관절각 차이의 평균 절댓값이다. 규제나 성공 조건이 아니다.
- 토크 포화는 strength 적용을 제거한 출력과 요청 토크의 차이로 계산하여 토크-속도 제한에 의한 clipping도 포착한다. 정적 한계 사용률은 출력/(정적 한계×strength)이며 동적 한계 사용률과 구분한다.
- actuator 관절 인덱스를 사용해 다리 순서와 actuator 내부 배열 순서가 달라도 대응시킨다.
- applied torque jump는 마지막 물리 substep에서 읽은 **50Hz 표본 간 차이**다. `unclipped_torque_target_jump`는 같은 q/qd에서 목표 변경으로 계산한 요청 토크 변화로 실제 적용 토크와 다르다. 200Hz 순간 충격을 이 값으로 확정하지 않는다.

## 접촉·지형 근사값의 한계

- 접촉은 현재 접촉력 크기 >3N, 하중 불균형은 네 바퀴의 |세계 Z 접촉력| 최대−최소를 합으로 나눈 값이다. 지면 법선 방향 힘의 정확한 분배가 아니다.
- 높이 ray의 바퀴별 최근접 유효 점 4개로 평면을 맞춘다. 퇴화하거나 ray가 무효면 평면 값은 누락한다. 평면 잔차 >.01m면 지면 법선/접촉점 속도에 대한 평면 가정이 부적절하다고 표시한다. 이 .01m는 계측 유효성 기준이며 제어 임계값이 아니다.
- `tangent_speed_approx_mps`는 반지름 .081m 원형 바퀴와 근사 법선을 가정한 접촉점 속도다. link 원점 속도와 바퀴 강체 각속도를 사용해 순수 구름의 회전을 제거한다. COM 속도를 원점 속도로 대체하지 않는다. 실제 contact manifold 측정이나 실물 센서 추정값이 아니다.
- 지형 종류는 생성기의 curriculum 열 배정 기준이다. 로봇이 경계를 넘어간 뒤 현재 접촉 지형을 재인식한 값이 아니다. 랜덤 열 배정의 정확한 대응을 알 수 없으면 종류별 통계를 생략한다.

## 고정 평가·조작 로그의 상세 분석

새 `control_snapshot`은 기존 필드를 보존하고 `diagnostic_*` 필드를 추가한다. 기존 물리 trace는 별도로 유지한다. 고정 평가의 `summary.json`에는 조건별 추종과 상태별 평균/중앙값/P95/최대, 정지 구간, 모드 전환, Recovery 구간, 고정 명령 응답이 추가된다.

명령 응답은 vx 오차 .05m/s 또는 yaw 오차 .10rad/s 이내를 .20초 연속 충족하는 최초 확인 시간이다. 도달하지 못하면 null이며 0초로 처리하지 않는다. 이 범위는 평가 정의일 뿐 보상·승급·제어 조건이 아니다.

이미 저장한 NPZ 또는 키보드 CSV만 오프라인 분석할 수도 있다. 시뮬레이터와 정책을 실행하지 않는다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH .venv/bin/python scripts/export_sensor_metrics.py \
  --trace results/새_평가/trace.npz --dt 0.02 --output results/새_평가_metrics
```

조작 로그는 `--trace .../trace.csv`로 바꾼다. 출력 폴더는 새 경로여야 한다. `metrics.json`과 정지/전환/회복/응답별 CSV를 만든다. 예전 trace에 없던 관절 토크나 guard 원인은 복원하지 않는다.

## 검증 범위

CPU 합성 자료로 조건별 표본 가중, RMSE, 상태 시간, 실제 dwell 원인, 부분 reset, reset 텔레포트 차단, 정상 이동 이탈, 미완료 사건, 순수 구름과 근사 slip, actuator 관절 인덱스, 로거 중복 방지, 보고서 분리를 검사한다. 실제 GPU 실행 비용·학습 성능·물리 정지 성능은 이 검증에 포함하지 않는다.
