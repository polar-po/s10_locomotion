# 정지·회복 고정 평가

`scripts/evaluate_stop_recovery.py`는 저장된 Drive 정책을 평가한다. 기본 Task는 `Research-S10-Stage1V17-Drive`다. 기본 제어기 `baseline`은 각 Task에서 학습한 제어를 적용한다. V18 체크포인트는 `--task Research-S10-Stage1V18-Drive --stop-controller baseline`으로 평가하면 학습 때와 같은 바퀴 Holding이 동작한다. 바퀴 제어 대조군은 V17 평가 인스턴스에 적용한다.

체크포인트 없이 V21 제어기 인계를 확인할 때는 [학습 전 인계 검사](stage1_v21.md#학습-전-인계-검사)를 따른다. `--holding-check`를 사용하면 전용 32조건과 물리 주기 기록이 적용된다.

## 실행

현재 정책 전체 검사:

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --checkpoint logs/rsl_rl/s10_stage1_drive_v17/2026-12-17_15-43-57/model_4999.pt \
  --physics-trace --viz none \
  --output "results/stop_recovery_$(date +%Y%m%d_%H%M%S)"
```

기본은 10지형×16이력×3반복=480조건이다. 같은 검사 시간끼리 최대 16환경씩 묶어 31개 묶음을 **별도 프로세스로 순차 실행**한다. 각 묶음이 끝날 때 원본 trace와 통계를 저장하고 보고서를 갱신한다. 중단 시 완료된 묶음은 남는다. `status.json`은 진행 중이던 묶음 번호, 단계, 실패 시 예외와 종료 코드를 기록한다. `worker_logs/batch_NNN.log`에는 자식 프로세스의 표준 출력과 오류를, `failure.log`에는 부모의 예외 전문을 남긴다. 재실행할 때는 새 출력 폴더를 지정한다.

## 같은 체크포인트로 다리와 바퀴를 따로 비교

먼저 평지에서 바퀴 제어를 동일하게 두고 정지 중 다리 목표만 비교한다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --checkpoint logs/rsl_rl/s10_stage1_drive_v17/2026-12-17_15-43-57/model_4999.pt \
  --stop-controller fixed_pd --leg-controller actor nominal_pd \
  --suite diagnostic --terrains flat --repeats 1 --batch-size 8 --physics-trace --viz none \
  --output "results/stop_legs_$(date +%Y%m%d_%H%M%S)"
```

각 후보 10조건이다. `nominal_pd`는 정지 명령 동안에만 다리 Actor 잔차를 0.15초에 걸쳐 줄여 기존 기본각 PD로 만든다. 재출발하면 Actor 다리 목표를 부드럽게 복귀시킨다. 이 대조군의 목적은 다리 잔차의 영향을 확인하는 것이다.

다리가 기존 Actor인 조건에서 바퀴만 비교하는 예시다. 첫 검사의 정적 다리 대조군까지 다시 교차해서 보려면 `--leg-controller actor nominal_pd`를 사용한다.

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --checkpoint logs/rsl_rl/s10_stage1_drive_v17/2026-12-17_15-43-57/model_4999.pt \
  --stop-controller fixed_pd soft_pd soft_reanchor_pd \
  --suite diagnostic --repeats 1 --batch-size 8 --physics-trace --viz none \
  --output "results/stop_wheels_$(date +%Y%m%d_%H%M%S)"
```

| 후보 | 정지 바퀴 제어 |
|---|---|
| `baseline` | 원래 V17 동작 |
| `holding_pd` | 기존 실험 대조군. Holding에서만 Actor 바퀴 잔차를 제거한다. |
| `holding_blend_pd` | 기존 Holding·Recovery 판정을 사용한다. Holding 진입 시 직전 바퀴의 위치제어 토크를 고정각 PD 목표로 0.15초간 이어준다. 감쇠는 매 물리 스텝 계산하고 Holding 해제 즉시 Actor 바퀴 제어가 복귀한다. |
| `holding_blend_xy_pd` | 동일한 홀드 진입 보간을 사용한다. Recovery에 쓰는 자이로 크기만 XYZ에서 roll·pitch로 바꾼다. 각속도 임계값과 유지 시간, 기울기 한계와 바퀴각 변위 조건을 공유한다. |
| `holding_blend_recovery_pd` | `holding_blend_pd`의 XYZ Recovery 판정과 진입 보간을 사용한다. Holding에서 Recovery에 들어갈 때, 직전 위치제어 토크를 Actor 위치제어 목표까지 0.15초간 연결한다. 새 이동 명령이 오면 Actor 바퀴 제어를 즉시 적용한다. |
| `fixed_pd` | 감속 중에는 D를 사용한다. 첫 Holding 각도를 잡고 Recovery와 재진입을 거쳐 정지 명령이 끝날 때까지 유지한다. |
| `soft_pd` | `fixed_pd`와 같은 기준각을 유지하고 Recovery에서만 P를 낮춘다. |
| `soft_reanchor_pd` | `soft_pd`와 같이 Recovery에서 P를 낮추고, 자세가 다시 안정돼 Holding에 재진입하면 그때의 각도를 잡는다. |

`fixed_pd`, `soft_pd`, `soft_reanchor_pd`는 자세 판정을 공유한다. roll/pitch 각속도 또는 기존 절대 기울기 조건으로 Recovery에 들어간다. 정지 감쇠 `-Kd*qd`는 물리 스텝마다 계산하고, 모드가 바뀔 때 **P 항만** 0.15초 동안 연결한다. 이전 검사의 전체 토크 변화율 제한 후보 `continuous_pd`는 퇴역했다. 현재 Actor 관측에는 평가 제동이 사용하는 기준각을 전달한다.

`--recovery-kp-scale` 기본 0.25는 soft 후보의 Recovery 중 P 비율이다. `--recovery-gyro-xy` 기본 0.5rad/s는 `fixed_pd`와 soft 후보에서 사용하는 Recovery의 roll/pitch 각속도 조건이다. `--recovery-tilt-deg`를 0보다 크게 주면 마지막 Holding 자세 대비 roll/pitch 편차가 해당 각도보다 크고 계속 커질 때 각속도 조건을 사용한다. 기존 절대 기울기 조건은 이 옵션과 독립이다. 먼저 같은 조건에서 한 값씩 바꾸고, 지형과 외란 방향을 바꿔 다시 확인한다.

## 바퀴 홀드 진입만 비교

두 후보 모두 다리를 Actor로 제어한다. 감속·이동·회복 중에는 바퀴도 Actor를 사용한다. 기존 정책의 Holding 기준각과 전환 조건을 공유하므로 차이는 Holding 진입 때의 위치제어 토크 보간이다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --checkpoint logs/rsl_rl/s10_stage1_drive_v17/2026-12-17_15-43-57/model_4999.pt \
  --stop-controller holding_pd holding_blend_pd --leg-controller actor \
  --terrains flat down8 down15 up15 cross_left10 cross_right10 rough3cm \
  --profiles initial_stop restart turn_left \
  --repeats 1 --batch-size 8 --physics-trace --viz none \
  --output "results/stop_holding_entry_$(date +%Y%m%d_%H%M%S)"
```

외란 없이 후보당 21개 조건을 비교한다. `holding_entry_wheel_torque_step_max_nm`은 Holding 진입 직후 한 정책 주기 안에서 인접한 물리 샘플의 최대 적용 토크 변화다. `physics.npz`의 `spring_blend_fraction`과 위치·감쇠 토크는 보간 후보의 실제 파형 확인에 사용한다. 토크 변화량과 함께 정지 구간의 전체 변위, 실제 정착 시간, 다리 관절 속도, Holding·Recovery 전환 횟수를 확인한다.

## Recovery 자이로 판정 비교

앞 명령의 바퀴 후보를 `--stop-controller holding_blend_pd holding_blend_xy_pd`로 지정한다. 두 후보 모두 다리를 Actor로 제어하며, 바퀴 진입 보간과 Recovery 이후 Actor 복귀 방법을 공유한다. `summary.json`의 Recovery 원인과 함께 `comparison.csv`에서 최초 리셋·이탈, 누적 변위, 실제 정착 구간과 정착 자세 유지 시간을 비교한다. Recovery가 줄어도 더 오래 흐르면 그 조건은 개선으로 집계하지 않는다.

## Recovery 전환 토크 비교

`holding_blend_recovery_pd`는 기존 `holding_blend_pd`와 동일한 지형·이력·반복·seed에서 비교한다. `holding_to_recovery_wheel_torque_step_max_nm`은 Recovery 진입 직후 한 정책 주기 안에서 인접한 물리 샘플의 최대 적용 토크 변화다. 편한 전환과 실제 정착을 각각 확인하며, 누적 변위와 이탈을 함께 확인한다.

| 검사 묶음 | 구성 |
|---|---|
| `--suite standard` | 기존 16개 이력. 기본값이다. |
| `--suite diagnostic` | 120초 초기 정지, 전진·후진·회전 후 정지, 재출발, Holding 중 외란, 고정 시각 외란, 감속·정착 중 외란을 대표하는 10개 이력이다. 전체 10지형에서 반복 1회면 후보당 100조건이다. |
| `--suite extended` | 기존 이력에 부호가 다른 전후·좌우 선속도 외란과 roll/pitch/yaw 각속도 외란, 약/강 강도, 감속·정착 중 외란을 포함한다. 전체 40개 이력이다. 전체 10지형에서 반복 1회면 후보당 400조건이므로 `--terrains` 또는 `--profiles`로 먼저 좁혀 볼 수 있다. |

후보 배열의 곱을 실행한다. 다리나 바퀴 후보가 여러 개면 후보 디렉터리별 보고서와 루트의 `comparison.csv`가 생성된다. 비교는 같은 `case_id`끼리 한다. `--plan`은 후보당 및 전체 조건 수를 출력한다.

원본에는 적용된 바퀴 토크, 새 후보의 P/D 요청 토크, 실제 위치 목표와 기준각을 기록한다. 비교표에는 Holding 중 다리 관절 속도 RMS, 정지 RMS 속도, 끝 5초 변위와 내리막 방향 변위, 외란 직후 최대 변위·기울기 변화 및 정착 시간이 남는다. 외란 직후 결과에는 실제로 관측한 시간도 남기므로 조기 종료 조건을 구분할 수 있다.

전체 실행 전에 평지의 장시간 초기 정지만 확인할 수 있다:

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --checkpoint logs/rsl_rl/s10_stage1_drive_v17/2026-12-17_15-43-57/model_4999.pt \
  --terrains flat --profiles initial_stop --repeats 1 \
  --physics-trace --viz none --output results/stop_recovery_flat_01
```

다음 학습의 결과는 `--checkpoint`만 해당 새 파일로 바꾸고 출력도 새 폴더를 쓴다. 다른 Task는 `--task`도 일치시킨다. 제어 계약이 다르면 거부하며 임의 우회·자동 변환하지 않는다. 기본값 5000회 학습은 변경하지 않는다. 실행 중인 학습이 있으면 물리 평가는 거부한다.

물리·정책 추론·결과 파일 생성 없이 계획만 확인:

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py --plan
```

`--plan --checkpoint ...`는 체크포인트의 설정 계약을 CPU에서 읽어 대조하지만 Actor 추론은 하지 않는다. `--batch-size`는 1~64로 바꿀 수 있다. 같은 조건 목록과 seed면 묶음 크기를 바꿔도 지형 메시·초기 자세·평가 입력이 같다. GPU 물리의 수치적 결과까지 비트 단위로 같다고 보장하는 뜻은 아니다.

## 지형과 입력

지형은 40×8m의 독립 타일이다. 학습 지형 생성기와 분리하며, 각 검사 로봇은 지정된 타일 하나에 배정한다. 타일 경계 0.6m 이내까지 가면 `escaped`로 종료 집계한다. 프로토콜 2부터 평가용 타일 경계를 단독으로 적용하며 자세 등 기존 실패 조건은 유지한다. 프로토콜 4는 평지만 있는 묶음도 MJWarp에서 초기화할 수 있도록 타일의 옆면과 밑면을 닫는다. 기존 상면과 같은 seed의 초기 자세는 그대로다.

| 이름 | 표면 |
|---|---|
| flat | 평지 |
| up8 / down8 | 월드 X 방향 ±8° 경사 |
| up15 / down15 | 월드 X 방향 ±15° 경사 |
| cross_left10 / cross_right10 | 월드 Y 방향 ±10° 횡경사 |
| rough1cm / rough3cm | 높이 ±1cm / ±3cm, 간격 20cm의 선형 보간 요철 |
| waves3cm | 높이 진폭 3cm, 파장 2m의 파형 |

경사는 중앙 평탄부가 없는 평면이다. 초기 정지 검사도 실제 경사 위에서 시작한다. 요철은 프로토콜·seed·지형·반복 번호로 생성한 로컬 RNG를 사용하며, 서로 다른 명령 이력은 같은 지형·초기 자세를 공유한다. 반복별 초기 위치 XY ±2cm, roll/pitch ±.01rad, yaw ±.03rad를 결정론적으로 바꾼다. 다리는 기본 관절각, 몸통은 수평에 가까운 자세로 표면보다 안전한 높이에 놓아 중력 안착하게 한다. 초기 낙하·안착은 initial_stop 검사에 포함한다.

| 이력 | 시간과 명령 |
|---|---|
| initial_stop | 0명령 120초 |
| forward_03 / forward_08 / forward_15 | 2초 안착 → 각각 vx .3/.8/1.5m/s 6초 → 0명령 30초 |
| backward_08 | 2초 안착 → vx −.8m/s 6초 → 0명령 30초 |
| turn_left / turn_right | 2초 안착 → yaw ±.8rad/s 6초 → 0명령 30초 |
| combined_left / combined_right | 2초 안착 → vx .6m/s + yaw ±.5rad/s 6초 → 0명령 30초 |
| speed_change | vx .3→1.0→.3m/s → 0명령 30초 |
| reverse_stop | vx .8→−.8m/s → 0명령 30초 |
| restart | vx .8m/s 6초 → 정지 20초 → vx −.3m/s 6초 → 정지 30초 |
| push_forward / push_side | 정지 중 몸통 X/Y 선속도 +.3m/s 순간 증가 |
| push_roll / push_pitch | 정지 중 몸통 X/Y 각속도 +.7rad/s 순간 증가 |

명령은 보간 없는 계단 입력이고, 실제 정지 여부는 기존 command deadband가 판정한다. 외란을 제외한 이동 이력의 최초 2초 정지 구간은 본 정지 통계에서 제외하고 raw trace에는 남긴다. 속도 명령만으로 사전 속도가 도달했다고 가정하지 않는다. 정지 직전 1초의 실제 vx/vy/yaw 평균과 직전 명령을 각 정지 구간에 저장한다.

기존 외란은 5~20초 사이에 Holding을 1초 유지한 첫 시점에 적용한다. 새 고정 시각 외란은 후보의 모드와 관계없이 같은 시각에 적용하고 직전 상태를 남긴다. 그 순간의 몸통 축 벡터를 월드 축으로 변환해 root 속도에 더한다. 지속 힘/토크 실험이 아니다. Holding을 기다리는 외란은 조건을 충족하지 못하면 미실시로 기록한다. 외란은 해당 시점 행동을 계산한 **뒤**, 물리 스텝 **전**에 적용하며, Actor는 다음 정상 관측에서 반응한다. 이 때문에 관측 이력이나 FSM을 추가로 전진시키지 않는다.

## 읽는 순서와 지표

1. `status.json`: 전체 완료·중단 여부, 완료한 묶음 수.
2. `report.md`: 지형×이력별 요약과 해석 기준.
3. `overview.csv`: 개별 조건별 정지 RMS·변위·상태 점유율·Recovery 빈도·실패·토크.
4. `by_terrain_profile.csv`: 반복 평균과 유효 조건 수·미정착 구간 수·외란 실시 수.
5. `stop_segments.csv`: 정지 명령 구간별 진입 속도·Holding 지연·실제 정착·최종/최대 변위·경로 길이·yaw 변화·말미 속도.
6. `holding_intervals.csv` / `recovery_intervals.csv`: 상태 유지 시간·개별 구간 변위·속도·토크·고정각 오차·정책 잔차. 해당 상태가 발생한 경우에 생성한다.
7. `impulses.csv`: 적용/미실시, 실제 정착 시간, Recovery 발생 여부, Holding 재진입 시간.
8. `summary.json`: 위 내용과 상태별 관절·바퀴·접촉·미끄럼 상세 분포, 전환 원인, 관측 종료 사유.
9. `plots/`: 실패·Recovery 반복·변위가 큰 최대 6조건의 속도·상태·바퀴 오차/잔차·자세·토크 PNG.

각 `batch_NNN/trace.npz`에는 50Hz 명령·몸통 정답·고정각·바퀴각·행동·목표 변화·토크·접촉·guard·Recovery 원인·유효 표본 마스크를 저장한다. `--physics-trace`를 쓰면 `physics.npz`에 물리 주기(현재 200Hz) 바퀴 속도·각도·요청/적용 토크·목표·기준각·상태·유효 마스크도 남긴다. 리셋을 횡단해 연결하지 않는다.

**실제 정착**은 몸통 XY 속도≤.05m/s, |yaw 속도|≤.10rad/s, gyro XY norm≤.15rad/s를 1초 연속 유지한 **확인 시점**이다. Holding 판정과 별개이며, 평가용 기준만 추가한 것이다. 이후 다시 흔들릴 수 있으므로 quiet 점유율·말미 속도·최대 변위도 함께 읽는다. 지면 경사를 고려해 world roll/pitch=0을 정착 조건으로 요구하지 않는다. world 기울기와 근사 지면 법선 대비 몸통 각도는 별도로 기록한다.

도달하지 못한 시간은 null/빈칸으로 둔다. 시간 평균은 도달한 표본만 포함하므로 유효 조건 수·미도달 수·실패 수를 같이 읽는다. 외란 뒤 실제로 안정됐으나 Recovery에 나가지 않았다면 실제 정착은 측정하되 Holding ‘재진입’ 시간은 null이다. Recovery 미발생·외란 미실시를 회복 성공률 100%로 바꾸지 않는다.

첫 reset·타일 이탈·비유한 상태 이후는 해당 조건의 측정에서 제외한다. 자동 reset 뒤에는 정책이 다시 움직이더라도 새 성공 에피소드로 합치지 않는다. reset 원인은 TerminationManager의 활성 조건 이름으로 남긴다. `completed`는 지정 시간까지 관측했다는 뜻이며 성공 인증이 아니다. 정지 명령 전체의 변위와 개별 Holding 기준 변위를 함께 남겨, 재진입마다 기준을 잡으면서 전체가 흐르는 현상을 숨기지 않는다.

## 비교와 범위

동일 `protocol_sha256`의 보고서끼리 비교한다. 프로토콜 3은 고정 시각 외란, 다리 대조군과 새 바퀴 후보, 추가 지표를 도입했다. 기본 명목 물성·관측 노이즈OFF·actuator 목표 전달 지연0·배터리 중간값·평균 행동이며, 기준각 센서 지연과 학습된 제어 방식은 그대로다. 물성 DR 전체·센서 잡음·실물 온도·지속 외력의 강건성 검사는 별도다. CPU 검증을 실제 정지·회복 성능으로 표현하지 않는다.

`metadata.json`은 체크포인트 SHA256·제어 계약·프로토콜/기준·모든 조건·초기 자세 seed·평가 소스 SHA256을 저장한다. 새로운 기준·조건을 도입할 때는 프로토콜 버전을 구분한다. 기존 결과를 다시 계산해 덮어쓰지 않는다.

## 구현 검증

CPU/합성 검사로 지형 메시와 경사 방향·높이 범위·RNG 독립성, 명령 변경 시점, Holding 외란 조건, 설정/제어 계약 보존, 실제 사전 속도 집계, 정착 dwell, 미도달·reset·외란 미실시, 보고서/PNG 생성, 부모/자식 CLI 경로, 설치된 RSL-RL 호환 설정, 합성 환경 루프의 외란 적용 순서·횟수·reset 이후 제외를 검사한다. 기존 정책의 Actor 추론이나 물리 시뮬레이션은 에이전트가 실행하지 않는다.

최초 프로토콜의 검증 범위와 소스 해시는 [검증 기록](stop_recovery_validation.json)에 남겨 두었다.


## V19 감속 탐색 비교

`--deceleration-noise mean sampled`로 이동 후 감속에서만 평균 행동과 체크포인트의 탐색 배율을 비교한다. V19의 `sampled`는 모델에 저장한 학습 분포를 확인하며, 과거 해시만 있는 모델은 알려진 배율과 일치할 때만 해석한다. `legacy_sampled`는 다리 0.5배·바퀴 1배로 고정한다. 실제 배율은 각 후보의 `metadata.json`에서 확인한다. 새 모델과 이전 모델은 각각 학습 당시의 Holding 행동 관측 방식을 사용한다. [V19 학습과 진단](stage1_v19.md)도 참고한다.
