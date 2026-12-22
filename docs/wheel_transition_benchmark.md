# V17 바퀴 PD·상태 전환 검사

실행 진입점은 `scripts/check_wheel_transitions.py`다. 학습 설정·기존 검사·기존 결과를 수정하지 않는 별도 검사다. 구현 중에는 CPU 검사만 수행하며 물리 실행은 사용자가 한다.

## Holding 진입·Recovery 조건 비교

바퀴가 굴러가더라도 자세가 안정되면 Holding에 진입하는 후보를 추가했다. 사용자 비교 실행 후 `posture_no_wheel_exit`를 V17 Drive/Walk 기본 규칙으로 채택했다. 공통 factory를 통해 학습·재생·평가·검사가 같은 규칙을 선택한다. 보상·게인·PPO·기본5000회는 유지한다.

다음 한 명령으로 기존 방식과 후보4개를 **별도 프로세스에서 순차 비교**한다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/check_wheel_transitions.py \
  --transition-sweep --viz none --output results/v17_holding_rules_01
```

|결과 폴더 / 규칙|진입 시 바퀴 속도 조건|바퀴 속도에 의한 Recovery|바퀴각 변위에 의한 Recovery|
|---|---|---|---|
|`original`|ON|ON|ON|
|`posture_all`|OFF|ON|ON|
|`posture_no_wheel_exit`|OFF|OFF|ON|
|`posture_no_displacement_exit`|OFF|ON|OFF|
|`posture_only`|OFF|OFF|OFF|

후보 간 바퀴 Kp10/Kd.25/기준각 지연5ms와 그 외 임계값·유지 시간은 같다. 사용자가 게인·지연을 명시하면 해당 값으로 다섯 규칙을 모두 비교한다. 원래 게인 비교용 `--sweep`과 함께 사용할 수 없다. 계획만 보려면 `--plan`을 추가한다.

새 네 후보는 **첫 Holding 진입과 Recovery에서의 재진입 모두** 바퀴 속도를 요구하지 않는다. 정지 명령, 스윙 완료, 다리 관절 속도, gyro XY/Z, 허용 기울기와 .20초 지속 조건은 유지한다. Holding 동안 기준각을 계속 현재각으로 갱신하지 않는다. 새 이동 명령은 즉시 Moving으로 전환한다. 큰 기울기 및 gyro에 의한 Recovery는 모든 후보에서 유지한다. 몸통 선속도·접촉 정답은 모드 판정에 쓰지 않는다.

각 규칙마다 평지·±8°·±15°에서 자연 상태 머신11개 시나리오, **55환경×22초**를 검사한다. 강제 Holding 조건은 제외한다. 기존 정지·정/역방향 재출발·잔여 속도·명령 경계·외란9개에 다음 두 조건을 더했다.

- 실제 Holding 후 월드 X 선속도 **+.80m/s** 순간 증가.
- 실제 Holding 후 월드 X 각속도 **+3.0rad/s** 순간 증가.

강한 입력도 Recovery 발생을 보장하지 않는다. 외란은4초 이후 Holding이 확인될 때 한 번 주며 미진입 시 미실시로 남긴다. 지속적인 힘/토크를 가하는 실험이 아니다. 정책 없이 다리는 기본자세 PD, 바퀴는 지정 행동을 사용하므로 학습된 회복·보행 성능을 검증하는 실험도 아니다. Walk에서는 clock/스윙 완료 판정은 작동하지만 다리 행동0이 실제 보행 궤적을 재현하지는 않는다.

결과는 규칙별 원본 파형·`summary.json`·`report.md`, 전체 `comparison.csv`에 저장한다. `transition_sweep_plan.json`에 규칙·동일 입력 조건을 남긴다. 초기2초 안의 진입/해제를 숨기지 않도록 다음을 추가했다.

- `first_holding_time_s`, `all_transitions`, `all_transition_counts`: 최초 진입과 전체 전환. 기존 `transitions`/`transition_counts`는 종전처럼2초 이후 집계를 유지한다.
- `holding_intervals`: Holding 유지 시간·구간 변위·종료 원인. 짧은 Holding과 Recovery의 반복을 확인한다.
- `whole_test_max_displacement_m`: 초기 제동을 포함한 전체 최대 수평 변위. 리셋이 있으면 이어 붙이지 않고 `null`이다.
- `whole_test_applied_torque_peak_nm`, `whole_test_max_abs_tilt_deg`, `whole_test_torque_clipped_sample_fraction`: 첫2초까지 포함한 토크·자세·토크 제한 기록.
- `entry_guard_raw_ok`와 `entry_guard_ok`: 기존 임계값의 원시 판정과 실제 활성 조건. 속도 조건OFF가 바퀴 속도0으로 잘못 해석되지 않게 한다.
- `recovery_signal_raw`와 `recovery_signal`: gyro/바퀴 속도/바퀴각 변위의 초과 신호와 활성 신호. `gyro`, `leg_qd`, `held_q`, dwell 이력도 저장한다. 큰 기울기는 별도 즉시 해제 조건이다.

체크포인트와 다른 규칙을 함께 사용할 수 없다. 기존 방식으로 학습한 정책이 변경된 전환에 적응했다고 해석하는 것을 막는다. 단일 후보만 보려면 예를 들어 `--suite transitions --transition-rule posture_no_wheel_exit`를 사용한다. `--transition-rule`을 생략하면 Task의 현재 기본값을 사용한다. 과거 방식을 재검사하려면 `--transition-rule original`을 명시한다. 이 실험의 ON/OFF 결과로 최종 제어 조건을 자동 선택하지 않는다.

## 실행

현재 후보 하나를 검사한다. 기본 Task는 V17 Drive, 기본값은 Kp=10, Kd=.25, 기준각 지연5ms다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/check_wheel_transitions.py \
  --viz none --output results/v17_wheel_transitions_01
```

게인·지연까지 비교하려면 다음 **한 명령**을 사용한다. 총6개 후보를 별도 프로세스로 순서대로 실행한다. 새 결과 폴더가 필요하며 중간 실패 시 다음 후보를 진행하지 않는다.

```bash
env -u PYTHONPATH uv run --locked python scripts/check_wheel_transitions.py \
  --sweep --viz none --output results/v17_wheel_sweep_01
```

후보는 기본값, Kp5/20, Kd.125/.5, 기준각 지연15ms다. 한 번에 한 변수만 바꾸는 탐색 후보이며 검증된 추천값이 아니다. 결과를 보고 유망한 범위를 좁힌다. 조합 효과까지 검증하는 전수 탐색은 아니다. 시뮬레이션 없이 계획만 출력하려면 `--plan`을 추가한다. `--angles 0`으로 평지만 먼저 검사할 수 있다.

## 실제 입력과 분리 조건

각 후보는 평지·±8°·±15°에서 16개 시나리오, 총80개 환경을22초씩 병렬 실행한다. 최초2초는 안착 구간이며 물리 파형은 처음부터 저장한다. 기본 검사에 신경망·PPO·속도 추종 제어기는 없다. 다리 행동은0으로 기본 관절각 PD를 유지하고 바퀴만 지정 행동을 입력한다.

|구분|조건|의미|
|---|---|---|
|지연 기준각 분리|행동0 / ±.10 / ±.30 펄스|자동 Holding을 막고 지연 기준각만 사용한다. 정·역방향 구동과 행동 제거 후 감속을 확인한다.|
|고정 기준각 분리|행동0 / +.10 잔차1초 / 작은·큰 외란|2초에 현재 바퀴각을 강제로 고정한다. 기본 scale에서 잔차 스텝은+.02rad다. Recovery 전환도 막으므로 PD 자체의 응답만 본다.|
|실제 상태 머신|정지 / 낮은·높은 행동으로 이동→정지→역방향→정지|모드를 강제로 바꾸지 않는다. 명령 크기는 고정 입력의 방향/상태를 지정할 뿐 목표 속도를 보장하지 않는다.|
|실제 상태 머신 외란|Holding 후 선속도+.05/+.30m/s 또는 각속도+.70rad/s|4초 이후 실제 Holding에 들어간 경우에만 외란을 준다. 끝까지 진입하지 못하면 외란 미실시로 기록한다. 회복 발생을 보장하지 않는다.|
|정지 시 초기 속도|2초에 정지 명령과 선속도+.10/+.50m/s 주입|2초 전에는 이동 명령으로 Holding 진입을 막는다. 명령 전환과 초기 속도를 분리해서 기록한다.|
|명령 경계|vx .045/.055, yaw .09/.11을 .1초마다 교대|deadband 양쪽의 결정론적 명령 변경이다. 실제 센서 잡음 실험이 아니다.|

외란은 **월드 X축 root 속도 순간 증가**다. 각속도도 월드 X축이다. 힘이나 토크를 지속적으로 가하는 실험이 아니며 IMU 축의 각속도 값을 강제로 맞추는 것도 아니다. 명목 물성·관측 잡음OFF·actuator 목표 전달 지연0·배터리 중간값 조건이다. 기준각 센서 지연과 정책20ms 목표 유지는 남는다.

`guard_checks.json`은 실제 상태 머신에 임계값±1%의 **합성 센서 입력**을 넣는 CPU 판정 검사다. 진입/해제 경계·짧은 펄스·진입 dwell 중 경계 왕복·명령 deadband를 확인한다. 물리 잡음이나 접촉 안정성을 검증한 것으로 해석하지 않는다.

## 출력과 판단

- `metadata.json`: 입력·지형·제어 계약·분리 검사 여부.
- `trace.npz`: 50Hz 명령·상태·기준각·바퀴각·속도·행동·몸통 거동·리셋.
- `physics.npz`: 200Hz 바퀴 속도·요청/실제 토크·기준각·목표각·상태.
- `events.json`: 외란 적용 시간·크기·직전 상태. Holding 미진입 시 외란 미실시를 명시한다.
- `summary.json`: 상태 전환 횟수/시점, 전환 경계의 실제 토크 변화, 정지 구간별 Holding 지연·변위·이동 거리, Recovery 복귀 여부/시간, 진입 대기 중 각 센서 조건의 미충족 비율, 토크 제한 발생 비율, 속도 RMS·마지막2초 주파수 성분.
- `report.md`: 빠른 비교 표와 검사되지 못한 조건.
- sweep의 `comparison.csv`: 후보별 주요 지표를 같은 열로 모은 표.

리셋 전후의 위치 변화와 상태 전환을 이어 붙이지 않는다. 토크 목표 변경으로 계산한 차이와 실제200Hz 토크 차이를 구분한다. 강제 Holding의 결과는 실제 진입 성공으로 취급하지 않는다. 진입0회·Recovery0회는 성공률100%가 아니다. 물리적 합격 임계값을 임의로 정해 자동으로 ‘안정’ 판정을 내리지 않는다. 토크/속도 한계, 열 한계, 허용 정지 거리·진동 등 요구 성능과 함께 해석해야 한다.

마지막2초에 리셋이나 비유한 속도 값이 있으면 해당 주파수 분석을 생략하고 이유를 표시한다. 비유한 물리 샘플은 개수를 남기고 JSON의 해당 비유한 수치를 `null`로 저장한다. 원본 파형은NPZ에 보존한다.

특정 값을 직접 비교하려면 `--wheel-stiffness`, `--wheel-damping`, `--reference-delay`를 쓴다. 임계값은 `--stop-profile /절대경로/profile.json`으로 기존 키만 덮어쓸 수 있다. 값의 단위는 현재 env cfg와 같으며 각도는rad다. 임계값 후보도 동일한 물리 조건과 분리 검사로 비교한다. 변경값은 이 실행에만 적용한다.

## 학습 후 검사

같은 스크립트에 해당 C 방식으로 학습한 체크포인트를 넣는다.

```bash
env -u PYTHONPATH uv run --locked python scripts/check_wheel_transitions.py \
  --checkpoint /절대경로/model_4999.pt --viz none \
  --output results/v17_wheel_policy_01
```

이때는 강제 기준각7개 조건을 제외하고 실제 상태 머신9개 조건만 사용한다. 총45환경이며 다리/바퀴 모두 정책 출력이다. 게인·지연·임계값 변경과 sweep은 허용하지 않는다. 전환 규칙은 Task 기본값을 사용하며 체크포인트 계약과 일치해야 한다. `--suite transitions`를 추가하면 강한 외란을 포함한55환경을 사용한다. 과거 규칙의 정책은 `--transition-rule original`을 명시해야 하며 나머지 계약도 일치해야 한다. Walk는 `--task Research-S10-Stage1V17-Walk`를 명시한다. 정책 없는 Walk 검사는 다리 행동0이므로 학습된 보행 궤적 성능 검사가 아니다.

현재 검사는 저마찰·센서 잡음·질량 오차·actuator 지연 DR 전체, 실제 실물 모터, 지속 외력 및 미지 험지의 강건성을 검증하지 않는다. 우선 명목 물리와 전환 구조의 문제를 찾는 용도다.
