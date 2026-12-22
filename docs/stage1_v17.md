# Stage1 V17 — 기본 구성 재정리

사용자가 승인한 별도 Drive/Walk Task 구현이다. V16에서 이어 학습하지 않는다. 기존 Task·체크포인트·로그·공유 Isaac Lab은 보존한다. 에이전트는 구현과 CPU 검증만 수행하며 물리·정책 추론·학습은 직접 실행하지 않는다. 사용자가 실행한 바퀴 검사 후 아래 Holding/Recovery 규칙을 채택했다. 게인과 임계값은 추가 검증 대상이다.

현재 Drive/Walk 기본값은 `commands.base_velocity.transition_rule=posture_no_wheel_exit`다. 바퀴 속도에 의한 Holding 진입 제한과 Recovery 해제를 사용하지 않는다. 기존 규칙으로 학습한 V17 체크포인트를 현재 기본값에 이어 학습하거나 재생하면 제어 계약 불일치로 거부한다. 새 기본값으로 처음부터 학습한다.

## 구성

| 항목 | V17 |
|---|---|
| Task | `Research-S10-Stage1V17-Drive`, `Research-S10-Stage1V17-Walk` |
| 환경 기반 | `S10BaseEnvCfg`에서 조립, V5~V16 환경 상속 없음 |
| 정책 | Drive/Walk 각각 하나의 Actor와 하나의 Critic, 이동·정지는 정책 내부 통합 |
| Actor | IMU 각속도·중력, 유효 명령, 다리 위치/전체 관절 속도, 이전 행동, 기준각 방식 2개, 바퀴 기준각 오차 4개 |
| Actor 속도 | 실제·추정 몸통 선속도 없음, 속도 추정기 및 MSE 학습 없음 |
| 이력 | 현재 포함 5프레임, 오래된 것→현재 순서, 50Hz에서 80ms 구간 |
| 차원 | Drive: 63×5=315, Walk: 67×5=335 |
| Walk 추가 관측 | 진폭×sin/cos 위상 2개, 실제 주파수·듀티 각 1개 |
| Critic | 현재 센서 프레임+현재 실제 몸통 선속도 3개+높이 ray 187개, Drive 253/Walk 257 |
| 행동 | 다리 12개 기본각 잔차+바퀴 4개, 총 16개 |
| PPO | 표준 PPO, MLP 512/256/128 ELU, rollout 24, epoch 5, minibatch 4, LR .001 adaptive, gamma .99, lambda .95, entropy .003 |
| 대칭 | 데이터 증강·mirror loss 모두 OFF |
| 학습 | 각각 처음부터 5000 iteration, save 100, 20초/1000스텝 에피소드 |

설정과 가중치는 `env_cfg_v17.py`, 보상 계산은 `rewards_v17.py`에 있다. 제어 계산은 버전 없는 `wheel_control.py`와 `stage1/sensor_control.py`, 저장 계약은 `baseline_runner.py`에 있다.

## 바퀴 제어와 시간 순서

기본 C는 `q_des = q_ref + 0.20 * action`이다. Moving/Deceleration/Recovery의 `q_ref`는 지연된 측정 각도, Holding에서는 진입 시 측정한 고정 각도다. Holding에서도 Actor는 계속 잔차를 출력한다. 절대 엔코더 각도를 자르거나 modulo로 감지 않는다. 기존 바퀴 속도 행동을 동시에 연결하지 않는다.

- 바퀴 후보: Kp=10 Nm/rad, Kd=.25 Nm·s/rad, armature=.0005, 토크 제한 14Nm, 속도 제한 65.5rad/s.
- 물리 dt=.005s, decimation=4, 외부 PD 200Hz/정책 50Hz. Newton solver 설정은 공통 RoughPhysicsCfg를 유지한다.
- 매 물리 스텝 **직전** 엔코더를 저장한다. 정책 경계 t에서 가장 최근 저장값은 t−5ms다. 15ms 후보는 세 샘플 중 가장 오래된 것을 사용한다.
- 경계에서 모드·기준각을 갱신한 뒤 관측한다. 다음 행동 처리에서 바로 그 기준각을 사용하고, 20ms 동안 목표를 고정한다. 물리 루프에서는 다음 경계를 위한 엔코더 이력만 갱신한다.
- 기준각 센서 지연과 actuator 목표 전달 지연은 별개다. 초기 바퀴 목표 전달 지연은 0이다. 정책의 20ms 영차 유지가 없어지는 것은 아니다.
- 부분 리셋은 해당 환경의 모드·기준각·엔코더 이력·관측 이력을 새 물리 상태로 초기화한다. resume은 물리 상태나 Holding 각도를 복원하지 않는다.

Holding 진입 때 현재 바퀴각을 잡고, 잔여 구름으로 생기는 위치 오차를 통해 제동한다. Actor 행동 변화로 인한 목표 변화는 별도로 남는다. 같은 기준각에서 행동이1 바뀌면 포화 전 목표 토크 변화는 이 후보에서2Nm다. 계측은 목표 변화에 의한 계산 토크 차이와 실제 모터 토크를 구분한다.

## 정지 상태

외부 정지는 `norm(command_xy)<.05` **그리고** `abs(command_yaw)<.10`일 때다. 이때 세 명령을 모두 0으로 만든다. 이 유효 명령을 관측·보행·추종·정지 처리에 공통으로 사용한다. 제자리 회전은 정지가 아니다.

| 상태 | 기준각 | 전환 |
|---|---|---|
| Moving | 지연 측정 | 정지 명령→Deceleration |
| Deceleration | 지연 측정 | 아래 조건 지속→Holding |
| Holding | 진입 시 고정 | 새 이동 명령→Moving 즉시, 외란 조건→Recovery |
| Recovery | 지연 측정 | 진입 조건 재충족→새 기준각으로 Holding |

Holding 진입은 다음을 **모두 .20초** 충족해야 한다.

- 정지 명령이고 Walk 진폭이 0일 것. 진행 중 스윙을 먼저 완료한다.
- 최대 다리 속도 <.5rad/s. 바퀴 속도 및 몸통 선속도는 진입 조건으로 사용하지 않는다.
- gyro XY norm <.10rad/s, |gyro Z|<.05rad/s.
- |roll| 및 |pitch|<20°. 이 각도는 진입 안전 범위이며 목표 자세가 아니다.

Holding 해제는 |roll/pitch|>30° 즉시, gyro norm>.5rad/s가 .04초, 또는 |q_hold−q|>.5rad가 .06초다. 바퀴 속도만으로는 Recovery에 들어가지 않는다. 다리 움직임만으로도 해제하지 않는다. 새 이동 명령은 최소 체류시간 없이 즉시 해제한다. Recovery에서의 재진입도 같은 .20초 자세·다리 안정 조건을 사용하고 현재각을 새로 잡는다. Holding 동안 기준각을 계속 갱신하지 않는다. 정책의 다리·바퀴 잔차는 모든 상태에서 계속 적용된다.

이전 비교용 `entry_wheel_speed=.25`, `exit_wheel_speed=1`, 해당 dwell 값은 `stop_profile`에 보존하지만 현재 기본 규칙에서는 비활성이다. `original`을 선택하면 이전 판정을 재현한다. 규칙 정의와 factory는 `wheel_control.py` 한 곳에서 관리하며 학습·재생·평가·비교 검사에서 공유한다. 선택 이름은 체크포인트 제어 계약에 저장한다. 선택 정보가 없는 과거 V17 계약은 `original`로만 해석하며 새 기본값으로 자동 전환하지 않는다.

이 판정은 IMU와 엔코더 기반 휴리스틱이다. 바퀴가 잠긴 채 몸통이 미끄러지는 경우의 실제 정지·접촉을 확정할 수 없다. 실제 몸통 속도·접촉·지형은 보상/Critic/진단에서만 사용한다. Holding 진입 가점이나 Holding 각도 오차 보상은 추가하지 않았다.

사용자가 실행한 `results/v17_holding_rules_01`의 정책 없는 Drive 비교에서 새 진입 후보는 경사44조건 모두 Holding에 들어갔다. 바퀴 속도에 의한 해제ON에서는 제동 중 왕복이 관찰됐고, OFF에서는 왕복이 줄었다. 다만 −15°의 강한 선속도 외란에서 최대 기울기 약21.2°가 관찰돼 강한 외란 대응은 추가 검증 대상이다. 바퀴각 변위 해제는 그 검사에서 발동하지 않았다. 이 결과는 학습된 Drive/Walk 회복 성능을 입증하지 않는다.

## 보행

기존 기구학 가변 clock의 계산을 재사용한다. 주파수 범위 2~3Hz, 선호 2→2.5Hz, 듀티 범위 .55~.70, 선호 .65→.55, 최소 스윙 .14초, clearance .05m, 주파수 필터 .20초, 진폭 전환 .30초다. 대각 위상은 0/.5/.5/0, 높이 기준은 sin²이다. 두 듀티 모두에서 이중 지지인 구간에서만 듀티를 갱신한다.

명령과 nominal FK 위치를 사용하며 추정 속도를 사용하지 않는다. Walk 명목 범위는 vx±1, vy±.25m/s, yaw±.8rad/s다. 결합 명령이 작업 범위를 넘으면 세 축의 비율을 유지한 채 함께 축소한다. 학습·키보드·고정 평가에 같은 변환을 적용하고 요청/실제 유효 명령을 각각 기록한다. 최대 속도 세 축을 동시에 달성한다는 의미는 아니다. 주파수·듀티는 이 후보 범위를 기준으로 이후 물리 결과에서 조정한다.

정지 요청 시 진행 중 스윙을 끝내고 이중 지지에서 진폭을 낮춘다. 잔여 스윙에는 접촉·높이 보상이 계속 적용된다. 기존처럼 .50초 정지 확인 뒤 재출발할 때는 0/.5 중 한 대각 위상을 선택하고, 짧은 정지에서는 기존 위상을 유지한다. 위상 재선택은 진폭0일 때만 한다. 관절 궤적 재생·수평 발 궤적·IK·Raibert·가변 clearance는 추가하지 않았다.

## 보상과 커리큘럼

추종은 Deep 원본의 몸통 좌표계 지수식이다. 선속도 `5*exp(-sum(error_xy²)/.15)`, yaw `3*exp(-error_yaw²/.25)`이며 Walk에도 곱셈 품질 gate 없이 적용한다. 로그·평가 속도도 몸통 좌표계로 통일한다. 이전 heading/world-Z 지표와 수치를 그대로 섞지 않는다.

| 기본 항목 | 가중치/설정 |
|---|---|
| 수직 속도 / roll·pitch 각속도 | −2 / −.05, 기본 제곱 비용 |
| 다리 토크 / 다리 가속도 | −2e−5 / −2e−7, 전역 gait 배율 없음 |
| 행동 변화 / 관절 한계 / 비바퀴 접촉 | −.025 / −1 / −2 |
| 자세 | **한 항목만**: 관절 오차², hipx 비중4, 이동 Drive .20/Walk .03, 정지 1.5로 1초 보간 |
| 높이 | −.5, .40m 중심 ±.03m band |
| 자세각 | −.5, roll5°/pitch15° band, 추가 정지 수평 비용 없음 |
| Drive 접촉 | +.5, 접촉 비율 |
| Walk 접촉 / clearance / shortfall | +3 / −1 / −.75, 진폭 연동 |
| Walk 접촉점 중심 이동 / 접촉 중 바퀴 회전 | −.5 / −.5, 진폭 연동 |

중복 정지 속도 비용·정지 종합 품질·좌우/전후 형상·내외측/FK 형상·추가 자세 초과 비용·회전 형상 규제를 제거했다. 폭과 hip 토크는 진단으로 남긴다. 다리 토크/가속도/행동 비용에는 원본의 전역 `gait_level`을 연결하지 않는다.

지형 승급은 원본의 거리 방식으로 단순화했다. 실제 변위가 타일 길이의 절반을 넘으면 승급, 명령 속도 시간 적분의 절반에 못 미치면 하향한다. 정지/제자리 회전 중 리셋 또는 병진 명령 노출이 없는 에피소드는 지형을 바꾸지 않는다. 에피소드 명령 전환 때문에 기대 거리는 마지막 명령×20초 대신 시간 적분한다. LP·숙달 조건·보행 품질 승급·속도와 DR의 연동은 없다. 속도 명령 승급은 원본 S10처럼 끄고 범위를 고정한다.

지형 **종류와 생성기는 Stage1의 평지40%/낮은 요철30%/양방향 피라미드 경사15%씩**을 선택했다. 4×4m 타일, 10행/20열, 초기 레벨0이다. 원본의 계단·박스 전체를 복구했다는 뜻이 아니다. V16의 큰 반복 지형/균일 스폰 역시 물려받지 않는다. 수정 모델의 원통 바퀴·self collision·nominal d 자세, robot 높이 .43m, robot을 제외한 지면 ray 보정은 유지했다.

명령은 4~8초마다 고정 비율로 재샘플링한다. stop/전후/좌우/yaw/결합 비율은 Drive .20/.50/0/.15/.15, Walk .20/.35/.15/.15/.15다. deadband 안으로 뽑힌 작은 명령도 정지가 되므로 실제 정지 비율은 20%보다 조금 높다. 자동 난도 조정 없이 이동→정지·재출발과 독립 interval push를 경험한다.

다리 actuator의 원본 delay/gain/strength/bias/토크-속도 DR과 질량·COM·마찰·물리 관성 보정은 유지한다. reset gain DR은 다리에만 적용한다. 바퀴 gain/strength는 고정, bias와 목표 전달 지연은0, 토크-속도 계수 랜덤화는 유지한다. reset 속도0/다리 offset±.03rad/roll·pitch±3°, push .2m/s 범위 10~15초 간격이다. 과거의 강한 회복 자세 리셋 및 커리큘럼 push는 가져오지 않는다.

## 실행 — 사용자가 수행

CPU 검사(물리 실행 없음):

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m pytest tests/test_stage1_v17.py -q
```

먼저 정책 없이 바퀴 C 후보를 검사한다. 평지·±8°·±15°에서 정지, 이동/정지/재출발, 정지 외란의 15조건을 22초씩 병렬 실행한다. 다리는 기본 PD, 바퀴는 명령 부호에 따른 ±.20 행동이다. 학습된 추종 성능 평가가 아니다.

```bash
env -u PYTHONPATH uv run --locked python scripts/check_sensor_control.py \
  --task Research-S10-Stage1V17-Drive --variant C --viz none \
  --physics-trace --output results/v17_control_C_01
```

진동·토크 포화·리셋·자세 붕괴·Holding 전환을 먼저 확인한다. `metadata.json`, `summary.json`, `trace.npz`, `physics.npz`를 저장한다. 출력은 항상 새 폴더를 사용한다. 게인/지연 후보 검사는 체크포인트 없이 `--wheel-stiffness 10 --wheel-damping 0.25 --reference-delay 0.005`를 지정한다. 지연은 물리 dt의 양의 정수 배여야 한다. 이 명령들은 자동 실행하지 않았다.

확인 후 짧은 학습 확인과 본학습은 다음과 같다. 짧은 학습도 사용자가 실행한다.

```bash
bash scripts/train_stage1_v17.sh drive --num_envs 32 --max_iterations 2 --run_name smoke_v17
bash scripts/train_stage1_v17.sh walk --num_envs 32 --max_iterations 2 --run_name smoke_v17
bash scripts/train_stage1_v17.sh both
```

기본은 C다. A=이동/정지 모두 속도, B=이동 속도/Holding 위치, C=이동 상대 위치/Holding 위치다. 같은 입력 레이아웃·보상·명령 조건을 사용한다. 속도 scale5rad/s, 위치 scale.20rad, damping.25를 명시하며 A/B 이동에서는 Kp만0으로 선택한다. 원본 Kd.8 속도 정책과 동일하다는 뜻은 아니다. A/B는 필요시 `env.controller_variant=A` 또는 `B`와 별도 `--run_name`으로 **새 학습**한다. 세 방식의 물리 검사는 `--variant`로 선택한다. 6개 장기 학습을 자동으로 시작하지 않는다.

같은 V17/같은 variant를 추가 2000회 이어 학습하는 예시:

```bash
bash scripts/train_stage1_v17.sh drive --checkpoint /절대경로/model_4999.pt --max_iterations 2000
```

현재 공식 CLI의 `--max_iterations`는 resume 시 추가 횟수다. optimizer/LR/iteration과 지형 레벨을 복원하고 새 물리 에피소드를 시작한다. Task·제어 방식·관측·모델·물리·보상 또는 지형/DR이 다르면 거부한다. 환경 수와 지형 배치도 일치해야 한다. V16에서 resume하지 않는다.

키보드 조작은 실제 학습 후 해당 체크포인트로 실행한다.

```bash
env -u PYTHONPATH uv run --locked python scripts/play.py \
  --task Research-S10-Stage1V17-Drive --checkpoint /절대경로/model_4999.pt
```

Walk는 Task의 `Drive`를 `Walk`로 바꾼다. 별도 바퀴 기준각/목표/실제각·토크·상태·몸통 속도를 기록하며 추정기 그래프는 만들지 않는다. 관측 이력과 기준각을 계측 때문에 갱신하지 않는다. UI에는 고정 명령 범위와 Walk에서 투영한 유효 명령을 표시한다. 기존 `scripts/evaluate.py`는 과거 평가용이다. V17은 다음 고정 연구 조건 평가를 사용한다.

2026-12-17 재생 UI·지도 보완: Newton GL의 `S10 Speed` 패널을 기본으로 펼친다. 최근 10초의 몸통 좌표계 vx·vy·yaw 명령/실제 속도를 겹쳐 표시하고 Moving/Deceleration/Holding/Recovery 이름도 표시한다. 실제 속도는 시뮬레이터 진단 정답이며 Actor 입력이나 추정기 출력이 아니다. 상세 지표는 Live Plots에 표시하고, CSV와 설정 파일은 `--telemetry-output 새경로`를 줬을 때만 저장한다. `--no_control_plots`로 그래프를 끌 수 있다.

V17 기본 재생 지도는 8×8m 타일 4행×5열, 외곽을 제외한 32×40m다. 열(+Y)은 평지·요철·파형·반복 피라미드·반복 역피라미드이며, 행(+X)의 난도는 0·1/3·2/3·1로 고정한다. 최고 행은 학습의 경사 15°·요철 높이 3cm 상한을 포함한다. 파형은 높이 진폭 .5~3cm의 별도 재생 진단 지형이며 학습 경험 지형이라고 해석하지 않는다. 피라미드는 4m cell/2m 평탄부를 유지하므로 큰 타일 때문에 피라미드 높이가 커지지 않는다. 처음에는 최저 난도 평지에서 시작한다. `--training_map`은 원래 학습 지도, 학습 지형/커리큘럼과 과거 Task 재생 지도는 기존 설정을 사용한다.

사용자 관찰에서 Drive 회전 시 자세 불안정이 남았다. 회전 자세 개선은 후속 과제로 기록하며, 네 바퀴 접촉 유지와 trot 형태 들기 중 어떤 동작을 유도할지는 보류한다. 이번 UI·지도 보완에서 회전 보상·접촉 유도·정지 제어 규칙을 바꾸지 않는다.

```bash
env -u PYTHONPATH uv run --locked python scripts/check_sensor_control.py \
  --task Research-S10-Stage1V17-Drive --checkpoint /절대경로/model_4999.pt \
  --variant C --category all --repeats 3 --viz none \
  --output results/v17_drive_eval_01
```

평가는 명목 물성·gain·strength·bias·목표 전달 지연0·배터리 중간값·관측 노이즈OFF이며 지정한 push만 적용한다. Actor 계약을 바꾸지 않고 runtime 샘플값을 명목값으로 만든다. 코드에서 이를 학습 DR 성능이라고 해석하지 않는다. 서로 다른 제어 방식에는 각 방식으로 학습한 체크포인트를 사용한다.

## 검증 기록

구 Task 42개의 작업 전후 설정 SHA256이 동일하다(`stage1_v17_baseline.json`, 기준 HEAD `bdf958f`). 새 모듈의 CPU 검사는 엔코더 지연과 snapshot, 모드 체류/해제/리셋, Holding 중 Actor 잔차, unwrapped 각도, 실제 ObservationManager의 315/335차원·시간 순서·부분 reset·특권 속도 차단, 결합 보행 명령, 표준 PPO 합성 업데이트·checkpoint·평가 계약을 확인한다. 기존 정책을 불러 추론하지 않는다.

초기 전체 검사에서 623개가 통과하고 과거 V10.1/V11의 지도 크기 기대값 6개가 불일치했다. 기대값은16×16m인데 기존 HEAD의 `playback_terrain.py`는12×8m다. HEAD 함수만 메모리에 로드해 동일한 6개 실패를 재현했고, 커밋 `65f82b0`에서 의도적으로 12×8m/4m 피라미드 6개로 바꾼 사실을 확인했다. 옛 검사 두 파일의 기대값을 그 변경에 맞췄고 피라미드 cell 크기도 검사한다. 기존 지형 코드는 변경하지 않았다. 메시·스폰 표 생성도 CPU에서 재검증한다.

2026-12-17 초기 구현 검증: 전체 **629개 통과**, 실패/오류0, 그중 V17 신규28개다. 정적 검사·셸 문법·diff 검사가 통과했고 기존 Task42개의 설정 해시도 다시 대조했다. CLI/설정/메타데이터8개 경로는 시뮬레이터 생성 직전 차단하는 대역으로 확인했다. `stage1_v17_validation.json`의 최상위 기록과 소스 SHA256은 이 초기 검증 시점의 기록이다.

Holding 규칙 반영 후 전체 CPU 재검사: **698개 통과**, 실패/오류0, 관련 집중 검사97개 통과, 정적 검사·셸 문법·diff 검사 통과. 기존 Task42개의 설정 해시가 초기 보존 지문과 동일함을 다시 확인했다. 학습 CLI와 같은 물리 preset을 해석한 설정으로 체크포인트 일치/불일치·기존 계약 처리·평가 경로를 검증했다. 현재 소스 SHA256과 범위는 같은 JSON의 `holding_rule_update`에 기록했다.

사용자 물리 검사의 범위와 한계는 정지 상태 절에 기재했다. 에이전트는 새 물리 실행·기존 정책 추론·학습을 하지 않았다. 학습된 회복 성능·실물 전환은 미검증이며 CPU 통과를 물리 검증으로 대신하지 않는다.

## 보상 확장 없는 진단 지표

학습된 Drive의 정지·회복 전용 평가는 [고정 평가 사용법](stop_recovery_evaluation.md)을 따른다. `scripts/evaluate_stop_recovery.py`에서 초기 정지·이전 속도 변화·회전·재출발·Holding 후 외란을 여러 지형에서 검사한다. 학습 설정이나 제어기를 바꾸지 않으며 다음 체크포인트에도 같은 프로토콜로 사용한다.

사용자 승인으로 V17의 계측을 확장했다. [지표 사용법](sensor_metrics.md)에 정지 진입·Holding·Recovery·정지 구간 전체, 명령 종류/속도별 추종, 자세·관절/바퀴 토크·접촉·지형 경험의 분류와 분모를 정리했다. 콘솔은 Overview, TensorBoard와 종료 보고서는 상세 분류를 제공한다. 새 옵션 없이 다음 실행부터 적용하며 진행 중인 학습에는 소급 반영하지 않는다. 보상·관측·커리큘럼·게인·전환 규칙·PPO·5000회 기본값·제어 계약을 변경하지 않는다. 과거 검증의 SHA256은 해당 검증 시점의 기록이며 새 계측 검증은 별도 기록한다.
