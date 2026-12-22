# Stage1 v15 — 축별 보상·난도별 LP·기구학 Frequency/Duty

사용자 승인에 따라 오류 수정과 평가·보상·커리큘럼·가변 Frequency/Duty를 함께 구현한다.
오류 수정만 적용한 별도 본학습을 선행 조건으로 두지 않는다.
**학습·시뮬레이션·기존 체크포인트 추론은 실행하지 않았다. 운동 성능은 미검증이다.**

## 보존 및 제외

v7~v14 Task/설정/보상 계산식/checkpoint/gate 계약/결과를 보존한다.
진행 중인 v14 보행을 중지·재개·재실행하거나 v14 계산을 소급 변경하지 않는다.
직접 PPO, 센서 Actor/특권 Single Critic, 10프레임 MLP 선속도 추정기와 MSE/detach,
독립 Drive/Walk, 16개 직접 행동, 20초 에피소드, 지형·스폰·PD·randomization을 유지한다.
원본 모델과 공유 Isaac Lab을 변경하거나 commit/push/merge하지 않는다.

SLIP scheduler, 가변 clearance, Raibert/수평 발 궤적/IK 행동, 곱셈 보상 gate,
새 정지 종합 품질 보상, Multi-Critic/정책 통합은 제외한다.
회전 자세/형상 규제는 기본값을 유지하고 Drive 내부 형상 항만 끄는 별도 비교를 준비한다.
실제 속도 Actor 대조군, Hybrid, Barrier 보상, Multi-Critic은 보류한다.

## 파일과 기존 오류

| 파일 | 역할 |
|---|---|
| `stage1/env_cfg_v15.py` | 새 환경/runner 설정, 모든 보상 연결·가중치·실험값 |
| `stage1/rewards_v15.py` | 활성축 추종·비활성축 비용·정지 바퀴 비용의 계산식 |
| `stage1/signals.py` | 새 축별 오차/허용오차/품질 함수 |
| `stage1/gait_scheduler.py` | 명령 속도·작업 범위 제약·동적 높이 기준·실제 위상 적분 |
| `stage1/curriculum.py` | 별도 `KinematicVelocityCommand`, `quality_terrain_curriculum` |
| `task_curriculum.py` | 별도 `PreviewTerrainTaskSampler`, 난도별 LP·숙달·제한 탐색 |
| `kinematics.py` | 원본 URDF FK/Jacobian/정적 IK 분석. 제어에는 연결하지 않음 |
| `quality_metrics.py` | 저장 trace의 축별·위상별·정지·전환 진단 |
| `evaluation.py`, `stage1_gate.py` | 고정 평가와 별도 v15 gate schema |
| `observations.py`, `symmetry.py`, `velocity_learning.py` | Duty 관측·불변 반전·별도 Actor 입력 계약 |
| `training.py`, `playback.py`, `control_telemetry.py` 등 | v15 저장/복원/키보드/계측 연결 |

버전 접미사는 env cfg/reward 파일에만 추가한다. 공통 구현은 기능 파일과 별도 클래스에 둔다.
v15의 clock metric은 상태 tensor 대입 대신 독립 buffer에 누적하고 유효 스텝 수로 나눈다.
metric reset이 실제 frequency/amplitude 상태를 지우지 않는다.
보상·발 높이 진단·커리큘럼·고정 평가·키보드는 같은 `dynamic_gait_reference()`의
실제 phase/amplitude/Duty와 sin² 높이 기준을 사용한다. 이전 버전의 계산은 유지한다.
새 고정 평가의 clearance도 학습과 동일하게 각 바퀴의 최근접 실제 지면 높이를 사용한다.
요철의 높이를 지형 origin 평면과 혼동하지 않는다.
기존 `walking_pass`는 순간 판정이며 새 위상별/주기 지표와 수치 의미를 구분한다.

## 축별 평가와 보상

명령/평가는 yaw-aligned 수평 XY와 world Z 각속도이다. 추정기는 기존 body-frame 선속도 xyz다.
Actor 각속도는 IMU이고 선속도 추정기가 yaw를 추정하지 않는다.
고정 평가의 초기 스케일은 아래 실험값이며 최적값/실측 노이즈 한계라고 주장하지 않는다.

| 항목 | X | Y | Yaw |
|---|---:|---:|---:|
| 활성 판정 | 0.05m/s | 0.05m/s | 0.10rad/s |
| 활성 절대 허용오차 하한 | 0.05m/s | 0.05m/s | 0.05rad/s |
| 비활성 절대 허용오차 | 0.03m/s | 0.03m/s | 0.05rad/s |
| 활성도 보간 시작 | 0.02m/s | 0.02m/s | 0.04rad/s |
| 넓은 추종 보상 폭 | 0.50m/s | 0.25m/s | 0.50rad/s |
| 비활성 비용 스케일 | 0.10m/s | 0.10m/s | 0.20rad/s |

활성 상대 허용오차는 20%, 작은 활성 명령의 허용오차 상한은 명령 크기의 60%다.
활성도는 시작~판정 사이의 smoothstep이다. 상한도 연속적으로 연결하여 경계에서 허용오차가 뛰지 않는다.
작은 활성 명령에 완전 정지가 성공할 수 없고 비활성 Y 허용오차는 전진 명령에 따라 커지지 않는다.
연속 품질은 `q=1/(1+(error/tolerance)²)`이며 오차=허용오차에서 0.5다.
성공은 모든 필요한 축의 개별 통과이며 평균 품질로 대체하지 않는다.
학습 승급의 활성축은 기존 지형별 상대 오차 `(0.20,0.30,0.35,0.35)`와
절대 하한 `(0.05,0.07,0.08,0.08)`의 여유를 보존한다.
비활성축에는 독립 스케일 `(1,1.4,1.6,1.6)`을 적용한다.
고정 benchmark는 이 완화를 사용하지 않는다.

Task reward는 축별 넓은 Gaussian 50% + 허용오차 Gaussian 50%의 활성도 가중 평균 70%와
최저 품질 30%를 합친다. 최대 weight는 9로 기존 linear 5+yaw 4의 최대 크기를 참고했다.
두 설계가 동등하다는 뜻은 아니다. 기존 별도 yaw weight는 0이며 비활성축 Pseudo-Huber weight는 -0.5다.
동일 오차에 곱셈 gate를 추가하지 않는다.

정지 바퀴 비용은 `h(x)=2*(sqrt(1+x²)-1)`의 평균 50% + 최대 50%다.
평지에서 `x=0.081*wheel_joint_velocity/0.02`, gain 0.75를 사용한다.
기존 지면 적응 바퀴 허용오차를 유지해 경사에서는 같은 속도의 비용을 완화한다.
모든 바퀴가 평지 허용오차와 같은 속도일 때 새 비용 약 0.621로 기존 약 0.632와 가깝다.
정지 후 자세 복원에 필요한 회전까지 과하게 억제하지 않도록 큰 오차 구간을 조율했다.
`k=h(1)`, `g(x)=min(h(x),k)+0.20*max(h(x)-k,0)`를 바퀴별로 계산한 뒤 평균/최대 집계한다.
허용오차 안쪽과 경계 값은 그대로이며 바깥 증가량만 1/5로 줄인다. 함수는 연속·단조·비포화이고
경계에서 기울기는 달라진다. PPO는 이 비용을 상태에 대해 직접 미분하지 않는다.

평지·네 바퀴 같은 원주 속도·정착 보간 완료 조건의 **외부 weight 적용 전** 비교:

| 원주 속도 [m/s] | v14 | 초기 v15 | 조율한 v15 |
|---|---:|---:|---:|
| 0.02 | 0.632 | 0.621 | 0.621 |
| 0.05 | 0.998 | 2.539 | 1.005 |
| 0.10 | 약 1 | 6.149 | 1.727 |
| 0.20 | 약 1 | 13.575 | 3.212 |

`stop_tail_gain=0.20`은 비교 가능한 초기 실험값이고 실제 복원 성능의 최적값이 아니다.
정지 명령에서 활성 추종 보상은 0이므로 기존 추종 보상까지 포함한 전체 보상 균형이 달라진다.
실제 학습에서는 정지 중 각 보상과 종료율을 함께 확인한다. 새 정지 보상을 추가하거나
자세/정지 보상 가중치를 일괄 강화하지 않았다.
외부 wheel weight는 유지하지만 내부 스케일/gain을 별도로 정했다.
이동 중 기존 v14 비용을 보존하고 착지/정착 blend로 새 정지 비용에 연결한다.
실제 바퀴 속도가 작아져야 비용이 켜지는 조건은 없다.
기존 지면 적응 자세/형상 복원·악화 방향 비용·Drive 회전 허용 범위는 유지한다.

## 기구학 Frequency/Duty

기본 바퀴 위치의 명령 속도는 `u_i=(vx-yaw*y_i, vy+yaw*x_i)`이다.
네 발 최대 속력으로 아래 선호값을 고른다.

- 선호 주파수: 0.3m/s 이하 2Hz, 1m/s 이상 2.5Hz, 중간 선형 보간.
- 선호 Duty: 같은 속력 구간에서 0.65→0.55.
- 허용 주파수 **2~3Hz**, Duty **0.55~0.70**, 최소 swing 시간 **0.14초**.
- 수평 작업 타원의 반경: 전후 **0.12m**, 좌우 **0.05m**. 높이는 기존 **0.05m** 고정.

```
rate = max_i 0.5 * sqrt((u_ix/0.12)² + (u_iy/0.05)²)
frequency >= duty * rate
frequency <= (1-duty) / 0.14
```

Duty 후보 31개마다 허용 f 구간에 선호 f를 투영한다. 정규화한 f/Duty 선호값과의 제곱 거리 합이
가장 작은 가능한 조합을 선택한다. **선호 상한 2.5Hz와 허용 상한 3Hz는 다르다.**
최종 `vx=1,yaw=0.8`은 이 작업 범위 근사에서 2.5Hz 이내의 가능한 조합이 없어 상한을 3Hz로 뒀다.
모든 명령에서 3Hz를 요구하지 않는다.

f/Duty는 0.2초 시정수로 평활화한다. Duty는 새 값과 이전 값 모두가 이중 지지인 phase에서만
갱신해 스윙을 자르지 않는다. 진행 중인 swing에도 `(1-duty)/frequency >= 0.14` 상한을 적용한다.
정지는 기존처럼 다음 이중 지지까지 진행한 뒤 phase 고정·진폭 감소·자세 복원을 수행한다.

기본 자세 주변의 고정 지지점·일정 상대 속도 **근사**이며 실제 발 궤적을 강제하지 않는다.
회전의 정확한 접촉 궤적, 충돌/토크/동역학 안정성의 해가 아니다.
평활화 중에는 지지 이동거리 제약을 순간적으로 위반할 수 있으며 현재 적용값의 위반을
`quality_scheduler_feasible`에 기록한다. 불가능하더라도 명령을 조용히 축소하지 않는다.

정적 CPU 검사: 각 다리 기본 높이에서 8방향×21점 타원 경계 복귀와 sin² 높이를 원본 URDF 제한 내
IK/Jacobian으로 대조했다. 최대 위치 오차 약 6.2e-10m, 0.14초 복귀의 최대 관절 속도 약 16.38rad/s,
최소 관절 제한 여유 약 0.449rad이었다. 모델 actuator velocity limit은 25.76rad/s다.
**표본 경로의 정적 가능성**이며 전체 작업 공간 인증/실제 운동 검증이 아니다. IK는 제어에 사용하지 않는다.

## 관측/저장/배포

- Drive policy 57×10, Actor 현재 프레임+추정 속도 60개 유지.
- Walk policy **61×10**, Actor **64개**: frequency와 현재 Duty를 포함한다.
- 추정기는 센서/이전 행동 50×10 → XYZ MLP `[256,128,64]` 그대로다.
  명령·phase·frequency·Duty는 추정기 입력에서 제외하며 MSE/detach를 유지한다.
- 기존 진폭 기반 phase 관측과 반 주기 반전을 유지한다. f/Duty는 좌우 반전에서 불변이다.
- export는 Actor/추정기이다. 배포 호출자가 같은 clock과 history를 관리해야 한다.
- v14 가중치를 자동 이식하지 않는다. 같은 v15 설정·명령·지형·환경 수의 resume만 허용한다.
  v15 checkpoint에는 보상 설정 지문도 저장하며 보상 변경 후 resume을 거부한다.
  Actor 재생은 학습 보상 지문 일치를 요구하지 않는다. 관측/행동 계약은 기존대로 검사한다.

## 커리큘럼과 평가 분모

기존 속도 단계/지형별 독립 승급·강등·전환과 명령/지형 확률 질량을 유지한다.
순간/주기/진행/생존/노출 승급 문턱을 일괄 낮추지 않는다. 새 측정 정의가 과거 수치와 같다는 뜻은 아니다.

| 문맥 내 역할 | 목표 확률 |
|---|---:|
| 바로 이전 속도 단계 복습, 불가능하면 이전 지형 단계 | 20% |
| 현재 일반 학습 | 45% |
| 현재 상한 bin | 20% |
| 바로 다음 속도 **또는** 지형 단계 탐색 | 10% |
| 현재 허용 범위 균일 탐색 | 5% |

과거 단계가 없으면 현재 범위에서 복습한다. 다음 탐색은 현재 명령/지형 최소 32회와 생존 95%를
요구하며 추종률 60% 같은 숙달 조건으로 막지 않는다. 안전 근거가 부족하거나 마지막 단계이면
해당 10%를 현재 일반 학습에 돌린다. 다음 단계 8회 이상에서 생존이 강등 기준 80% 미만이면
해당 탐색의 20%만 남기고 나머지를 현재 단계에 돌린다. 완전히 막아 재탐색을 없애지 않는다.
목표 확률과 실제 종료 묶음의 경험 비율을 구분한다.

한 preview에서 속도/지형을 동시에 올리지 않는다. LP count/score/progress/survival을
`[속도 단계, 지형 단계, task bin]`별로 저장해 범위가 달라진 같은 bin을 섞지 않는다.
v14에도 연속 점수 LP가 있었고 이번에는 축별 품질과 난도 문맥 분리를 추가했다.
과거 복습/다음 탐색은 현재 숙달·전환 창에서 제외한다. 현재 평지 상한 bin 또는 해당 지형 최상위 행만
승급에 사용한다. `mastered_*`는 검증 이력, `unlocked_*`는 제한 탐색 허용 이력이다.
실제 표본 허용은 현재 단계와 안전 조건을 매번 확인한다. 모든 상태를 checkpoint에 저장/검증/복원한다.

주기 평균은 실제 phase 진행량 한 주기를 부분 경계까지 시간 적분한다. 내부 분산도 기록한다.
Drive에는 보행 위상이 없으므로 기존 2Hz 기준의 0.5초 속도 평균 창을 유지한다.
명령 변경/ramp/정지/reset 시 history를 폐기한다. 최초 주기 관측 warmup만 주기 분모에서 제외하고
조기 종료 뒤 남은 예정 구간은 실패로 남긴다. 보행은 다리별 stance/swing 유효 시간으로 정규화하고
스윙 표본이 없으면 품질을 1로 채우지 않는다. 실제 평가 시간 비율/바퀴 구름 품질도 구분한다.
승급 보행 성적에는 접촉·발 높이의 통과 시간 비율을, LP에는 연속 높이 품질을 사용한다.
바퀴 통과율과 연속 바퀴 품질도 각각 구분하며 전환 판정에는 모든 유효 명령 구간 중 최저 성적을 사용한다.

주요 로그:

- `Metrics/base_velocity/{gait_frequency_hz,gait_amplitude,posture_settle_blend}`: 시간 평균.
- `Metrics/base_velocity/quality_*`: 축별 RMSE/bias, 실제 주기 분산, 활성/비활성 품질, 적용 clock 가능성.
- `Curriculum/forward_speed/allocation/*`: 실제 역할별 비율.
- `<명령>/<지형>/{current,retention,preview}` 및 `/gate/*`: 역할별 성적과 실제 승급 대상 표본/표본 수.
- 기존 상황별 추정기 RMSE/bias/표본 수와 항목별 reward 로그는 유지한다.
  보상 크기만으로 원인이나 PPO 기울기 상충을 확정하지 않는다.

## 고정 benchmark

기존 gate를 보존하고 v15는 `s10_stage1_v15_axis_phase_gate_1`을 사용한다.
Walk 완료 표는 전후진 최종 1m/s와 yaw 0.8rad/s를 포함한다.
축별 성공·생존·정지/경사 지지·다리별 stance/swing/높이를 각각 확인한다.
새 gate와 v14 학습 평균을 직접 비교하지 않는다.

`quality_summary.json`: 활성/비활성축 RMSE·bias·P95, 주기 평균/내부 RMSE/분산, 다리별 stance/swing/
clearance, 관측 contact 주파수/Duty, 착지 간 이동거리·바퀴 중심 속도, 접촉 중 바퀴 속도와 구름/횡방향
미끄러짐, 바퀴 RPM, 정지 변위/경로/heading, 기능적 정지·액추에이터·자세 품질, 기계적 에너지를 기록한다.
접촉점은 법선/바퀴 형상에 따른 근사이고 실제 전기 에너지/CoT가 아니다.
관측 contact 주파수는 채터링 영향을 받을 수 있다. 빈 표본은 null과 표본 수로 구분한다.

기본은 2초 출발→12초 정지의 16초 평가다. `--transition-benchmark`는
2초 출발→8초 정지→12초 반대 방향 재출발→18초 정지의 22초 평가다.
rise/settling/overshoot/stopping distance와 0.3초 연속 정착을 기록하며 정착 실패 시간은 null이다.
전환 진단과 정상 상태 완료 gate는 별도로 실행한다.
각 정지 전환에는 `recovery`를 추가한다. 기존 `settling_time_s`는 속도 기준이고,
`recovery.posture.settling_time_s`와 `recovery.geometry.settling_time_s`는 정지 명령 이후
각각 0.3초 연속 허용 범위를 만족한 **구간 시작 시점**이다.
자세는 기존 지면 적응 관절 자세 ratio, 형상은 기존 정지 X/Y 허용 범위와 지형 여유를 사용한다.
두 판정은 바퀴 회전·접촉 등 전체 정지 성공을 대신하지 않는다.
`remains_settled`는 이후 예정 구간 끝까지 유지했는지, `delay_after_velocity_settling_s`는
속도 정착보다 늦은 복원의 지연을 기록한다. 지면 측정이 무효이거나 첫 실패 이후인 표본은
통과에 사용할 수 없다. 미복원은 null, 기록 자체가 없는 구 trace는 `available=false`로 구분한다.
`error_by_elapsed_s`는 정지 명령 후 0.5초 단위의 관절 RMS/최대 오차, 형상 X/Y 평균/최대 오차,
정규화 오차와 통과율, 예정/유효 표본 수를 기록한다. 실패 뒤 오차를 0으로 채우지 않는다.
v13/v14도 `--quality-benchmark`로 같은 축별 기준의 별도 요약을 생성할 수 있다.
구버전 기본 summary/gate는 변경하지 않는다. 동일 seed/명령/지형/시간/randomization/반복 수로 비교한다.

## 사용자 실행 명령

진행 중인 보행 학습과 함께 자동 실행하지 않는다.

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/legacy/train_stage1_v15.sh both
```

기본 Drive→Walk 각각 4096환경·5000회 새 학습이다. `both` 대신 `drive`/`walk`를 지정할 수 있다.
직접 CLI의 runner와 실행 스크립트 모두 기본값은 5000이다. 앞으로도 기본 학습 횟수는 5000회를 유지한다.
기본 학습에서 회전 규제는 그대로다. Drive 회전 비교가 필요하면 아래를 **별도 새 학습**으로 실행한다.
정지 복원·외곽 형상·접촉·자세 규제와 추종 보상은 유지하고 `inner_turn_gain`만 0으로 바꾼다.
기본 학습과 같은 seed/횟수/환경 수를 사용하며, 실행 폴더를 구분하고 모델을 이어 쓰지 않는다.

```bash
bash scripts/legacy/train_stage1_v15.sh drive \
  env.rewards.support_width.params.inner_turn_gain=0.0 \
  agent.experiment_name=s10_stage1_drive_v15_turn_relaxed
```

이 비교는 기본 `both` 실행에 자동으로 추가되지 않는다.
같은 v15 resume 예시(실제 checkpoint 경로 사용):

```bash
bash scripts/legacy/train_stage1_v15.sh drive \
  --checkpoint /절대경로/model_3700.pt \
  --resume_optimizer_state --max_iterations 1299
```

resume의 max_iterations는 추가 횟수다. 저장 iter 다음부터 시작하므로 위 예시는 4999까지다.

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate.py \
  --task Research-S10-Stage1V15-Walk --checkpoint /절대경로/model_4999.pt \
  --stage1-gate --repeats 3 --seed 42 --output results/v15_walk_gate_seed42

env -u PYTHONPATH uv run --locked python scripts/evaluate.py \
  --task Research-S10-Stage1V15-Drive --checkpoint /절대경로/model_4999.pt \
  --quality-benchmark --repeats 3 --seed 42 --output results/v15_drive_common_seed42

env -u PYTHONPATH uv run --locked python scripts/evaluate.py \
  --task Research-S10-Stage1V15-Walk --checkpoint /절대경로/model_4999.pt \
  --transition-benchmark --repeats 3 --seed 42 --output results/v15_walk_transition_seed42

env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard \
  --task Research-S10-Stage1V15-Walk --checkpoint /절대경로/model_4999.pt
```

output은 새 경로를 쓴다. 기존 모델은 해당 v13 Teacher/v14 Task로 같은 조건에서 비교한다.
seed 집합과 반복 수를 맞추고 raw trace/영상은 Git에 올리지 않는다. 평가 CLI는 학습 중 실행을 거부한다.
같은 v15 관측 구조에서 clock만 v14 방식으로 비교할 때:

```bash
bash scripts/legacy/train_stage1_v15.sh walk env.commands.base_velocity.gait_scheduler_enabled=False
```

이 경우 v14 주파수 보간과 Duty 0.6을 사용한다. 다른 v15 개선은 유지하며 설정이 다른 실행 간 resume은 금지한다.
CPU 검사와 정적 기구학 분석(정책/물리 실행 없음):

```bash
env -u PYTHONPATH OMP_NUM_THREADS=1 uv run --locked python -m pytest tests/test_stage1_v15.py -q
env -u PYTHONPATH uv run --locked python -c \
  'from s10_locomotion.kinematics import analyze_gait_workspace; print(analyze_gait_workspace(directions=8, samples=21))'
```

## 연구 및 검증 범위

[LP-ACRL](https://arxiv.org/html/2601.17428)의 signed LP/softmax를 참고하되 원문의 episodic reward 대신
S10 측정 품질과 난도 문맥·복습·제한 탐색을 사용한다.
[Walk These Ways](https://proceedings.mlr.press/v205/margolis23a.html)는 보행 파라미터 조건화의 참고이며
전체 제어/보상/가중치를 재현하지 않았다. 센서 Actor/지도학습 추정기/특권 Critic은 v14 구조를 유지한다.
새 scheduler에 SLIP 경험식은 없다.

CPU 계약·수식·가상 센서/reward manager·합성 PPO minibatch·새 합성 checkpoint 저장/복원·
정적 FK/Jacobian/IK 표본·평가 집계·기존 버전 회귀와 정적 검사만 수행한다.
테스트에서 물리 step은 실패하도록 막으며 기존 정책 대신 새 합성 Actor를 검사한다.
실제 실행 기록(2026-12-14):

- v7~v15·평가·제어 계측·키보드·보고서 관련 전체 CPU 검사: **328 passed, 0 failed**.
- 마지막 요철 clearance 보완과 추가 검사 후 영향 범위 재검사:
  `tests/test_stage1_v15.py tests/test_evaluation.py tests/test_keyboard_playback.py`:
  **53 passed, 0 failed**. 이 중 최종 v15 검사는 **32개**다.
- 변경/추가 Python 파일 Ruff, `bash -n scripts/legacy/train_stage1_v15.sh`, `git diff --check` 통과.
- 전체 CPU 실행에는 56개 경고, 마지막 영향 범위 실행에는 37개 경고가 있었다.
  통과 수치를 경고/버그 없음 또는 학습 성능 확인으로 해석하지 않는다.
- 물리 rollout, 실제 학습, 저장된 기존 정책 추론, 고정 benchmark의 물리 실행은 **미실행**.
- v14 env cfg/reward·원본 모델·PD·기존 결과를 변경하지 않았다. 진행 중 학습을 제어하지 않았다.

v14 완료 결과 검토 후 보완 검증(2026-12-14):

- 바퀴 비용의 기준점 보존/큰 오차 증가량 완화/비포화/경사 여유/이동 중 기존 비용 보존 검사 통과.
- 합성 trace에서 몸통 정지 0초·자세 복원 1초·형상 복원 2초를 분리하고,
  0.2초 일시 통과·조기 종료·무효 지면·기록 누락이 성공으로 처리되지 않는지 검사 통과.
- Drive 회전 비교 CLI가 내부 형상 계수만 변경하고 별도 실험명을 사용하는지 검사 통과.
- 새 합성 checkpoint의 정상 resume과 바퀴 비용/회전 규제가 다른 resume 거부 검사 통과.
- 최종 v15 CPU 검사 **37 passed**, 관련 v7~v15·평가·계측·키보드·학습 로그·보고서
  전체 CPU 검사 **361 passed, 0 failed, 56 warnings**.
- 변경 Python Ruff, `bash -n scripts/legacy/train_stage1_v15.sh`, `git diff --check` 통과.
- 실제 학습·물리·기존 checkpoint 추론·운동 성능 검증은 계속 **미실행**.
