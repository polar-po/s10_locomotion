# 기준 회전 진단과 Play 제어 계측

코드·CPU 검사만 수행했습니다. 아래 명령의 물리 시뮬레이션은 사용자 실행으로 확인합니다.
기존 v5/v6/v7 학습 Task의 행동·보상·게인과 체크포인트는 변경하지 않습니다.
변경 Python 파일의 Ruff 검사와 CPU 회귀 검사를 수행했습니다.
회전 진단은 실제 launcher의 설정 검증도 GUI/화면 없는 모드 각각 통과했습니다.
이 검증은 물리 엔진 실행을 포함하지 않습니다.

## 1. 정책 없이 기본 회전 확인

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/check_turn.py --output results/turn_reference_01
```

새 결과 경로가 필요합니다. 1대의 로봇이 무한 평지에서 기본 다리 목표각을 PD로 유지하고,
정책 행동 16개를 모두 0으로 전달합니다. 바퀴는 v6/v7 Drive와 같은 기구학 기준만 사용합니다.
지연 0, 모터 강도/PD 배율 1, 위치 바이어스 0, 배터리 계수 0.35로 고정합니다.
질량·관성·마찰·자세·게인 랜덤화와 밀침은 끕니다. 로봇 마찰계수는 0.8, 바닥은 1.0이며
multiply 합성, 반발계수는 0입니다. 원래 충돌 모델과 토크/속도 한계는 유지합니다.
따라서 학습의 모든 랜덤 조건을 재현하는 시험은 아닙니다.

기본 순서는 정지 2초 → 좌회전 6초 → 정지 2초 → 우회전 6초 → 정지 2초입니다.
yaw 명령은 ±0.4 rad/s, 각 회전 구간의 상승/하강은 0.3초씩입니다.
넘어짐 등 종료 조건이 발생하면 첫 reset에서 멈춥니다. 좌·우를 같은 연속 실행에서 확인하며,
완전히 독립적인 두 초기 상태를 비교하는 실험은 아닙니다.

기본 기준속도는 바퀴당 약 ±0.895 rad/s입니다. 실제 속도가 0일 때 nominal Kd=0.8의
요청 토크는 약 ±0.716 Nm입니다. 최대 출력 한계 14 Nm가 그대로 요청되는 것이 아닙니다.
이 수치는 코드의 정적 계산이며 실제 회전 가능 여부를 입증하지 않습니다.

기본 시험 후 필요할 때 **한 변수씩**, 새 경로로 비교합니다.

```bash
# 기준속도만 2배, 게인은 0.8 유지
env -u PYTHONPATH uv run --locked python scripts/check_turn.py --wheel-speed-scale 2 --output results/turn_reference_scale2_01

# 게인만 1.6, 기준속도 배율은 1 유지
env -u PYTHONPATH uv run --locked python scripts/check_turn.py --wheel-kd 1.6 --output results/turn_reference_kd16_01
```

이 인자는 별도 진단 인스턴스에만 적용됩니다. 고정 다리 자세에서는 네 바퀴의 횡방향
미끄러짐이 필요하므로, 실패 시 기구학 부호 오류라고 단정할 수 없습니다.
바퀴 목표→실제 회전→모터 출력→몸통 yaw를 순서대로 읽어야 합니다.
화면 없이 기록하려면 `--viz none --fast`를 추가합니다.

결과 폴더:

- `env.yaml`, `metadata.json`: 실제 진단 설정, 인자, 관절 순서, 기준 자세 기하.
- `trace.csv`: 제어 step마다 명령·속도·목표·실제 바퀴속도·출력·접촉·실제 관절각·보상 기여.
- `tracking.png`: 기본 S10 Speed와 같은 vx/vy/wz 및 추정기 RMSE 네 그래프.
- `control.png`, `torque.png`, `estimation.png`: 상세 제어·토크·실제/추정 비교. 정책 없는 진단에는 추정 속도가 없어 NaN입니다.
- `summary.json`: 좌/우 회전 정상 구간의 실제 yaw·오차·병진 속력·바퀴별 목표/응답/토크 평균.
- `status.json`: `completed`/`terminated`/`interrupted`/`error`. `completed`는 시험 순서 완료를 뜻하며 추종 합격 판정이 아닙니다.

요약의 회전 정상 구간은 상승 시작 후 `ramp + 0.5`초부터 하강 시작 전까지입니다.
좌/우 구간이 비어 있으면 그 방향까지 실행되지 않았거나 정상 구간 자료가 없는 것입니다.

## 2. 기존 정책의 Play 그래프

```bash
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard \
  --task Research-S10-Stage1V7-Drive \
  --checkpoint logs/rsl_rl/s10_stage1_drive_v7/2026-12-08_18-20-31_full5000_seed42/model_4999.pt
```

Walk는 Task를 `Research-S10-Stage1V7-Walk`, 체크포인트를
`logs/rsl_rl/s10_stage1_walk_v7/2026-12-09_00-36-28_full5000_seed42/model_4999.pt`로 바꿉니다.
**그래프는 기본으로 표시됩니다.** Stage1 키보드 Play를 시작하면
왼쪽 상단 **S10 Speed**가 기본으로 펼쳐져 있습니다. 그래프는 위에서부터 vx, vy, wz,
추정기 RMSE 네 개입니다. 최근 약 10초의 vx/vy는 `cmd`/`act`/`est`를 명령과 같은 수평 heading
좌표계에서 비교합니다. 몸통 선속도 추정치를 로봇 자세로 world에 회전한 뒤 yaw를 제거합니다.
wz는 world z축 기준 `cmd`/`act`를 표시합니다. 현재 추정기는 선속도 3축만 출력하므로
wz의 `est`는 N/A이며 자이로 측정이나 실제값을 추정기 출력으로 대신 표시하지 않습니다.
네 번째 그래프는 최근 1초의 몸통 vx/vy/vz 추정 오차 RMSE [m/s]입니다. 아직 1초가
모이지 않았으면 모인 표본을 사용하고, reset 시 창을 비우며 reset 행은 제외합니다.
추정기가 없는 v8 교사·v7 Oracle·이전 정책에서는 est와 RMSE가 N/A입니다.
수직 world 속도의 0 기준선·실제 비교는 Live Plots의 `vz_world_mps`에 유지합니다.
기존 몸통 좌표계의 실제/추정 선속도 비교는 Live Plots의 `vx_body_mps`/`vy_body_mps`/`vz_body_mps`와
저장된 `estimation.png`에서 계속 확인할 수 있습니다.
제어 로그를 저장하려면 `--telemetry-output 새경로`를 추가합니다. 지정한 폴더에 CSV·설정을 저장하고,
이전 Stage1 정책은 Play 종료 시 PNG·요약도 생성합니다. 기본 Play는 화면 그래프만 표시합니다.
`--no_control_plots`로 화면 그래프를 끈 상태에서도 저장 경로를 주면 기록할 수 있습니다.

바퀴·토크·접촉 등 상세 그래프는 Newton 창의 **Live Plots**에서 해당 항목 왼쪽 `▶`를 누릅니다.
`s10`이라는 별도 하위 메뉴는 없습니다. 이 상세 그래프의 숫자 범례는 다음과 같습니다.

| 그래프 | 범례와 단위 |
|---|---|
| `vx_body_mps`, `vy_body_mps`, `vz_body_mps` | [0] 실제, [1] 추정, m/s |
| `vx_heading_mps`, `vy_heading_mps` | [0] 명령, [1] 실제, [2] 추정, m/s |
| `vz_world_mps` | [0] 0 기준선(수직 명령 없음), [1] 실제 수직 속도, m/s |
| `yaw_world_radps` | [0] 명령, [1] 실제, [2] 추정(N/A), rad/s |
| `estimator_rmse_mps` | [0] 몸통 vx, [1] 몸통 vy, [2] 몸통 vz RMSE, 최근 1초, m/s |
| `fl_wheel_radps` 등 | [0] 기구학 기준, [1] 보정, [2] 최종 목표, [3] action 전 실제, rad/s |
| `fl_wheel_response_radps` 등 | [0] 최종 목표, [1] action 후 실제, rad/s |
| `fl_torque_Nm` 등 | [0] 요청, [1] 모터 제한/강도 적용 후 출력, Nm |
| `tilt_deg` | [0] roll, [1] pitch, 도 |
| `track_width_m` | [0] 앞, [1] 뒤, 몸통 기준 좌우 바퀴 중심 간격, m |
| `fl_contact` 등 | 접촉력 이력의 최대 크기 >3 N이면 1 |

`fl/fr/hl/hr`는 앞왼쪽/앞오른쪽/뒤왼쪽/뒤오른쪽입니다.
기구학 항이 없는 Walk/v5의 기준은 0이며, 바퀴 정책 출력 전체가 보정으로 표시됩니다.
보정은 `최종 목표−기준`입니다. 최종 clip이 적용되면 단순 `5 × 정책 행동`과 다를 수 있습니다.

추정 속도는 **몸통 좌표계** 실제 속도와 비교합니다. 명령 추종은 보상과 같은 yaw만 제거한
**수평 heading 좌표계** 선속도 및 **world z축** 각속도와 비교합니다.
경사에서 이 두 선속도 좌표계를 섞으면 안 됩니다.

U/O는 좌/우 회전, I/K는 전/후진이며 함께 누를 수 있습니다. 일반 키와 Shift의 실제 명령
상한은 터미널 출력을 따릅니다. 초기·전환·좌/우·전진·복합 명령을 각각 충분히 기록합니다.
학습 분포에서 정지에 가까운 자료만으로 추정기 성능을 판단하지 않습니다.
`summary.json`에는 **실제 몸통 xy 속력** `<0.1`, `0.1–0.3`, `≥0.3 m/s`별 추정 RMSE와
표본 수가 들어갑니다. 표본 0인 구간의 정확도는 확인되지 않은 것입니다.
이 구분만으로 회전·충격·미끄러짐·지형 전체의 일반화가 검증되는 것은 아닙니다.

CSV의 `time_before_s`는 action 전 상태·추정·명령·접촉 시점이고, `time_after_s`는 해당
action의 응답 시점입니다. 토크는 마지막 물리 substep의 값이며 제어 주기 평균이 아닙니다.
렌더링은 physics step 중 실행되므로 S10 Speed/Live Plots는 마지막으로 **완료된 행**을 표시합니다.
reset 행의 action 후 값은 NaN이며 요약에서 제외합니다.
CSV에는 몸통·heading 추정치, 축별 추정 RMSE, `vertical_reference_vz=0`과 `vertical_true_vz`가
포함됩니다. 과거 CSV를 다시 그릴 때 미기록 열은 미기록으로 표시하며 실제값으로 대체하지 않습니다.
보상 열 `reward_*`는 가중치 적용 후 **dt를 곱하기 전** 기여입니다. 실제 step reward에는 dt가 곱해집니다.

종료 시 CSV에서 PNG와 요약을 생성합니다. 과거 명시 경로에 저장된 CSV만 다시 그리는 예시:

```bash
env -u PYTHONPATH uv run --locked python -c 'from s10_locomotion.control_telemetry import write_control_report; write_control_report("results/play_drive_v7_control_01")'
```

## 3. 기본자세 폭 확인

`assets/stage1_model.py::nominal_joint_positions()`의 Stage1 기준은 hipx 4개가 모두 0입니다.
전방 hipy/knee는 −0.5/+1.0 rad, 후방은 +0.5/−1.0 rad입니다.
URDF 순기구학의 좌우 바퀴 중심 간격은 앞/뒤 모두 **0.362382 m**입니다.
`assets/s10_cfg.py`의 Deep 원본 hipx는 좌 +0.1/우 −0.1 rad이고,
원본 다리 각도까지 적용한 간격은 **0.293049 m**입니다.
따라서 현재 Stage1 기준자세는 원본보다 약 6.93 cm 넓습니다.
이는 정적 기준각의 기하 비교입니다. 실제 Play의 정책 행동·PD 오차·하중에 따른 자세는
별도이며, CSV의 `q_*`, `q_error_*`, `front_track_m`, `rear_track_m`로 확인합니다.

물리 엔진을 열지 않고 모델 기준값을 재계산하는 명령:

```bash
env -u PYTHONPATH uv run --locked python -c 'import json; from s10_locomotion.turn_diagnostic import stance_geometry; print(json.dumps(stance_geometry(), indent=2))'
```

## 4. v12 회전 재배치·정지 자세의 원인 기록

기존 모델을 그대로 재생하면서 다리의 정책 목표와 실제 응답을 기록합니다. 재학습이나 PD·보상 변경은 없습니다.
사용자 재생과 별개로 이번 계측 수정에서는 학습·물리 시뮬레이션·정책 추론을 실행하지 않습니다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard \
  --task Research-S10-Stage1V12-Drive-Teacher \
  --checkpoint logs/rsl_rl/s10_stage1_drive_v12_teacher/2026-12-12_14-41-55/model_4999.pt \
  --telemetry-output "results/play_control/$(date +%Y%m%d_%H%M%S)"
```

평지에서 시작해 다음 순서로 대략 90초 기록합니다. 전후진은 Shift 없이 낮은 속도로 짧게 움직여
평지 근처에 머물고, 회전에서는 I/K를 누르지 않습니다. 같은 실행에서의 순차 비교이며 독립 초기 조건 비교는 아닙니다.

| 순서 | 조작 | 유지 시간 |
|---|---|---:|
| 1 | 아무 키도 누르지 않음 | 10초 |
| 2 | I: 전진 | 4초 |
| 3 | 키를 놓고 정지 | 5초 |
| 4 | K: 후진 | 4초 |
| 5 | 키를 놓고 정지 | 5초 |
| 6 | Shift+U: 제자리 좌회전 | 10초 |
| 7 | 키를 놓고 정지 | 10초 |
| 8 | Shift+O: 제자리 우회전 | 10초 |
| 9 | 키를 놓고 정지 | 30초 |

Esc로 종료한 뒤 분석에는 `--telemetry-output`에 지정한 폴더 경로만 알려주면 됩니다.
실제 명령·시간은 CSV로 확인하므로 손으로 정밀하게 시간을 맞출 필요는 없습니다.

추가 기록과 단위:

- `action_leg_<leg>_<joint>`: 이번 정책의 다리 출력, 액션 wrapper clip 전 무차원 값.
- `q_target_before_*`: action 전의 이전 처리 목표각 [rad]. `q_*`, `q_error_*`, `qd_before_*`는
  같은 action 전 실제각·기본자세 오차·실제 관절속도 [rad, rad, rad/s]입니다.
- `q_target_*`: 이번 action을 scale·기본각 offset·clip 처리한 목표각 [rad], **액추에이터 지연 전**입니다.
- `q_after_*`, `qd_after_*`: 같은 action 뒤 실제각·실제 관절속도 [rad, rad/s].
- `q_tracking_error_*`: 이번 지연 전 목표각에서 동작 후 실제각을 뺀 값 [rad].
  지연·위치 바이어스를 적용한 모터 내부 PD 오차와 동일하다고 해석하지 않습니다.
- `leg_torque_request_*`, `leg_torque_output_*`: 다리 요청·출력 토크 [Nm], 마지막 물리 substep입니다.
  출력에는 토크 제한과 모터 강도가 반영되므로 요청과 출력 차이를 제한 효과 하나로만 해석하지 않습니다.
- `wheel_position_body_<leg>_<x|y|z>`: action 전, 몸통 root link 기준 바퀴 링크 원점 [m].
  접촉점이나 wheel COM이 아닙니다. 링크 좌표가 없는 환경에서는 NaN으로 기록합니다.
- `contact_force_body_<leg>_<x|y|z>`: action 전 마지막 센서 표본의 몸통 좌표계 접촉력 [N].
  기존 `contact_before_*`는 이력 최대치 기준 판정이라 두 값의 시간 집계 방식은 다릅니다.

`leg=fl/fr/hl/hr`, `joint=hipx/hipy/knee`입니다. 다리 토크는 바퀴가 섞이지 않도록 native joint ID로 읽습니다.
reset 행의 action 후 값은 NaN입니다. 계측은 관측 이력·액션 처리·지연 버퍼를 추가 갱신하지 않습니다.

새 CSV에는 종료 시 `leg_tracking.png`(기본각·목표각·실제각), `leg_torque.png`(요청·출력),
`wheel_positions.png`(몸통 기준 바퀴 XYZ)가 추가됩니다. 기존 네 속도 그래프는 유지합니다.
Live Plots에서도 `fl_hipx_rad`, `fl_hipx_torque_Nm`, `fl_wheel_position_body_m` 등의 항목을 펼칠 수 있습니다.
키보드 재생의 회전 요약은 명령 유지 시간이 ramp+0.5초를 넘은 표본을 사용합니다.
전용 기준 진단의 명시적인 `diagnostic_settled` 판정은 그대로 따릅니다.

해석 순서는 회전에서 목표각이 먼저 변하는지, 목표를 유지하는데 실제각이 밀리는지,
관절 하중이 누적되다 재배치 후 줄어드는지입니다. 이 로그만으로 마찰·PD 중 하나를 원인으로 확정하지 않습니다.
