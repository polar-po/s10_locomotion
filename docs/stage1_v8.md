# Stage1 v8 — 교사 PPO와 추정기 학생

상태: 사용자 실행 교사 학습은 Drive/Walk 모두 5000 iteration 종료했습니다. 저장 로그에서 Drive는 조기 종료로 붕괴했고 Walk는 생존하지만 동시 속도 추종이 부족했습니다. 2026-12-10 요청에 따라 학습·재생 경사를 피라미드 방식으로 수정했습니다. 수정 후 재학습·물리 재생은 미실행입니다. `PASS`는 아래 고정 평가를 실제 실행해 얻어야 하며 CPU 검사 통과를 주행 성공으로 해석하지 않습니다.

## 설계와 파일

주행·보행을 계속 독립 정책으로 학습합니다. 출력은 다리 목표각 12개와 바퀴 목표속도 4개입니다. v8 주행은 기구학 기준값을 더하지 않습니다. 바퀴 action scale은 5rad/s, 최종 목표 clip은 ±100rad/s입니다. action 자체가 ±1로 제한되는 구조는 아닙니다. 기존 RandomPDActuator·물리 dt 0.005s·정책 50Hz·모터 한계·지연·물성 랜덤화는 유지합니다.

| 역할 | 학습 방식 | 액터 입력 |
| --- | --- | --- |
| 교사 | PPO | 노이즈 없는 실제 선속도·각속도·중력·관절 상태·이전 행동·명령·높이 스캔·바퀴별 접촉 및 접촉력, 보행은 위상 추가 |
| 학생 | 교사 행동 모방 + 속도 지도학습 | 현재 센서 관측·명령·이전 행동·추정 선속도, 보행은 위상 추가 |
| 속도 추정기 | 실제 몸통 선속도 3축을 정답으로 MSE 지도학습 | 기존 50차원 센서/이전 행동 × 10프레임, MLP [256,128,64] |

학생이 직접 방문한 상태에서 고정된 교사가 정답 행동을 만듭니다. 학생의 보상·크리틱으로 PPO 업데이트하지 않습니다. 교사와 학생을 동시에 PPO 학습하지도 않습니다. 학생의 모방 손실은 `0.5*(다리 12개 MSE 평균 + 바퀴 4개 MSE 평균)`이고 추정기 MSE를 계수 1.0으로 더합니다. 추정 속도는 액터 입력에서 detach하므로 추정기는 속도 MSE로만 학습됩니다. 학생은 결정론적으로 행동하며 탐색 노이즈를 넣지 않습니다. 라벨은 현재 RSL-RL rollout buffer에서 학습하며, 전체 과거 데이터셋을 계속 누적하는 원형 DAgger 구현은 아닙니다.

교사/critic 전용 그룹이 학생의 `VelocityActor` forward에 들어가지 않는 계약과 교사 가중치 동결을 CPU에서 검사합니다. 학생 JIT/ONNX 입력은 기존처럼 `policy` 히스토리 하나입니다. 학생의 teacher 그룹은 학습 시 라벨 생성에만 필요합니다.

ETH 휠레그 논문의 특권 교사·학생 방문 상태 라벨링을 참고했습니다. 원논문의 학생은 GRU와 높이 스캔을 사용합니다. 여기서는 사용자 합의에 따라 기존 블라인드 10프레임 MLP 추정기를 유지하므로 완전 재현은 아닙니다. [원논문 Low-level Policy Details·S7](https://junja94.github.io/learning_robust_autonomous_navigation_and_locomotion_for_wheeled_legged_robots/assets/paper/AOW_preprint.pdf)

| 파일 | 담당 |
| --- | --- |
| `tasks/locomotion/config/s10/stage1/env_cfg_v8.py` | Task 환경·관측·행동·보상 연결/가중치·PPO/학생 설정 |
| `stage1/rewards_v8.py` | 보상식. 추종식 외 공통 자세·정지식은 보존된 v6 함수 재사용 |
| `stage1/curriculum.py` | 기존 승급 구현 + 과제별 표본 배분 구현. 각 env cfg가 선택 |
| `stage1/observations.py`, `stage1/terrains.py` | 교사 접촉 관측, 공통 지형 구현. 과거 v8 경사판 함수는 보존하되 현재 학습에서는 선택하지 않음 |
| `stage1/events.py` | 과거 경사판 초기 높이 보정 보존. 현재 피라미드는 기존 root reset 사용 |
| `task_curriculum.py` | 환경과 분리된 진행도 기반 task sampler 및 저장 상태 |
| `teacher_student.py` | 기존 추정기 학생·모방/속도 손실 |
| `training.py` | 기존 runner + 교사 초기화·학생 resume·재생 계약 |
| `stage1_gate.py` | 고정 완료 표, 통과 기준, 보고서 검증 |

버전별 구현 파일은 `env_cfg_vN.py`와 `rewards_vN.py`만 추가합니다. 커리큘럼·관측·이벤트·지형·학습 runner는 위 기능 파일에 함께 두고 각 env cfg가 필요한 함수·클래스를 선택합니다. 기존 버전의 함수·클래스와 기본값은 유지합니다. 실험별 실행 스크립트·테스트·문서의 버전 이름과 학습 명령은 그대로 유지합니다.

환경/보상은 v6를 상속하고 변경점을 v8 env cfg에서 명시합니다. 선속도 보상 5.0, yaw 보상 4.0 및 기존 자세·정지·접촉 항의 가중치를 유지합니다. v8에서는 보상·기록·평가의 yaw 허용 오차 하한을 0.10에서 0.05rad/s로 줄입니다. 선속도 오차 하한은 0.05m/s입니다. 상대 오차는 두 경우 모두 명령 크기의 20%입니다. 작은 회전 명령에 정지한 상태가 통과하는 문제를 줄이며, 기존 v5~v7 판정은 바꾸지 않습니다.

## 속도·지형 커리큘럼

단일 전역 상한의 승급/강등 대신 `(명령 종류, 선속도 구간, yaw 구간, 지형 종류, 지형 행)`별로 과제를 구분합니다.

- Drive: 정지·직진·역진·좌우 제자리회전·전진 좌우회전·후진 좌우회전, 총 9종.
- Walk: 위 9종 + 좌우 횡보행, 총 11종.
- 각 명령 종류의 전체 배분량은 동일합니다. 제자리회전 좌/우는 각각 Drive의 1/9, Walk의 1/11을 유지합니다. 종류 안에서 과제 난도의 배분을 조절합니다.
- 속도 구간 경계는 목표 상한의 `[0, 0.2, 0.5, 1]`입니다. 비영 선속도 최소 0.05m/s, yaw 최소 0.15rad/s입니다. 명령 없는 축은 정확히 0입니다.
- 전체 과제 탐색 10%, 쉬운 과제 복습 20%, 진행도 기반 배분 70%를 혼합합니다. 초기에는 쉬운 과제 prior가 진행도 항에도 작용하고 경험이 쌓이면 줄어듭니다.
- 과제 점수는 총 보상이 아니라 명령별 정규화한 연속 추종 점수이며, 보행 품질·정지 바퀴 속도·기울기·지형 노출을 반영합니다. 요청한 축에서 실제 속도가 완전히 0이면 그 축의 점수는 0입니다.
- 넘어짐으로 종료한 에피소드는 연속 점수에 0.5를 곱합니다. 제동 중 실패도 포함합니다. 생존 통계도 별도로 저장합니다.
- 미리 정한 평가 구간 전체를 분모로 사용해 조기 실패가 남은 시간을 분모에서 지우지 못하게 합니다. 지형이 실제 바퀴 아래에서 관측되지 않으면 그 지형의 높은 점수를 기록하지 않습니다.
- 과제별 점수 EMA 차이의 EMA를 signed learning progress로 사용합니다. 회전 성능이 나빠도 직진이 회전 표본을 모두 가져갈 수 없습니다.

[LP-ACRL](https://arxiv.org/html/2601.17428v1)의 signed progress/softmax 배분을 참고했습니다. 원논문은 episodic reward를 쓰고 ANYmal에서 검증했습니다. 명령 종류별 최소 배분, 복습·탐색·초기 prior, 추종 점수 사용은 S10을 위한 변형이며 논문과 같은 결과를 보장하지 않습니다.

학습 목표 범위는 Drive vx ±1.5m/s, vy 0, yaw ±1.0rad/s; Walk vx ±0.8m/s, vy ±0.25m/s, yaw ±0.8rad/s입니다. 이 범위를 sampler가 경험할 수 있다는 것과 실제로 추종할 수 있다는 것은 다릅니다. v8의 `progress=1`/Shift 상한은 **목표 범위**이며 학습 성공의 증거가 아닙니다.

지형은 24×24m 타일, 10행×4열입니다. 평지·5~30mm 요철·피라미드/역피라미드 경사를 각각 한 열에 둡니다. 경사 범위는 기존처럼 `(0, tan(15°))`, 중앙 평탄부 2m, 타일 내부 평탄 테두리 0.25m입니다. 표면은 height field 삼각망이며 타일 바깥 네 변은 높이 0으로 연결됩니다. CPU 메시 검사에서 최대 난도 타일의 한쪽 경사 구간이 8m 이상인 것을 확인했습니다. 피라미드의 대각 방향 경사는 설정값과 다를 수 있으며, 기존 고정 평면 경사 평가는 별도 조건입니다.

기존 v8 교사는 얇은 경사판을 사용하는 이전 지형에서 학습됐습니다. 새 지형으로 재생할 수는 있지만 기존 학습 조건의 정확한 재현이 아닙니다. 지형 생성 함수·경사 범위·중앙 평탄부 등을 체크포인트 과제 계약에 포함해 이전 경사판 커리큘럼 통계를 새 피라미드 학습에 resume하지 못하게 했습니다. 기존 모델·로그는 보존합니다. v5~v7 Task는 변경하지 않습니다.

v8 키보드 재생의 기본 지도는 12×12m 타일 2행×4열입니다. 학습 지도는 24×24m 타일이며 `--training_map`으로 볼 수 있습니다. v5~v7의 재생 지도 크기는 기존대로 유지합니다. 피라미드 중앙에서 제자리회전만 하면 중앙 평탄부에 머무를 수 있으므로 이를 경사 위 회전 경험으로 해석하지 않습니다.

한 에피소드는 10초입니다. 0~1초 정지 → 1~8초 배정 명령 → 8~10초 정지입니다. 명령 전환은 0.3초 ramp, 점수 계산은 시작/ramp 후 0.5초를 더 제외합니다. 시간표가 깨지지 않도록 초기 episode length 무작위화는 끕니다. 외란 크기의 자동 승급은 이번 버전에서 사용하지 않으며 초기 약한 밀침 설정을 유지합니다.

피라미드에서는 생성기가 돌려주는 중앙 평탄부 origin 높이를 사용하고 기존 root reset으로 시작합니다. 과거 경사판용 추가 초기 Z 보정을 적용하지 않습니다. 초기 관절각과 샘플링하는 자세·속도 범위는 유지합니다. 실제 착지·장시간 지지 안정성은 수정 후 물리 실행으로 검증해야 합니다.

TensorBoard `Curriculum/forward_speed/` 아래 `task_coverage`, `terrain_level_sampled`, `그룹명/sampled_score`, `그룹명/episodes`를 봅니다. `sampled_score`는 적응적으로 뽑힌 학습 표본의 통계이며 고정 완료 평가의 성공률과 다릅니다. 학생 `Loss/behavior_legs`, `Loss/behavior_wheels`, `Loss/velocity_mse`, `Loss/velocity_rollout_rmse_x/y/z`는 모방 오차와 추정 오차를 구분합니다.

## 실행 순서

아래 명령은 사용자 실행용입니다. 자동 실행하거나 교사 뒤에 학생을 무조건 시작하지 않습니다. 5000 iteration은 기본 예산이지 성능 보장이 아닙니다.

주행 교사부터 시작합니다.

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/legacy/train_stage1_v8.sh drive teacher
```

실험 이름은 `s10_stage1_drive_v8_teacher`이고 Task는 `Research-S10-Stage1V8-Drive-Teacher`입니다. 보행은 `bash scripts/legacy/train_stage1_v8.sh walk teacher`입니다. 두 교사를 차례로 실행하려면 `both teacher`를 사용합니다. 기존 `train_stage1.sh`/`scripts/legacy/train_stage1_v7.sh`는 이전 버전용으로 유지합니다.

교사 재생과 고정 완료 평가입니다. `/실제경로/teacher.pt`는 생성된 모델 파일로 바꿉니다. 재생에는 옆의 `params/env.yaml`도 필요합니다. 속도 그래프와 기록은 기존처럼 기본으로 켜집니다.

```bash
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard --task Research-S10-Stage1V8-Drive-Teacher --checkpoint /실제경로/teacher.pt
env -u PYTHONPATH uv run --locked python scripts/evaluate.py --task Research-S10-Stage1V8-Drive-Teacher --checkpoint /실제경로/teacher.pt --stage1-gate --output results/eval_v8_drive_teacher_01
```

평가가 끝나면 `gate.json`에 `passed`, 조건별 `failed` 항목을 기록합니다. `completed`와 `passed`를 구분합니다. 평가 실패 시 잘못된 교사를 학생에게 복사하지 않습니다.

교사 평가를 통과한 뒤 학생을 시작합니다. 같은 교사 파일의 SHA256을 gate 보고서와 대조합니다. 교사 optimizer·iteration·과제 배분 상태는 학생 초기화에 복사하지 않습니다.

```bash
bash scripts/legacy/train_stage1_v8.sh drive student /실제경로/teacher.pt /home/noh/s10/s10_locomotion/results/eval_v8_drive_teacher_01/gate.json
```

학생 Task는 `Research-S10-Stage1V8-Drive-Student`, 실험 이름은 `s10_stage1_drive_v8_student`입니다. 보행 학생은 `walk student`, 보행 교사 파일과 보행 gate 파일을 사용합니다. 서로 다른 교사가 필요하므로 `both student`는 지원하지 않습니다.

학생 재생과 완료 평가입니다.

```bash
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard --task Research-S10-Stage1V8-Drive-Student --checkpoint /실제경로/student.pt
env -u PYTHONPATH uv run --locked python scripts/evaluate.py --task Research-S10-Stage1V8-Drive-Student --checkpoint /실제경로/student.pt --stage1-gate --output results/eval_v8_drive_student_01
```

교사/학생 모두 이어 학습은 같은 역할·주행/보행·병렬 환경 수·지형/과제 설정을 사용하고 명시적인 로컬 체크포인트를 지정합니다. 예를 들어 학생 resume은 다음과 같습니다. 학생 resume에는 교사 gate 경로를 다시 지정할 필요가 없습니다.

```bash
env -u PYTHONPATH uv run --locked python scripts/train.py --task Research-S10-Stage1V8-Drive-Student --viz none --num_envs 4096 --max_iterations 1000 --checkpoint /실제경로/student.pt
```

`max_iterations`는 이 재개에서 추가 실행할 횟수입니다. 모델·optimizer·과제별 EMA/진행도/횟수는 복원하지만 물리 상태·히스토리·난수까지 동일한 재개는 아닙니다. v8 재생은 모델만 읽으며 학습 지도나 optimizer를 복원하지 않습니다.

TensorBoard는 전체 로그를 그대로 엽니다.

```bash
env -u PYTHONPATH uv run --locked tensorboard --logdir logs/rsl_rl --port 6006
```

## 고정 Stage1 완료 기준

이 수치는 이번 v8에서 선택한 공학적 기준이며 원논문의 표준값은 아닙니다. 학습 중 임의로 낮춰서 통과 처리하지 않습니다.

- 평지, 요철 진폭 5/30mm, 경사 ±3/8/15°를 평가합니다.
- Drive 선속도 0.1/0.5/1.5m/s, yaw 0.2/0.4/1.0rad/s를 사용합니다. Walk는 선속도 0.1/0.3/0.8, yaw 0.15/0.3/0.8, 횡속도 0.05/0.1/0.25입니다. 직진·역진·좌우 순수 회전 및 전후진×좌우 회전의 모든 선속도/yaw 조합을 포함합니다.
- 조건별 최소 3회 반복합니다. Drive 441조건×3=1323환경, Walk 495조건×3=1485환경입니다. 지형 메시지는 9종을 공유합니다.
- 조건별 전체 예정 추종 구간에서 동시 추종 통과율 ≥80%, 제동 후 정지 통과율 ≥80%, 16초 전체에서 무실패 비율 ≥90%를 요구합니다. 3회 반복이면 셋 모두 무실패여야 합니다. 정지 과제는 추종 구간에서도 정지 통과율 ≥80%를 요구합니다.
- 보행은 접촉 패턴 일치 ≥80%, 각 다리 스윙 중 비접촉 비율 ≥60%, 접촉 중 바퀴 평균 원주속력 ≤0.05m/s도 요구합니다.
- 선속도 허용 오차 `max(0.05m/s, 명령 속력의 20%)`, yaw 허용 오차 `max(0.05rad/s, |명령 yaw|의 20%)`입니다. 정지 기준은 실제 수평 속력 ≤0.02m/s, yaw ≤0.05rad/s, 각 바퀴 원주속력 ≤0.02m/s입니다.
- 첫 실패 이후 autoreset으로 얻은 표본은 성공으로 세지 않고, 예정 구간 전체를 분모로 유지합니다. 한 조건의 실패를 다른 조건의 성공으로 평균내어 숨기지 않습니다.

기본 평가는 관측 노이즈·밀침 없이 nominal 동역학에서 수행합니다. `--randomized`를 붙이면 물성·모터 랜덤화 조건으로 별도 평가할 수 있습니다. 이 완료 기준이 실기 전이·센서 오류·외란 전 범위의 검증을 대신하지는 않습니다. 경사 통과를 Stage2로 넘기지 않습니다.

두 학생의 gate가 모두 통과하면 다음 명령으로 Stage1 완료를 확인합니다. 이후 작업은 Stage2 통합·주행/보행 전환입니다.

```bash
env -u PYTHONPATH uv run --locked python scripts/legacy/check_stage1_v8_ready.py --drive results/eval_v8_drive_student_01/gate.json --walk results/eval_v8_walk_student_01/gate.json
```

## 검증 기록

CPU 검사에서 Task/CLI 해석, 직접 바퀴 출력, 특권 정보 격리, 속도 추정기 입력, 교사 동결, 실제 RSL-RL buffer를 통한 모방/속도 손실 업데이트, 교사 초기화와 학생 resume, 과제 상태 저장/복원, 좌우 접촉/힘 반전, 정지 회전의 실패 판정, 고정 평가 조건 누락 거부를 확인합니다. 기존 버전 회귀 검사도 함께 수행합니다. GPU 물리 step이나 `runner.learn()`은 이 검사에서 호출하지 않습니다.

파일 배치 정리 후 확인: 전체 CPU 검사 **296개 통과**(기존 266개 + v8 30개), 변경 Python 파일 Ruff 통과, 학습 쉘 스크립트 `bash -n` 통과. 환경·agent 설정 24종은 import 경로를 제외하고 정리 전과 동일합니다. 기존 커리큘럼·지형 함수 본문을 보존했고, 정리 전 v8 경로로 저장한 체크포인트의 모델·과제 상태 복원 검사도 통과했습니다. 네 v8 Task의 launcher 설정 검증은 simulator를 실행하지 않고 통과했습니다. 교사/학생 성능, GPU 메모리·처리량, 경사 착지와 회전의 물리적 안정성은 미검증입니다.

2026-12-10 피라미드 복구: `tests/test_stage1_v8.py`와 `tests/test_keyboard_playback.py` **49개 통과**, 변경 Python 파일 Ruff 통과. 두 방향의 24m 피라미드 메시를 CPU에서 생성해 외곽 높이 0·전체 면적 덮임·중앙 지지 평탄부·8m 이상 경사 구간을 확인했습니다. 재생 크기 분리와 지형이 다른 커리큘럼 상태 복원 거부도 검사했습니다. 물리 시뮬레이션·정책 실행·학습은 호출하지 않았습니다.
