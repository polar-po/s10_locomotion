# S10 프로젝트 인수인계 — 2026-12-15

## 1. 먼저 알아야 할 현재 상태

사용자가 개인 계정으로 Codex를 옮긴다. 이전 대화가 새 계정으로 자동 전달된다고 가정하지 않는다. 이 문서는 작업 목적·규칙·근거·미완료 항목을 넘기기 위한 자료다.

사용자는 현재 다른 GPT와도 작업 중이며 **테스트 도구와 일부 기능만 수정했고, 논의한 V16 학습 변경 전체는 아직 시키지 않았다**고 명시했다. 실제 저장소에는 최근 GUI·진단 준비 변경이 있다. 이를 보존하고 최신 코드부터 읽는다.

문서 작성 직전 확인한 상태:

- 경로: `/home/noh/s10/s10_locomotion`, 브랜치 `main`.
- HEAD: `8fb6a92` — 기본 키보드 속도 UI와 재생 지도 조정.
- 문서 작성 시작 시 `git status --short` 출력 없음. 이 인수인계 폴더는 이번 요청으로 새로 작성했다.
- 직전 V15 검토 시작 때 읽었던 HEAD는 `1149740`이었다. 그 이후 다른 작업의 변경이 들어왔으므로 과거 상태 설명을 현재 상태로 단정하면 안 된다.
- V15 Drive/Walk 학습은 각각 5000회 완료했고 `model_4999.pt`가 있다.
- V16 설계의 독립 검토는 **진행 도중 인수인계 요청으로 전환됐다. 전체 검토 결론·V16 최종 설계는 아직 제출하지 않았다.**
- 이번 인수인계 작업에서는 생산 코드·설정·모델을 수정하지 않았고, 학습·물리 시뮬레이션·체크포인트 추론을 실행하지 않았다.

새 에이전트의 첫 일은 이 문서를 기계적으로 따르는 것이 아니라 현재 `AGENTS.md`, 최근 변경과 근거 파일을 대조하는 것이다. 이후 사용자가 맡기는 구체 작업을 이어간다.

## 2. 읽는 순서와 파일 역할

| 자료 | 역할 |
|---|---|
| 루트 `AGENTS.md` | 프로젝트의 원래 협업 규칙과 버전별 승인 이력 |
| `START_PROMPT.md` | 새 대화에 붙여 넣을 시작 프롬프트 |
| `AGENTS_SUPPLEMENT.md` | 대화·실행·보존·근거·버전 관리 주의사항 |
| 이 문서 | 사용자 의도, 현재 상태, 기술 사실, 미완료 작업 |
| `V16_REVIEW_REQUEST.md` | 사용자가 준 V16 검토 요구 원문 사본. 확정 사양이 아님 |
| `evidence/report.md` | 기존 진단 결과 보고서 원본 사본 |
| `evidence/evidence.json` | 기존 표 수치와 인과 개입 결과 |
| `evidence/manifest.json` | 기존 조사 당시 출처·실험 목록. 현재 HEAD를 뜻하지 않음 |
| `diagnostic_scripts/` | 기존 진단·분석 스크립트의 보관 사본. 자동 실행하지 말 것 |
| `evidence/control_period_test_A*` | 다른 작업에서 생성한 최근 A 조건 실행 상태·요약 사본 |
| `TRANSFER_MANIFEST.json` | 이번 인수인계 시점의 파일 해시와 로컬 전용 자료 목록 |
| `AGENTS_ORIGINAL_SNAPSHOT.md` | 작성 당시 루트 규칙 사본. 최신 루트 규칙을 우선 확인 |

폴더 내부 상대 경로는 이 문서가 있는 폴더 기준이다. 프로젝트 경로는 저장소 루트 기준이다. 원본 진단의 명령·경로는 당시 로컬 디렉터리를 전제로 하므로 클라우드에 그대로 실행하지 않는다.

## 3. 사용자가 원하는 결과

S10의 실기 적용을 염두에 둔 빠르고 정확한 속도 추종·회전·안정성·지형 적응이 목적이다. 기술 요소를 늘리는 것이 목적이 아니다.

### Drive

- V5 때처럼 충분한 선속도를 내고 명령을 정확히 추종하기.
- 전후진뿐 아니라 회전 및 제자리 회전에서 yaw 오차와 불필요한 병진 이동 줄이기.
- 조작 이후 정지에서 점점 흐르는 현상과 FL 단독 반대 방향 회전 해결.
- 경사에서는 기존 적응 능력을 보존하면서 정지 성능 개선.
- 불필요한 다리 벌어짐·관절각 편차와 Hip 토크 부담 억제.

### Walk

- 특히 저속에서 V5보다 느려진 추종 성능 개선.
- 뒷다리 모임과 이동 후 자세 복원 부족 해결.
- 평지 직진에서는 위상을 고려한 다리 궤적과 자세가 지나치게 다르지 않기.
- 회전·횡이동·경사·험지에서는 필요한 비대칭 허용. 모든 다리 관절각이나 궤적을 무조건 같게 고정하는 요구가 아님.

### 정지와 추정

- 별도 정지 Policy를 만드는 것이 아니라 **하나의 정책에서** 작은/없는 명령에 대해 실제 움직임 억제, 기본 자세 유지·복원, 외란 회복, 경사·험지 적응, 자연스러운 이동/정지 천이를 수행하길 원한다.
- 정지 명령이라도 실제로 밀리고 구를 수 있다. 실제 속도를 숨기거나 관절을 무조건 얼리는 처방을 원하지 않는다.
- IMU·FK로 평지를 판단한 뒤 정지에서 명목 자세를 회복하는 아이디어를 논의했지만, 구현·검증된 평지 확정 장치가 있는 것으로 설명하면 안 된다.
- 신경망 추정기의 편향과 실제 드리프트의 원인을 구별하고 신뢰할 수 있는 추정을 원한다.

### 답변 방식

- 사용자가 Drive/Walk/질문으로 나눠 물으면 각각 빠짐없이 답한다.
- 로그를 읽지 않고 추측하거나, 사용자의 관찰을 그대로 확정 원인으로 반복하는 것을 싫어한다.
- 시간이 걸려도 실제 코드·지표·실험에 기반한 정확한 설명을 원한다.
- 동조보다 독립적인 판단을 원한다. 확실하지 않으면 충분한 근거와 추론 범위를 명시한다.

## 4. 확정 이력과 미승인 제안 구별

### 이미 적용·학습한 V15 범위

- clock 진단 집계 및 보행 높이 기준 오류 수정.
- 활성/비활성축 평가와 보상 분리, 연속 품질, 지지/스윙 및 정지·천이 평가.
- 정지 바퀴 비포화 비용과 큰 오차 증가량 조율.
- 난도 문맥별 LP, 숙달 영역 복습, 한 단계 Preview.
- 기구학 가변 Frequency/Duty, 작업 범위·최소 스윙 시간·위상 연속성 고려.
- 센서/추정 속도 Actor와 특권 Critic의 직접 PPO 및 기존 추정기 MSE 병행.
- 주행/보행 각각 5000회 기본값.

### 당시 제외하거나 보류한 것

- SLIP scheduler, 가변 clearance, Raibert, 수평 발 궤적, IK 행동, 정책 통합은 V15에 추가하지 않았다.
- 곱셈형 보상 게이트와 새로운 정지 종합 품질 보상을 추가하자는 안도 제외했다. 기존 standing quality나 승급 지표의 곱셈이 전부 제거됐다는 뜻은 아니다.
- 회전 형상 규제 완화, 평지 정지 Hybrid, 실제 속도 입력 대조군은 비교 후 판단할 아이디어였다. Oracle은 이후 진단으로 실행했지만 상시 실기 입력으로 승인된 것은 아니다.
- KAIST HOUND의 Barrier·보행 설계·Multi-Critic 등은 상황을 보고 후속 검토하기로 했다. 지금 도입하기로 확정한 것이 아니다.

### V16 검토 중인 것

저층 발진 수정법, 탐색/개방/숙달 조건, 고속 경험 확대, 비활성축 보상 조율, 정지 deadband 통일·복원 경험, 경사 정지, Drive 회전 규제, 형상 비용, 궤적 일관성, 추정기, Frequency/Duty 비교, Multi-Critic 적용 여부, Play GUI를 독립 검토하라는 요청이다.

**D=0.4, dt=0.0025, 배분 15/35/20/20/10, 개방 문턱 60/80/50/95 등은 후보값이다.** V16 설계 전체와 신규 장기 학습은 사용자 승인 전 시작하지 않는다. 원문의 A~F 형식, 종합표와 ablation 계획 요구까지 `V16_REVIEW_REQUEST.md`에 보존했다.

## 5. 프로젝트 구조와 버전 흐름

- 원본: Deep Robotics `rl_training`과 S10 모델. 고정 commit은 `docs/upstream.md`, 파일별 해시는 manifest를 따른다.
- 공통 실행 기반: Isaac Lab 3.0 계열 + Newton/MuJoCo Warp + RSL-RL. 공유 IsaacLab은 읽기만 하고 S10 소스에서 확장한다.
- V5: 중요한 기준 정책. 현재 V15와 Actor 속도 정보·보상·커리큘럼 등이 달라 버전 비교를 단일 요소 ablation으로 해석할 수 없다.
- V6: Drive 기구학 wheel feedforward + residual을 사용한 버전이 있어 재검토 후보. 현재 V15가 이 행동 구조를 그대로 쓰는 것은 아니다.
- V7: 센서 이력 MLP 속도 추정기와 지도학습.
- V8~V13 계열: 특권 교사/학생 및 명령별 커리큘럼·정지/복원 설계가 발전했다. 버전별 정확한 차이는 소스와 문서로 확인한다.
- V14: 센서/추정 속도 Actor의 직접 PPO로 전환. 기존 10프레임 추정기 지도학습 병행, Walk 속도 연동 clock.
- V15: 축별 품질·보상, Preview/LP, 기구학 가변 Frequency/Duty 등.
- Stage1은 독립 Drive·Walk 정책이다. Stage2 정책 통합·자동 전환은 현재 구현 범위가 아니다.

중요 경로:

```text
src/s10_locomotion/tasks/locomotion/config/s10/__init__.py   Task 등록
src/s10_locomotion/tasks/locomotion/config/s10/stage1/
  env_cfg.py, env_cfg_v6.py ... env_cfg_v15.py
  rewards.py, rewards_v6.py ... rewards_v15.py
  commands.py, curriculum.py, signals.py, observations.py
  gait_scheduler.py, symmetry.py, events.py
src/s10_locomotion/task_curriculum.py
src/s10_locomotion/velocity_learning.py
src/s10_locomotion/actuator/PDActuator.py
src/s10_locomotion/playback.py, playback_ui.py, playback_terrain.py
src/s10_locomotion/control_telemetry.py
src/s10_locomotion/physics_diagnostics.py, evaluation.py
src/s10_locomotion/training.py
scripts/train.py, play.py, evaluate.py, test_control_period.py
scripts/train_stage1_v15.sh
```

## 6. 기준 체크포인트와 원자료

모두 저장소 루트 기준이며 기존 파일을 보존한다.

| 정책 | 체크포인트 |
|---|---|
| V15 Drive | `logs/rsl_rl/s10_stage1_drive_v15/2026-12-14_23-17-34/model_4999.pt` |
| V15 Walk | `logs/rsl_rl/s10_stage1_walk_v15/2026-12-15_03-12-59/model_4999.pt` |
| V5 Drive | `logs/rsl_rl/s10_stage1_drive_v5/2026-12-07_00-48-54/model_4999.pt` |
| V5 Walk | `logs/rsl_rl/s10_stage1_walk_v5/2026-12-07_06-29-52/model_4999.pt` |

- 원본 수동 조작: Drive `results/play_control/2026-12-15_10-59-56_145605/trace.csv`, Walk `results/play_control/2026-12-15_11-03-36_626009/trace.csv`.
- 기존 상세 조사: `results/investigation_20261215/`.
- 공유용 학습 요약: `docs/experiments/s10_stage1_drive_v15/2026-12-14_23-17-34/` 및 `docs/experiments/s10_stage1_walk_v15/2026-12-15_03-12-59/`.
- `params/env.yaml`, `params/agent.yaml`도 체크포인트와 함께 보존해야 실제 학습 조건·호환성을 확인할 수 있다.
- README와 오래된 환경 문서에 과거 시점의 ‘미검증’, ‘v4 활성’, ‘3000회’ 등이 남아 있다. 현재 실제 코드·저장 설정·최신 사용자 지시를 우선한다.

## 7. V15 실제 구현에서 혼동하면 안 되는 사실

아래는 V15 기준이며 새 변경이 있으면 다시 확인한다.

### 정책·행동·추정기

- 행동 16개: FL→FR→HL→HR의 다리 12개 위치 잔차 + 바퀴 4개 직접 속도 목표.
- 다리 스케일 hipx 0.125, hipy/knee 0.25, 바퀴 5.0. 스케일은 관절 잔차의 하드 한계가 아니다.
- 명목 hipx는 네 다리 모두 0, 앞 hipy/knee=-0.5/+1, 뒤=+0.5/-1.
- Actor는 현재 센서 프레임에 추정 선속도 3개를 붙여 사용한다. 10프레임은 추정기의 입력 이력이지 Actor가 전체 이력을 직접 받는다는 뜻이 아니다.
- 추정기: 50 특징×10프레임 → MLP 256/128/64 → 몸통 좌표계 선속도 XYZ, MSE 지도학습. Actor에는 detach. recurrent/Kalman 적분기가 아니다.
- 추정기 입력은 각속도·중력, 다리 관절각 12개, 전체 관절속도 16개, 이전 행동 16개. 명령·바퀴각·위상은 제외. 선형 가속도·토크·접촉은 현재 추정기 입력이 아니다.
- PPO와 추정기 손실이 같은 업데이트 과정에서 최적화된다. detach는 추정값을 통한 PPO 역전파를 막는 것이며, 업데이트 중 Actor의 입력 추정 분포까지 고정하는 것은 아니다.
- 정정(후속 코드·저장 설정·체크포인트 대조): V5 Actor는 실제 선속도를 입력받지 않는다. `base_lin_vel=null`, Actor 첫 층 입력은 Drive 57/Walk 59다. V15는 추정 속도 3개 등을 추가한 Drive 60/Walk 64다. 이전 보고서의 ‘V5 실제 속도 관측’ 설명은 오류이며 속도 비교 수치 자체는 유지된다. `ERRATA_20261215.md`를 함께 읽는다.

### 물리·PD

- 기본 외부 물리 dt=0.005s, decimation=4, 정책 dt=0.02s.
- wheel Kp=0, Kd=0.8, effort limit=14Nm, velocity limit=65.5rad/s, armature=0.0005.
- RandomPD는 현재 관절속도를 읽어 명령 지연 후 목표와 비교하고 explicit torque를 계산한다. 모터 세기·속도별 포화·게인 랜덤화가 있다.
- Newton/MJWarp 내부 substep과 외부 PD 갱신은 구별해야 한다. 내부 substep을 늘리는 것만으로 PD가 그 주기마다 재계산되는 것은 아니다.
- dt를 바꾸면 지연의 물리 시간, 접촉 이력 범위, 센서 갱신, 랜덤화·집계와 처리량을 확인해야 한다.
- Kp=0은 토크 해제가 아니다. wheel target=0도 실제 바퀴가 돌면 속도 제동 토크를 만든다. 실제 속도 0에서 경사 유지 토크를 내려면 비영 목표 등이 필요할 수 있다.

### 추종·정지·형상

- V15 활성축 추종 weight +9: 정밀/넓은 커널 0.5/0.5, 평균/최약축 0.7/0.3. 비활성축 비용 -0.5, 스케일 (0.10,0.10,0.20).
- 정지: XY 명령 norm<0.05m/s 그리고 |yaw 명령|<0.10rad/s.
- 정지 motion, standing quality, 자세·형상 복원, 바퀴 비용, 접촉 복구 신호는 이미 있다. ‘정지 학습이 없다’는 설명은 틀리다.
- Walk는 스윙을 끝내고 진폭을 줄이며 정지하고 자세 복원에 1초 보간을 사용한다. 별도 정지 Flag/경과 시간 관측은 없다.
- 정지 deadband와 활성 추종 smooth blend가 겹친다. vx=0.04 또는 yaw=0.08이면 stopped=True인데 해당 축 blend≈0.741이다. 정확히 0인 명령의 장시간 드리프트를 이 중첩만으로 설명할 수는 없다.
- SupportGeometryCost는 이미 각 바퀴의 명목 대비 XY와 내부 복원을 평가하므로 뒷폭 보상을 새로 추가하기 전에 중복을 확인한다.
- 좌우 mirror augmentation은 켜져 있고 PPO mirror loss는 꺼져 있다. 좌우 대칭으로 뒷다리가 함께 모이는 자세나 앞/뒤 차이를 이것만으로 없앨 수 없다.
- 기존 unit_error/pseudo-Huber 비용을 무조건 포화 비용이라고 설명하지 않는다. 실제 함수를 확인한다.

### 커리큘럼·보행 clock

- 평지 승급: instant≥0.70, cycle≥0.90, gait≥0.70, survival≥0.95, directed progress≥0.70. 128개 에피소드 창, 연속 2개 통과 창이 필요하다. 험지/경사는 별도 완화 기준과 노출 조건이 있다.
- Drive와 Walk의 저장 speed stage는 0에 정체됐다. Drive/Walk 병목은 동일하지 않다.
- allocation=(retention,current,frontier,preview,uniform)=(0.20,0.45,0.20,0.10,0.05).
- Preview는 현재 문맥의 32개 이상 경험·생존≥0.95 이후 한 단계만 탐색한다. 실패 시 배분을 줄인다. uniform도 허용 문맥 안이며 최종 고속 전체에 대한 균일 탐색이 아니다.
- `mastered_*`, `unlocked_*` 상태는 이미 있다. 검토 중 코드에서 `unlocked_*`는 탐색한 단계 기록에 가깝고, 일반 표본 배분의 기준은 여전히 `speed_stage`다. 이를 새로운 개방 단계로 그대로 간주하면 안 된다. 최종 개선안은 아직 미확정이다.
- Walk gait 승급은 balanced phase 통과×coverage×wheel pass 구조다. 보상 곱셈 게이트와 다른 경로다.
- LP는 연속 추종 품질과 보행 품질을 사용하지만 승급 문턱 자체를 완화하지 않는다. 정체된 태스크를 자동으로 우선하는 보장도 없다.
- Frequency 2~3Hz, Duty 0.55~0.70, 최소 swing 0.14s, half travel=(0.12,0.05)m. 발 위치별 명령 속력으로 작업 타원 제약과 선호 f/duty를 계산한다. IK 발 목표를 만드는 것은 아니다.

## 8. 기존 진단의 주요 결과와 해석 한계

전체 조건·그림·수치는 `evidence/report.md`, `evidence/evidence.json`을 읽는다. 아래 값은 **새로 수행한 실험이 아니라 이전에 수행한 실험의 인수인계 요약**이다.

### 속도 비교

평지·명목 물성·잡음/외란 없음, 명령 시작 2초, 공통 8~18초 평균:

| 명령 m/s | Drive V5 | Drive V15 |
|---:|---:|---:|
| 0.30 | 0.299 | 0.276 |
| 0.50 | 0.496 | 0.467 |
| 0.75 | 0.744 | 0.676 |
| 1.00 | 0.986 | 0.863 |
| 1.50 | 1.463 | 1.198 |

| 명령 m/s | Walk V5 | Walk V15 |
|---:|---:|---:|
| 0.15 | 0.155 | 0.115 |
| 0.30 | 0.308 | 0.268 |
| 0.50 | 0.477 | 0.471 |
| 0.75 | 0.591 | 0.606 |
| 1.00 | 0.663 | 0.665 |

Drive 저하는 분명하고 Walk는 특히 저속 저하다. 모든 속도에서 Walk가 더 느린 것은 아니다. 저장 학습 상한 밖 명령은 일반화 진단이며 숙달 인증이 아니다. 초기 `drive_speed`의 1.5m/s 긴 재생은 타일 끝 이탈이 있어 `drive_speed_longplane`의 유효 구간을 사용했다.

### ‘안정성 보상을 먹느라 일부러 느리다’ 가설

0.5m/s 평지에서 wheel target만 1.25배로 했을 때 vx≈0.459~0.460→0.490~0.491, 총 보상률≈9.964~9.997→10.463~10.469였다. 이 조건에서는 느린 행동이 총 보상 최선이라는 설명이 지지되지 않는다.

그러나 고정 평지 대조 하나로 전체 학습 분포의 보상 충돌을 부정할 수 없다. 1.25배를 생산 처방으로 확정하지 않는다. 경험·탐색·수렴·커리큘럼·저층 루프 문제의 기여는 추가 분리가 필요하다.

### 학습 승급 병목

- Drive 마지막 500회에 기록된 scalar 평균: 전진 linear pass≈0.939, yaw pass≈0.638, 동시 pass≈0.603. flat frontier instant≈0.638, cycle/gait≈0.999. 비활성 yaw 등 순간 동시 기준이 병목이다.
- Walk flat frontier instant≈0.156, cycle≈0.501, gait≈0.238. yaw 문턱 하나만의 문제가 아니다.
- 이 평균은 기록 scalar 산술평균이다. 에피소드 가중 평균이나 모든 iteration이 기록됐다는 뜻이 아니다.

### FL 발진과 실제 정지 드리프트

- 바퀴 축·순서·PD 산술·토크 scatter에서 상시 FL 부호 반전 오류는 발견하지 못했다.
- 재현 조건에서 FL은 외부 물리 5ms마다 약 -9/+13.5rad/s를 번갈아 보이는 약 100Hz 발진이었다. 평균 +2.25rad/s, 나머지 바퀴는 약 -0.5였다.
- 50Hz 로그는 한 위상만 샘플링해 실제 동작을 오해하게 만들었다. 토크 계산 전 속도와 적분 후 속도를 섞어 PD 부호 오류로 단정하면 안 된다.
- 32개 초기 랜덤 조건 중 발진을 보인 4개에서 모든 정책 행동을 고정했어도 발진이 지속됐다. 같은 고정 목표에서 wheel damping 절반 개입 후 네 경우 모두 큰 교대 진동이 사라졌고 reset은 없었다.
- 별도 복귀 실험의 재현 환경 1개에서는 damping 개입 후 정책 복귀 시 실제 정지 vx≈0.0493→0.00104, 추정 RMSE≈0.01345→0.00596으로 줄었다. 추정기 가중치는 바꾸지 않았다.
- 저층 속도 루프와 현재 접촉·샘플링·동역학의 조합이 중요한 원인이라는 근거다. NN 목표가 매번 바뀌어야 생기는 현상은 아니다. 실제 하드웨어 고장이나 정확한 Newton 수치 안정 한계를 증명한 것은 아니다.
- dt=0.0025 대조에서 발진이 없었지만 기본 dt의 다른 반복도 조용했다. 단일 성공만으로 dt 해법을 확정하지 않는다. 4/32를 일반 고장 확률로 쓰지 않는다.

### 추정기가 ‘흐른다’는 관찰

원본 Drive 정지에서 실제 vx는 약 0.047→0.057로 커지고 추정 vx는 약 0.037에 머물렀다. 최근 1초 RMSE가 증가한 것이며 누적 RMSE나 적분기 drift가 아니다. 발진과 슬립·정책 출력이 실제 상태를 바꿨고 추정 편향이 남았다.

동일 V15 Actor에 실제 속도를 넣는 Oracle 진단도 했지만, 이것은 같은 정책의 입력 교체이지 Oracle로 재학습한 정책이 아니다. 평지 정상 추종은 큰 차이가 없었다. 원본 정지 조건의 조용한 대조는 비결정성 때문에 단독 인과 확정 근거로 쓰지 않는다.

### 경사 정지

첫 2초는 두 비교군 모두 명목 PD로 착지, 이후 V15 정책 또는 명목 PD, 명령=0. 각 양방향 경사·두 반복 평균:

| 경사 절댓값 | V15 하강 속도 m/s | 명목 PD m/s |
|---:|---:|---:|
| 5° | 0.0201 | 0.0319 |
| 10° | 0.0314 | 0.0641 |
| 15° | 0.0316 | 0.0958 |

정책은 더 잘 제동했지만 완전 정지는 아니다. 이 주 비교는 reset이 없었다. 처음부터 정책을 켜 수평으로 내려놓은 별도 -15° 조건은 초기 착지 실패가 반복돼 정지 성능 평균으로 쓰지 않았다.

### 뒷다리 모임

- 원본 Walk 정지에서 HL 목표/실제 hipx≈+0.175/+0.200, HR≈-0.166/-0.194rad. 목표부터 안쪽인 것은 확인됐다.
- 원본 앞/뒤 폭≈0.371/0.235m. 보상은 soft 제약이다.
- 별도 평지 이동 후 정지에서 네 hipx 목표 잔차만 0으로 하면 대표 반복 앞/뒤 폭≈0.318/0.305→0.383/0.386m, 정지 보상률≈2.028→2.530, 토크 비용 감소.
- 네 hip 모두 바꿨고 원본과 같은 자세를 복원한 실험이 아니다. rear-only 원인이나 항상 좁은 자세가 유리하다는 증거로 쓰지 않는다. Multi-Critic이 필요하다는 증거도 아니다.

### 회전

V15 Drive 평지 고정 yaw 명령 0.25/0.5/0.75/1.0에서 실제≈0.18/0.47/0.65/0.79rad/s. 병진 드리프트가 있다. 구조상 회전 불가능한 것은 아니다. 네 바퀴가 고정 진행방향·위치를 유지하면서 횡미끄러짐까지 모두 0이면 제자리 회전 제약이 생긴다. 스키딩·다리 재배치·하중 이동·발 들기와 보상 간의 타협을 검토해야 한다.

## 9. 다른 GPT가 추가한 최근 기능과 실제 확인 범위

HEAD `1149740` 이후 변경을 읽어 확인했다. 구현의 전체 검증이나 코드 리뷰가 완료됐다는 뜻은 아니다.

| 변경 | 현재 파악한 상태 | 주의사항 |
|---|---|---|
| `playback_ui.py` | I/K/J/L/U/O 독립 슬라이더, Ctrl+click 숫자 입력, 학습 범위 제한, Raw, STOP, requested/target/ramp 표시 | Newton viewer 내부 floating 창이다. 별도 OS 창이 아니다. Opposite link 체크박스는 현재 코드에서 확인하지 못했다 |
| 기본 play | 키보드+속도 UI 기본, `--no-speed-ui`로 기존 Shift, `--auto` 자동 명령 | 과거 ‘Shift가 학습 상한에 묶인다’는 설명을 새 기본 UI 전체에 그대로 적용하면 안 된다. 새 UI는 학습 상한 제한 기본 해제 |
| 재생 지도 | v10~v15 작은 반복 피라미드 재생 지도 조정 | 학습 지형 변경과 구별한다. 긴 고속 평가는 작은 지도 이탈을 피해야 함 |
| `physics_diagnostics.py` | A~E dt/D 비교 설정, 물리 시간 기준 지연 환산, wheel PD 계측 | contact force는 50Hz trace에만 있고 물리 스텝 접촉력 기록이 아님 |
| `PDActuator.py` | 선택적 diagnostic_callback 추가 | ‘기존 actuator 파일에 아무 변화가 없다’고 말하면 틀림. 기본 gain 변경과 진단 hook 추가를 구별 |
| `evaluation.py` | 진단 인자 및 지형 열별 incline 설정 정렬 | 최근 오류 수정으로 기존 진단 재현 조건이 달라질 수 있음 |
| `scripts/test_control_period.py` | A/B/C/D/E 별도 프로세스 순차 진단 도구 | 장기 학습 도구 아님. 모든 조건이 실행·통과됐다고 말하면 안 됨 |

로컬 결과의 metadata/matrix에서 확인한 최근 상태:

- `results/control_period_test_A`: A만 실행됐으며 CUDA device-side assert로 failed. 비교 성능으로 사용하지 않는다.
- `results/control_period_test_A_v2`: A만 completed, dt=0.005, decimation=4, damping=0.8, 22초, trace와 요약 파일이 있다.
- 이 인수인계 작업은 위 상태 파일만 확인했다. **A_v2 성능 수치의 상세 검토, B~E 결과 검증, GPU/GUI 통합 동작 검증을 완료하지 않았다.**
- 사용자나 다른 GPT가 더 실행했을 수 있으므로 새 에이전트는 최신 파일과 대화를 다시 확인한다.

## 10. 아직 끝나지 않은 검토와 다음 순서

원래 진행 중이던 요청은 V16 제안의 독립 검증이다. 새 사용자가 그 작업을 이어 달라고 하면 원문 전체를 읽고 다음을 진행한다.

1. 현재 코드·저장 설정·체크포인트와 기존 진단 근거를 대조한다. 이미 있는 기능을 중복 설계하지 않는다.
2. 최근 GUI·진단 준비 변경 및 A_v2 결과를 먼저 확인한다. 이전 실패와 완료 결과를 혼동하지 않는다.
3. 저층 발진의 안정성 비교를 최우선으로 한다. 정확한 메커니즘과 실기 actuator 일치는 아직 미확정이다. A/B/C 우선, 필요시 D/E처럼 효율적인 실험 설계를 검토한다. 실제 실행은 현재 사용자 위임 범위에 맞춘다.
4. 고속 경험의 실제 노출량과 speed stage 정체를 분리한다. 기존 Unlocked/Mastered를 새 구조처럼 또 추가하지 않는다. 단순 범위 확장 비교군도 고려한다.
5. 보상·평가 허용오차와 정지 deadband의 불일치를 수치로 검토한다. 보상 항 개수만 보고 Multi-Critic을 결론내리지 않는다.
6. 정지 복원·형상·경사 적응에 이미 있는 기능을 먼저 평가하고 부족한 데이터/비용/관측을 구분한다.
7. V5/V15 동일 평가, 위상별 발 궤적, 정지 reward 실효 크기, 경사 Oracle, dt/D 처리량 비교 등 아직 안 한 대조를 명시한다.
8. 논문 원문과 공식 구현을 확인하고 번호별 A현재 구현/B원인/C근거/D판정/E개선/F부작용·검증을 작성한다. 최종 표·우선순위·Drive/Walk 차이·Fresh vs Fine-tuning·ablation 계획을 제시한다.
9. V16 본격 구현과 신규 장기 학습은 최종 설계 보고 후 사용자 승인 범위에서만 한다.

검토 중 얻은 부분적인 판단은 최종 확정안이 아니다. 예를 들어 ‘비활성축 비용을 평가 tolerance로 정규화’, ‘명령 유효값 통일’, ‘opening과 mastery 분리’, ‘기존 형상 비용 보완’은 근거를 더 대조해야 한다. PPO는 시뮬레이터 reward의 속도 미분을 직접 역전파하는 방식이 아니므로 reward 곡선 기울기와 정책 gradient를 혼동하지 않는다.

## 11. 논문·공식 구현 출발점

아래는 이전 조사에서 사용했거나 검토 대상으로 찾은 출발점이다. **이 목록의 모든 저장소를 이미 상세 검토한 것은 아니다.** 인용하려면 해당 원문·코드를 직접 확인하고 버전/commit을 기록한다.

- Keep Rollin’: https://dbellicoso.github.io/assets/pdf/bjelonic2019keep.pdf
- Wheeled-legged navigation/locomotion, Lee et al. 2024: https://arxiv.org/html/2405.01792v1
- Racing a Wheeled Quadruped: https://arxiv.org/html/2606.26313v1 ; https://github.com/meisman-ucb/go2w-roll-control-mpc
- Long-distance Go2-W navigation: https://link.springer.com/article/10.1186/s40648-026-00363-4
- LP-ACRL: https://arxiv.org/html/2601.17428v1
- CHRL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11564515/
- Legged Gym: https://github.com/leggedrobotics/legged_gym
- Rapid Locomotion: https://github.com/Improbable-AI/rapid-locomotion-rl
- Walk These Ways: https://github.com/Improbable-AI/walk-these-ways
- DreamWaQ: https://arxiv.org/abs/2301.10602
- HIM: https://arxiv.org/abs/2312.11460 ; https://github.com/Sage-PhysicalAI/HIMLoco
- Learned Contact Estimation / InEKF: https://proceedings.mlr.press/v164/lin22b.html
- Multi-critic Whole-body Twist Tracking: https://arxiv.org/html/2507.08656v1

기존 보고의 주의점: Lee의 yaw±1.5는 학습 명령 범위, Racing의 yaw π/3는 MPC의 soft threshold이며 실측 최대 회전 속도가 아니다. Multi-Critic의 그룹별 정규화 Advantage 합산은 보상 충돌 자동 해결을 보장하지 않는다. 인용할 때 원문을 다시 확인한다.

## 12. 환경과 실행 명령 취급

환경은 `docs/environment.md`와 `uv.lock`을 출발점으로 실제 설치를 확인한다. 과거 기록인 Python3.12·Newton1.6.1·RSL-RL5.5.1 등을 현재 값으로 무조건 단정하지 않는다. 공유 IsaacLab checkout의 hash도 확인한다.

읽기 전용 초기 확인:

```bash
cd /home/noh/s10/s10_locomotion
git status --short
git log -12 --oneline
git -C /home/noh/IsaacLab rev-parse HEAD
```

실행 환경에서는 보통 `env -u PYTHONPATH uv run --locked python ...`을 사용한다. `python`이 셸에서 없다고 환경을 새로 만들지 않는다. 상태 확인만을 위해 `uv sync`나 의존성 업데이트를 자동 실행하지 않는다. pandas는 기존 가상환경에 없으므로 그것만을 위해 의존성을 추가하지 말고 numpy/csv 등을 사용한다.

아래는 사용자가 실행할 수 있는 기존 V15 재생 예다. **이 문서를 읽은 에이전트에 대한 실행 지시가 아니다.**

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/play.py \
  --task Research-S10-Stage1V15-Drive \
  --checkpoint logs/rsl_rl/s10_stage1_drive_v15/2026-12-14_23-17-34/model_4999.pt

env -u PYTHONPATH uv run --locked python scripts/play.py \
  --task Research-S10-Stage1V15-Walk \
  --checkpoint logs/rsl_rl/s10_stage1_walk_v15/2026-12-15_03-12-59/model_4999.pt
```

기존 V15 새 학습 스크립트는 `bash scripts/train_stage1_v15.sh both`다. 지금 다시 실행할 필요가 있다는 의미가 아니다. V16 Task/스크립트가 이미 있다고 가정해 가상의 명령을 주지 않는다. resume은 동일 버전·저장 설정의 정합과 현재 runner의 iteration 지정 의미를 확인한 뒤 안내한다.

## 13. 계정·환경 이동 시 보존

- 같은 PC/동일 Linux 사용자이면 저장소·가상환경·로그가 남아 있는지 확인하고 그대로 사용한다. Codex 계정이 바뀌었다는 이유만으로 재설치하거나 학습을 다시 하지 않는다.
- 다른 환경이면 소스·`uv.lock`·설계/학습 보고서 외에 체크포인트+params, 원본 CSV/NPZ, 자산/manifest를 별도로 옮겨야 한다. GitHub clone만으로 완전 복구되지 않는다.
- 이 폴더와 별도로 제공되는 zip에는 핵심 문서·수치·작은 그림·스크립트 사본만 있다. 체크포인트·대형 raw trace·가상환경·로봇 자산 전체는 들어 있지 않다.
- 다른 PC에서는 `TRANSFER_MANIFEST.json`으로 누락과 SHA-256을 확인한다. 원본 조사 manifest의 과거 HEAD와 현재 코드 HEAD가 다른 점도 기록한다.
- 계정 인증정보·토큰을 문서나 Git에 넣지 않는다. 계정 간 대화 기억이 전달됐다고 주장하지 않는다.
