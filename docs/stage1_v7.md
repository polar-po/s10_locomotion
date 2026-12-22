# 1단계 v7: 속도 추정과 독립 Drive/Walk

상태: 코드와 CPU 검사를 완료했습니다. 실제 시뮬레이션 학습·주행·성능 평가는 실행하지 않았습니다.

## 변경 범위

v6의 보상·행동·액추에이터·지형·명령 커리큘럼·Walk 위상을 유지하고 속도 관측 구조만 비교합니다. 기존 v5/v6 Task, 모델, 로그는 보존합니다.

v7의 환경·추정기·PPO 설정 파일은 `stage1/env_cfg_v7.py`입니다. v6의 환경·보상 스케일은 `env_cfg_v6.py`에서 상속하며, 보상 계산식은 `rewards_v6.py`가 제공합니다. v7의 값을 별도로 실험할 때는 `env_cfg_v7.py`에 덮어쓰기를 명시합니다. `v7.py`는 이전 import 경로 호환용이며 활성 Task는 `env_cfg_v7.py`를 직접 참조합니다. 파일 구조 정리는 실제 보상 값·학습 알고리즘 변경이 아닙니다.

| 조건 | Drive Task | Walk Task | 로그 폴더 |
|---|---|---|---|
| 기존 기준 | `Research-S10-Stage1V6-Drive` | `Research-S10-Stage1V6-Walk` | 기존 v6 폴더 |
| 추정 속도 | `Research-S10-Stage1V7-Drive` | `Research-S10-Stage1V7-Walk` | `s10_stage1_{drive,walk}_v7` |
| 실제 속도 | `Research-S10-Stage1V7-Drive-Oracle` | `Research-S10-Stage1V7-Walk-Oracle` | `s10_stage1_{drive,walk}_v7_oracle` |

로그는 모두 `logs/rsl_rl/` 아래 새 실행 폴더에 저장합니다. Drive와 Walk는 추정기·Actor·Critic·optimizer를 공유하지 않습니다. 모두 새 초기값에서 시작하며 v5 Actor 복사는 사용하지 않습니다.

## 관측과 학습

- 정책 주기: 기존과 같은 0.02초. 현재를 포함한 10프레임의 첫 시점과 마지막 시점 차이는 0.18초입니다.
- 센서 히스토리는 IsaacLab ObservationManager가 관리합니다. 저장 순서는 oldest → newest이고, 추정기에는 current → past 순서로 변환해 넣습니다. reset된 환경은 새 에피소드의 첫 프레임으로 채우며, 단순 get_observations 호출로 히스토리를 진행하지 않습니다.
- Drive의 기존 57차원, Walk의 기존 59차원을 각각 10프레임 보관합니다. Actor의 행동 MLP는 그중 **최신 1프레임 + 추정 속도 3개**만 받습니다. 행동 MLP 입력은 60/62차원입니다.
- 추정기 입력은 각속도 3, 중력 방향 3, 다리 상대 관절각 12, 전체 관절속도 16, 이전 행동 16을 합친 50차원 × 10프레임입니다. 명령·마스킹된 바퀴 관절각·보행 위상·실제 선속도·지형 정보는 추정기 입력에서 제외합니다. 센서 스케일과 노이즈는 v6와 같으며, Actor 최신 프레임과 추정기 최신 프레임은 같은 관측값입니다.
- 추정기는 MLP `[256, 128, 64]`, ELU, 출력은 몸통 좌표계의 `[vx, vy, vz]`(m/s)입니다. 은닉층 크기와 MSE 계수 1.0은 이번 S10 구현의 선택입니다.
- 정답은 별도 `velocity_target` 그룹의 노이즈·스케일링 없는 `root_lin_vel_b`입니다. 같은 관측 시점의 정답을 PPO rollout에 함께 저장합니다.
- 추정기는 MSE 지도학습, Actor는 PPO, Critic은 PPO의 가치 회귀로 병행 학습합니다. 각 PPO minibatch에서 `PPO loss + 1.0 * velocity MSE`로 한 번의 optimizer step을 수행합니다.
- **추정 속도는 Actor로 전달할 때 detach합니다.** 추정기 파라미터는 MSE로만 학습하고, 정책 보상이 속도 출력의 물리적 의미를 바꾸지 않게 합니다. 이 gradient 경계는 이번 구현의 명시적인 선택이며, 원논문의 공개되지 않은 구현 세부와 동일하다고 주장하지 않습니다.
- Actor/Critic은 기존 `[512, 256, 128]` MLP와 PPO 설정을 유지합니다. Critic의 실제 선속도·지형 관측은 바꾸지 않습니다. 좌우 증강은 10프레임 모두와 속도 정답의 y 부호에 적용됩니다.
- Oracle은 현재 관측 1프레임과 실제 선속도 3개를 받는 일반 MLP/PPO입니다. 추정기나 히스토리는 사용하지 않습니다.

Drive는 기구학 기본 바퀴 속도 + 정책 잔차, Walk는 기존 다리/바퀴 행동과 접촉 중 구름 억제를 유지합니다. 정책 출력은 둘 다 16개입니다.

## 논문과의 관계

참고: [Learning Robust and Flexible Locomotion of Wheel-Legged Quadruped Robots in Complex Terrains](https://rasevents.org/uploads/documents/pdfviewer/46/3c/200357-1697.pdf), II-C, III-B.

10프레임 MLP 속도 추정, 실제 속도 MSE 지도학습, PPO와의 병행 학습, Actor의 추정 속도/현재 관측 입력을 참고했습니다. 원논문은 하나의 정책과 다양한 CPG 접촉 패턴을 학습합니다. 이번 실험은 v6 기준의 독립 Drive/Walk, 기존 보상·고정 Walk 위상·Drive 기구학 잔차를 유지하므로 원논문의 완전한 재현이 아닙니다. 통합 정책은 다음 비교 과제입니다.

이번에는 교사–학생, GRU, 잠재벡터, 기본 발 궤적/역기구학, P3O를 추가하지 않습니다.

## 학습 명령

프로젝트 디렉터리에서 실행합니다. 아래 명령 자체가 실제 학습을 시작합니다.

```bash
cd /home/noh/s10/s10_locomotion

# 추정 속도: Drive가 정상 종료된 뒤 Walk를 독립적으로 새 학습
bash scripts/legacy/train_stage1_v7.sh both estimated --seed 42 --run_name full5000_seed42

# 실제 속도 입력 비교: 별도 새 실행
bash scripts/legacy/train_stage1_v7.sh both oracle --seed 42 --run_name full5000_seed42
```

스크립트 기본값은 환경 4096개, 5000 iteration입니다. `both` 대신 `drive`/`walk`로 한 종류만 실행할 수 있고 뒤에 CLI 인자를 전달할 수 있습니다. 5000은 첫 비교의 고정 학습 예산이며 수렴을 보장하는 숫자는 아닙니다.

기존 기준을 같은 조건으로 새로 학습하는 명령:

```bash
env -u PYTHONPATH uv run --locked python scripts/train.py --task Research-S10-Stage1V6-Drive --viz none --num_envs 4096 --max_iterations 5000 --seed 42 --run_name velocity_baseline_seed42
env -u PYTHONPATH uv run --locked python scripts/train.py --task Research-S10-Stage1V6-Walk --viz none --num_envs 4096 --max_iterations 5000 --seed 42 --run_name velocity_baseline_seed42
```

기존 v6 Walk 결과 중에는 v5 Actor 초기화와 초기 지형 범위 변경을 적용한 실행이 있습니다. 그런 과거 결과를 위 cold-start 조건과 동일한 통제 실험으로 해석하지 않습니다. 세 조건을 비교할 때 환경 수·iteration·seed·초기 지형·초기화 방식을 맞춥니다.

같은 v7 체크포인트를 이어 학습하려면 동일 Task/환경 수에서 `--checkpoint /절대경로/model_XXXX.pt`를 전달합니다. 추정/Oracle 또는 Drive/Walk를 바꾼 resume은 거부합니다. optimizer, 추정기 가중치와 커리큘럼도 함께 복원하며 물리 에피소드는 새로 시작합니다.

## 재생과 평가

회전 실패 원인 분리를 위한 [정책 없는 기준 회전 진단·Play 속도/바퀴 제어 그래프](control_diagnostics.md)를 추가했습니다.
이 도구 추가로 v7의 학습 보상·행동·게인·추정기 구조는 변경하지 않습니다.

`/절대경로/model_4999.pt`는 실제 생성된 체크포인트로 바꿉니다. 키보드 재생은 체크포인트 옆의 `params/env.yaml`도 필요합니다.

```bash
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard --task Research-S10-Stage1V7-Drive --checkpoint /절대경로/model_4999.pt
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard --task Research-S10-Stage1V7-Walk --checkpoint /절대경로/model_4999.pt
```

Oracle 모델은 Task 뒤에 `-Oracle`을 붙입니다. 일반 자동 재생도 같은 Task와 체크포인트를 사용합니다. 재생은 Actor만 로드하며 학습용 optimizer나 지형 배열을 복원하지 않습니다. 체크포인트의 버전·Drive/Walk·추정/Oracle·히스토리 메타데이터를 확인합니다.

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate.py --task Research-S10-Stage1V7-Drive --checkpoint /절대경로/model_4999.pt --output results/eval_v7_drive_seed42
env -u PYTHONPATH uv run --locked python scripts/evaluate.py --task Research-S10-Stage1V7-Walk --checkpoint /절대경로/model_4999.pt --output results/eval_v7_walk_seed42
```

평가 출력은 새 경로여야 합니다. 기존 평가와 같은 명령·경사 조건을 사용하며 실제 평가는 아직 실행하지 않았습니다. Oracle 비교도 해당 Task 이름으로 실행합니다. v6/추정/Oracle 결과는 기존 `scripts/compare_stage1.py` 명령의 `--baseline`, `--candidate`, `--output`으로 비교합니다.

추정기 학습 로그는 `Loss/velocity_mse`, `Loss/velocity_rollout_rmse_{x,y,z}`, `Loss/velocity_rollout_bias_{x,y,z}`입니다. rollout 지표는 업데이트 전 실제 행동에 사용된 파라미터의 오차입니다. 학습 분포의 지표이므로 일반화 성능 검증과 구별합니다.

평가 `summary.json`에는 각 구간의 `velocity_estimator.rmse_xyz`와 `bias_xyz`가 추가됩니다. `trace.npz`의 `velocity_estimate_b`, `velocity_true_b_before_action`, `estimation_time`은 모두 action 직전 시점의 짝입니다. 이 시계열로 전환 시 지연을 별도 분석할 수 있습니다. 현재 요약은 지연 값을 자동 추정하지 않습니다. 기존 속도 추종·정지·보행 접촉·미끄러짐 지표도 유지합니다. 이 평가 지도는 평면 경사 중심이므로 복잡 지형 통과 능력은 별도 실제 평가가 필요합니다.

## 추론 내보내기

추정 Actor의 TorchScript/ONNX에는 추정기와 행동 MLP를 함께 포함합니다. 입력은 `policy` 히스토리 570/590개이며 실제 속도 정답이나 Critic 관측은 포함하지 않습니다. 외부 배포 시 센서 스케일·관절 순서·oldest → newest 히스토리를 호출자가 동일하게 구성하고 reset해야 합니다. 내보낸 모델 자체는 히스토리를 누적하지 않습니다. Oracle은 실제 선속도가 필요한 진단용 모델입니다.

## 수행한 확인

- 전체 CPU 회귀 검사 243개 통과 후, 실제 ONNX 파일 생성·checker·ReferenceEvaluator 수치 비교 2개와 실제 키보드 CLI 설정 해석 검사 4개를 추가로 통과했습니다(총 249개). simulator 생성/step 또는 runner.learn은 호출하지 않았습니다.
- 관측·보상·액추에이터·명령·지형 보존, 히스토리 순서와 부분 reset, 실제 속도/지형의 추정 Actor 입력 유입 방지, 지도학습 gradient 경계, 좌우 반전, 합성 TensorDict의 PPO optimizer step, 가중치/optimizer 저장·복원, 추정/Oracle 교차 로드 거부를 검사했습니다.
- TorchScript 파일을 저장·재로드해 실제 Actor 출력과 비교했고, ONNX 파일도 실제 추정기 포함 출력과 수치 비교했습니다.
- 변경한 Python 파일의 Ruff 검사 통과. 저장소 전체 Ruff 검사에는 이번에 수정하지 않은 기존 이식 파일의 73건이 남아 있어 전체 lint 통과로 기록하지 않습니다.
- 학습 쉘 스크립트는 `bash -n` 구문 검사를 통과했습니다. 문서의 명령은 학습·주행 성능의 실행 확인을 대신하지 않습니다. GPU/물리 환경에서의 실행과 추정 정확도·추종·지형 성능은 사용자 실행 결과로 확인해야 합니다.
