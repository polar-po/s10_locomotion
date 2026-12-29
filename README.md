# S10 Locomotion

[Stage2 V1 통합 정책](docs/stage2_v1.md)은 하나의 정책에서 Drive와 Walk를 전환합니다. 실행은 `bash scripts/train_stage2_v1.sh`이며 학습·물리 성능은 검증 전입니다.

현재 주행은 [V26 Drive](docs/stage1_v26.md), 보행은 [V28 Walk](docs/stage1_v28.md)입니다. V28 보행은 `bash scripts/train_stage1_v28.sh walk 5000`으로 처음부터 학습합니다. [V27 Walk](docs/stage1_v27.md)는 비교용으로 유지합니다.

[Stage1 V22 Drive](docs/stage1_v22.md)에 다리 고정 해제, 정지 부하, 잡음 분포, 회전 자세 변경과 V21 대조 평가를 정리했습니다.

**Stage1 V17**은 추정기 없는 5프레임 센서 Actor와 기본 PPO, 상대 위치 바퀴 제어, 명령 기준 정지를 사용합니다.
Drive/Walk는 별도 Task이며 V16 이하의 코드·결과는 보존합니다. 새 바퀴 제어의 물리 안정성과 학습 성능은 아직 검증하지 않았습니다.
[V17 설계·CPU 검증·물리 검사·실행 명령](docs/stage1_v17.md)을 확인하세요.
V17 학습 명령은 `bash scripts/train_stage1_v17.sh both`입니다(주행→보행 각각 5000회, 새 학습). 먼저 문서의 새 제어 물리 검사 결과를 확인합니다.

Deep Robotics S10의 모델·RandomPDActuator·관측·PPO를 기반으로 Isaac Lab 3.0/Newton에서 학습하는 독립 프로젝트입니다. 공유 Isaac Lab과 Go2 소스·환경은 변경하지 않습니다. 아래 설명과 v15/v16 문서는 이전 버전용입니다.

보존한 이전 구현은 **Stage1 v14: 센서·기존 속도 추정기를 사용하는 직접 PPO**입니다. Actor는 추정 속도를, Critic은 실제 속도·접촉·지형 정보를 사용하며 추정기를 지도학습으로 함께 최적화합니다. 교사 모방학습은 사용하지 않고 v13 교사와 기존 모델·결과를 비교 기준으로 보존합니다. 보행 전후진 상한 ±1.0m/s, 속도 연동 2~2.5Hz clock, 착지 후 정지 복원과 상황별 추정 진단을 추가했습니다. 실제 운동 성능은 아직 미검증입니다. [v14 설계·명령](docs/stage1_v14.md)을 따릅니다.

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/legacy/train_stage1_v14.sh both
```

주행 다음 보행을 각각 5000회 처음부터 학습합니다. `teacher` 인자는 붙이지 않습니다. 이하의 v5~v13 설명·명령은 과거 버전용이며 그대로 유지합니다.

기존 v5 Task는 `Research-S10-Stage1-Drive`와 `Research-S10-Stage1-Walk`이며 각각 **v5·4096환경·최대 5000 iteration**입니다. 주행 후 보행을 독립적으로 새로 학습하며 3000 시점 체크포인트도 평가합니다. Actor는 블라인드이고 지면 높이는 Critic·보상·평가에만 사용합니다. 모드 관측·통합·비전·MPC·중력보상은 포함하지 않습니다.

v5를 보존한 수정 실험은 `Research-S10-Stage1V6-Drive` / `Research-S10-Stage1V6-Walk`입니다. 주행 기구학 잔차, 추종·지지 자세·정지 보상, Actor 초기화와 동일 조건 평가 방법은 [v6 설계](docs/stage1_v6.md)를 따릅니다. [시험 결과](docs/stage1_v6_validation.md)는 코드 실행 확인과 실제 성능을 구분해 기록합니다. 기존 `train_stage1.sh`는 계속 v5를 실행합니다.

속도 추정기 지도학습과 PPO를 병행하는 독립 정책은 `Research-S10-Stage1V7-Drive` / `Research-S10-Stage1V7-Walk`입니다. 실제 속도 입력 비교 작업은 각 이름 뒤에 `-Oracle`을 붙입니다. 입력·손실·비교 조건과 학습/재생 명령은 [v7 설계](docs/stage1_v7.md)를 따릅니다.

환경 설정과 보상 가중치·스케일은 `stage1/env_cfg_v6.py`, `stage1/env_cfg_v7.py`에서 버전별로 관리합니다. `rewards_v6.py`에는 계산식만 둡니다. 기존 v5 설정은 `stage1/env_cfg.py`입니다.

v8도 `stage1/env_cfg_v8.py`와 `stage1/rewards_v8.py`로 관리합니다. 커리큘럼·관측·이벤트·지형은 버전 없는 기능 파일에 구현하고 각 env cfg에서 선택합니다. 기존 버전의 구현은 유지하며, 기능 파일을 버전마다 복제하지 않습니다.

v9도 `stage1/env_cfg_v9.py`와 `stage1/rewards_v9.py` 두 파일에 버전을 붙입니다. `bash scripts/legacy/train_stage1_v9.sh drive teacher`는 새 v9 교사를 학습하며, 기존 실행 스크립트의 Task는 바꾸지 않습니다.

v10도 `stage1/env_cfg_v10.py`와 `stage1/rewards_v10.py`로 관리합니다. 보상 계산식·가중치는 v9와 동일하고, 전환 함수는 기존 `curriculum.py`, 표본 배분과 전환 승급 상태는 기존 `task_curriculum.py`에 추가합니다. `bash scripts/legacy/train_stage1_v10.sh drive teacher`는 별도 v10 실행을 시작합니다. 진행 중인 v9는 이 수정으로 바뀌지 않습니다.

v10은 8m 피라미드를 반복하고 네 지형 모두 중앙 8×8m에서 균일 스폰합니다. `env -u PYTHONPATH .venv/bin/python scripts/view_terrain.py`로 물리 실행 없이 지형·스폰 HTML을 봅니다(`--row 9`: 최종 난도). 터미널은 보상·핵심 지표를 남기고 커리큘럼 단계는 변화할 때만 표시합니다. 상세 기록은 TensorBoard에 남습니다.

## 이번 변경과 검증 범위

장시간 정지 경험, 개별 정지 품질 가점, 연속 수평·중립 자세 벌점, 좌우 데이터 증강, yaw 추종 및 급격한 명령 전환 경험을 보강했습니다. 보행은 이동 자세 벌점을 완화하고 스윙의 최악 발 높이 미달도 반영합니다. 입출력 차원·물리·지형·모터 설정은 유지합니다. 실제 학습 성과는 아직 검증하지 않았습니다. [최종 보상표와 입출력](docs/stage1.md)을 확인하세요.

공통 설정은 `config/s10/base_env_cfg.py`와 `events.py`, 1단계 설계는 `stage1/`에서 관리합니다. 0단계·실패 v1 Task를 제거했고 이전 소스·실패 실행은 `results/source_snapshots/`, `results/retired_runs_20261204/`에 보관했습니다. 완료된 주행 v2·보행 v3 체크포인트와 로그는 기존 경로에 유지했습니다.

## 사용자 실행 순서

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/check_physics.py
```

새 물리 비교는 `s10-physics-v3`입니다. 기존 v2 기록에는 관성을 중복 회전한 오류가 있어 새 기록과 섞지 않습니다. 자세한 조건은 [물리 검사](docs/physics_check.md)에 있습니다.

정책 없는 자세 점검과 짧은 학습 실행을 확인합니다.

```bash
env -u PYTHONPATH uv run --locked python scripts/check_stage1.py
env -u PYTHONPATH uv run --locked python scripts/train.py --task Research-S10-Stage1-Drive --viz none --num_envs 32 --max_iterations 2 --run_name smoke_v5
env -u PYTHONPATH uv run --locked python scripts/train.py --task Research-S10-Stage1-Walk --viz none --num_envs 32 --max_iterations 2 --run_name smoke_v5
```

확인 후 본학습 명령은 다음과 같습니다. 기존 체크포인트에서 자동 재개하지 않습니다.

```bash
bash scripts/train_stage1.sh
```

## 기존 성공 정책 재생

```bash
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard --task Research-S10-Stage1-Drive --checkpoint logs/rsl_rl/s10_stage1_drive_v2/2026-12-03_22-52-37/model_2999.pt
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard --task Research-S10-Stage1-Walk --checkpoint logs/rsl_rl/s10_stage1_walk_v3/2026-12-04_02-36-29/model_2999.pt
```

기존 정책은 저장 당시 위상 동작을 사용합니다. 새 보상으로 학습된 정책이 아닙니다. Play 기본은 I/K 전후진, J/L 횡이동(보행), U/O 회전 및 오른쪽 속도 슬라이더입니다. X 또는 키 놓기는 정지 명령입니다. v5의 작은 8×16m 지도와 v10~v15의 24×32m 재생 지도가 기본이고 `--training_map`으로 해당 학습 지도를 봅니다. `--auto`로 자동 명령 재생, `--no-speed-ui`로 기존 Shift 키보드 조작을 선택합니다.

기존 Shift 모드(`--no-speed-ui`)는 체크포인트에 저장된 학습 도달 명령 상한을 사용합니다. 슬라이더 모드는 학습 상한 제한을 기본 해제합니다. 기본 완충을 없애려면 `--raw_commands`, 최종 목표 상한을 시험하려면 `--untrained_limits`입니다. 주기적 밀침은 재생에서 기본 비활성이며 `--training_disturbances`로 켭니다. 기존 v2/v3/v4 재생도 지원합니다.

v5 이어 학습은 커리큘럼 진행도와 지형 레벨도 복원합니다. 물리 상태·난수까지 완전히 재현하는 재개는 아닙니다. v4 가중치를 v5에 자동으로 이어 쓰지 않습니다.

- [1단계 설계와 수치](docs/stage1.md)
- [프로젝트 구조](docs/architecture.md)
- [정리 내역](docs/cleanup_plan.md)
- [고정 원본과 출처](docs/upstream.md)

## 공유용 학습 보고서

학습 종료 후 요약·최종 지표·50회 구간별 추이(CSV·그림)·실제 실행 설정·출처를
`docs/experiments/<실험명>/<실행명>/`에 자동 저장합니다.
기존 `git add .` → `git commit` → `git push`로 소스와 보고서를 함께 올릴 수 있습니다.
체크포인트·원본 TensorBoard·재생 조작 로그·영상은 계속 제외합니다.
완료된 v10 주행·보행 보고서와 수동 내보내기 방법은 [학습 기록](docs/experiments/README.md)에 있습니다.

## v13 정지 복원·회전 형상 개선

20초·1000스텝을 유지하며 자세 악화 방향, 느린 몸통 드리프트, 회전 중 내부 형상 복원 신호를 개선합니다.
보행 clock의 대칭 일관성을 수정하고 일부 이동 에피소드의 마지막 4~8초를 정지 복원에 배분합니다.
[설계·계수·검증 범위](docs/stage1_v13.md)를 확인하세요.

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/legacy/train_stage1_v13.sh both teacher
```

주행 5000회 → 보행 5000회를 처음부터 학습합니다. v12와 기존 체크포인트는 보존합니다.

## v12 처음부터 학습

정지 자세 복원과 지형별 독립 승급을 적용하며, 정지·이동 에피소드는 모두 20초·1,000스텝입니다.
보행 속도는 초기 상한부터 5단계로 확대하고, 요철·경사는 승급용 추종·보행 조건에 여유를 줍니다.
[자세 보상·승급 기준·로그 해석](docs/stage1_v12.md)을 확인하세요.

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/legacy/train_stage1_v12.sh both teacher
```

체크포인트 없이 주행 5000회 → 보행 5000회를 순서대로 학습합니다.

## v11 처음부터 학습

`env_cfg_v11.py`와 `rewards_v11.py`에서 이동 지지 형상 가중치 `-0.30`을 유지하고
정지 시에만 실효 가중치를 `-0.60`으로 강화합니다. [v11 설계·로그·초기화 범위](docs/stage1_v11.md)를 확인하세요.

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/legacy/train_stage1_v11.sh both teacher
```

체크포인트 없이 랜덤 초기화하고 커리큘럼 0단계부터 주행 5000회 후 보행 5000회를 실행합니다.
시작 학습률은 두 정책 모두 `0.001`, adaptive입니다. `drive`/`walk`로 개별 실행할 수 있습니다.
