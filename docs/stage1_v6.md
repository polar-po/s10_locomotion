# S10 Stage1 v6

v5는 기본 Task와 재생 경로에 보존하고, 수정 실험은 다음 Task로 분리합니다.

| 정책 | Task | 실험 폴더 |
|---|---|---|
| 주행 | `Research-S10-Stage1V6-Drive` | `logs/rsl_rl/s10_stage1_drive_v6/` |
| 보행 | `Research-S10-Stage1V6-Walk` | `logs/rsl_rl/s10_stage1_walk_v6/` |

기본 설정은 각각 4096환경·5000회입니다. 이 숫자는 학습 실행 지시가 아닙니다. 먼저 작은 시험을 수행하고 실제 운동으로 판단합니다. 기존 v5 로그·모델과 공유 Isaac Lab·Go2는 수정하지 않습니다.

## 설정 파일 위치

- `stage1/env_cfg.py`: 기존 v5의 공통/주행/보행 설정.
- `stage1/env_cfg_v6.py`: v5를 상속한 v6 환경 변경과 보상 함수 연결, 보상 가중치·파라미터. 주행/보행 클래스 안에 각각 직접 명시합니다.
- `stage1/rewards_v6.py`: v6 보상 계산식. 다른 설정을 복사하거나 덮어쓰지 않습니다.

`configure_rewards()`와 보상 묶음을 새로 만든 뒤 복사하는 단계를 제거했습니다. v6 Task는 `env_cfg_v6.py`를 직접 참조하며, 기존 `v6.py`는 이전 import 경로를 위한 재수출만 남깁니다. Task 이름과 보상 항 이름, 실제 계산식·가중치·관측·물리는 유지합니다. 정지 자세 계수 12/2도 `env_cfg_v6.py`의 `posture.params`에 명시합니다. 계산 함수의 동일한 기본 인자는 과거 저장 설정 호환용입니다.

새 실험 버전은 `env_cfg_vN.py`에서 환경과 스케일을 관리합니다. v7의 별도 실험값은 `env_cfg_v7.py`에서 덮어쓰고, v6의 학습 설계를 바꾸는 방식으로 적용하지 않습니다.

## 행동과 물리

Actor/Critic 관측, 다리 12개 목표각, 명령 슬롯·주기, 보행 위상, 지형 생성과 승급 기준, PD·지연·토크 제한은 v5와 같습니다. 출력은 16차원입니다. 보행 바퀴에는 기본 주행 속도를 추가하지 않습니다.

Drive의 마지막 네 행동만 잔차가 됩니다. FL/FR/HL/HR 순서에서

```
wheel_y = (+0.181191, -0.181191, +0.181191, -0.181191) m
radius = 0.081 m
omega_base = -(vx_command - yaw_command * wheel_y) / radius
omega_target = omega_base + 5.0 * residual_action
```

원본 URDF의 네 바퀴 축은 모두 −Y이고 기본 d 자세에서 +X 전진은 음의 회전입니다. 위치는 기본자세의 고정 근사입니다. 다리 상대운동·자세·접촉 때문에 생기는 차이는 잔차가 보정합니다. 축 부호·위치·반지름은 URDF와 대조하는 회귀 검사가 있습니다.

기존 행동 설정처럼 최종 목표속도는 ±100 rad/s로 clip하며, 실제 모터 토크·속도 한계는 기존 actuator에서 처리합니다. 잔차를 ±1로 새로 제한하지 않습니다. 정지 명령에서도 잔차는 양·음 모두 가능하므로 제동 토크를 학습할 수 있습니다. 목표속도는 실제 속도를 강제하지 않습니다.

## 보상 변경

| 항목 | v6 |
|---|---|
| yaw | 넓은 항 50% + 정밀 항 50%. 가중치 4 유지 |
| 선속도 | 넓은 항은 vx60/vy40, 전체 비중 50%. 정밀 항 50%는 성공 판정과 같은 벡터 오차·허용오차 사용 |
| hipx | 이동 계수 크기 Drive 2.0, Walk 0.4. hipy/knee 완화와 분리 |
| hipy/knee | 이동 계수 크기 Drive 0.20, Walk 0.03 유지 |
| 정지 자세 | 기존 posture의 hipx 12, 나머지 2 유지 |
| 지지 위치 | 접촉 중 각 바퀴의 몸통 기준 y가 중립에서 ±5cm를 초과할 때 `U(초과량, 5cm)` 평균, 가중치 −0.5 |
| 정지 운동 | 몸통 선속도 scale 0.02m/s, yaw scale 0.05rad/s. 가중치 −3 유지 |

정밀 선속도 항의 허용오차는 `max(0.05, 0.2 * norm(vx,vy))`m/s입니다. 한 축만 맞춰 정밀 점수를 받는 문제를 줄입니다. 보행의 선속도 gait gate 하한 0.60, yaw gate 없음, trot·스윙 높이·굴림 억제·접촉 운동 항은 유지합니다. 지지 위치 항은 스윙 중인 발을 벌하지 않는 부드러운 비용이며 안정성을 보장하는 하드 제한이 아닙니다.

이 수치들은 첫 검증값입니다. v5 측정에서 기구학 단독의 회전은 약했고 높은 차동 출력은 진동·후진도 만들었습니다. PD 게인을 높이는 진단 조건도 진동·토크 포화가 발생했습니다. 따라서 물리나 PD를 일괄 강화하지 않습니다.

## Actor 초기화와 이어 학습

v5 Drive는 행동 의미가 다르므로 v6 Drive 초기화나 resume에 사용하지 않습니다. v6 Walk는 명시적인 `agent.actor_initial_checkpoint`로 v5 Walk Actor만 가져올 수 있습니다. Gaussian 분포를 포함한 Actor 상태를 복사하고 Critic·optimizer·iteration·커리큘럼은 새 상태로 유지합니다. 출처 경로·SHA256·원본 iteration을 새 체크포인트에 기록합니다.

```
env -u PYTHONPATH uv run --locked python scripts/train.py --task Research-S10-Stage1V6-Drive --viz none --num_envs 1024 --max_iterations 500 --run_name scout

env -u PYTHONPATH uv run --locked python scripts/train.py --task Research-S10-Stage1V6-Walk --viz none --num_envs 1024 --max_iterations 500 --run_name scout agent.actor_initial_checkpoint=logs/rsl_rl/s10_stage1_walk_v5/2026-12-07_06-29-52/model_4999.pt
```

Actor 초기화와 resume은 함께 쓰지 않습니다. resume은 같은 버전·모드·명령 범위·환경 수·지형 크기를 요구합니다. 보행 경사 노출이 부족하면 별도의 시험에서 `env.scene.terrain.max_init_terrain_level=2`로 시작 범위를 넓힐 수 있습니다. 이는 기존 승급 성취로 간주하지 않으며 시험 설정에 명시적으로 기록합니다. 지형 모양이나 합격 기준은 낮추지 않습니다.

## 동일 조건 평가

```
env -u PYTHONPATH uv run --locked python scripts/evaluate.py --task Research-S10-Stage1-Drive --checkpoint <v5_checkpoint> --output results/eval_v5_drive
env -u PYTHONPATH uv run --locked python scripts/evaluate.py --task Research-S10-Stage1V6-Drive --checkpoint <v6_checkpoint> --output results/eval_v6_drive
env -u PYTHONPATH uv run --locked python scripts/compare_stage1.py --baseline results/eval_v5_drive --candidate results/eval_v6_drive --output results/compare_drive
```

출력 경로는 새 경로여야 합니다. `--randomized`는 학습 물성·모터 분포를 사용하고, 기본값은 마찰 0.8·모터 명목값·지연 없음입니다. 두 조건 모두 관측 노이즈·외란을 끄고 초기 몸통 자세를 고정합니다. `--fast`는 주행의 0.8/1.2m/s 명령 묶음입니다. 명령·반복 횟수·난수 seed·물성 조건이 다르면 비교를 거부합니다.

평지와 3°·5°·8°의 일정한 경사에서 2초 안정화, 10초 명령, 4초 정지를 수행합니다. 4~12초 구간의 추종과 13~16초 구간의 제동을 평가합니다. 첫 reset 이후 상태는 평균에서 제외하고, 실패 이후의 예정 샘플은 성공으로 계산하지 않습니다. `quiet_fraction`은 몸통 속력 ≤0.02m/s, yaw ≤0.05rad/s, 모든 바퀴의 관절 원주속력 ≤0.02m/s 조건이며 자세·접촉까지 포함한 기존 standing 판정과 구분합니다.

`trace.npz`에는 행동·목표/실제 바퀴속도·토크·몸통 상태·발 위치/속도·접촉·스윙 목표가 저장됩니다. `summary.json`은 조건별 지표입니다. 접촉 미끄러짐은 바퀴 하단의 근사점 속도이므로 실제 접촉 manifold의 정확한 측정은 아닙니다. 비교 도구는 CSV·JSON·PNG를 만듭니다. 평균 속도만으로 안정성이나 명령 추종 성공을 판단하지 않습니다.

## 검증 상태

코드 검사, 실행 검사, 학습 결과를 구분해서 기록합니다. v5 기준 측정은 `results/v5_quantitative_eval_20261207T075532Z_x9u6im23/`에 있습니다. [v6 시험 기록](stage1_v6_validation.md)에 학습량과 동일 조건 평가 결과를 남깁니다. 시험 전에 성능 개선을 완료로 주장하지 않습니다.
