# V16 사전 준비: 속도 GUI / wheel 물리 스텝 진단

이 브랜치는 V15 학습 설정이나 기존 체크포인트를 바꾸지 않습니다. V16의 최종
PD gain 및 물리 dt는 아직 결정하지 않습니다. GPU/GUI 통합 실행은 로컬에서 검증해야 합니다.

## 키보드 조작

기본 play 명령이 키보드+속도 UI입니다. `--keyboard`, `--speed-ui`는 호환용으로 계속 허용합니다.

    python scripts/play.py --keyboard --task Research-S10-Stage1V15-Drive --checkpoint /path/model.pt --speed-ui

Newton 시각화 창 내부 오른쪽에 독립적인 S10 Keyboard Control 창이 표시됩니다.
기존 S10 Speed/Live Plots는 왼쪽에 유지됩니다. 별도 OS 창은 생성하지 않으며
조작 창의 위치와 크기는 뷰어에서 조절할 수 있습니다. I/K/J/L/U/O는 기존 뷰어에서 조작합니다.
슬라이더 Ctrl+click으로 숫자를 직접 입력합니다. X/키 해제/STOP은 정지 목표입니다.
슬라이더 편집 중에는 이동 입력을 차단합니다. X/STOP은 기계적 긴급 제동이 아닙니다.
학습 상한 제한은 기본 해제이며, 체크를 켜면 학습 도달 범위로 제한합니다.
Requested / Target / Ramp command를 구분하고 학습 상한 밖의 입력에는 경고합니다.
Drive의 Y 범위가 0이면 해당 슬라이더를 비활성화합니다.
기존 명령 ramp를 유지하고 Raw commands로 즉시 명령을 선택할 수 있습니다.
기존 Shift 키보드 모드는 `--no-speed-ui`, 자동 명령은 `--auto`로 선택합니다.
V5~V15의 Stage1 Task에서 같은 UI를 사용하며 각 Task의 최종 명령 범위를 따릅니다.
공유 IsaacLab의 UI API를 수정하지 않습니다. GUI 통합은 실제 로컬 버전에서 검증해야 합니다.

## 재생 지도

v10~v15 기본 지도는 12×8m 타일 2행×4열(24×32m, 외곽 제외)입니다.
평지 바로 옆에 역경사, 이어 요철과 일반 경사를 배치합니다.
각 경사 타일은 4m 피라미드 6개(3×2), 1.2m 정상 평탄부와 기존 경사 범위를 사용합니다.
두 행은 기존 낮은/높은 난도를 유지합니다. 평지 타일 중앙에서 출발합니다.
v5~v7의 기존 4×4m 타일과 v8~v9의 12×12m 타일은 유지합니다.
`--training_map`은 원본 학습 지도 및 원본 스폰을 그대로 사용합니다.
작은 지도는 시각적 진단용으로, 장시간 고속 평가에는 정량 평가 또는 학습 지도를 사용하세요.

## 제어주기 비교

    python scripts/test_control_period.py --checkpoint /path/model.pt --output results/control_period_v15 --variants A B C D E

| Case | physics dt | decimation | policy dt | wheel D |
|---|---:|---:|---:|---:|
| A | 5 ms | 4 | 20 ms | 0.8 |
| B | 5 ms | 4 | 20 ms | 0.4 |
| C | 2.5 ms | 8 | 20 ms | 0.8 |
| D | 2.5 ms | 8 | 20 ms | 0.4 |
| E | 1 ms | 20 | 20 ms | 0.8 |

정지/전후진/회전, 0/3/5/8도 평면 경사에서 22초 전환 평가를 수행합니다.
기존 평가기의 조건과 동일한 착지 및 지형 생성 절차를 이용합니다.
--randomized는 기존 평가의 랜덤 물성을 활성화합니다. dt 변경 시 최대 지연을
물리 시간 기준으로 환산합니다(양자화 차이 있음). 같은 seed라도 세부 접촉 궤적이 동일하다는
뜻은 아닙니다. 15도 경사 및 특정 FL 발진 초기조건의 재현은 별도 로컬 진단이 필요합니다.

각 조건에 trace.npz(50 Hz 속도/접촉/자세 등), summary.json,
quality_summary.json, metadata.json, wheel_physics.npz 및 wheel_physics_summary.json을 저장합니다.
wheel_physics의 values는 [physics step, env, wheel, field], fields와 joint_names
배열로 관절 순서 및 단위를 확인합니다. 입력 qd, 지연 후 목표, 요청 및 적용
토크는 같은 actuator compute에서 기록하며 다음 샘플이 다음 compute의 입력입니다.
접촉력은 기존 50 Hz trace에만 저장하므로 물리 스텝별 접촉력으로 해석하지 않습니다.
마지막 정지 3초의 AC RMS, 연속 차분 RMS, Nyquist 인근 파워 비율 및 peak Hz를
요약합니다. reset 발생 구간은 제외합니다. 주파수 단독으로 발진을 확정하지 마세요.
PD compute 횟수가 예상 물리 스텝과 다르면 예외로 중단합니다.

계측은 GPU→CPU 동기화를 포함하므로 처리량 비교는 별도 새 결과 경로에서
`--no-physics-trace`로 실시합니다. 각 조건은 새 프로세스에서 순차 실행하며
실패 시 로그와 matrix.json을 남기고 중단합니다. 학습 중에는 기존 평가기의
training guard를 따릅니다. 결과 경로는 새 디렉터리여야 합니다.

    python -m pytest tests/test_control_preparation.py tests/test_keyboard_playback.py

이 브랜치의 코드 작성 환경에는 S10 GPU 시뮬레이터가 없으므로 실제 실행 결과를
보장하지 않습니다. 로컬에서 먼저 A 한 조건과 GUI를 확인한 뒤 전체 비교를 수행하세요.

### Fixed evaluation terrain mapping

Each fixed planar evaluation column now has its own incline configuration in case
order, since the root reset and support reward index the configuration list by
terrain column. This avoids out-of-range indexing when there are more cases than
distinct slope types. Existing training terrain configurations are not changed.


## PD 200 Hz 고정 비교 (V16 미확정)

    python scripts/test_control_period.py --checkpoint /path/model.pt --output results/pd200 --variants A_FIXED C_FIXED E_FIXED

| Variant | physics dt | PD dt | policy dt | wheel D |
|---|---:|---:|---:|---:|
| A_FIXED | 5ms | 5ms | 20ms | 0.8 |
| C_FIXED | 2.5ms | 5ms | 20ms | 0.8 |
| E_FIXED | 1ms | 5ms | 20ms | 0.8 |

실제 S10의 내부 제어 주기는 미확인이다. 200Hz는 기존 모델을 보존하기 위한
가정이다. 기존 A-E는 PD도 physics마다 계산했으므로 구분한다. C_FIXED와 E_FIXED는
동일한 explicit PD/토크 포화/강도 모델을 5ms마다 계산하고 완성 토크를 각각
2개/5개 물리 스텝에 영차 유지한다. 지연 버퍼도 5ms마다 갱신한다.
평가 실행에서만 controller를 attach하며 학습/체크포인트/공유 IsaacLab은 변경하지 않는다.
초기 환경 생성은 계측 밖이고 첫 평가 step부터 200Hz 스케줄이 적용된다.
모든 policy step의 실제 compute 및 PD update 횟수와 부분 reset 경계를 검사한다.

16개 관절 전체를 physics-rate로 저장한다. joint_physics_<group>.npy는
[step, env, joint, field] float32, joint_physics_index.npz는 시간/PD tick/reset,
pd_cadence.json은 필드/관절 순서 및 실제 호출 수, joint_physics_summary.json은
마지막 3초와 전체 0.5초 창의 공통 80-100Hz RMS를 저장한다.
reset 오염 창은 제외한다. 100Hz Nyquist의 위상 의존성과 스펙트럼 누출에
주의하고 원시 파형도 확인한다. 토크 hold는 기록된 actuator 출력에서 검사하며
실제 solver 접촉력이나 최종 내부 제약 토크를 측정하는 것은 아니다.
원래 A/C/E도 --all-joint-trace로 동일 포맷의 비교가 가능하다.
--no-physics-trace는 계측 없이 cadence만 검사한다. 전체 계측은 E에서
수백 MB 이상의 디스크와 동기화 비용을 쓰므로 반복 수 증가 전에 용량을 확인한다.
nominal과 randomized는 새 폴더에 따로 실행한다. 원래 발진 사례의 동일 초기 상태
고정 replay 및 실제 모터와 대조는 후속 검증이다. 이 변경은 GPU 실행 미검증이다.


## 내부 적분 수렴성 비교 (PD 200 Hz 유지)

공유 Isaac Lab 기준 commit e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4의
`NewtonManager.step`, `_run_solver_substeps`, `_simulate_physics_only`,
`NewtonCfg` 및 `RoughPhysicsCfg`를 확인했다. 기존 preset은 num_substeps=2,
implicitfast, use_mujoco_contacts=False이며 collision_decimation=0이면
외부 tick당 collision pipeline 호출 1회, 내부 적분 dt=외부 dt/num_substeps다.
외부 explicit PD는 solver substep마다 다시 계산하지 않는다.

| Variant | outer dt | PD dt | substeps | solver dt | external collision period |
|---|---:|---:|---:|---:|---:|
| A_FIXED | 5ms | 5ms | 2 | 2.5ms | 5ms |
| S4 | 5ms | 5ms | 4 | 1.25ms | 5ms |
| S10 | 5ms | 5ms | 10 | 0.5ms | 5ms |
| C_FIXED | 2.5ms | 5ms | 2 | 1.25ms | 2.5ms |
| E_FIXED | 1ms | 5ms | 2 | 0.5ms | 1ms |

    python scripts/test_control_period.py --checkpoint /path/model.pt --output results/solver_convergence --variants A_FIXED S4 S10 C_FIXED E_FIXED

모두 policy 20ms, PD 5ms, 기존 Gain과 지연 tick을 유지한다.
S4/S10은 원래 외부 tick 및 접촉 재검출 주기를 유지한 채 내부 적분 횟수만 바꾼다.
같은 solver dt인 S4/C_FIXED 및 S10/E_FIXED의 비교에는 외부 충돌·센서·기타
갱신 차이도 포함되므로 순수 접촉 요인 분리로 해석하지 않는다.
기존 preset이 다르거나 launcher가 physics 설정을 덮는 경우 명시적으로 거부한다.
초기화 후 manager의 실제 substep 수, solver dt 및 collision_decimation을 확인하고
metadata.json의 runtime_solver_timing에 저장한다. 내부 적분 시각별 상태를
추가로 기록하는 것은 아니다. S4/S10의 관절 원자료는 외부 200Hz 샘플이며
100Hz보다 높은 주파수는 식별 불가하다. C_FIXED/E_FIXED도 내부 solver 샘플이 아니다.
공통 80~100Hz 대역과 원시 파형, 추종, 정지 및 reset을 비교한다.
발진 재현 실패는 해결 증명이 아니고, 단일 정책의 성능 향상도 sim2real 입증이 아니다.
기존 A~E 기본 실행과 기존 학습 설정은 그대로 유지한다. GPU 실행 미검증.
