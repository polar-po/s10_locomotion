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
