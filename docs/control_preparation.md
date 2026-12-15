# V16 사전 준비: 속도 GUI / wheel 물리 스텝 진단

이 브랜치는 V15 학습 설정이나 기존 체크포인트를 바꾸지 않습니다. V16의 최종
PD gain 및 물리 dt는 아직 결정하지 않습니다. GPU/GUI 통합 실행은 로컬에서 검증해야 합니다.

## 키보드 조작

기존 play 명령에 `--speed-ui`를 추가합니다.

    python scripts/play.py --task Research-S10-Stage1V15-Drive --checkpoint /path/model.pt --speed-ui

기존 Newton 시각화 창과 별도 Tk 조작 창을 배치합니다. **조작 창에 포커스를
두고** I/K/J/L/U/O를 누릅니다. 각 키의 크기를 슬라이더 또는 숫자 입력 후 Enter로
설정합니다. X, 키 해제, 포커스 손실, 조작 창 닫기는 정지 목표를 전달합니다.
창 닫은 뒤에는 legacy 키보드로 자동 복귀하지 않습니다. 다시 시작하세요.
기존 명령 ramp를 유지하고 Raw commands로 즉시 명령을 선택할 수 있습니다.
X/STOP은 목표 정지이며 기계적 긴급 제동이 아닙니다.
Drive의 Y 슬라이더는 최종 명령 범위가 0일 때 비활성입니다.
학습 상한 제한 체크를 끄면 설정된 최종 범위 안에서 학습 상한 외 명령을 보낼 수 있습니다.
기존 체크포인트의 학습 상한 메타데이터가 없으면 초기 범위가 보수적 대용값입니다.
GUI가 필요 없으면 기존 명령 그대로 실행합니다. Tk가 없는 경우 해당 Python
환경의 tkinter 지원을 설치/확인하세요. Viewer 창에서 조작하는 legacy 방식은 변경하지 않습니다.
GUI 이벤트는 simulation step에서 처리되므로 pause 동안 UI 반응이 지연될 수 있습니다.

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
