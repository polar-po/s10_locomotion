# S10 물리엔진 비교

`scripts/check_physics.py`는 한 번 실행으로 **Newton과 OVPhysX**의 모든 검사 조건을 별도 프로세스에서 순차 실행합니다. 기본 비교 엔진은 명시적으로 `newton_mjwarp`와 `ovphysx`이며, OVPhysX 누락 시 Isaac Sim PhysX나 CPU로 대체하지 않습니다. 학습·정책 추론을 하지 않고 기존 Task·모델 파일·학습 로그를 변경하지 않습니다. 사용자가 두 엔진의 air/nominal을 각각 두 번 실행해 기록을 생성했습니다. 전체 32조건 비교는 아직 완료되지 않았습니다.

2026-12-04 사용자의 첫 실행은 Newton/air/nominal의 접촉 센서 초기화에서 중단됐습니다. 검사 Scene의 기존 `Robot/[^/]*`는 USD의 `Robot/Geometry/...` 아래에 중첩된 링크를 찾지 못했습니다. 학습 Scene과 같은 `Robot/Geometry/.*`로 수정하고 실제 USD의 강체 링크 17개가 모두 일치하는지 비시뮬레이션 회귀 검사에 추가했습니다. 이 수정은 학습 Scene·학습 모델의 변경이 아니며, 엔진 간 비교 결과도 아직 생성되지 않았습니다. 실제 재실행은 사용자가 같은 기본 명령으로 수행합니다.

그다음 사용자 실행은 센서·솔버 초기화를 통과했지만 첫 관절 명령에서 실패했습니다. 기록기가 현재 API에 없는 `robot.actuators.command`를 사용한 오류입니다. 실제 공개 API인 `robot.actuators.target_command.set_position_index/set_velocity_index`로 수정했습니다. 기록 루프를 `collect_steps`로 분리하고, 실제 Lab 클래스에서 만든 엄격한 API 모형과 실제 CPU RandomPDActuator를 연결해 4조건×2프로필 각각 800개 샘플의 명령·토크·상태·접촉력 매핑·저장·재읽기를 검사합니다. 이 검사의 관절·접촉 상태는 합성값이며 실제 물리엔진을 실행하거나 CPU 물리엔진으로 대체하지 않습니다. 중단·접촉력 누락·잘못된 목표 배열도 실패로 처리하는지 검사합니다. 실제 두 엔진의 초기화·step·비교 검증은 사용자 재실행으로 확인해야 합니다.

학습 프로세스가 있으면 사전 GPU 점검과 시뮬레이션 시작 전에 `blocked_training_active`, 종료 코드 2로 중단합니다. 현재의 `scripts/train.py`뿐 아니라 주행 다음 보행을 시작하는 `train_stage1.sh`도 검사합니다. 이 보호는 `/proc`에서 알려진 학습 진입점을 확인하는 보조 검사이며 모든 종류의 GPU 작업을 감지하는 자원 스케줄러는 아닙니다. 기존 결과를 읽는 `--compare`는 GPU를 사용하지 않으므로 허용합니다. `--allow-concurrent-training`은 사용자가 명시적으로 동시에 실행할 때만 사용하는 예외 옵션입니다.

## Task와 공통 설정

1단계는 Task 이름이 아니라 개발 단계입니다. 실제 등록 Task는 `Research-S10-Stage1-Drive`와 `Research-S10-Stage1-Walk` 두 개이며 각각 별도 정책을 학습합니다. `Stage1RewardsCfg`는 공유 설정이고, 보행 환경은 주행 설정을 상속하여 일부 항목을 교체하거나 `None`으로 제외합니다.

물리 비교는 이 두 RL Task를 실행하지 않습니다. 1단계와 같은 S10 USD·d 자세·자기 충돌·RandomPDActuator를 사용하는 작은 Scene을 따로 만듭니다. 보상·명령 샘플링·높이 센서·랜덤화 이벤트·종료 조건·자동 리셋을 제거하여 물리·제어 경로를 비교합니다. 이 Scene의 관측은 정책 입력이 아니라 진단 기록입니다.

## 실행 환경부터 확인

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/check_physics.py --preflight
```

이 명령은 두 Python 환경의 필수 패키지와 CUDA 가용성만 확인하고 시뮬레이션은 시작하지 않습니다. `ready_to_attempt`는 초기화 성공을 보장하는 상태가 아닙니다.

현재 S10 가상환경에는 OVPhysX 런타임이 없고 기존 Go2 가상환경에는 `ovphysx==0.6.4.72118723`이 있습니다. OVPhysX 실행 Python을 지정하지 않으면 현재 Python을 먼저 확인하고, 필요하면 같은 홈 디렉터리의 `go2/go2_locomotion/.venv/bin/python`을 확인합니다. Go2 소스·가상환경·로그를 수정하거나 동기화하지 않고 해당 Python을 자식 프로세스로 실행하는 방식입니다.

명시적으로 선택하려면 `--python-ovphysx`를 사용합니다. 두 환경의 **공통 Isaac Lab·PyTorch·NumPy 버전과 실제 Isaac Lab 소스 경로**가 일치해야 합니다. 다르면 시뮬레이션 전에 중단합니다. 스크립트는 양쪽 프로세스에서 같은 S10 프로젝트의 `src`와 모델을 읽습니다. 의존성을 설치하거나 가상환경을 변경하지 않습니다.

```bash
env -u PYTHONPATH uv run --locked python scripts/check_physics.py \
  --preflight --python-ovphysx /home/noh/go2/go2_locomotion/.venv/bin/python
```

위 기존 배치를 유지하면 이 옵션도 자동 선택되므로 생략할 수 있습니다. 선택한 Python과 각 후보의 사전 점검 결과를 모두 저장합니다. 장기적으로 S10 환경에 OVPhysX 버전을 고정해 설치할 수 있지만, 현재 실행 중인 학습 때문에 이번 변경에서는 설치하지 않았습니다.

Isaac Sim PhysX도 선택 기능으로 남깁니다. 해당 런타임을 별도로 준비한 경우에만 `--engines newton_mjwarp isaacsim_physx --python-physx /실제_환경/bin/python`을 지정합니다. 현재 S10 환경의 변환용 패키지는 `SimulationApp` 실행 환경이 아니며, OVPhysX 비교가 공식 Isaac Sim 전체 환경의 재현이라는 의미도 아닙니다.

## 실제 실행

한 엔진의 단일 조건만 직접 기록할 때:

```bash
env -u PYTHONPATH uv run --locked python scripts/check_physics.py \
  --record --backend newton_mjwarp --case stand --profile nominal
```

학습 종료 후, 한 번의 명령으로 전체 자동 비교:

```bash
env -u PYTHONPATH uv run --locked python scripts/check_physics.py
```

기본은 **4조건 × 2모터 설정 × 2엔진 × 2반복 = 32개 기록 프로세스**입니다. 각 기록은 물리 5ms 간격 800step, 총 4초입니다. 정책 제어 주기에 맞춰 목표값은 20ms마다 바꾸고 그 사이 유지하며, PD 계산·기록은 5ms마다 수행합니다. 런타임 시작·종료 시간이 별도로 들므로 짧은 물리 시간과 전체 소요 시간은 다릅니다. 엔진은 동시에 실행하지 않습니다.

작은 범위부터 확인하려면 `--cases air stand --profiles nominal`을 추가합니다. 이것은 전체 검사 완료로 표시되지 않습니다. 각 프로세스 제한 시간은 기본 600초이며 `--worker-timeout`으로 바꿀 수 있습니다.

| 조건 | 장면과 입력 | 확인 목적 |
|---|---|---|
| `air` | 중력 0, 지면 없음, 자유 몸통. 작은 다리 목표 변화와 정·역방향 바퀴 명령 | 접촉을 제외한 액추에이터·관절 동역학 |
| `stand` | 평지·중력, 기본 자세 유지 | 낙하·정착·지지 접촉·자세 안정성 |
| `roll` | 평지, 속도 증가·좌우 차동·정지 | 구름·조향·제동에 대한 반응 |
| `step` | 같은 구름 명령과 높이 4cm의 단차 | 단차에 접근했을 때 접촉 반응. 승월 성공을 요구하는 정책 시험이 아님 |

`nominal`은 지연·편차를 끕니다. `delayed`는 다리 5step/바퀴 3step 지연, PD 0.85배, 모터 강도 1.1배, 영점 오차 +0.04rad, 배터리 계수 0.45로 고정합니다. 난수를 같은 seed로 뽑았다는 이유만으로 동일성을 가정하지 않고, 범위를 한 값으로 고정합니다. 모든 랜덤화 조합의 검증은 아닙니다.

바퀴 회전축은 원본 URDF에서 모두 -Y이므로 +X 접근에 음의 바퀴 속도를 사용합니다. 구름·단차 조건이 실제로 움직임이나 기하학적 도달을 만들지 못하면 그 사실을 기록합니다. 단차 도달 지표는 바퀴 위치와 반지름으로 판단한 기하학적 증거이며 특정 물체와의 접촉 확정이 아닙니다.

## 기록과 검사

매 실행은 새로운 `results/physics_check_<UTC시각>/`에 저장됩니다. 기존 결과는 덮어쓰지 않습니다.

- `preflight.json`: 사용한 Python·패키지 버전·필수 모듈·CUDA 가용성
- `<설정>/<조건>/<엔진>_repeat_<번호>/command.json`, `process.log`: 실제 실행 명령과 로그
- 각 `data/trace.npz`, `record.json`: 물리 스텝별 기록과 실제 backend·모델·설정·소스 정보
- `<설정>/<조건>/comparison.png`: 몸통 위치·관절·바퀴 속도·토크·법선 접촉력 그래프
- `summary.json`: 엔진 간 차이와 같은 엔진의 반복 차이, 실패·미실행 상태

관절은 이름으로 16개를 명시적으로 재배열하며 몸체·접촉력도 이름으로 맞춥니다. quaternion은 공통 API의 xyzw이며 q와 -q를 같은 방향으로 처리합니다. 연속 바퀴 각도는 비교할 때 unwrap합니다.

토크 기록은 물리 적분 직전에 읽은 상태와 같은 스텝의 액추에이터 출력을 짝지으며, 적분 이후 상태는 별도 필드입니다. 독립 NumPy 수식으로 지연·PD·속도별 포화·모터 배율을 검사합니다. 기록한 토크는 **액추에이터가 제출하는 토크**이며, 접촉 제약 반력이나 엔진이 추가 제한을 적용한 뒤의 실효 토크는 아닙니다. 두 엔진의 상태가 달라지면 PD 피드백 때문에 토크도 달라질 수 있습니다.

관성은 공통 `body_inertia`가 이미 링크 좌표계인 것을 사용합니다. 원본 행렬과 CoM pose를 모두 보존하되 CoM 회전을 다시 곱하지 않습니다. 사용자 air 기록에서 원본 관성의 엔진 간 최대 차이는 약 1.49e-8 kg·m²였지만 기록기가 이중 회전해 약 0.00399의 차이를 만들었습니다. 허용 오차를 완화하지 않고 변환을 수정했습니다.

비교 전 다음을 검사합니다.

- 고정 프로토콜·전체 800step·시간 그리드·동일 명령·유한 값·quaternion·상태 시점 연결
- 요청한 실제 backend 모듈. OVPhysX를 요청했으면 OVPhysX인지 확인하고 임의 대체를 거부
- 동일 모델과 검사 코드 해시, 공용 checkout commit·tracked source diff·핵심 파일 해시
- 공통 Isaac Lab·PyTorch·NumPy 버전
- 실제 스폰된 USD 충돌 형상 종류·수, 실제 import된 질량·링크 관성·CoM·관절 제한·armature
- 요청한 초기 자세·몸통 위치·초기 속도
- 각 실행의 실제 제어 경로에서 계산한 토크와 수식의 일치

Newton은 현재 험지 preset의 내부 substep 2와 solver 설정을 사용하고 OVPhysX는 같은 공용 preset의 명시적 OVPhysX 설정을 사용합니다. 선택적으로 Isaac Sim PhysX를 요청한 경우에는 그 preset을 사용합니다. 두 엔진의 solver 수치가 같은 의미라고 가정하지 않습니다. 실제 설정을 기록해 이 차이를 남깁니다. 마찰은 양쪽 로봇과 바닥에 같은 USD 재질 값을 주지만 각 엔진의 접촉 해석까지 동일하다는 뜻은 아닙니다.

## 해석과 한계

`measured_requires_review`는 **기록의 유효성과 비교 조건을 확인하고 차이를 측정했다는 상태**입니다. 물리 일치 합격이나 실물 정확성 합격이 아닙니다. 근거 없는 오차 상한을 넣어 자동 합격을 만들지 않습니다. 같은 엔진의 반복 차이와 엔진 간 차이를 함께 보고, 필요한 물리량과 허용 오차를 정해 판단합니다.

누락된 runtime·초기화 실패·시간 초과·중단·NaN·토크 경로 불일치·모델 차이는 성공으로 처리하지 않습니다. 실패하면 로그와 실패 사유를 남깁니다. 일부 조건만 실행하거나 입력이 의도한 운동을 유발하지 못한 경우는 `partial_requires_review`입니다. 자세 붕괴도 별도로 표시하므로 양쪽이 함께 넘어진 결과를 성공으로 읽으면 안 됩니다.

이 비교는 현재 Isaac Lab 3.0의 **엔진 차이를 분리**하려는 검사입니다. Deep의 Isaac Lab 2.3.2 전체 환경, 원본 보상·관측·랜덤화, 학습 정책, 실제 모터와의 일치를 입증하지 않습니다. 원본 액추에이터의 고정 입력 토크 비교는 [actuator_check.md](actuator_check.md)의 별도 도구를 사용합니다.

실제 엔진 실행은 사용자가 수행합니다. 단위 검사는 합성 기록과 실패 분기를 다루며 물리 시뮬레이션 통과의 대용이 아닙니다.

이번 변경은 프로토콜 `s10-physics-v3`입니다. 기존 v1/v2 기록을 섞거나 자동 변환하지 않습니다. v2의 중복 관성 회전 기록은 그대로 보존하고 새 실행에서 올바른 좌표계를 기록합니다. 관련 단위 검사에는 관성 좌표계와 800샘플 기록 루프·저장/재읽기, 실제 설정 클래스의 생성과 원본 설정 불변, OVPhysX Python 자동 선택, 32회 순차 실행 구성, 학습 중 차단이 포함됩니다. 설정 생성 검사는 런처 경계에서 중단하고, 기록 루프 검사는 실제 API 명세와 CPU 액추에이터에 합성 상태를 연결합니다. 에이전트는 SimulationContext·SimulationApp·물리 step을 실행하지 않습니다. 사용자의 v2 air 실측은 생성됐지만, 올바른 관성 프레임을 기록하는 새 v3의 전체 32회 실행은 아직 남아 있습니다.
