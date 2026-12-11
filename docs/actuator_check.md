# 액추에이터 토크 점검

`scripts/check_actuator.py`는 정책·물리 시뮬레이션을 실행하지 않습니다. 현재 학습의 환경·모델·보상·체크포인트를 변경하지 않습니다. 기본 장치는 CUDA이며 CPU로 자동 전환하지 않습니다.

학습 프로세스를 감지하면 CUDA 점검 전에 `blocked_training_active`, 종료 코드 2로 중단하고 해당 상태만 기록합니다. `train_stage1.sh`의 주행 다음 보행 대기 구간도 보호합니다. 학습이 끝난 뒤 실행하며, 명시적으로 동시에 실행하려는 경우에만 `--allow-concurrent-training`을 사용합니다.

## 현재 구현의 수식 검사

프로젝트 루트에서 실행합니다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/check_actuator.py
```

12개 다리 관절과 4개 바퀴 관절을 각각 4개 가상 환경의 텐서로 검사합니다. 물리 환경 인스턴스는 만들지 않습니다. 명목 모터, 고정 지연(다리 5step·바퀴 3step), 고정된 PD·영점·모터 편차와 2step 지연의 세 조건을 사용합니다. 한 step은 액추에이터 호출 1회이며 현재 학습에서는 5ms입니다.

입력은 영오차, 작은 오차, 큰 명령, 정·역방향 회전속도, 시간에 따라 변하는 명령을 포함합니다. 18번째 인덱스에서 일부 환경만 리셋합니다. 현재 구현의 토크를 독립 NumPy 수식과 비교하며, 원본처럼 추가 feedforward 토크는 사용하지 않는지 함께 검사합니다. 이 NumPy 계산은 기대값 산출용이며 현재 액추에이터 계산은 지정한 장치에서 수행합니다.

기본 모터 수치는 `assets/s10_cfg.py` 기준입니다. 모든 랜덤화 범위를 검증하거나 1단계의 이벤트 호출 순서까지 재현하는 검사는 아닙니다. 같은 에피소드의 PD 배율 반영은 기존 `tests/test_actuator.py`에서 별도로 다룹니다.

새 `results/actuator_check_<UTC시각>/`에 다음을 저장합니다.

- `traces.npz`: 동일 입력·출력 토크·프로토콜·소스 해시·실행 환경 정보
- `report.json`: 조건별 최대 절대 오차·RMSE·통과 여부

절대 허용 오차는 0.00002Nm, 상대 허용 오차는 0.00001입니다. 실패하면 종료 코드 1을 반환합니다. 기존 결과 디렉터리는 덮어쓰지 않습니다.

## Deep 원본 출력과 비교

현재 프로젝트에서 수식 검사가 통과한 것만으로 원본 출력 일치를 주장하지 않습니다. 원본 Isaac Lab 2.3.2 환경에서 **같은 스크립트**를 실행해 기준 기록을 먼저 얻어야 합니다. `--upstream-file`은 `docs/source_map.json`에 고정된 Deep 파일의 SHA256만 허용하며, 파일의 코드나 수식을 수정하지 않고 읽습니다.

원본 환경을 활성화한 터미널에서 실행할 명령입니다. 아래 `python`은 원본 의존성을 사용하는 Python이어야 합니다. 이 프로젝트의 `uv run`으로 대체하면 원본 환경 검증이 아닙니다. 원본 환경이 설치·구동 가능한지는 아직 확인하지 않았습니다.

```bash
python /home/noh/s10/s10_locomotion/scripts/check_actuator.py \
  --upstream-file /home/noh/s10/upstream/rl_training/source/rl_training/rl_training/actuator/PDActuator.py \
  --output /home/noh/s10/s10_locomotion/results/actuator_deep_reference
```

그다음 현재 프로젝트 환경에서 실행합니다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/check_actuator.py \
  --reference results/actuator_deep_reference/traces.npz
```

원본 기록과 프로토콜·파라미터·입력이 다르면 비교를 거부합니다. 기록에 있는 원본 소스 해시도 확인합니다. `original_comparison`이 `null`이면 원본 출력 비교는 수행되지 않았습니다. 이 기능은 서로 다른 런타임의 토크 기록 비교이며 PhysX–Newton의 실제 운동·접촉 비교가 아닙니다.

## 기존 점검과 역할

| 위치 | 검사 범위 |
|---|---|
| `tests/test_actuator.py` | 지연·포화·부분 리셋·이벤트와 PD 연결의 계산 기능 |
| `scripts/check_actuator.py` | 고정 입력 시퀀스의 수식 검사·원본 출력 비교·기록 저장 |
| `scripts/check_stage1.py` | 실제 Newton 환경에서 0행동 기본 자세의 높이·기울기·리셋 여부 |

실물 모터 일치, 정책 성능, 전체 랜덤화 범위와 PhysX–Newton 운동 비교는 별도 검증입니다.

실제 두 엔진의 물리 실행·기록 비교 도구는 `scripts/check_physics.py`이며 [physics_check.md](physics_check.md)에 조건과 실행 환경 요구 사항을 기록합니다. 이 문서의 토크 수식 검사와 구분합니다.

## 구현 시 확인 범위

추가한 기록 비교·비유한 값 판정·부분 리셋 기대값의 단위 검사 8개와 Ruff는 통과했습니다. 실제 CUDA 토크 점검, 원본 런타임의 기록 생성, PhysX–Newton 운동 비교는 미실행입니다. 토크 점검과 결과 확인은 사용자가 위 명령으로 실행합니다.
