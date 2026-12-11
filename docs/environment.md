# 환경 및 실행

## 확인한 환경

2026-12-03에 S10 전용 가상환경의 설치 메타데이터와 로컬 소스를 확인했습니다.

| 항목 | 기준 |
|---|---|
| 공용 Isaac Lab | `/home/noh/IsaacLab`, `VERSION=3.0.0` |
| 공용 소스 commit | `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4` |
| Python | 3.12.13, 지원 범위 `>=3.12,<3.13` |
| PyTorch / Torchvision | 2.11.0+cu130 / 0.26.0+cu130 |
| Newton | 1.6.1 |
| MuJoCo / MuJoCo Warp | 3.12.0 / 3.12.0 |
| Warp | 1.17.0 |
| RSL-RL | 5.5.1 |
| URDF importer | isaacsim-asset-isolated 6.2.0.0 / urdf-usd-converter 0.3.2 |
| 물리 / 시각화 | `physics=newton_mjwarp` / `--viz newton_gl` |

Isaac Lab 모노레포의 `VERSION`과 각 배포 패키지 버전은 구분합니다. 예를 들어 `isaaclab`의 설치 버전은 28.0.0, `isaaclab-newton`은 9.1.4이며 위 소스 checkout을 editable로 참조합니다. `isaacsim-asset-isolated` 설치는 URDF 변환 의존성 설치이며, 원본 Isaac Sim 5.1 실행 환경을 별도로 설치한 것이 아닙니다.

설치 시 공용 Isaac Lab의 tracked working tree는 깨끗했습니다. `uv.lock`은 Python 의존성을 잠그지만 editable Isaac Lab checkout의 Git commit까지 고정하지 않습니다. 공유 checkout을 다른 작업에서 바꾸면 S10에도 영향을 줍니다.

```bash
git -C /home/noh/IsaacLab rev-parse HEAD
git -C /home/noh/IsaacLab status --short
```

## 설치와 모델 복원

현재 PC는 아래 과정까지 완료되어 있습니다. 재설치 또는 모델 해시 확인에 사용합니다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv sync --locked
env -u PYTHONPATH uv run --locked python scripts/restore_assets.py
env -u PYTHONPATH uv run --locked python scripts/prepare_assets.py
env -u PYTHONPATH uv run --locked python scripts/prepare_stage1_assets.py
env -u PYTHONPATH uv run --locked python scripts/restore_assets.py --check
env -u PYTHONPATH uv run --locked python scripts/prepare_assets.py --check
```

`restore_assets.py`는 manifest에 고정한 원본 URDF·메시 18개 파일만 가져옵니다. 기존 파일은 해시만 확인하며 덮어쓰지 않습니다. 네트워크 대신 모델 checkout을 사용하려면 다음과 같이 지정합니다.

```bash
env -u PYTHONPATH uv run --locked python scripts/restore_assets.py \
  --source /home/noh/s10/upstream/rl_training/deep_robotics_model
```

`prepare_assets.py`는 시뮬레이션을 실행하지 않고 USD를 생성합니다. 원본 링크를 병합하지 않고, 관절 drive의 stiffness/damping을 0으로 가져온 뒤, 원통 충돌 형상을 원본 설정대로 캡슐로 바꿉니다. 생성 위치는 `src/s10_locomotion/assets/data/s10/converted/s10.usd`입니다. 원본 모델 및 생성 파일의 해시는 각 manifest에 기록됩니다.

기존 변환 결과는 재사용하면서 구조·해시를 검사합니다. 실패 후 남은 불완전한 `converted/` 디렉터리나 해시가 다른 파일을 자동 삭제·덮어쓰기하지 않습니다. 원인을 확인하고 기존 폴더를 별도 이름으로 보존한 뒤 다시 생성합니다.

새 PC에서는 `~/IsaacLab`과 `~/s10/s10_locomotion` 배치를 유지합니다. 프로젝트의 `../../IsaacLab` 상대 경로가 이 배치를 전제로 합니다. 공유 checkout이 사용 중이면 이 프로젝트 설치를 위해 임의로 checkout을 전환하지 않습니다. S10 저장소는 현재 로컬 신규 Git 저장소이며 원격 주소·commit은 아직 없습니다.

## 현재 검증과 실행

현재 활성 Task는 주행·보행 v4입니다. 0단계와 실패 v1의 활성 Task는 제거했습니다. 원본과 이식 초기에 대한 기록은 [upstream.md](upstream.md), 현재 설계는 [stage1.md](stage1.md)를 참고하세요.

```bash
env -u PYTHONPATH uv run --locked python scripts/list_envs.py
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES='' uv run --locked pytest -q
```

위 검사는 실제 환경 생성·물리 step·학습을 실행하지 않습니다. 모델 가져오기·기하 구조 검사·합성 상태의 명령/보상/승급 검사·CPU 액추에이터 계산·가중치 저장/로드를 포함합니다. CUDA 전용 검사 한 개는 위 명령에서 건너뜁니다. 이 설정은 검사 프로세스에만 적용되며 본학습이나 물리 비교를 CPU로 바꾸지 않습니다.

사용자 실행 순서는 [README](../README.md)의 물리 비교 → 0행동 점검 → 각 Task 2회 스모크 학습 → 본학습입니다. 새 v4의 실제 학습 성과는 아직 확인하지 않았습니다.

## 재개와 기존 정책

본학습은 `bash scripts/train_stage1.sh`로 주행 다음 보행을 각각 처음부터 3000회 실행합니다. 새 실험 경로는 `logs/rsl_rl/s10_stage1_drive_v4/`와 `s10_stage1_walk_v4/`입니다. 이전 정책에서 재개할 때는 보상·위상·커리큘럼이 달라진 점을 고려해야 하며 환경 진행도와 물리 상태는 PPO 가중치만으로 복원되지 않습니다.

성공한 기존 주행 v2와 보행 v3의 재생 명령은 README에 있습니다. 명령과 지도는 현재 요청한 전후진 대칭·작은 지도이며, 기존 모델을 새 보상으로 재학습한 것은 아닙니다. 키보드 조작은 I/K 전후진, J/L 횡이동(보행), U/O 회전, Shift 빠른 명령, X/키 놓기 정지입니다. WASD는 카메라, Space는 일시정지입니다. `--train_env_cfg`는 관측 노이즈를 유지하고 `--training_map`은 원래 학습 지도를 선택합니다. 자세 실패·지형 밖 종료는 유지하되 키보드 재생의 20초 자동 종료만 해제합니다.

원본 공통 MDP 수식 비교는 고정된 `../upstream/rl_training` 또는 `S10_UPSTREAM` checkout을 사용합니다. 원본이나 모델이 없으면 관련 검사가 건너뛰어지므로 통과 수만으로 전체 검증을 판단하지 않습니다.
