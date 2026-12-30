# 환경과 복원

## Ubuntu 24.04로 옮길 때

**Git은 소스와 인수인계, Drive는 모델과 실험 원본을 담당한다.** VS Code에서는 `~/s10/s10_locomotion`을 열고 [AGENTS.md](../AGENTS.md)와 [최신 연구 인수인계](CODEX_HANDOFF_KO.md)를 확인한다. `~/s10`에서 열면 한 단계 아래에 저장소가 있다.

### 포맷 전

- 전체 백업은 `S10_Ubuntu24_20261230/`이다. `S10_20261230_Stage2_V3_6999.tar.gz`는 선별본이라 과거 이벤트와 상당수 원시 기록이 빠져 있다.
- 원본 백업 폴더를 변경하면 기존 체크섬이 깨진다. 이후의 문서는 Git 브랜치 또는 별도 문서 ZIP으로 옮긴다.
- 원본 PC에서 아래 명령의 로컬 검증과 외부 대조를 모두 통과해야 한다. `gdrive:`는 기존 PC의 개인 rclone 원격 이름이다. 원격 경로나 계정이 다르면 자기 백업 위치를 먼저 확인한다. 누락, 해시 불일치, 대조 불가, API 오류가 있으면 포맷을 보류한다.

```bash
(
  set -e
  cd "$HOME/s10/S10_Ubuntu24_20261230"
  sha256sum --quiet -c SHA256SUMS
  rclone check . gdrive:S10_Ubuntu24_20261230 --one-way --progress
)
```

누락분 보충은 백업의 `00_RESTORE_KO.md`에 있는 `rclone copy` 절차를 사용한다. 외장 디스크를 쓸 경우 백업 폴더를 복사하고 **외장 디스크 쪽 폴더에서** `sha256sum --quiet -c SHA256SUMS`로 확인한다.

### 새 PC에서

1. 전체 백업을 받고 `00_RESTORE_KO.md` 순서대로 검증한다. 홈에 기존 `s10/` 또는 `IsaacLab/`이 있으면 먼저 내용을 확인한다. 같은 경로에 별도의 Git 복제와 번들 복원을 중복 실행하지 않는다.
2. 기본 복원 방식은 `01_s10.bundle`에서 `meeting-stage2-v1`을 복제하고, 02~10을 홈 기준으로 푸는 것이다. `RESTORED.sha256`은 홈 디렉터리에서 대조한다. 02는 Isaac Lab v3.0.0 소스 스냅샷이므로 자체 `.git`이 없어도 된다. 03에 로봇과 정책이 있다.
3. 번들에 있는 커밋은 `92e4976ffea499ceb4eff57819e087bf82a87e38`이다. 새 문서를 GitHub에 올린 경우 아래처럼 브랜치와 차이를 먼저 확인한다. GitHub 인증은 새 PC에서 별도로 준비한다. `09_old_packs.tar.zst`에서 복원된 세 압축본은 미추적 파일로 남는다.

```bash
cd "$HOME/s10/s10_locomotion" &&
git status -sb &&
git remote -v &&
git fetch origin meeting-stage2-v1 &&
git diff --stat HEAD..FETCH_HEAD
```

원격이 `https://github.com/polar-po/s10_locomotion.git`이고 현재 브랜치가 `meeting-stage2-v1`이며 의도한 변경만 있으면 사용자가 `git merge --ff-only FETCH_HEAD`로 반영할 수 있다. GitHub에 올리지 않은 문서는 별도 `S10_docs_20261231.zip`의 안내를 따른다. 두 방법 중 하나를 선택한다. 이후 저장소 안의 `docs/CODEX_HANDOFF_KO.md`를 우선 읽는다.

4. Git, zstd, uv와 호환되는 GPU 드라이버를 준비한다. 이전 PC는 Ubuntu 22.04.5, uv 0.11.32, Python 3.12.13이었다. 새 OS에서 가상환경을 다시 만들고 아래 경로를 확인한다. 복원한 USD는 재생성할 필요가 없다. `restore_assets.py --check`는 원본 파일용이므로 실제 USD도 별도로 확인한다.

```bash
(
  set -e
  cd "$HOME/s10/s10_locomotion"
  test -f ../../IsaacLab/pyproject.toml
  test -s src/s10_locomotion/assets/data/s10/stage1_v2/s10.usd
  test -s logs/rsl_rl/s10_stage2_v1_unified/2026-12-29_01-17-03_unified_scratch/model_6999.pt
  test -s logs/rsl_rl/s10_stage2_v3_unified/2026-12-30_03-28-59_active_hold_scratch/model_6999.pt
  env -u PYTHONPATH uv sync --locked --python 3.12.13
  env -u PYTHONPATH uv run --locked python scripts/restore_assets.py --check
)
```

5. 원래 프로젝트 경로는 `/home/noh/s10/s10_locomotion`이다. 사용자 이름이 바뀌면 과거 기록의 절대 경로와 예전 재개용 심볼릭 링크를 확인한다. 패키지 설치, GPU 인식, [V1 재생](stage2_v1.md) 및 실제 제어 성능은 서로 다른 점검 단계다.

## 기존 PC에서 확인한 환경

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

## 원본 모델이 없을 때의 초기 준비 기록

처음 모델을 준비했던 명령입니다. 전체 백업에서 모델을 복원했다면 위의 파일 검사를 우선합니다.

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

## 프로젝트 검증

현재 통합 Task는 [V1](stage2_v1.md)과 [V3](stage2_v3.md)다. CPU에서 설정과 합성 입력 검사를 수행하는 예시다.

```bash
cd "$HOME/s10/s10_locomotion" &&
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES='' \
  uv run --locked python -m pytest -q tests/test_stage2*.py tests/test_torque_replay.py
```

재개 전에는 저장된 Task, 환경 수, 제어 계약과 학습 설정을 확인한다. 체크포인트로 재개해도 물리 에피소드와 센서 이력은 새로 시작한다. 실험별 차이는 [프로젝트 구조](architecture.md)와 [인수인계](CODEX_HANDOFF_KO.md)를 참고한다.

원본 공통 MDP 수식 비교는 고정된 `../upstream/rl_training` 또는 `S10_UPSTREAM` checkout을 사용합니다. 원본이나 모델이 없으면 관련 검사가 건너뛰어지므로 통과 수만으로 전체 검증을 판단하지 않습니다.
