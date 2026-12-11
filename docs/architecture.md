# S10 프로젝트 구조

공유 `/home/noh/IsaacLab`을 참조하는 독립 uv 패키지입니다. S10 모델·액추에이터·MDP·실험 설정은 이 프로젝트에서 관리하며 Go2와 공유 프레임워크는 수정하지 않습니다.

```text
scripts/
  train.py / play.py              # Lab 학습·재생 진입점, 키보드 분기
  train_stage1.sh                 # 주행 v4 → 보행 v4, 각각 3000회
  check_stage1.py                 # 정책 없는 자세 물리 점검
  check_actuator.py               # 토크 수식·원본 참조 검사
  check_physics.py                # Newton ↔ OVPhysX 자동 순차 비교
src/s10_locomotion/
  assets/                        # 원본·변환 USD·현재 USD·manifest
  actuator/PDActuator.py          # Deep 기반 지연·랜덤 PD·속도 의존 토크 제한
  playback.py / playback_terrain.py
  validation/                    # 물리 기록·분석·학습 중 실행 보호
  tasks/locomotion/
    mdp/                         # Deep 기반 공통 함수 라이브러리
    velocity_env_cfg.py          # 공통 Lab 환경 구성요소
    config/s10/
      base_env_cfg.py            # 공통 로봇·관절·행동·관측·물성 연결
      events.py                  # 공통 리셋·관측 보정·관성·PD 동기화
      agents/rsl_rl_ppo_cfg.py    # Deep 기반 PPO·MLP
      stage1/
        env_cfg.py               # 독립 주행·보행 선택, v4
        commands.py              # 명령·시계·지표·기존 성공 정책 위상 호환
        curriculum.py            # v4의 독립 승급·하락·지형 평가
        rewards.py               # 1단계 함수·계수 목록
        signals.py / terrains.py
logs/rsl_rl/                     # 성공 v2/v3 및 새 v4 실험
results/                         # 진단·이전 소스·정리한 실패 실행, Git 제외
```

활성 Task는 Drive/Walk 두 개입니다. 0단계와 실패 v1 재현 Task를 제거했습니다. `config/s10/rewards.py`를 거치는 보상 계층은 없으며 `stage1/rewards.py`가 공통 MDP 함수를 직접 재사용하거나 새 함수를 정의합니다. `None`은 주행/보행에서 해당 항목의 등록을 제외합니다.

모델 생성은 원본 URDF→중간 변환 USD→현재 원통 충돌 USD 순서입니다. 중간 USD는 실패한 학습 결과가 아니므로 유지합니다. 성공한 정책 파일은 그대로이며 기존 v2/v3 재생은 저장 당시 위상을 유지합니다. 물리·관측 배열·행동·모터·PPO 변경과 실험 설계 변경은 구분합니다.
