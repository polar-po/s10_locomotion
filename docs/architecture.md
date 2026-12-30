# S10 프로젝트 구조

현재 연구는 [Stage2 V1](stage2_v1.md)과 [V3](stage2_v3.md)의 비교다. 저장소 루트는 `~/s10/s10_locomotion`이다. [연구 현황과 실행명](CODEX_HANDOFF_KO.md), [환경 복원](environment.md)을 함께 본다.

## 코드에서 확인할 곳

아래 경로는 `src/s10_locomotion/`을 기준으로 한다. 설정 디렉터리는 [tasks/locomotion/config/s10/](../src/s10_locomotion/tasks/locomotion/config/s10/)이다.

| 질문 | 확인할 경로 |
|---|---|
| 어떤 Task가 어느 설정을 쓰는가 | 설정 디렉터리의 `__init__.py`. Stage2 V3 → V1 → Stage1 V28 순으로 상속을 추적한다. |
| 전환 요청이 실제 스윙에 언제 적용되는가 | `stage2/commands.py`, `stage2/mode_transition.py`, 패키지 루트의 `command_shape.py` |
| 명령 분포와 지형 승급은 어떻게 다른가 | `stage2/curriculum.py`, `stage1/stop_training.py`, `stage1/stop_spawn.py` |
| 누가 바퀴와 다리의 목표를 정하는가 | `stage1/sensor_control.py`, `stage1/full_holding.py`, `stage2/stable_holding.py` |
| 지연, 감쇠, 토크 제한은 어디서 계산하는가 | `actuator/PDActuator.py`. 관련 [토크 재계산](torque_replay.md) |
| 이동과 정지 보상은 어떻게 연결되는가 | `stage2/env_cfg_v1.py`, `stage2/rewards_v1.py`, `stage2/env_cfg_v3.py` 및 상속한 Stage1 항목 |
| 탐색 분포와 실제 제어 축, PPO 갱신은 어디에 있는가 | `baseline_runner.py`, `holding_ppo.py`, `sensor_symmetry.py`, `stop_smoothness.py` |
| 전환 사건과 자세 편차를 어떻게 집계하는가 | `stage2/metrics.py`, `sensor_diagnostics.py`, `sensor_measurements.py` |
| 학습 통계와 보고서가 다른 이유는 무엇인가 | `training.py`, `experiment_reports.py`, `stage2_report.py` 및 [출력 형식](experiments/README.md) |
| 수동 조작과 고정 평가 조건은 어디서 바꾸는가 | `playback.py`, `playback_ui.py`, `stop_recovery_evaluation.py`. 학습과 공유하는 명령 경로도 점검한다. |

## 실행 파일과 자료

- 저장소의 `scripts/train_stage2_v1.sh` 및 `scripts/train_stage2_v3.sh`가 `scripts/train.py`에 Task를 넘긴다. `scripts/play.py`와 `scripts/evaluate_stop_recovery.py`에는 학습 시점과 일치하는 Task와 모델을 지정한다.
- 제어, 재생·평가, PPO 단위 검사는 `tests/test_stage2*.py`에 있다. `scripts/diagnose_torque_replay.py`는 저장된 물리 기록으로 계산한다. 지면 추정 연구는 [별도 실험](ground_study.md)이다.
- 실행 원본은 `logs/rsl_rl/<실험명>/<실행명>/`, 공유용 요약은 `docs/experiments/<실험명>/<실행명>/`, 고정 평가와 조작 기록은 `results/`다. Git으로 받은 문서만 있어도 학습 요약은 읽을 수 있다.
- 로봇 원본과 생성한 모델은 `src/s10_locomotion/assets/data/s10/`에 있다. `converted/`와 실제 학습용 `stage1_v2/`를 구분한다. [원본 출처](upstream.md)와 manifest를 보존한다. 공유 Isaac Lab과 다른 로봇 프로젝트는 변경하지 않는다.
