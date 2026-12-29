# S10 Stage1 V25 주행·보행과 독립 지면 실험

## 실행

저장소 루트에서 실행한다. 아래 명령은 지면 추정기 학습, 새 시드 평가, 수직 계단 평가, 주행 학습, 보행 학습을 순서대로 실행한다. 하나라도 실패하면 다음 작업을 시작하지 않는다. 같은 실행기의 중복 호출을 잠금 파일로 막는다. 다른 터미널에서 별도로 실행한 GPU 작업은 사용자가 확인한다.

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/train_stage1_v25.sh all
```

| 인자 | 실행 내용 |
|---|---|
| `compare` | V24 두 체크포인트의 회전과 최종 체크포인트의 정지 잡음 비교만 수행 |
| `ground` | 고정 V24 정책으로 지면 추정기를 학습하고 새 시드와 계단에서 재평가 |
| `drive` 또는 `walk` | 선택한 V25 정책만 처음부터 학습 |
| `both` | V25 Drive 다음 Walk를 처음부터 학습 |
| `all` | `ground` 다음 `both`를 실행. `compare`는 선택 사항 |

기본 학습 횟수는 각 5,000회다. 두 번째 인자에 양의 정수를 주면 선택한 각 학습에 같은 횟수가 적용된다. 새 정책은 4,096환경, 지면 실험은 512환경을 쓴다. 짧은 연결 점검은 `bash scripts/train_stage1_v25.sh both 10`으로 독립 실행할 수 있다. 이 명령도 실제 학습이며 이후 `both`를 다시 호출하면 새로 시작한다. 실행기는 현재 터미널을 사용한다. 별도 세션이 필요하면 먼저 `screen -S s10_v25`에서 실행하고 Ctrl+A, D로 분리한다.

```bash
tail -n 80 -F logs/s10_stage1_v25.log
```

공유 로그는 이어 쓰며 모델과 실험 요약은 실행별로 각각 `logs/rsl_rl/s10_stage1_{drive,walk}_v25`, `docs/experiments/s10_stage1_{drive,walk}_v25`에 남는다. 지면 연구는 [실험 문서](ground_study.md)를 참조한다. 같은 정책을 이어서 학습하려면 해당 V25 체크포인트를 명시한다. 아래 예시는 Drive에 2,000회 추가하는 경우다.

```bash
env -u PYTHONPATH uv run --locked python -u scripts/train.py \
  --rl_library rsl_rl --task Research-S10-Stage1V25-Drive --viz none \
  --num_envs 4096 --max_iterations 2000 --checkpoint "$DRIVE_CKPT" --run_name turn_shape_more
```

`DRIVE_CKPT`와 `WALK_CKPT`에는 각 실행의 실제 .pt 경로를 설정한다. 재개할 때 저장된 옵티마이저와 학습률을 복구한다. 기본값을 변경한 실험은 동일한 제어·학습 설정을 사용해야 한다. 시뮬레이터의 순간 상태와 이전 에피소드의 관측 이력은 복원 범위에서 제외된다.

## 주행

- V24의 속도 추종, 정지 기준, 회복, 다리 PD 인계, 관측 노이즈, 정지 민감도 손실과 약한 미러 손실을 유지한다. Actor 입력은 64 × 5, 행동은 다리 12축과 바퀴 4축이다. 활성 보상 항목은 17개다.
- 기존 `turn_geometry` 안에서 좌우 중 더 짧은 전후 간격에 여유 1 cm를 추가한다. 비용이 시작되는 간격은 제자리 37 cm, 이동 회전 38.5 cm다. 정지, 진단 기준 36 cm 및 잠금 조건은 그대로다.
- 앞축과 뒤축의 좌측 바퀴 중심 y에서 우측 y를 뺀 폭이 28~45 cm를 벗어나면 큰 쪽 이탈만 반영한다. 비용 크기는 이탈 6 cm에서 절반이며 형상 항 내부 계수는 0.15다. 두 바퀴를 함께 옆으로 기울여도 폭이 같으면 추가 비용도 같다. 기존 yaw 램프를 사용한다. 회전 중 4점 접촉은 약하게 선호한다.
- 폭 기준은 한 번의 V24 Play `results/v24_play_noise_20261224_122453/trace.csv`에서 전진 1.5 m/s, yaw −1 rad/s인 371프레임을 참고한 실험값이다. 앞 폭 중앙값 42.3 cm, 뒤 폭 중앙값 30.9 cm, 뒤 폭 하위 5% 약 25.5 cm였다. 지형·방향별 최적 범위는 아직 검증하지 않았다.
- `compare`는 동일한 4개 지형과 시드에서 V24 model_5000과 model_7999를 비교한다. 제자리, 0.6 m/s 복합 회전, 1.5 m/s 고속 회전을 각각 좌우로 보며 폭 p05/50/95, 전후 간격, 어긋남, HipX 토크, vx·yaw 오차, 4점 지지율을 함께 확인한다. 각 조건은 1회라 경향 확인용이다. V25도 아래 명령으로 같은 비교를 한다.

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --task Research-S10-Stage1V25-Drive --checkpoint "$DRIVE_CKPT" \
  --terrains flat up8 cross_right10 rough3cm --repeats 1 --batch-size 8 --seed 42 \
  --profiles turn_left turn_right combined_left combined_right fast_left fast_right \
  --holding-trial obs --viz none --output "results/v25_turn_$(date +%Y%m%d_%H%M%S)"
```

## 보행

- V17 트롯을 V24의 정지·회복 구조와 결합한 독립 정책이다. 전후 ±1 m/s, 좌우 ±0.25 m/s, yaw ±0.8 rad/s이며 조합 명령은 작업 범위를 만족하도록 비율을 유지해 축소한다. 움직일 때 전후, 횡이동, 제자리 회전, 복합 명령의 상대 가중치는 35, 15, 15, 15다.
- 기구학 clock은 2~3 Hz, duty 0.55~0.70, 최소 스윙 0.14초, 목표 높이 5 cm다. 명령 전환 직후 필터 지연 동안 실현 가능 지표가 낮아질 수 있다. 좌우 반사 시 진폭을 곱한 sin·cos 위상을 함께 반전한다. 주파수와 duty를 포함해 Actor 입력은 68 × 5다.
- 주행의 전륜·후륜 폭 제약과 4점 지지 유도는 보행 중 사용하지 않는다. 트롯 접촉, 스윙 높이와 부족분, 지지 바퀴 중심 속도, 회전속도 비용을 사용한다. 공중 헛돌기는 기존 수동 바퀴 비용 안에서 0.10을 곱한다. 바퀴 출력 4축은 유지한다.
- 정지 명령은 즉시 적용하며 진행 중인 스윙을 마치고 위상 진폭을 0으로 낮춘 뒤 잠금을 허용한다. 이 과정에서 정지 형상 비용과 정지 민감도 손실이 마지막 스윙을 막지 않게 한다. 실제 착지 여부는 학습 결과로 확인한다.

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
  --task Research-S10-Stage1V25-Walk --checkpoint "$WALK_CKPT" \
  --profiles forward_08_stop7 backward_08_stop7 lateral_left lateral_right turn_left turn_right restart \
  --terrains flat up8 cross_right10 rough3cm --repeats 1 --batch-size 8 --seed 42 \
  --holding-trial obs --viz none --output "results/v25_walk_stop_$(date +%Y%m%d_%H%M%S)"
```

## 공통 검토 기준

- 학습 에피소드 할당은 이동 전용 40%, 이동 후 정지 30%, 초기 자연 정지 5%, 정지 유지 연습 10%, 외란 후 정지 12%, 외란 후 재출발 3%다. 실제 정지 진입 횟수와 시간은 훈련 요약에서 별도로 본다. 준비 구간은 학습 배치에서 제외한다. 바퀴 잠금 중 12축, 전체 잠금 중 0축, 이동·감속·회복 중 16축이 Actor 갱신에 참여한다. 전체 잠금 중에도 Critic은 결과를 평가한다.
- 선택 실험 `env.holding_rate_tau_s=0.02`는 바퀴만 잠긴 동안 Actor의 새 자이로와 관절 속도 관측만 평활한다. 기본값은 0초다. `compare`에서 전체 관측 잡음, 자이로만, 관절 속도만, 전체 잡음에 20·40 ms 필터를 각각 비교한다. 진입 지연, 풀 홀딩 유지, 재출발, 밀침 후 복귀를 함께 본다. PD와 전환 판단, Critic에는 이 필터를 적용하지 않는다.
- 200 Hz로 연속 두 표본 모두 절댓값 20 Nm를 넘고 부호가 바뀐 다리 토크를 센다. 축별·모드별 횟수, 목표각 유지, 연속 반전, 전환 및 접촉 감지 직후를 구분한다. 조건은 중복되며 동시 발생만으로 원인을 판정할 수 없다. 보행은 위상별 지지·스윙 접촉, 대각 일치, 지지 구름과 중심 속도, 근사 간극, 횡속도 오차를 함께 본다.
- 요약은 500회 구간별로 비교한다. 주행은 형상 개선과 추종·토크·종료율의 균형, 보행은 실제 다리 교대와 바퀴 주행 편법 여부가 핵심이다. 지면 추정 결과는 두 정책에 입력하지 않는다.

## 공유 지형 생성 오류 수정

`curriculum_rough`에서 3차 보간 직후의 일시적 높이 차이가 7.5 cm를 초과해 Isaac Lab이 정점 XY를 옮기면, 이후 높이 제한을 적용해도 스폰 표의 격자점이 복구되지 않았다. CPU 단일 타일 최대 난도에서 NumPy 시드 92로 재현했다. 최종 높이의 최대 가능 차이가 수직면 변환 임계값 이하일 때만 해당 변환을 건너뛴다. 10 cm 격자와 ±3 cm 높이 제한은 유지한다. 수정 전 정상인 시드 42의 정점과 삼각형은 동일함을 검사했다. 같은 생성기를 사용하는 이전 Task에도 이 수정이 적용된다. 기존 모델·로그와 Isaac Lab 원본은 변경하지 않는다.
