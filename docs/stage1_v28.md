# S10 Stage1 V28 Walk

V28은 [V27 보행](stage1_v27.md)에서 반복된 뒷무릎 토크 반전을 줄이기 위한 보행 전용 실험이다. 주행은 [V26 Drive](stage1_v26.md)를 유지한다.

## 학습

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/train_stage1_v28.sh walk 5000
```

`Research-S10-Stage1V28-Walk`를 환경 4,096개로 처음부터 학습한다. 실행 이름은 `walk_fixed_kd_scratch`다. 터미널에서 실행되므로 학습 중에는 창을 열어 둔다. 다른 터미널에서는 다음 명령으로 같은 출력을 볼 수 있다.

```bash
cd /home/noh/s10/s10_locomotion
tail -n 80 -F logs/s10_stage1_v28.log
```

학습 디렉터리는 `logs/rsl_rl/s10_stage1_walk_v28/`, 요약은 `docs/experiments/s10_stage1_walk_v28/` 아래에 생긴다. 재개와 재생 시 태스크, Kd, 보상 등 체크포인트 설정을 검증한다.

## 변경 근거

V27 보행 모델 6999로 시드 42, 환경 4,096개, 정책 1,200스텝을 비교했다. 리셋 후 첫 100 ms를 제외하고 5 ms 간격의 양쪽 적용 토크 절댓값이 모두 20 N·m를 넘으며 부호가 바뀐 표본 쌍을 셌다.

| V27 진단 조건 | 12축 전체 반전 건수 | 100만 유효 쌍당 반전 | 왼쪽 뒷무릎 최장 연속 반전 |
|---|---:|---:|---:|
| 기존 게인 무작위화 | 2,582 | 11.04 | 250 ms |
| Kd만 1.5 고정 | 512 | 2.19 | 215 ms |
| Kp만 80 고정 | 2,177 | 9.31 | 280 ms |

Kd 고정에 민감한 현상이지만 긴 연속 반전은 남았다. Kd만 고정한 조건에서 저장된 최장 16개 구간 중 왼쪽 뒷무릎 15건은 모두 첫 반전 시 굽힘이 25° 미만이었다. 긴 사건을 골라 저장했으므로 이 수치로 전체 반전 발생 확률을 추정할 수 없다.

별도 정지 평가의 유효 이동 표본에서 굽힘 25° 미만은 액터 관측 잡음 OFF에서 18/5,800, ON에서 13/5,800이었다. 별도 모터 편차 평가에서는 152/4,800이었다. 세 묶음 모두 왼쪽 뒷무릎에서 발생했다. 25°는 기존 보행과의 간섭을 줄이기 위해 선택한 실험 시작값이다.

근거 파일은 `results/v27_torque_gains_20261228_170409_48535/comparison.md`, 같은 폴더의 `KD/bursts.csv`, `results/v27_hold_20261228_130702`와 `results/v27_hl_20261228_133628`의 배치별 `trace.npz`다. 관절각은 `diagnostic_leg_error`에 기본각을 더해 복원하고 `valid`, `diagnostic_stop`, `diagnostic_mode`로 이동 표본을 선별했다.

## 제어와 보상

- 다리 12축 모두 실제 PD 계산에 쓰는 Kd를 1.5로 고정한다. 두 단계 게인 난수 추출을 유지하고 리셋 이벤트 후 해당 환경의 `random_damping`을 설정한다. 매 정책 명령 처리 시에도 토크 진단과 물리 계산 전에 고정값을 적용한다. 바퀴는 기존 제어기를 쓴다.
- Kp, 모터 강도, 영점, 배터리, 지연, 물성, 센서 잡음, 탐색은 V27과 같다. 포화와 모터 강도 배율이 뒤에서 적용되므로 실제 출력 토크의 감쇠 성분은 환경에 따라 달라질 수 있다. 정책 50 Hz, PD 200 Hz, 보폭, 주파수, 듀티, 정지·회복 판정과 PPO 설정을 유지한다.
- 이동 중에만 기존 `posture` 비용에 다리별 `0.25 × clamp(1 − 굽힘각 / 25°, 0, 1)²`를 합산한다. 전방은 무릎 관절각, 후방은 그 음수를 굽힘각으로 쓴다. 25° 이상에서 0, 20°에서 0.01, 15°에서 0.04, 완전히 펴면 0.25다. 정지 요청부터 이 비용은 0이다. 목표각과 토크를 직접 제한하지 않는다.
- 학습 요약은 500회마다 50 Hz 유효 이동 표본 수, 다리별 문턱 미만 비율과 표본당 추가 비용을 표시한다. 종료 직전 등 유효 표본에서 제외된 구간이 있으므로 에피소드 보상과 분모가 다르다. 기존 200 Hz 비접촉 스윙 분석에서 쓰는 45°와 Kd 1.70은 이전 버전과 비교하기 위한 통계 구간이다.

## 학습 후 확인

같은 셸에서 5,000회 완료한 가장 최근 실행의 모델을 고른다. 특정 실행을 보려면 해당 실행의 모델 경로를 직접 지정한다.

```bash
cd /home/noh/s10/s10_locomotion
checkpoint=$(find logs/rsl_rl/s10_stage1_walk_v28 -type f -name model_4999.pt | sort -V | tail -n 1)
bash scripts/trace_walk_v28.sh --checkpoint "$checkpoint"
```

먼저 V28 고정 Kd 조건 A를 평가하고 이어서 같은 모델에서 Kd까지 V27 방식으로 무작위화한 STRESS를 평가한다. 두 실행 모두 정책 가중치를 업데이트하지 않고 학습 시의 행동 탐색을 사용한다. 명령 뒤에 `--plan`을 붙이면 설정만 검사한다. 결과는 `results/v28_torque_*/comparison.md`에 남는다.

V28의 A는 V27의 KD와, V28의 STRESS는 V27의 A와 비교한다. 이동 중 관절별 반전 빈도와 최장 지속 시간, 추종 오차, 뒷다리 형상을 함께 본다. 두 버전은 별도 학습이고 학습된 지형 배치도 달라질 수 있다. V28 내 두 평가로는 무릎 보상만의 효과를 분리할 수 없다.

키보드 재생과 관측 잡음 OFF/ON 정지 비교는 다음 명령을 사용한다. 재생에 관측 잡음을 넣으려면 `--train_env_cfg`를 추가한다.

```bash
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard \
    --task Research-S10-Stage1V28-Walk --checkpoint "$checkpoint"

env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
    --task Research-S10-Stage1V28-Walk --checkpoint "$checkpoint" \
    --command-shape step --holding-trial baseline obs \
    --terrains flat up8 rough3cm up15 --profiles forward_08_stop7 backward_08_stop7 lateral_left lateral_right change_restart \
    --repeats 1 --seed 42 --batch-size 16 --compact --viz none \
    --output "results/v28_hold_$(date +%Y%m%d_%H%M%S)"
```
