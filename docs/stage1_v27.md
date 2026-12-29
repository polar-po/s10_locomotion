# S10 Stage1 V27 Walk

V27은 보행 전용이다. 주행은 [V26 Drive](stage1_v26.md)를 유지한다. 바퀴와 다리의 잠금 조건은 [V26 고정 정책 비교](v26_control_studies.md)에서 선택했다. 7,000회 학습 결과와 추가 검사 명령은 [V27 보행 진단과 저장 방식](v27_walk_diagnostics.md)에 있다.

## 학습

```bash
cd /home/noh/s10/s10_locomotion
bash scripts/train_stage1_v27.sh walk
```

`Research-S10-Stage1V27-Walk`를 4,096개 환경에서 5,000회 처음부터 학습한다. 실행 이름은 `walk_hold_lateral_scratch`다. 터미널 출력은 `logs/s10_stage1_v27.log`에도 남는다. 다른 터미널에서 `tail -n 80 -F logs/s10_stage1_v27.log`로 확인한다. 두 번째 인자로 반복 횟수를 지정할 수 있다.

## 제어와 학습

- 정지 명령의 기준, 마지막 스윙을 마치는 절차, 다리 속도와 기울기 조건을 유지한다. 첫 바퀴 잠금은 1초 유예 없이 50 Hz의 연속 10표본을 확인한다. 몸통 XY 각속도 크기와 yaw 각속도 절댓값은 각각 최대 0.20 미만, RMS 0.10 미만, 마지막 표본 0.10 미만이어야 한다. yaw는 부호를 유지한 평균의 절댓값도 0.05 미만이어야 한다. 단위는 rad/s다. 회복 후 재진입은 기존 규칙을 쓴다.
- 바퀴를 잡은 뒤 다리만 정책으로 조정한다. 전체 잠금은 최소 1초를 기다리고 0.50초 창의 양 끝을 포함한 26표본에서 yaw RMS 0.045 rad/s 이하, 부호를 유지한 평균의 절댓값 0.030 rad/s 이하를 모두 요구한다. 기존 몸통 각속도 피크, 자세, 관절 움직임, 토크 추정, 바퀴각 변화, 발 간격 검사와 0.20초 인계 절차를 유지한다. 잠금 각도와 해제·회복 판정은 V26과 같다.
- 순수 횡이동에서 정밀 추종 보상의 횡속도 오차를 1.8배 한 뒤 제곱한다. 넓은 추종 보상과 정지·전후진·회전·복합 명령은 기존 식을 쓴다. 보상 항 수, 보행 작업공간, 주파수, 듀티, 토크 제한, PD 및 물리 설정은 유지한다.
- 독립 보행 정책은 68차원 관측 5프레임과 16개 행동을 쓴다. 접촉·지면 정답은 액터 입력에 추가하지 않는다. 기존 학습 시나리오, 지형, 센서 노이즈, 탐색, 행동 소유권에 따른 PPO 마스크, 대칭·부드러움 손실, 500~1,500회 비용 조정 일정을 유지한다.
- 제어 설정을 체크포인트에 저장한다. V27 재생과 재개에는 같은 태스크를 사용한다. V26 모델은 기존 태스크로 실행한다.

## 재생과 평가

아래는 같은 셸에서 사용한다. 가장 최근 실행에서 번호가 가장 큰 모델을 선택한다. 특정 실행을 비교할 때는 `checkpoint`에 해당 파일의 경로를 직접 지정한다.

```bash
cd /home/noh/s10/s10_locomotion
checkpoint=$(find logs/rsl_rl/s10_stage1_walk_v27 -name 'model_[0-9]*.pt' -type f | sort -V | tail -n 1)
env -u PYTHONPATH uv run --locked python scripts/play.py --keyboard \
    --task Research-S10-Stage1V27-Walk --checkpoint "$checkpoint"
```

관측 잡음을 포함한 재생은 위 명령 끝에 `--train_env_cfg`를 붙인다. 다음 평가는 V26과 같은 4지형·5이력에서 잡음 OFF/ON을 비교한다. 각 조건은 20사례, 재출발 이력을 포함해 최대 28정지 구간이다.

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
    --task Research-S10-Stage1V27-Walk --checkpoint "$checkpoint" \
    --command-shape step --holding-trial baseline obs \
    --terrains flat up8 rough3cm up15 --profiles forward_08_stop7 backward_08_stop7 lateral_left lateral_right change_restart \
    --repeats 1 --seed 42 --batch-size 16 --compact --viz none \
    --output "results/v27_hold_$(date +%Y%m%d_%H%M%S)"
```

속도 보간은 다음 별도 평가에서만 바꾼다. `accel_ramp`는 각 축의 속력 증가에만 첫 변화부터 목표까지 0.40초의 선형 램프를 적용하고 감속과 정지 요청은 즉시 전달한다. 역전은 반대 방향으로 0부터 키운다. 보행 작업공간 제한을 다시 확인한다. 학습과 키보드 재생은 계속 계단 입력을 쓴다.

```bash
env -u PYTHONPATH uv run --locked python scripts/evaluate_stop_recovery.py \
    --task Research-S10-Stage1V27-Walk --checkpoint "$checkpoint" \
    --command-shape step ramp accel_ramp --holding-trial obs --terrains flat rough3cm \
    --profiles change_speed change_reverse change_turn change_yaw change_interrupt change_restart change_lateral \
    --repeats 1 --seed 42 --batch-size 16 --compact --viz none \
    --output "results/v27_commands_$(date +%Y%m%d_%H%M%S)"
```

## 판독

기존 학습 요약의 500회 구간별 표에서 좌우 횡이동 추종과 의도하지 않은 전진·회전, 자연 정지 후 첫 바퀴·전체 잠금, 재조정·회복 및 5초 유지 시 부하를 확인한다. 전체 잠금의 yaw 차단 비율은 실제 RMS와 평균 조건을 함께 반영한다. 정지 구간의 길이에 따라 성공 기회가 달라지므로 고정 평가에서는 4·7·30초 구간을 구분한다.

토크 반전은 5 ms 간격의 같은 관절에서 양쪽 토크 절댓값이 모두 20 N·m를 넘고 부호가 바뀐 사건이다. 첫 정책 주기와 이후, 접촉 시작·종료, 예정 스윙과 비접촉 스윙, 명목 게인 대비 상하, 목표 지연별 노출량을 함께 기록한다. 접촉은 직전 50 Hz 표본이므로 정확한 충돌 시각이나 인과를 확정하지 않는다. 재출발 충격은 바퀴 잠금과 전체 잠금에서 출발한 경우를 구분해 첫 정책 주기 내 다리 12축의 최대 인접 토크 변화량을 집계한다.
