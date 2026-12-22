# Stage1 V19 Drive

`Research-S10-Stage1V19-Drive`는 주행·정지·회복에 한 Actor를 사용한다. 제어 주기는 20 ms, 관측은 5프레임이다. 주행·정지 전환 임계값, 바퀴 위치 PD와 0.15초 인계, 다리 Actor 제어는 V18과 같다. 실물 성능과 수정 후 수렴 여부는 아직 검증하지 않았다.

## 현재 본 학습

아래 명령은 기존 200회 학습의 마지막 모델에서 Actor·Critic·탐색 분포와 지형 열별 난도를 가져온다. 새 optimizer로 0회부터 5,000회를 실행한다. 기존 결과는 보존한다.

```bash
cd /home/noh/s10/s10_locomotion
env -u PYTHONPATH uv run --locked python scripts/train.py --rl_library rsl_rl \
  --task Research-S10-Stage1V19-Drive --viz none \
  --num_envs 4096 --max_iterations 5000 --run_name balanced_masked \
  agent.initial_v19_checkpoint=logs/rsl_rl/s10_stage1_drive_v19/2026-12-19_15-59-02_balanced_coverage/model_199.pt
```

- `scripts/train.py`의 V19 학습 기본값은 `env.balanced_training=true`, `env.deceleration_noise_scale=0.05`다. 재생·고정 평가는 학습 전용 지형 생성이나 준비 동작을 사용하지 않는다.
- `agent.initial_v19_checkpoint`를 지정하면 시작 학습률은 기본 `0.00001`이다. 무작위 초기화로 새로 시작할 때의 기본값은 `0.001`이다. 이후 두 경우 모두 PPO adaptive를 사용한다. 실제 첫 optimizer 스텝의 학습률은 `V19/PPO/lr_first`에 기록한다.
- `--checkpoint`는 같은 제어 방식·학습 분포·환경 수로 이어 학습한다. 기본적으로 저장된 optimizer와 LR을 복원한다. 새 optimizer로 이어가려면 `--no-resume_optimizer_state`를 추가한다. 이 경우 LR 기본값은 `0.00001`이다. 가중치 초기화와 재개를 동시에 지정하거나, optimizer를 복원하면서 별도의 LR을 지정하면 실행 전에 중단한다.
- `--max_iterations`는 재개 시 추가 횟수다. 예를 들어 수정 후 저장한 `model_999.pt`에서 총 5,000회를 채우려면 위 명령의 초기화 인자를 `--checkpoint <해당 모델 경로>`로 바꾸고 `--max_iterations 4000`을 쓴다.
- 이전 V19 모델은 당시의 행동 관측 방식으로 재생·평가할 수 있다. 수정된 방식으로 옮길 때는 가중치 초기화를 사용한다. 이전 방식의 optimizer와 학습 회차를 새 관측 방식에 그대로 연결할 수 없다.

## 제어와 탐색

| 상태 | 다리 탐색 배율 | 바퀴 탐색 배율 | 바퀴 제어 |
|---|---:|---:|---|
| Moving | 1 | 1 | Actor |
| Deceleration | 0.05 | 0.05 | Actor |
| Holding | 0.25 | 제외 | 고정각 PD |
| Recovery | 0.05~0.25 | 0.05~1 | Actor |

표의 값은 학습하는 기본 표준편차에 곱하는 배율이다. Holding에서는 PD가 받아들인 바퀴 잔차 0을 Actor와 Critic의 이전 행동으로 기록한다. 실제 바퀴 토크는 PD가 계산한다. 연속 두 제어 구간 모두 바퀴를 Actor가 담당했을 때만 해당 바퀴의 행동 변화량을 벌점에 포함한다. 다리는 계속 계산한다. PPO는 수집 시점의 상태와 배율을 보관하고 Holding의 바퀴 네 차원을 샘플링 결과와 기존·신규 로그 확률, 엔트로피, KL에서 제외한다. 준비 구간은 PPO 손실 및 정규화에서 제외한다.

Recovery의 탐색 감소는 이번에 적용한 설계 가정이다. IMU의 XY 각속도 크기, yaw 각속도 절댓값, roll·pitch 중 큰 절댓값을 각각 진입 기준에서 0, 이탈 기준에서 1이 되도록 선형 보간하고 0~1로 제한한다. 세 값 중 최대가 1이면 기존 탐색 강도를 쓰고 0이면 감속 배율까지 낮춘다. 다리 속도와 안정 유지 시간을 미리 만족할 필요가 없다. 실제 Holding 판정에는 계속 기존 센서 조건과 연속 0.2초 기준을 적용한다. `env.recovery_noise_taper=false`로 탐색 감소 효과를 비교할 수 있다.

회전 시 yaw 명령 크기 0.10~0.30 rad/s 사이에서 네 바퀴 지지 비용을 점진적으로 적용한다. 가장 작은 위쪽 접촉력이 8 N보다 작을 때만 비용을 부과한다. 위쪽 힘은 지면 법선 하중의 근사다.

## 에피소드와 지형

| 비율 | 에피소드 |
|---:|---|
| 40% | 주행 전용 |
| 30% | 주행 후 자연 정지 및 재출발 |
| 5% | 초기 자연 정지 및 출발 |
| 10% | 준비 Holding 후 정지 명령 유지 |
| 12% | 준비 Holding 후 외란과 정지 명령 하의 복귀 |
| 3% | 준비 Holding 후 강한 yaw 외란과 Recovery 중 재출발 |

비율은 배정 확률이다. 일반 정지는 5~9초다. 준비 구간에서는 기본 다리 목표각과 지연 바퀴 기준을 쓴다. 최소 0.24초 이후 세 바퀴 이상 지지와 자세 안정이 0.10초 연속 유지되면 인계한다. 0.90초 안에 충족하지 못하면 일반 정지 제어로 넘긴다. 외란은 Holding 0.90초 이상 및 잔여 관측 시간 조건이 충족될 때 적용한다. 외란 후 정지 유지 시나리오에서 강한 yaw·기타 강한 외란·약한 외란의 비율은 50/25/25다. 외란을 배정해도 실제로 적용되지 않을 수 있다.

평지·요철·피라미드·역피라미드 타일 비율은 40/30/15/15다. 타일 폭은 4 m이고 경사 중앙 평탄부 폭은 1.2 m다. 지면 메시에서 스폰 후보를 만들고 경사면 후보 부족을 기록한다. 이동 후 정지 시나리오에서 0.4 m 이상 이동한 뒤 측정된 경사·요철에 들어오면 정지 시점을 앞당긴다.

## 해석과 검증

`docs/experiments/s10_stage1_drive_v19/<실행명>/summary.md` 하나에 진행 중 에피소드를 포함한 사건 수, 실제 학습률, 상태별 KL과 표준편차, 지지면별 경험량을 남긴다.

- `V19/Events/*`는 이번 iteration에 실제 발생한 사건이다. 정지·진입과 회복·복귀는 다른 구간에 걸칠 수 있다. 지지면 표는 에피소드 시작 구간에 귀속한다. 첫 지지가 없던 초기 자연 정지는 진입 전 확인한 첫 지지면으로 보완한다.
- `Metrics/base_velocity/*`의 상세 진단은 에피소드 종료 시 집계한다. `Episode_Termination/*`는 환경별 마지막 종료 원인이다. 실제 종료 수는 `V19/Events/terminated_count`, 자세 종료 수는 `bad_orientation_count`를 본다.
- `V19/PPO/*`는 실제 optimizer 스텝의 첫 값·최소·최대·마지막 LR 및 상태별 KL과 탐색 표준편차다. 상태별 KL은 진단용이다. 학습률은 기존 PPO가 전체 미니배치의 평균 KL로 조절한다.
- `scripts/evaluate_stop_recovery.py --deceleration-noise sampled`는 V19 체크포인트의 감속 배율을 사용한다. 이동 후 감속에만 노이즈를 적용하고 다른 상태에서는 평균 행동을 쓴다. `legacy_sampled`는 고정 0.5/1.0 배율을 사용한다.
