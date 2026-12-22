# s10_stage1_drive_v19 / 2026-12-19_13-00-04_coverage

- Task: `Research-S10-Stage1V19-Drive`
- 상태: **completed** (expected iteration and checkpoint observed)
- seed: 42; 최종 iteration: 199 (0부터 시작)
- 범위: 학습 로그 요약. 고정 조건 평가와 수동 재생 관찰은 이 보고서에서 수행하지 않았습니다.
- 원본 TensorBoard·체크포인트·조작 CSV·영상은 포함하지 않습니다.

## 집계 기준

최종 값에는 실제 기록 iteration을 함께 표시합니다. 마지막 500회 평균은 해당 구간에 기록된 scalar의
산술평균이며 에피소드 수 가중 평균이 아닙니다. 누락은 0으로 채우지 않습니다.
추종 통과율은 정밀 추종 능력이고, 보행 품질 지표만으로 이동 추종 성공을 판정하지 않습니다.
`Episode_Reward/*`는 가중 누적 보상을 최대 에피소드 시간으로 나눈 값입니다.
`Train/mean_reward`는 최근 종료 에피소드의 누적 보상 통계입니다.

## 주요 결과

| 지표 | 최종 기록 iter | 최종 값 | 마지막 500회 평균 | 표본 수 |
|---|---:|---:|---:|---:|
| `Train/mean_reward` | 199 | 53.7019 | 17.8448 | 180 |
| `Train/mean_episode_length` | 199 | 920.77 | 830.188 | 180 |
| `Metrics/base_velocity/error_vel_xy` | 199 | 0.23834 | 0.397156 | 200 |
| `Metrics/base_velocity/error_vel_yaw` | 199 | 0.534129 | 0.596857 | 200 |
| `Episode_Termination/time_out` | 199 | 0.946777 | 0.687243 | 200 |
| `Metrics/base_velocity/Overview/Tracking/vx_rmse_mps` | 199 | 0.250987 | 0.494658 | 112 |
| `Metrics/base_velocity/Overview/Tracking/yaw_rmse_radps` | 199 | 0.853878 | 0.811785 | 112 |
| `Metrics/base_velocity/Overview/Stop/holding_speed_mps` | 197 | 0.177993 | 0.129974 | 31 |
| `Metrics/base_velocity/Overview/Stop/segment_final_displacement_m` | 199 | 0.481827 | 0.465636 | 91 |
| `Metrics/base_velocity/Overview/Transition/recovery_per_stop_minute` | 199 | 0 | 1.2515 | 93 |
| `Metrics/base_velocity/Overview/Posture/tilt_peak_deg` | 199 | 14.4476 | 44.0739 | 112 |

## 최종 커리큘럼

단계는 허용 명령·지형 범위의 기록이며 실제 속도나 지형 주파 보장이 아닙니다.

| 항목 | 마지막 값 | 기록 iter |
|---|---:|---:|

## 과정에서 확인할 점


## 500회 단위 정지·회전 추이

시간·횟수는 구간 내 합계다. RMS와 접촉률은 해당 지표의 표본 수를 사용한다.

| iter | 정지 s | Holding s | Holding 진입 | Recovery 진입 / 복귀 | Holding 속도 RMS m/s | 회전 yaw RMS rad/s | 회전 네 바퀴 접촉 % |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0–199 | 7,436.5 | 5.6 | 112 | 112 / 0 | 0.162 | 0.940 | 0.7 |

| iter | 진입 차단 다리 / gyro XY / yaw % | Recovery 원인 gyro / 각변위 / 기울기 | 정지 순변위 m | 회전 최소 위쪽 하중 N |
|---|---:|---:|---:|---:|
| 0–199 | 100.0 / 99.7 / 94.8 | 112 / 0 / 0 | 0.473 | 0.4 |

| iter | 준비 선택 / 진입 / 시간 초과 | 자연 진입 초기 / 이동 뒤 | 외란 약 / 강 | 외란 후 Recovery 약 / 강 | Holding / Recovery 중 재출발 |
|---|---:|---:|---:|---:|---:|
| 0–199 | 112 / 112 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 112 |

### 정지 이력·지형별 전체 경험량

| 조건 | 정지 s | Holding s | Recovery s |
|---|---:|---:|---:|
| `Origin/Backward` | 1,938.1 | 0.0 | 0.0 |
| `Origin/CombinedLeft` | 534.2 | 0.0 | 0.0 |
| `Origin/CombinedRight` | 554.9 | 0.0 | 0.0 |
| `Origin/Forward` | 1,777.9 | 0.0 | 0.0 |
| `Origin/InitialNatural` | 725.6 | 0.0 | 0.0 |
| `Origin/InitialPrepared` | 803.7 | 5.6 | 798.1 |
| `Origin/YawLeft` | 556.1 | 0.0 | 0.0 |
| `Origin/YawRight` | 546.1 | 0.0 | 0.0 |
| `Terrain/flat` | 3,052.4 | 2.4 | 323.4 |
| `Terrain/low_rough` | 2,195.5 | 1.4 | 217.2 |
| `Terrain/slope` | 1,091.1 | 0.8 | 107.5 |
| `Terrain/slope_inv` | 1,097.5 | 1.0 | 149.9 |

## 설정·출처·미검증 범위

- 실제 실행 설정: [env.yaml](env.yaml), [agent.yaml](agent.yaml)
- 전체 최종 지표: [final_metrics.json](final_metrics.json)
- 50회 구간별 추이: [learning_curve.csv](learning_curve.csv)
- 실행·소스 출처 및 집계 방법: [metadata.json](metadata.json)
- 소스 변경 내용은 기록된 commit·dirty 상태와 해당 버전 설계 문서를 확인하세요.
- 학습 시점 소스 출처가 없으면 미기록으로 남깁니다. 보고서 생성 시점의 commit으로 대체하지 않습니다.
- 고정 평가: 미실행/이 보고서에 미첨부. 수동 재생: 이 보고서에 미첨부.

![학습 추이](learning_curve.png)
