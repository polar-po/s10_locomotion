# s10_stage1_drive_v14 / 2026-12-14_02-14-08

- Task: `Research-S10-Stage1V14-Drive`
- 상태: **completed** (expected iteration and checkpoint observed)
- seed: 42; 최종 iteration: 6999 (0부터 시작)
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
| `Train/mean_reward` | 6999 | 162.322 | 158.744 | 500 |
| `Train/mean_episode_length` | 6999 | 990.71 | 980.509 | 500 |
| `Metrics/base_velocity/forward_tracking_pass` | 6997 | 0.785507 | 0.681765 | 208 |
| `Metrics/base_velocity/backward_tracking_pass` | 6997 | 0.89548 | 0.708881 | 210 |
| `Metrics/base_velocity/turn_tracking_pass` | 6999 | 0.0021645 | 0.00161123 | 205 |
| `Metrics/base_velocity/combined_tracking_pass` | 6999 | 0 | 0.00259257 | 283 |
| `Metrics/base_velocity/standing_pass` | 6999 | 0.00863597 | 0.0239027 | 359 |
| `Metrics/base_velocity/walking_pass` | 6999 | 0 | 0 | 359 |
| `Metrics/base_velocity/standing_contacts` | 6999 | 1 | 0.993774 | 359 |
| `Metrics/base_velocity/error_vel_xy` | 6999 | 0.0122263 | 0.024685 | 359 |
| `Metrics/base_velocity/error_vel_yaw` | 6999 | 0.0863658 | 0.124171 | 359 |
| `Episode_Termination/time_out` | 6999 | 0.999512 | 0.998485 | 359 |
| `Metrics/base_velocity/posture_stop_geometry_x_error_m` | 6999 | 0.015076 | 0.0198322 | 358 |
| `Metrics/base_velocity/posture_stop_geometry_y_error_m` | 6999 | 0.0346074 | 0.0327827 | 358 |
| `Metrics/base_velocity/posture_stop_stance_length_m` | 6999 | 0.45077 | 0.437915 | 358 |
| `Metrics/base_velocity/posture_stop_front_width_m` | 6999 | 0.290178 | 0.294591 | 358 |
| `Metrics/base_velocity/posture_stop_rear_width_m` | 6999 | 0.335888 | 0.338971 | 358 |
| `Metrics/base_velocity/posture_stop_geometry_pass` | 6999 | 0.368045 | 0.174469 | 358 |
| `Metrics/base_velocity/posture_stop_posture_pass` | 6999 | 0.998022 | 0.834494 | 358 |
| `Metrics/base_velocity/posture_stop_wheel_pass` | 6999 | 0.0136352 | 0.0332247 | 358 |
| `Metrics/base_velocity/posture_move_geometry_x_error_m` | 6999 | 0.0248969 | 0.0289891 | 347 |
| `Metrics/base_velocity/posture_move_stance_length_m` | 6999 | 0.424878 | 0.43318 | 347 |

## 최종 커리큘럼

단계는 허용 명령·지형 범위의 기록이며 실제 속도나 지형 주파 보장이 아닙니다.

| 항목 | 마지막 값 | 기록 iter |
|---|---:|---:|
| `Curriculum/forward_speed/backward/rough_terrain_stage` | 1 | 6999 |
| `Curriculum/forward_speed/backward/slope_inv_terrain_stage` | 3 | 6999 |
| `Curriculum/forward_speed/backward/slope_terrain_stage` | 3 | 6999 |
| `Curriculum/forward_speed/backward/speed_stage` | 5 | 6999 |
| `Curriculum/forward_speed/backward/terrain_stage` | 3 | 6999 |
| `Curriculum/forward_speed/backward/transition_stage` | 4 | 6999 |
| `Curriculum/forward_speed/backward_left/rough_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/backward_left/slope_inv_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/backward_left/slope_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/backward_left/speed_stage` | 0 | 6999 |
| `Curriculum/forward_speed/backward_left/terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/backward_left/transition_stage` | 0 | 6999 |
| `Curriculum/forward_speed/backward_right/rough_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/backward_right/slope_inv_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/backward_right/slope_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/backward_right/speed_stage` | 0 | 6999 |
| `Curriculum/forward_speed/backward_right/terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/backward_right/transition_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward/rough_terrain_stage` | 1 | 6999 |
| `Curriculum/forward_speed/forward/slope_inv_terrain_stage` | 3 | 6999 |
| `Curriculum/forward_speed/forward/slope_terrain_stage` | 3 | 6999 |
| `Curriculum/forward_speed/forward/speed_stage` | 5 | 6999 |
| `Curriculum/forward_speed/forward/terrain_stage` | 3 | 6999 |
| `Curriculum/forward_speed/forward/transition_stage` | 4 | 6999 |
| `Curriculum/forward_speed/forward_left/rough_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward_left/slope_inv_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward_left/slope_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward_left/speed_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward_left/terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward_left/transition_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward_right/rough_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward_right/slope_inv_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward_right/slope_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward_right/speed_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward_right/terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/forward_right/transition_stage` | 0 | 6999 |
| `Curriculum/forward_speed/left_turn/rough_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/left_turn/slope_inv_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/left_turn/slope_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/left_turn/speed_stage` | 0 | 6999 |
| `Curriculum/forward_speed/left_turn/terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/left_turn/transition_stage` | 0 | 6999 |
| `Curriculum/forward_speed/right_turn/rough_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/right_turn/slope_inv_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/right_turn/slope_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/right_turn/speed_stage` | 0 | 6999 |
| `Curriculum/forward_speed/right_turn/terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/right_turn/transition_stage` | 0 | 6999 |
| `Curriculum/forward_speed/stop/rough_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/stop/slope_inv_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/stop/slope_terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/stop/speed_stage` | 0 | 6999 |
| `Curriculum/forward_speed/stop/terrain_stage` | 0 | 6999 |
| `Curriculum/forward_speed/stop/transition_stage` | 0 | 6999 |

## 과정에서 확인할 점

- `Metrics/base_velocity/forward_tracking_pass`의 최고 구간 평균: 4800~4849회 0.7892. 표본 분포가 다른 학습 중 통계이므로 최적 체크포인트 판정은 아닙니다.
- `Metrics/base_velocity/backward_tracking_pass`의 최고 구간 평균: 4550~4599회 0.8000. 표본 분포가 다른 학습 중 통계이므로 최적 체크포인트 판정은 아닙니다.
- 정지 성공률의 마지막 구간 평균: 0.0239027. 접촉률과 별도로 확인해야 합니다.

## 설정·출처·미검증 범위

- 실제 실행 설정: [env.yaml](env.yaml), [agent.yaml](agent.yaml)
- 전체 최종 지표: [final_metrics.json](final_metrics.json)
- 50회 구간별 추이: [learning_curve.csv](learning_curve.csv)
- 실행·소스 출처 및 집계 방법: [metadata.json](metadata.json)
- 소스 변경 내용은 기록된 commit·dirty 상태와 해당 버전 설계 문서를 확인하세요.
- 학습 시점 소스 출처가 없으면 미기록으로 남깁니다. 보고서 생성 시점의 commit으로 대체하지 않습니다.
- 고정 평가: 미실행/이 보고서에 미첨부. 수동 재생: 이 보고서에 미첨부.

![학습 추이](learning_curve.png)
