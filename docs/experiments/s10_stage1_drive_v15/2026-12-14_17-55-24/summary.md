# s10_stage1_drive_v15 / 2026-12-14_17-55-24

- Task: `Research-S10-Stage1V15-Drive`
- 상태: **interrupted** (completion not verified)
- seed: 42; 최종 iteration: 2488 (0부터 시작)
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
| `Train/mean_reward` | 2488 | 88.253 | 87.1314 | 500 |
| `Train/mean_episode_length` | 2488 | 1000 | 997.903 | 500 |
| `Metrics/base_velocity/forward_tracking_pass` | 2486 | 0.561947 | 0.519676 | 40 |
| `Metrics/base_velocity/backward_tracking_pass` | 2475 | 0.47094 | 0.457371 | 50 |
| `Metrics/base_velocity/turn_tracking_pass` | 2477 | 0.194489 | 0.186579 | 71 |
| `Metrics/base_velocity/combined_tracking_pass` | 2488 | 0.210993 | 0.21165 | 115 |
| `Metrics/base_velocity/standing_pass` | 2488 | 0 | 0.000955097 | 210 |
| `Metrics/base_velocity/walking_pass` | 2488 | 0 | 0 | 210 |
| `Metrics/base_velocity/standing_contacts` | 2488 | 0.994748 | 0.988435 | 210 |
| `Metrics/base_velocity/error_vel_xy` | 2488 | 0.0316807 | 0.0345433 | 210 |
| `Metrics/base_velocity/error_vel_yaw` | 2488 | 0.0829714 | 0.0746055 | 210 |
| `Episode_Termination/time_out` | 2488 | 1 | 0.99978 | 210 |
| `Metrics/base_velocity/posture_stop_geometry_x_error_m` | 2488 | 0.0165263 | 0.0198858 | 209 |
| `Metrics/base_velocity/posture_stop_geometry_y_error_m` | 2488 | 0.00799947 | 0.0128703 | 209 |
| `Metrics/base_velocity/posture_stop_stance_length_m` | 2488 | 0.422945 | 0.419956 | 209 |
| `Metrics/base_velocity/posture_stop_front_width_m` | 2488 | 0.341644 | 0.351326 | 209 |
| `Metrics/base_velocity/posture_stop_rear_width_m` | 2488 | 0.351129 | 0.348351 | 209 |
| `Metrics/base_velocity/posture_stop_geometry_pass` | 2488 | 0.894958 | 0.435135 | 209 |
| `Metrics/base_velocity/posture_stop_posture_pass` | 2488 | 1 | 0.996479 | 209 |
| `Metrics/base_velocity/posture_stop_wheel_pass` | 2488 | 0 | 0.00309289 | 209 |
| `Metrics/base_velocity/posture_move_geometry_x_error_m` | 2488 | 0.0236626 | 0.0267702 | 192 |
| `Metrics/base_velocity/posture_move_stance_length_m` | 2488 | 0.417061 | 0.422929 | 192 |

## 최종 커리큘럼

단계는 허용 명령·지형 범위의 기록이며 실제 속도나 지형 주파 보장이 아닙니다.

| 항목 | 마지막 값 | 기록 iter |
|---|---:|---:|
| `Curriculum/forward_speed/backward/rough/mastered_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward/rough/unlocked_stage` | 2 | 2488 |
| `Curriculum/forward_speed/backward/rough_terrain_stage` | 1 | 2488 |
| `Curriculum/forward_speed/backward/slope/mastered_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward/slope/unlocked_stage` | 2 | 2488 |
| `Curriculum/forward_speed/backward/slope_inv/mastered_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward/slope_inv/unlocked_stage` | 2 | 2488 |
| `Curriculum/forward_speed/backward/slope_inv_terrain_stage` | 1 | 2488 |
| `Curriculum/forward_speed/backward/slope_terrain_stage` | 1 | 2488 |
| `Curriculum/forward_speed/backward/speed_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward/terrain_stage` | 1 | 2488 |
| `Curriculum/forward_speed/backward/transition_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_left/rough/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/backward_left/rough/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/backward_left/rough_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_left/slope/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/backward_left/slope/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/backward_left/slope_inv/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/backward_left/slope_inv/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/backward_left/slope_inv_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_left/slope_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_left/speed_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_left/terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_left/transition_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_right/rough/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/backward_right/rough/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/backward_right/rough_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_right/slope/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/backward_right/slope/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/backward_right/slope_inv/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/backward_right/slope_inv/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/backward_right/slope_inv_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_right/slope_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_right/speed_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_right/terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/backward_right/transition_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward/rough/mastered_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward/rough/unlocked_stage` | 2 | 2488 |
| `Curriculum/forward_speed/forward/rough_terrain_stage` | 1 | 2488 |
| `Curriculum/forward_speed/forward/slope/mastered_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward/slope/unlocked_stage` | 2 | 2488 |
| `Curriculum/forward_speed/forward/slope_inv/mastered_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward/slope_inv/unlocked_stage` | 2 | 2488 |
| `Curriculum/forward_speed/forward/slope_inv_terrain_stage` | 1 | 2488 |
| `Curriculum/forward_speed/forward/slope_terrain_stage` | 1 | 2488 |
| `Curriculum/forward_speed/forward/speed_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward/terrain_stage` | 1 | 2488 |
| `Curriculum/forward_speed/forward/transition_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_left/rough/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/forward_left/rough/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/forward_left/rough_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_left/slope/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/forward_left/slope/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/forward_left/slope_inv/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/forward_left/slope_inv/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/forward_left/slope_inv_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_left/slope_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_left/speed_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_left/terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_left/transition_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_right/rough/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/forward_right/rough/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/forward_right/rough_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_right/slope/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/forward_right/slope/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/forward_right/slope_inv/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/forward_right/slope_inv/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/forward_right/slope_inv_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_right/slope_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_right/speed_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_right/terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/forward_right/transition_stage` | 0 | 2488 |
| `Curriculum/forward_speed/left_turn/rough/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/left_turn/rough/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/left_turn/rough_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/left_turn/slope/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/left_turn/slope/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/left_turn/slope_inv/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/left_turn/slope_inv/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/left_turn/slope_inv_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/left_turn/slope_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/left_turn/speed_stage` | 0 | 2488 |
| `Curriculum/forward_speed/left_turn/terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/left_turn/transition_stage` | 0 | 2488 |
| `Curriculum/forward_speed/right_turn/rough/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/right_turn/rough/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/right_turn/rough_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/right_turn/slope/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/right_turn/slope/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/right_turn/slope_inv/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/right_turn/slope_inv/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/right_turn/slope_inv_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/right_turn/slope_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/right_turn/speed_stage` | 0 | 2488 |
| `Curriculum/forward_speed/right_turn/terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/right_turn/transition_stage` | 0 | 2488 |
| `Curriculum/forward_speed/stop/rough/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/stop/rough/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/stop/rough_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/stop/slope/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/stop/slope/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/stop/slope_inv/mastered_stage` | -1 | 2488 |
| `Curriculum/forward_speed/stop/slope_inv/unlocked_stage` | 1 | 2488 |
| `Curriculum/forward_speed/stop/slope_inv_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/stop/slope_terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/stop/speed_stage` | 0 | 2488 |
| `Curriculum/forward_speed/stop/terrain_stage` | 0 | 2488 |
| `Curriculum/forward_speed/stop/transition_stage` | 0 | 2488 |

## 과정에서 확인할 점

- `Metrics/base_velocity/forward_tracking_pass`의 최고 구간 평균: 2450~2488회 0.5548. 표본 분포가 다른 학습 중 통계이므로 최적 체크포인트 판정은 아닙니다.
- `Metrics/base_velocity/backward_tracking_pass`의 최고 구간 평균: 2000~2049회 0.5140. 표본 분포가 다른 학습 중 통계이므로 최적 체크포인트 판정은 아닙니다.
- 정지 성공률의 마지막 구간 평균: 0.000955097. 접촉률과 별도로 확인해야 합니다.

## 설정·출처·미검증 범위

- 실제 실행 설정: [env.yaml](env.yaml), [agent.yaml](agent.yaml)
- 전체 최종 지표: [final_metrics.json](final_metrics.json)
- 50회 구간별 추이: [learning_curve.csv](learning_curve.csv)
- 실행·소스 출처 및 집계 방법: [metadata.json](metadata.json)
- 소스 변경 내용은 기록된 commit·dirty 상태와 해당 버전 설계 문서를 확인하세요.
- 학습 시점 소스 출처가 없으면 미기록으로 남깁니다. 보고서 생성 시점의 commit으로 대체하지 않습니다.
- 고정 평가: 미실행/이 보고서에 미첨부. 수동 재생: 이 보고서에 미첨부.

![학습 추이](learning_curve.png)
