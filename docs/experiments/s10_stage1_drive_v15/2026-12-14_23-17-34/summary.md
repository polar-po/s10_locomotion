# s10_stage1_drive_v15 / 2026-12-14_23-17-34

- Task: `Research-S10-Stage1V15-Drive`
- 상태: **completed** (expected iteration and checkpoint observed)
- seed: 42; 최종 iteration: 4999 (0부터 시작)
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
| `Train/mean_reward` | 4999 | 96.9925 | 101.934 | 500 |
| `Train/mean_episode_length` | 4999 | 1000 | 1000 | 500 |
| `Metrics/base_velocity/forward_tracking_pass` | 4984 | 0.61805 | 0.603406 | 23 |
| `Metrics/base_velocity/backward_tracking_pass` | 4986 | 0.740385 | 0.609108 | 23 |
| `Metrics/base_velocity/turn_tracking_pass` | 4986 | 0.298735 | 0.28386 | 26 |
| `Metrics/base_velocity/combined_tracking_pass` | 4986 | 0.2707 | 0.293808 | 31 |
| `Metrics/base_velocity/standing_pass` | 4986 | 0.00251229 | 0.00302775 | 36 |
| `Metrics/base_velocity/walking_pass` | 4986 | 0 | 0 | 36 |
| `Metrics/base_velocity/standing_contacts` | 4986 | 0.999356 | 0.999319 | 36 |
| `Metrics/base_velocity/error_vel_xy` | 4986 | 0.0268901 | 0.0274538 | 36 |
| `Metrics/base_velocity/error_vel_yaw` | 4986 | 0.0660778 | 0.0591677 | 36 |
| `Episode_Termination/time_out` | 4986 | 1 | 1 | 36 |
| `Metrics/base_velocity/posture_stop_geometry_x_error_m` | 4986 | 0.0145634 | 0.0136092 | 36 |
| `Metrics/base_velocity/posture_stop_geometry_y_error_m` | 4986 | 0.0045482 | 0.00619809 | 36 |
| `Metrics/base_velocity/posture_stop_stance_length_m` | 4986 | 0.484522 | 0.482314 | 36 |
| `Metrics/base_velocity/posture_stop_front_width_m` | 4986 | 0.361162 | 0.368972 | 36 |
| `Metrics/base_velocity/posture_stop_rear_width_m` | 4986 | 0.3669 | 0.361119 | 36 |
| `Metrics/base_velocity/posture_stop_geometry_pass` | 4986 | 0.982797 | 0.914728 | 36 |
| `Metrics/base_velocity/posture_stop_posture_pass` | 4986 | 1 | 1 | 36 |
| `Metrics/base_velocity/posture_stop_wheel_pass` | 4986 | 0.00326296 | 0.00526587 | 36 |
| `Metrics/base_velocity/posture_move_geometry_x_error_m` | 4986 | 0.0237877 | 0.0193244 | 35 |
| `Metrics/base_velocity/posture_move_stance_length_m` | 4986 | 0.500413 | 0.491038 | 35 |

## 최종 커리큘럼

단계는 허용 명령·지형 범위의 기록이며 실제 속도나 지형 주파 보장이 아닙니다.

| 항목 | 마지막 값 | 기록 iter |
|---|---:|---:|
| `Curriculum/forward_speed/backward/rough/mastered_stage` | 1 | 4986 |
| `Curriculum/forward_speed/backward/rough/unlocked_stage` | 3 | 4986 |
| `Curriculum/forward_speed/backward/rough_terrain_stage` | 2 | 4986 |
| `Curriculum/forward_speed/backward/slope/mastered_stage` | 1 | 4986 |
| `Curriculum/forward_speed/backward/slope/unlocked_stage` | 3 | 4986 |
| `Curriculum/forward_speed/backward/slope_inv/mastered_stage` | 1 | 4986 |
| `Curriculum/forward_speed/backward/slope_inv/unlocked_stage` | 3 | 4986 |
| `Curriculum/forward_speed/backward/slope_inv_terrain_stage` | 2 | 4986 |
| `Curriculum/forward_speed/backward/slope_terrain_stage` | 2 | 4986 |
| `Curriculum/forward_speed/backward/speed_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward/terrain_stage` | 2 | 4986 |
| `Curriculum/forward_speed/backward/transition_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_left/rough/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/backward_left/rough/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/backward_left/rough_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_left/slope/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/backward_left/slope/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/backward_left/slope_inv/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/backward_left/slope_inv/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/backward_left/slope_inv_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_left/slope_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_left/speed_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_left/terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_left/transition_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_right/rough/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/backward_right/rough/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/backward_right/rough_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_right/slope/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/backward_right/slope/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/backward_right/slope_inv/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/backward_right/slope_inv/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/backward_right/slope_inv_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_right/slope_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_right/speed_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_right/terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/backward_right/transition_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward/rough/mastered_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward/rough/unlocked_stage` | 2 | 4986 |
| `Curriculum/forward_speed/forward/rough_terrain_stage` | 1 | 4986 |
| `Curriculum/forward_speed/forward/slope/mastered_stage` | 1 | 4986 |
| `Curriculum/forward_speed/forward/slope/unlocked_stage` | 3 | 4986 |
| `Curriculum/forward_speed/forward/slope_inv/mastered_stage` | 1 | 4986 |
| `Curriculum/forward_speed/forward/slope_inv/unlocked_stage` | 3 | 4986 |
| `Curriculum/forward_speed/forward/slope_inv_terrain_stage` | 2 | 4986 |
| `Curriculum/forward_speed/forward/slope_terrain_stage` | 2 | 4986 |
| `Curriculum/forward_speed/forward/speed_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward/terrain_stage` | 2 | 4986 |
| `Curriculum/forward_speed/forward/transition_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_left/rough/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/forward_left/rough/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/forward_left/rough_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_left/slope/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/forward_left/slope/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/forward_left/slope_inv/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/forward_left/slope_inv/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/forward_left/slope_inv_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_left/slope_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_left/speed_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_left/terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_left/transition_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_right/rough/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/forward_right/rough/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/forward_right/rough_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_right/slope/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/forward_right/slope/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/forward_right/slope_inv/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/forward_right/slope_inv/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/forward_right/slope_inv_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_right/slope_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_right/speed_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_right/terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/forward_right/transition_stage` | 0 | 4986 |
| `Curriculum/forward_speed/left_turn/rough/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/left_turn/rough/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/left_turn/rough_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/left_turn/slope/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/left_turn/slope/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/left_turn/slope_inv/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/left_turn/slope_inv/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/left_turn/slope_inv_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/left_turn/slope_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/left_turn/speed_stage` | 0 | 4986 |
| `Curriculum/forward_speed/left_turn/terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/left_turn/transition_stage` | 0 | 4986 |
| `Curriculum/forward_speed/right_turn/rough/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/right_turn/rough/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/right_turn/rough_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/right_turn/slope/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/right_turn/slope/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/right_turn/slope_inv/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/right_turn/slope_inv/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/right_turn/slope_inv_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/right_turn/slope_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/right_turn/speed_stage` | 0 | 4986 |
| `Curriculum/forward_speed/right_turn/terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/right_turn/transition_stage` | 0 | 4986 |
| `Curriculum/forward_speed/stop/rough/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/stop/rough/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/stop/rough_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/stop/slope/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/stop/slope/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/stop/slope_inv/mastered_stage` | -1 | 4986 |
| `Curriculum/forward_speed/stop/slope_inv/unlocked_stage` | 1 | 4986 |
| `Curriculum/forward_speed/stop/slope_inv_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/stop/slope_terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/stop/speed_stage` | 0 | 4986 |
| `Curriculum/forward_speed/stop/terrain_stage` | 0 | 4986 |
| `Curriculum/forward_speed/stop/transition_stage` | 0 | 4986 |

## 과정에서 확인할 점

- `Metrics/base_velocity/forward_tracking_pass`의 최고 구간 평균: 4850~4899회 0.6597. 표본 분포가 다른 학습 중 통계이므로 최적 체크포인트 판정은 아닙니다.
- `Metrics/base_velocity/backward_tracking_pass`의 최고 구간 평균: 4950~4999회 0.6790. 표본 분포가 다른 학습 중 통계이므로 최적 체크포인트 판정은 아닙니다.
- 정지 성공률의 마지막 구간 평균: 0.00302775. 접촉률과 별도로 확인해야 합니다.

## 설정·출처·미검증 범위

- 실제 실행 설정: [env.yaml](env.yaml), [agent.yaml](agent.yaml)
- 전체 최종 지표: [final_metrics.json](final_metrics.json)
- 50회 구간별 추이: [learning_curve.csv](learning_curve.csv)
- 실행·소스 출처 및 집계 방법: [metadata.json](metadata.json)
- 소스 변경 내용은 기록된 commit·dirty 상태와 해당 버전 설계 문서를 확인하세요.
- 학습 시점 소스 출처가 없으면 미기록으로 남깁니다. 보고서 생성 시점의 commit으로 대체하지 않습니다.
- 고정 평가: 미실행/이 보고서에 미첨부. 수동 재생: 이 보고서에 미첨부.

![학습 추이](learning_curve.png)
