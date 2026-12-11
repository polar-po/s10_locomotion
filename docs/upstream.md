# 원본 및 이식 기록

이 문서는 고정 Deep 원본과 초기 이식의 출처 기록이며, 정리한 0단계 Task의 실행 지시서는 아닙니다. 현재 v5/v6/v7 실험과 실행 명령은 README와 각 stage1 설계 문서를 따릅니다.

## 고정한 원본

- Deep 학습 코드: [rl_training](https://github.com/DeepRoboticsLab/rl_training/tree/b34435f8f6d56d2e1753169d031eae6b10b900fc), commit `b34435f8f6d56d2e1753169d031eae6b10b900fc`.
- 로봇 모델: [deep_robotics_model](https://github.com/DeepRoboticsLab/deep_robotics_model/tree/119a332c544fe7cedc48d83754bbc20d8cddcf40), commit `119a332c544fe7cedc48d83754bbc20d8cddcf40`.
- 원본 Task: `Rough-Deeprobotics-S10-v0`. 원본 README 기준 환경은 Isaac Lab 2.3.2 / Isaac Sim 5.1.0 / Python 3.11 / RSL-RL 5.0.1.
- 공용 이식 대상: Isaac Lab commit `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`, Newton / MuJoCo Warp, Python 3.12, RSL-RL 5.5.1.

파일별 경로·원본 SHA-256은 [source_map.json](source_map.json)에 기록했습니다. 모델 파일의 경로·해시·크기는 [model_manifest.json](../src/s10_locomotion/assets/model_manifest.json)에 있습니다. 학습 소스의 실행 import는 upstream checkout에 의존하지 않습니다.

## 그대로 유지한 학습 내용

| 항목 | Deep 기준 |
|---|---|
| 시간 | 물리 dt 0.005초, action decimation 4, episode 20초, 기본 4096 환경 |
| 행동 | 다리 위치 12개 + 바퀴 속도 4개, FL→FR→HL→HR 순서 |
| 행동 scale | hipx 0.125, hipy/knee 0.25, wheel 5.0, 기본 자세 offset |
| 행동 clip | runner 입력 ±100 및 관절 action term의 처리값 ±100 |
| Actor | 각속도·중력·속도 명령·상대 관절 위치·관절 속도·직전 행동, 57차원 구성 |
| Critic | Actor 항목 + 선속도 + 187개 높이 ray, 247차원 구성 |
| 관측 처리 | Actor 노이즈와 term scale/clip 유지, Critic 노이즈 없음, 관측 running normalization 없음 |
| 초기 자세 | base z=0.8, 좌/우 hipx ±0.1, 앞/뒤 hipy ∓0.35, knee ±0.65 |
| 다리 actuator | effort 50 Nm, 모델 velocity 25.76 rad/s, solver velocity 1e7, Kp=80, Kd=2, delay 0~5 step |
| 바퀴 actuator | effort 14 Nm, 모델 velocity 65.5 rad/s, solver velocity 1e7, Kp=0, Kd=0.8, delay 0~3 step, armature 0.0005 |
| motor randomization | strength 0.8~1.1, PD 배율 0.7~1.1, t_n_vel 0.2~0.5, 다리 bias ±0.1, 바퀴 bias는 원본 클래스 기본 ±0.04 |
| PPO | 24 step, MLP [512,256,128] ELU, Gaussian std=1.0/log, entropy 0.003, lr 0.001, adaptive KL, 50000 iteration, save 100 |

위 차원은 설정상 구성이며 실제 환경 manager에서의 shape 확인은 사용자 실행 검증에 남아 있습니다. `joint_pos_rel_without_wheel`은 바퀴 위치 열을 삭제하지 않고 0으로 마스킹하는 원본 구현을 유지합니다.

S10의 보상 가중치·수식·종료 조건·속도 명령 분포·gait/terrain curriculum을 유지했습니다. 원본은 순수 Driving 또는 trot 전용 정책으로 나뉘어 있지 않으며, 회전 gait 보상 등 원본 특성이 남아 있습니다. 단계 1의 목표를 이 Task의 검증 완료와 동일시하지 않습니다.

원본 Rough 지형의 계단·상자·요철·경사 설정을 유지했습니다. 2.3.2의 rough 설정과 velocity command 기반 클래스를 프로젝트에 포함해, 신버전 기본값 및 command metric 계산 변경이 암묵적으로 들어오지 않도록 했습니다. 지형 생성 함수와 공통 MDP 구현 자체는 설치된 3.0 소스를 사용하므로 전체 2.3.2 실행 결과를 복제한 것은 아닙니다.

## 호환성 변경

| 위치 | 변경과 이유 |
|---|---|
| 패키지 import·Task | `rl_training`을 `s10_locomotion`으로 재배치. 3.0의 `isaaclab_tasks.core.velocity` 경로와 공식 CLI/entry point 사용 |
| `velocity_env_cfg.py` | `sim.physx` 필드 대신 공식 `RoughPhysicsCfg`, Newton native actuator 끄기. 노이즈 이름 `UniformNoiseCfg` 사용(기본 add) |
| `s10_cfg.py` | Deep S10 블록만 추출, 3.0 PhysX/Newton schema config로 표현, 미리 변환한 프로젝트 USD 참조. 프레임워크 부모의 asset 목록에 추가하지 않음 |
| `RandomPDActuator` | `effort_limit`→`actuator_effort_limit`, `velocity_limit`→`actuator_velocity_limit`, reset의 None/slice/tensor 선택 처리 |
| `mdp/*.py` | asset/sensor의 `ProxyArray`에서 `.torch`로 명시적 접근. quaternion 함수를 포함한 수식은 유지 |
| `mdp/rewards.py` | `RotationGaitSymmetry.reset`이 전체/부분 slice·None·tensor를 처리하도록 변경. 선택된 환경의 접촉 이력만 초기화하며 보상 수식·공유 버퍼 포인터는 유지 |
| `mdp/events.py` | 제거된 `root_physx_view` 접근을 공통 `set_inertias_index` 등으로 교체. 각 관성 대각 성분의 독립 샘플링 및 초기 관성 기준을 유지 |
| `mdp/commands.py` | knee ID를 torch index로 변환, None·slice reset 시 tensor ID 생성. 기반 command의 원본 metric 계산 유지 |
| `rough_env_cfg.py` | 3.0 `replace()` 사용. 새 importer의 `/Robot/Geometry/base_link` 계층과 재귀 링크 경로에 센서 연결 |
| PPO config | dict actor/critic을 3.0 typed model config로 표현. 5.5.1 공식 distribution migration 사용. 폐기된 `policy=None`, `empirical_normalization` override 제거, 모델별 normalization=False 유지 |
| 모델 준비 | 오프라인 URDF→USD 변환, flatten, 원통→캡슐 후처리 및 manifest 기록 |

`use_newton_actuators=False`는 필수입니다. 공용 `schemas_actuators.py`의 native actuator 검증은 지원되는 built-in 클래스만 허용하며 Deep custom RandomPDActuator를 자동으로 같은 모델로 변환하지 않습니다. 프로젝트의 지연·bias·강도 랜덤화·토크-속도 곡선을 Lab 측에서 계산하도록 유지합니다.

## 모델 변환 근거

원본은 제공된 S10 USD가 아니라 `S10/urdf/S10.urdf`를 `merge_fixed_joints=False`, `replace_cylinders_with_capsules=True`로 가져옵니다. 따라서 동일 URDF·메시를 모델 원본으로 고정했습니다.

신버전 `UrdfConverterCfg.replace_cylinders_with_capsules`는 지원하지 않는 옵션입니다. 무시하도록 두지 않고 변환 후 충돌 Cylinder를 Capsule로 교체합니다. 치수는 [구형 importer 소스](https://github.com/isaac-sim/urdf-importer-extension/blob/9908f0341ee4c375a94d594c4eeb318dea3f4cf2/source/extensions/isaacsim.asset.importer.urdf/plugins/import/UrdfImporter.cpp)의 `addCapsule`을 따라 `height=URDF length`, `radius=URDF radius`로 유지합니다. capsule의 양 끝을 포함하는 extent도 갱신합니다.

오프라인 변환에서 확인한 구성은 질량이 있는 링크 17개, 가동 관절 16개, 충돌 형상 27개(캡슐 18개)입니다. IMU·라이다용 질량 없는 고정 프레임은 가동 관절 수에 포함하지 않습니다. 생성 USD는 외부 asset 의존성이 없는 하나의 flatten된 stage입니다.

## 물리 차이와 남은 확인

1. **마찰 랜덤화가 원본과 같지 않습니다.** 현재 Newton backend의 `randomize_rigid_body_material`은 마찰 계수 하나를 사용합니다. 소스에서 `dynamic_friction_range`, `num_buckets`, `make_consistent`를 무시한다고 명시합니다. 원본의 정지 마찰 0.3~1.0, 동마찰 0.3~0.8, 1024 bucket 설정은 보존했지만 현재 backend에서는 정지 마찰 범위만 하나의 마찰 계수로 사용됩니다. 별도 물리 모델 변경이나 파라미터 재설정은 이번에 하지 않았습니다.
2. PhysX의 solver iteration 4/1을 MuJoCo solver iteration과 같은 값으로 보지 않습니다. 공식 Newton rough preset의 `num_substeps=2`, `implicitfast`, `use_mujoco_contacts=False`를 사용합니다. PhysX 전용 depenetration·속도 제한·gyroscopic 설정을 schema에 보존해도 Newton에서 전부 동일하게 작용하는 것은 아닙니다.
3. 모델의 질량·관성·CoM은 USD 수준에서 확인하며, 런타임 질량/관성/CoM 변경과 solver 갱신의 효과는 사용자 실행 검증이 필요합니다. 공용 이벤트는 Newton의 CoM 변경이 불안정할 수 있음을 경고합니다. 원본 이벤트를 임의로 끄지 않았습니다.
4. 관성 랜덤화는 3.0 built-in으로 단순 대체하지 않았습니다. 원본은 Ixx/Iyy/Izz를 각각 샘플링하며, 3.0 built-in은 한 body에 같은 배율을 쓰기 때문입니다. startup mass 이벤트 전의 초기 관성을 보존한 뒤 원본 순서대로 씁니다. 이 방식이 질량 재계산 관성을 다시 덮는 원본 특성도 유지합니다.
5. quaternion은 3.0의 XYZW와 현재 math 함수를 함께 사용합니다. 원본의 WXYZ 상수를 임의로 추가하지 않았습니다. root position/link pose와 root velocity/CoM velocity alias 정의는 공용 data 소스를 따릅니다.
6. 접촉 센서의 net force/history/air-time, height ray hit의 값·업데이트 주기와 실제 접촉 시점은 실행 후 확인해야 합니다. 높이 센서는 Critic과 일부 보상이 사용하는 privileged 정보이며 Actor 비전 입력을 추가한 것은 아닙니다.
7. 원본 관절 위치 마스킹은 action/observation의 명시적 순서와 asset의 runtime joint index가 일치한다는 가정에 의존합니다. 신버전에서 관절 순서가 달라지면 바퀴 마스킹과 Critic 기본 관절 순서를 확인해야 합니다. 원본의 인덱싱을 성능 개선 명목으로 재설계하지 않았습니다.
8. actuator는 포화 뒤 motor strength를 곱합니다. 따라서 계산 출력은 명목 50/14 Nm보다 커질 수 있습니다. 별도의 solver effort limit 50/14와 구분해야 합니다. feedforward effort가 PD 계산에 더해지지 않는 원본 특성도 유지했습니다. 최종 solver 적용 토크는 실제 실행으로 확인해야 합니다.
9. CPU runner의 저장·로드 경로는 검증하지만 기존 Deep/PhysX 체크포인트의 호환성이나 Newton에서의 제로샷 성능은 보장하지 않습니다. 이 프로젝트에서 새로 만든 학습 체크포인트로 재생·재개를 확인합니다.

위 차이는 물리 엔진 변경에 따른 이식 한계입니다. 원본과 동일한 궤적·접촉력·학습 곡선을 보장하는 포팅으로 표현하지 않습니다. 단기 실행 오류를 해결한 뒤에도 장기 학습 결과를 확인해야 합니다.

## 라이선스

Deep 학습 소스의 [BSD 라이선스](../LICENSE), 파생 robot_lab의 [Apache 라이선스](../LICENSE-robot_lab), 모델의 [BSD 라이선스](../LICENSE-model), Isaac Lab의 [라이선스](../LICENSE-IsaacLab)와 원본 파일의 저작권 헤더를 보존합니다.

## v7 속도 지도학습 PPO 확장

`src/s10_locomotion/velocity_learning.py`의 `VelocityPPO.update`는 설치된 `rsl-rl-lib==5.5.1`의 `rsl_rl/algorithms/ppo.py::PPO.update`를 기반으로 프로젝트 내부에서 확장했습니다. 기준 파일 SHA-256은 `01a82cea45fa9d8ccb161bd75e07d8623d25450ff92982e9c9d59ca8a9b78393`입니다. 원본 저작권 헤더와 [RSL-RL BSD-3-Clause 라이선스](../LICENSE-RSL-RL)를 보존합니다. RSL-RL 설치 파일과 IsaacLab 소스는 수정하지 않았습니다.

변경은 같은 minibatch의 속도 MSE를 PPO 손실에 더하는 부분과 추정기 학습/rollout 오차 지표입니다. 기존 PPO의 확률비·clip·가치손실·엔트로피·대칭 증강·adaptive KL·분산 gradient 처리는 유지하며, GAE·롤아웃·optimizer 저장·복원은 상속합니다. 새로운 Actor, 추정기, 관측/체크포인트 계약은 S10 구현입니다. v7은 논문 구조를 참고한 학습 설계 변경이며 이식 호환성 수정과 구별합니다.
