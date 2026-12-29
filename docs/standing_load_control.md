# S10 V26 · 서 있는 로봇은 어떻게 하중을 버티는가

검토일 2026-12-27. 정지 자체를 다룬 연구와 공개 구현을 먼저 살펴보고, 보행 중 지지기·주행·시뮬레이션 연구에서 가져올 수 있는 원리를 구분했다. SDK 예제만으로 제조사의 상용 제어기를 추정하지 않았다.

## 1. 하중을 버티는 토크는 어디서 생기는가

바닥이 로봇에 가하는 접촉력을 $f$, 그 접촉점의 자코비안을 $J_c$, 구동 관절 선택 행렬을 $S$라고 두자. 부유 기저를 포함해 정지 상태의 평형을 쓰면 다음과 같다. 아래 수식에서 접촉력 부호는 지면이 로봇에 작용하는 방향을 양으로 잡았다.

$$
g(q)=S^T\tau+J_c(q)^T f, \qquad
\tau=g_j(q)-J_{c,j}(q)^T f .
$$

몸통의 비구동 6개 행에서는 접촉력의 합과 모멘트가 중력과 외력을 상쇄해야 한다. 다리 관절 행에서는 각 다리 자체의 중력과 발에 받는 반력의 모멘트가 함께 관절 토크를 결정한다. 매니퓰레이터처럼 관절 중력항만 더하면 지지 반력에 필요한 부분이 남는다. [Fahmi 등의 HyQ 전신 제어](https://iit-dlslab.github.io/papers/fahmi19ral.pdf)와 [Orsolino 등의 정적 평형 영역](https://iit-dlslab.github.io/papers/orsolino20tro.pdf)이 이 구분을 이해하기 좋다.

전동 관절에서 자주 보는 명령 인터페이스는 다음과 같다. 토크를 계산하는 주체는 제어 컴퓨터일 수도, 드라이버일 수도 있다. 더 안쪽의 전류 루프, 자체 마찰 보상, 토크 추정 방식은 기종마다 다르다. [Unitree 공개 시뮬레이터의 명령 합산식](https://github.com/unitreerobotics/unitree_mujoco/blob/main/simulate/src/unitree_sdk2_bridge.h)에서 항을 직접 볼 수 있다.

$$
\tau_{cmd}=\tau_{ff}+K_p(q_d-q)+K_d(\dot q_d-\dot q).
$$

- **위치 PD만 쓰는 경우** 정지하면 속도 항은 거의 0이다. 필요한 토크가 8 N·m이고 Kp가 80 N·m/rad면, 이상적인 한 관절은 목표에서 0.10 rad, 약 5.73° 떨어진 위치에서 버틴다. 외력이 달라지면 평형각이 이동한다. 하중이 걸린 채 실측각을 목표로 덮어쓰면 이 오차와 P 토크가 사라진다.
- **지지 토크를 별도 계산하는 경우** 같은 조건에서 6 N·m를 피드포워드로 주면 P 항에는 2 N·m만 남아 오차는 0.025 rad가 된다. 두 경우 모두 관절이 실제로 부담하는 토크는 8 N·m다. 전류나 발열을 낮추려면 자세, 접촉점, 반력 분배, 기구 구조 중 무언가가 바뀌어야 한다.
- **토크 명령을 주는 경우** 전신 제어기나 정책이 토크를 출력할 수도 있다. 상위에서 몸통의 위치·자세 오차를 쓰더라도 모터의 관절 위치 P 이득은 0일 수 있다. PD가 어느 좌표에서 무엇을 보정하는지 확인해야 한다.

위 예는 속도 0, 센서 오차·토크 포화·마찰·모터 강도 변화가 없는 단일 축 계산이다. S10 학습 중에는 영점 편차와 모터 강도까지 들어간다.

## 2. 정지와 균형을 직접 다룬 연구

| 연구 또는 공개 코드 | 실제로 한 일 | S10에서 읽을 점 |
|---|---|---|
| [Efficient and Robust Standing Postures of Quadruped Robots, 2026](https://doi.org/10.1002/adrr.202500178) | 외부 하중을 받는 사족 정지에서 토크를 최적화하고 가까운 자세까지 탐색한다. 여러 하중 방향에 대한 여유도 고려한다. 저자 초록의 특정 고하중 비교에서 감소량은 최대 50%다. | 가장 직접적인 참고다. 이 수치에는 자세 및 비교 조건이 포함되며 S10의 예상 개선율로 쓸 수 없다. |
| [Orsolino 등, Feasible Region](https://iit-dlslab.github.io/papers/orsolino20tro.pdf) | 넘어짐·미끄러짐 제약과 관절 토크 한계를 동시에 만족할 수 있는 무게중심 영역을 찾는다. | 지지다각형 안에 있어도 한 관절이 버티지 못할 수 있다. |
| [MIT Cheetah BalanceStand](https://github.com/mit-biomimetics/Cheetah-Software/blob/master/user/MIT_Controller/FSM_States/FSM_State_BalanceStand.cpp)와 [WBC 출력](https://github.com/mit-biomimetics/Cheetah-Software/blob/master/user/MIT_Controller/Controllers/WBC_Ctrl/WBC_Ctrl.cpp) | 네 다리를 지지 상태로 두고 각 다리의 수직 반력 참조를 코드의 body weight/4로 지정한다. WBC가 토크와 목표 관절 위치·속도 및 게인을 함께 전달한다. | 균등 분배는 참조다. 실제 각 발 하중이 언제나 같다는 보장이 없다. |
| [Unitree Go2 정지 예제](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/go2/low_level/go2_stand_example.py) | 관절 목표를 보간하고 Kp 60, Kd 5와 추가 토크 0을 보낸다. | 별도 반력 추정 없이 PD로 서는 공개 예다. 실제 상용 균형 모드나 장시간 열 한계를 보여주는 시험은 아니다. |
| [Unitree Go2-W 저수준 예제](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/go2w/go2w_stand_example.cpp) | 다리 12축은 위치 PD, 바퀴 4축은 예제 중 Kp 0, 목표 속도 +3, −3, 0 순서로 제어한다. | 마지막 속도 0은 감쇠를 만든다. 정지각을 기억하는 S10 바퀴와 달리 속도가 정확히 0일 때 이 식의 바퀴 토크는 0이다. 경사 주차 성능 자료는 없다. |
| [Cui 등, Standing Balance Maintenance](https://doi.org/10.1177/1687814020954975) | 가상 서스펜션을 구성해 사족 대각 지지 등에서 균형을 시뮬레이션했다. | 외란 시 몸통의 복원력과 감쇠를 설계하는 사례다. 실물 사족의 장시간 정지 실험과 구분한다. |
| [Herzog 등, Balancing Experiments](https://arxiv.org/abs/1305.2042) | 토크 제어 휴머노이드에 계층적 역동역학을 적용해 균형과 추종을 실험했다. | 상체 균형과 부수 자세 목표에 우선순위를 주는 근거다. |
| [iCub 다중 접촉 힘 제어](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2015.00006/full) | 양팔까지 쓰는 비공면 다중 접촉에서 접촉별 힘과 안정성을 고려한다. | 합력 하나로 개별 접촉의 위험을 판정하기 어렵다. iCub의 센싱 조건은 S10과 다르다. |
| [Charbonneau 등, iCub 균형과 보행](https://arxiv.org/abs/1707.08359) | 무게중심 및 골반 등 주요 과제에 높은 우선순위를 두고 자세를 낮은 우선순위로 둔다. | 경사에서 좌우 관절각 일치를 정지 성공의 필수 조건으로 두기 어렵다. |

## 3. 이동 중 지지력과 자세를 다루는 방법

| 자료 | 확인한 부분 | 적용 범위 |
|---|---|---|
| [Di Carlo 등, MIT Cheetah 3 convex MPC](https://dspace.mit.edu/bitstream/handle/1721.1/138000/convex_mpc_2fix.pdf) | 몸통 운동에 필요한 지면반력을 계획하고 지지 다리에 전달한다. | 정지에서는 요구 가속도가 거의 사라져도 중력과 외력에 해당하는 반력이 남는다. |
| [Kim 등, Mini Cheetah WBIC](https://arxiv.org/pdf/1909.06586) | 접촉력과 운동 과제로 관절 토크·위치·속도를 구한다. 논문 속 관절 PD는 40 kHz로 고수준 제어의 80배다. | 각 계층의 대역폭이 다르다. 이 숫자를 S10 물리 엔진 주기로 옮길 이유는 없다. |
| [Fahmi 등, HyQ Passive WBC](https://iit-dlslab.github.io/papers/fahmi19ral.pdf) | 몸통 임피던스, 마찰, 운동학, 토크 한계를 함께 고려하고 다른 지형에서 실험했다. | 기울기 허용과 지지력 제한을 함께 평가한다. |
| [Focchi 등, High-slope Terrain Locomotion](https://iris.unitn.it/bitstream/11572/226096/5/High-slope%20Terrain%20Locomotion.pdf) | 경사에서 준정적 힘 분배, 마찰 여유와 관절 부하를 다뤘다. | 경사에 따라 고부하 관절과 미끄러짐 여유가 같이 변한다. |
| [Unitree Guide의 힘 분배](https://github.com/unitreerobotics/unitree_guide/blob/main/unitree_guide/src/control/BalanceCtrl.cpp)와 [트롯 상태](https://github.com/unitreerobotics/unitree_guide/blob/main/unitree_guide/src/FSM/State_Trotting.cpp) | 지지발은 접촉력을 계산하고 스윙발은 발 위치·속도로 힘을 만든 뒤 관절 토크로 변환한다. | 제조사가 공개한 교육용 예제에서도 지지와 스윙에 요구하는 기능이 다르다. |
| [legged_control 명령 출력](https://github.com/qiayuanl/legged_control/blob/master/legged_controllers/src/LeggedController.cpp)과 [WBC 제약](https://github.com/qiayuanl/legged_control/blob/master/legged_wbc/src/WbcBase.cpp) | 해당 구현의 명령은 Kp 0, Kd 3, WBC 토크를 쓴다. | 관절 위치 오차에 의존하지 않고도 지지력을 만들 수 있는 구체적인 코드다. |
| [Sombolestan·Nguyen의 적응형 사족 조작](https://arxiv.org/abs/2209.13145) | 변화하는 미지의 물체 하중에 상호작용력을 적응시킨다. | 운반 중 하중 변화처럼 평형점 자체가 계속 달라질 때 참고한다. |

## 4. 강화학습이 하중을 맡는 방식

| 자료 | 관찰한 구조 |
|---|---|
| [Hwangbo 등, Learning Agile and Dynamic Motor Skills](https://arxiv.org/pdf/1901.08652) | ANYmal 정책은 목표각을 내고 시뮬레이션의 액추에이터 신경망은 목표와 관절 이력을 토크로 변환한다. 이는 학습 환경의 구동기 모델이다. |
| [Lee 등, Learning Quadrupedal Locomotion over Challenging Terrain](https://arxiv.org/pdf/2010.11251) | 정책이 다리 주파수와 발 위치 잔차를 출력한다. 같은 RL이라도 정책의 제어 대상은 다르다. |
| [Rudin 등, Learning to Walk in Minutes](https://proceedings.mlr.press/v164/rudin22a.html)와 [legged_gym 제어 코드](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py) | P 모드에서는 기본각에 행동 오프셋을 더하고 관절 PD로 토크를 만든다. 저속 XY 명령에서 기본각 편차를 계산하는 stand_still 함수가 있으나 [베이스 설정](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py)의 가중치는 0이다. 이 함수는 토크를 유지하는 제어기가 아니다. |
| [Margolis·Agrawal, Walk These Ways](https://arxiv.org/pdf/2212.03238) | 12개 목표 관절각을 PD로 추종한다. 동작 선택과 실제 토크 발생이 분리된 예다. |
| [Chen 등, Learning Torque Control](https://arxiv.org/pdf/2203.05194) | 실물 Unitree A1에서 RL이 직접 토크를 출력하는 접근을 검증했다. 모든 RL의 마지막 단계가 관절 위치 PD라는 전제에는 예외가 있다. |
| [Tan 등, Sim-to-Real](https://arxiv.org/pdf/1804.10332) | 모터 모델, 지연, 랜덤화를 함께 다룬다. 관측 잡음, 목표 전달 지연, PD 피드백 불확실성을 구분해서 비교할 근거다. |

이들 보행 논문의 정책 구조만으로 무명령 장기 정지 중 목표각을 고정하는지, 외란 시 어떤 조건으로 해제하는지까지 알 수는 없다. 속도 명령 0에서 계속 정책을 평가하는 경우와 S10처럼 별도 Full Holding 상태를 가진 경우를 구별해야 한다.

## 5. 바퀴를 가진 로봇에서 특히 중요한 결과

- [Bjelonic 등, Keep Rollin’](https://arxiv.org/pdf/1809.03557)은 비조향 바퀴까지 토크 제어하고 구름 제약, 마찰, 토크 제한을 전신 제어에 포함한다. 바퀴축이 회전할 자유도가 있으므로 일반 사족의 고정 지지점 가정을 그대로 적용하기 어렵다.
- [de Viragh 등, Linearized ZMP](https://www.research-collection.ethz.ch/server/api/core/bitstreams/b5edb7ba-bdb0-49a0-8ed9-25f2923613c3/content)는 몸통과 바퀴 경로의 동적 균형을 계획한다. [Belli 등의 CENTAURO](https://arxiv.org/pdf/2107.07507)는 조향 가능한 바퀴의 하이브리드 궤적을 다룬다. 두 구조 모두 S10의 정지각 잠금 효과를 직접 비교한 자료는 아니다.
- [ETH의 휠레그 자율주행 연구](https://arxiv.org/pdf/2405.01792)는 저수준 정책이 관절 위치와 바퀴 속도 명령을 만든다. 속도 0 명령만 보고 기계식 주차 브레이크나 고정각 정책을 쓴다고 단정할 수 없다.
- [Matsuzawa 등, Go2-W 장거리 실험 §7.1](https://arxiv.org/pdf/2606.21387)은 모터 온도와 60초 이동창 토크 RMS를 비교했다. 직진 중 힙이 벌어지고 토크가 커지는 현상을 관찰했다. 주기적으로 발을 들어 재배치한 정책에서 힙의 모터측 평균 제곱 토크는 제조사 제어기의 약 0.4배, 관절군 합은 약 1.15배였다. 표 5의 비교다. 별도 주행 표 6에서는 0.1 m/s 이하를 제외했다. **특정 관절의 과열 완화와 전체 토크 최소화가 다른 문제**라는 근거다. 정지 중 주기적 발 들기의 효과는 이 실험으로 알 수 없다.
- [Go2-W 회전 하중 이동 연구](https://arxiv.org/abs/2606.26313)는 고속 선회에서 무릎을 이용한 능동 롤 제어를 다룬다. 횡가속이 있는 전진 회전에 참고할 수 있다. 순수 제자리 회전이나 정지 기울기 규칙으로 일반화하지 않는다.

## 6. 정지 토크, 발열, 고주파 반전은 따로 판정한다

정지에서 관절 기계 출력 $\tau\dot q$은 거의 0이다. 모터로 버티면 전류가 흐르고 권선에서는 $I^2 R$ 손실이 발생한다. 동일 모터·전달계에서 토크 RMS는 발열 부담의 대용 지표로 쓸 수 있다. 서로 다른 축을 비교하려면 감속비, 효율, 토크 상수, 냉각, 측정 위치가 필요하다. [MIT Cheetah 에너지 설계](https://dspace.mit.edu/entities/publication/26489ffa-c684-4d0f-bb38-d28ddf99efbe)와 [Go2-W Fig. 17 및 표 5](https://arxiv.org/pdf/2606.21387)를 함께 볼 만하다.

- [Focchi 등, 임피던스 안정성과 수동성](https://iit-dlslab.github.io/papers/focchi16ctt.pdf)은 내부 토크 루프, 필터와 샘플링에 따라 가능한 강성·감쇠 조합이 달라짐을 분석한다. Kd를 키우거나 필터를 추가하는 방향 모두 시험이 필요하다.
- [Tan·Liu·Turk, Stable PD](https://faculty.cc.gatech.edu/~turk/my_papers/stable_pd.pdf)는 시뮬레이션에서 다음 상태를 고려한 PD 계산을 다룬다. 수치 적분 민감도를 점검할 이유를 준다. 실물 모터에 같은 해법이 통한다는 근거는 아니다.
- [Villa 등, 균형 제어 주기 민감도](https://elib.dlr.de/134112/1/Villa_Englsberger_Wieber_RAL2019.pdf)는 무게중심과 압력중심 수준의 제어를 분석한다. 상위 균형 루프 주기와 관절의 감쇠 피드백 주기는 각각 해석해야 한다.

## 7. S10 의사결정

[다리 목표 전달과 고정](../src/s10_locomotion/tasks/locomotion/config/s10/stage1/full_holding.py), [실제 PD 계산](../src/s10_locomotion/actuator/PDActuator.py), [V23 이후 하중 판정 설정](../src/s10_locomotion/tasks/locomotion/config/s10/stage1/env_cfg_v23.py), [바퀴 기준각](../src/s10_locomotion/wheel_control.py)을 대조했다. 현재 다리는 전달 지연을 지난 목표각을 고정한다. 이미 형성된 위치 오차가 계속 하중을 받는다. 관절각이나 속도가 변하면 토크는 달라진다. 고정은 전원 차단이나 기계식 잠금과 다르다.

[Walk V26 학습 요약](experiments/s10_stage1_walk_v26/2026-12-27_00-14-56_stride_scratch/summary.md)의 마지막 500회에서 5초 연속 Full Holding 4,085건의 초기와 후기 최대 축 RMS는 5.461, 5.352 N·m였다. 같은 구간에서 자연 정지 17,481건 중 5초 내 Full 진입은 633건이었다. 앞은 유지에 성공한 일부 표본이고 뒤는 자연 정지 기회 전체다. 오래 유지한 일부에서 부하가 크지 않다는 관찰과 전체 진입이 어렵다는 관찰은 양립한다.

같은 구간의 큰 반전 2,590건 중 HL 무릎 2,124건, 전달 목표 변화 0.00001 rad 이하 2,436건, D 절댓값이 P보다 큰 비율 94.98%, 반전 후 토크 포화 3.514%다. Wheel·Recovery·Full의 해당 반전율은 0이었다. 포화가 항상 원인이라거나, 잠금 상태에서 하중을 받기 때문에 이 반전이 생겼다는 해석은 지지되지 않는다. 같은 목표에서 단발성 제동과 여러 틱 연속 반전을 분리한다. [계측 정의](../src/s10_locomotion/drive_diagnostics.py)상 접촉은 직전 정책 주기의 정보다. 이 자료만으로 무릎이 공중에 있었는지 확정하기 어렵다.

[Drive V26의 같은 구간](experiments/s10_stage1_drive_v26/2026-12-26_16-43-47_turn_support_scratch/summary.md)에서는 자연 정지 17,301건 중 12,054건이 5초 내 Full로 진입했다. 5초 연속 유지 8,994건에서 최대 축 RMS 평균은 5.503 → 5.567 N·m였다. 큰 반전 217건 중 D 우세 98.62%, 포화 40.55%, 인접 반복 177건이었다. Drive는 총 반전이 적어도 연속 반복과 포화 비중이 높다. 학습 중 명령·지형·행동 분포가 다른 두 정책을 같은 조건에서 시험한 결과로 해석하면 안 된다.

### 권장 순서

1. 현재 바퀴 고정 → 다리 미세조정 → 전달된 목표각 고정을 유지한다. 먼저 [V26 비교 실험](v26_control_studies.md)에서 정지 진입과 이동 중 반전을 따로 본다.
2. 정지 자세를 개선한다면 먼저 오프라인에서 같은 지형·같은 명령 이력의 후보를 비교한다. 발 위치와 무게중심, 실제 접촉력, 마찰·토크 여유, 축별 RMS, 몸통 흔들림과 외란 복구를 본다. 시뮬레이터 접촉 정답은 평가에만 사용한다.
3. 후보의 발 위치를 먼저 고정하고 몸통을 소폭 움직여도 하중 여유가 늘어나는지 본다. 자세를 바꾸려면 바퀴를 굴리거나 발을 들어야 하는 조건은 별도 재배치 문제다. 잠금 후 네 다리를 강하게 끌어서 새 자세를 만들지 않는다.
4. 향후 피드포워드를 넣는다면 진입 직전 토크를 보존해야 한다. 동일한 순간의 상태와 게인에서 추가 토크를 Δτ만큼 늘릴 때 위치 목표를 −Δτ/Kp만큼 옮기면 선형 구간의 합이 보존된다. 실제 적용에는 포화, 영점, 지연, 강도 배율을 반영해야 한다. 지금 구현에는 추가하지 않았다.
5. 실기 장시간 유지 가능성은 연속 정격, 드라이버 전류·온도 로그와 경사 정지 시험이 필요하다. 시뮬레이션의 50 N·m 모델 한계와 5초 유지 자료만으로 열 여유를 판정할 수 없다.
