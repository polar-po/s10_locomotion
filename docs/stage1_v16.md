# Stage1 V16

- V15 기반 직접 PPO, 기존 10-frame estimator, 50 Hz policy, 200 Hz PD, 기존 Newton substeps 및 nominal actuator gains 유지.
- V16 Task: Research-S10-Stage1V16-Drive/Walk. 각각 5000 iterations, fresh initialization. 기존 버전/모델 보존.
- 실제 speed_stage 개방과 strict mastery 분리: flat active cycle pass 0.60, survival 0.95, gait contact/free-swing per-leg minimum 0.50, progress 0.70, 128 episodes x 2 windows. Strict threshold와 terrain gate 유지. Preview와 retention은 strict/opening gate에서 적절히 분리한다.
- Allocation 0.15/0.35/0.20/0.20/0.10 (retention/current/frontier/preview/uniform); 없는 retention은 current/frontier로 재배분. 실제 개방 단계와 context count를 저장한다.
- Stop deadband: norm XY <0.05 m/s AND |yaw|<0.10 rad/s -> zero command. Actor/Reward/Gait/metrics 공통. 별도 mode observation 없음.
- Active tracking +9 유지; inactive scales 0.03/0.03/0.05, weight -0.15; yaw_drift 중복 제거, stop에서는 전용 stop cost 사용.
- 정지 형상 inner gain 0.50, 경사 선속도/바퀴 원주속도 허용 상한 0.06 m/s. 평지 stop episode 일부에 hipx symmetric/rear-only perturbation 0.08~0.18 rad, independent stopped push axis bound 0.05~0.20 m/s. 이동 recovery hold 기존 유지.
- Drive moving outward rate gain 0.05. Pure turn posture/contact/quiet-leg factor 0.5, inner turn gain 0; outer geometry/joint/torque safety 유지. No kinematic wheel target or new policy.
- Walk moving outward growth 보류. 기존 gait scheduler/clearance/observations 유지.
- 값들은 최초 실험값이며 최적값이나 실기 성능을 보장하지 않는다.
- 별도 공통 연구 평가: [research_evaluation.md](research_evaluation.md).
- CPU regression, local simulator smoke and trained policy validation are distinct. Do not claim unexecuted checks.
