"""Opt-in wheel control diagnostics. No training configuration is changed on disk."""

import json
import math

import numpy as np

VARIANTS = {
    "A": (0.005, 0.8),
    "B": (0.005, 0.4),
    "C": (0.0025, 0.8),
    "D": (0.0025, 0.4),
    "E": (0.001, 0.8),
}
FIXED_PD_VARIANTS = {
    "A_FIXED": (0.005, 0.8),
    "C_FIXED": (0.0025, 0.8),
    "E_FIXED": (0.001, 0.8),
    "S4": (0.005, 0.8),
    "S10": (0.005, 0.8),
}
FIXED_PD_SUBSTEPS = {"A_FIXED": 2, "C_FIXED": 2, "E_FIXED": 2, "S4": 4, "S10": 10}
FIELDS = ("target_raw_radps", "target_delayed_radps", "velocity_before_radps",
          "requested_Nm", "applied_Nm", "random_damping")


def configure_control_variant(cfg, physics_dt=None, wheel_damping=None, pd_dt=None):
    old_dt = float(cfg.sim.dt)
    policy_dt = old_dt * int(cfg.decimation)
    dt = old_dt if physics_dt is None else float(physics_dt)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("physics dt must be finite and positive")
    decimation = round(policy_dt / dt)
    if decimation < 1 or not math.isclose(dt * decimation, policy_dt, rel_tol=0, abs_tol=1e-9):
        raise ValueError("physics dt must divide the existing policy dt")
    if wheel_damping is not None:
        if not math.isfinite(wheel_damping) or wheel_damping < 0:
            raise ValueError("wheel damping must be finite and nonnegative")
        cfg.scene.robot.actuators["wheel"].damping = float(wheel_damping)
    control_dt = dt if pd_dt is None else float(pd_dt)
    if not math.isfinite(control_dt) or control_dt <= 0:
        raise ValueError("PD dt must be finite and positive")
    hold_steps = round(control_dt / dt)
    if hold_steps < 1 or not math.isclose(hold_steps * dt, control_dt, rel_tol=0, abs_tol=1e-9):
        raise ValueError("PD dt must be an integer multiple of physics dt")
    if decimation % hold_steps:
        raise ValueError("PD dt must divide policy dt")
    ratio = old_dt / control_dt
    # Delay buffers advance only on PD updates, not on held physics substeps.
    # Preserve physical lag in seconds, quantized to the controller tick.
    if not math.isclose(ratio, 1.0):
        for actuator in cfg.scene.robot.actuators.values():
            actuator.min_delay = round(actuator.min_delay * ratio)
            actuator.max_delay = round(actuator.max_delay * ratio)
        event = cfg.events.randomize_actuator_gains
        if event is not None:
            for key in ("initial_delay", "final_delay"):
                event.params[key] = {name: round(n * ratio) for name, n in event.params[key].items()}
    cfg.sim.dt = dt
    cfg.decimation = decimation
    # Keep sensor update periods in seconds; leave renderer decimation synchronized.
    if hasattr(cfg.sim, "render_interval"):
        cfg.sim.render_interval = decimation
    return hold_steps


def configure_solver_substeps(cfg, substeps):
    """Change only the Newton MJWarp internal integration count, for evaluation."""
    from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg

    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("solver substeps must be a positive integer")
    physics = cfg.sim.physics
    if not isinstance(physics, NewtonCfg) or not isinstance(physics.solver_cfg, MJWarpSolverCfg):
        raise ValueError("solver substep comparison requires the resolved Newton MJWarp preset")
    if physics.solver_cfg.use_mujoco_contacts or physics.collision_decimation != 0:
        raise ValueError("expected original external Newton collision pipeline, once per outer tick")
    if physics.num_substeps != 2:
        raise ValueError("expected original two-substep preset; inspect the installed configuration")
    if cfg.sim.use_newton_actuators:
        raise ValueError("expected original explicit S10 actuators")
    physics.num_substeps = substeps


def solver_timing(cfg):
    physics = cfg.sim.physics
    n = getattr(physics, "num_substeps", None)
    collision = getattr(physics, "collision_decimation", None)
    solver = getattr(physics, "solver_cfg", None)
    return dict(
        solver_substeps=n,
        solver_dt=float(cfg.sim.dt) / n if n else None,
        collision_decimation=collision,
        use_mujoco_contacts=getattr(solver, "use_mujoco_contacts", None),
        integrator=getattr(solver, "integrator", None),
    )


def verify_solver_timing(cfg, expected_substeps):
    """Read the actual initialized manager schedule; do not modify shared Lab."""
    from isaaclab_newton.physics.newton_manager import NewtonManager

    expected_dt = float(cfg.sim.dt) / expected_substeps
    actual = dict(
        solver_substeps=int(NewtonManager._num_substeps),
        solver_dt=float(NewtonManager._solver_dt),
        collision_decimation=int(NewtonManager._collision_decimation),
    )
    if (actual["solver_substeps"] != expected_substeps
            or not math.isclose(actual["solver_dt"], expected_dt, rel_tol=0, abs_tol=1e-9)
            or actual["collision_decimation"] != 0):
        raise RuntimeError(f"actual Newton timing differs from requested timing: {actual}")
    return actual


def sweep_cases(walking, repeats):
    # Incline evaluator uses evenly spaced contiguous groups of four angles.
    vmax, yaw = (1.0, 0.8) if walking else (1.5, 1.0)
    specs = [("stop", (0,0,0)), ("forward", (0.3,0,0)), ("high_forward", (vmax,0,0)),
             ("high_backward", (-vmax,0,0)), ("left_turn", (0,0,yaw)), ("right_turn", (0,0,-yaw))]
    return [dict(angle=a, name=n, command=c, repeat=r) for a in (0,3,5,8)
            for n,c in specs for r in range(repeats)]


def spectrum_metrics(velocity, dt):
    """Per wheel AC amplitude, alternating-step power ratio and peak frequency."""
    x = np.asarray(velocity, dtype=np.float64)
    if x.shape[0] < 4 or not np.isfinite(x).all():
        raise ValueError("need at least four finite samples")
    centered = x - x.mean(axis=0)
    power = np.abs(np.fft.rfft(centered, axis=0)) ** 2
    power[0] = 0
    freqs = np.fft.rfftfreq(len(x), dt)
    total = power.sum(axis=0)
    high = power[freqs >= 0.8 * (0.5 / dt)].sum(axis=0)
    return {
        "mean_radps": x.mean(axis=0),
        "ac_rms_radps": np.sqrt((centered ** 2).mean(axis=0)),
        "step_delta_rms_radps": np.sqrt((np.diff(x, axis=0) ** 2).mean(axis=0)),
        "near_nyquist_power_fraction": np.divide(high, total, out=np.zeros_like(total), where=total > 1e-12),
        "peak_hz": np.where(total > 1e-12, freqs[power.argmax(axis=0)], 0.0),
    }


class WheelPhysicsTrace:
    """Record pre-integration qd and same-compute delayed target/torque.

    Contact force remains in the ordinary policy-rate trace; no claims of
    substep contact alignment are made. The next sample is the next PD input.
    """

    def __init__(self, env, cases, output, dt):
        self.actuator = env.scene["robot"].actuators["wheel"]
        self.cases, self.output, self.dt = cases, output, dt
        self.names = list(self.actuator.joint_names)
        self.samples, self.steps, self.reset_rows = [], [], []
        self.step = -1
        self.start = 0
        self.expected = round(env.step_dt / dt)

    def attach(self):
        if getattr(self.actuator, "diagnostic_callback", None) is not None:
            raise RuntimeError("wheel diagnostic callback already installed")
        self.actuator.diagnostic_callback = self.record

    def record(self, *values):
        import torch
        if self.step >= 0:
            self.samples.append(torch.stack(values, dim=-1).detach().cpu().numpy().copy())
            self.steps.append(self.step)

    def begin_policy_step(self, step):
        self.step = step
        self.start = len(self.samples)

    def end_policy_step(self, dones):
        if len(self.samples) - self.start != self.expected:
            raise RuntimeError("PD compute cadence does not match physics dt; inspect actuator update path")
        self.reset_rows.append(dones.detach().cpu().numpy().reshape(-1).astype(bool))
        self.step = -1

    def save(self):
        self.actuator.diagnostic_callback = None
        values = np.stack(self.samples)
        steps = np.asarray(self.steps)
        resets = np.stack(self.reset_rows)
        if not np.isfinite(values).all():
            raise RuntimeError("non-finite physical trace")
        np.savez_compressed(self.output / "wheel_physics.npz", values=values,
                            policy_step=steps, reset=resets,
                            time_s=np.arange(len(values)) * self.dt,
                            fields=np.asarray(FIELDS), joint_names=np.asarray(self.names))
        # Last three seconds of the stop segment, excluding reset-contaminated cases.
        mask = np.arange(len(values)) * self.dt >= len(values) * self.dt - 3.0
        rows = []
        for i, case in enumerate(self.cases):
            if resets[steps[mask], i].any():
                rows.append(dict(case=case, valid=False, reason="reset in window"))
                continue
            metrics = spectrum_metrics(values[mask, i, :, 2], self.dt)
            rows.append(dict(case=case, valid=True,
                             wheels={name: {k: float(v[j]) for k,v in metrics.items()}
                                     for j,name in enumerate(self.names)}))
        (self.output / "wheel_physics_summary.json").write_text(
            json.dumps(dict(dt=self.dt, fields=FIELDS, joints=self.names, cases=rows), indent=2, allow_nan=False))
