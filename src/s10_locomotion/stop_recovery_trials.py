"""Opt-in V26 experiments. Never registered in a training or playback task."""

import numpy as np
import torch

from .wheel_control import EntryWindow as EntryWindow

KD = {"kd100": 1.0, "kd125": 1.25, "kd175": 1.75, "kd200": 2.0}
FULL_YAW_RMS = {"window_full045": 0.045}
ENTRY = ("window", "window_after1", *FULL_YAW_RMS)
SHAPES = ("step", "ramp", "scurve", "accel_ramp")
TRIALS = ("original", *ENTRY, *SHAPES, *KD, "pd200x4", "pd400x2")
DOMAINS = ("nominal", "gains", "delay", "varied")


def settings(trial, domain):
    if trial not in TRIALS or domain not in DOMAINS:
        raise ValueError("Unknown V26 trial or leg domain")
    hz = 400 if trial == "pd400x2" else 200
    substeps = 4 if trial == "pd200x4" else 2
    spec = dict(
        v26_trial=trial,
        leg_domain=domain,
        pd_hz=hz,
        policy_hz=50,
        physics_dt=1 / hz,
        integration_hz=hz * substeps,
        substeps=substeps,
        nominal_leg_kd=KD.get(trial, 1.5),
    )
    if trial in FULL_YAW_RMS:
        spec["full_yaw_rms_radps"] = FULL_YAW_RMS[trial]
    return spec


class CommandShape:
    """Evaluation-only 50 Hz commands. Symmetric shapes have 0.20 s group delay."""

    def __init__(self, reference, kind):
        if kind not in SHAPES:
            raise ValueError(kind)
        self.accel_only = kind == "accel_ramp"
        if self.accel_only:
            self.value = torch.zeros_like(reference)
            self.goal = torch.zeros_like(reference)
            self.origin = torch.zeros_like(reference)
            self.age = torch.zeros_like(reference, dtype=torch.long)
            return
        weights = {"step": [1], "ramp": [1] * 21, "scurve": np.convolve(np.ones(11), np.ones(11))}[kind]
        self.weights = reference.new_tensor(weights)[:, None, None]
        self.weights /= self.weights.sum()
        self.history = reference.new_zeros((len(weights), *reference.shape))

    def reset(self, ids):
        if self.accel_only:
            for field in (self.value, self.goal, self.origin, self.age):
                field[ids] = 0
            return
        self.history[:, ids] = 0

    def update(self, requested):
        if self.accel_only:
            # Per axis, pass braking immediately. Start increasing speed from
            # the current output, or from zero when the direction changes.
            changed = requested != self.goal
            start = torch.where(requested * self.value < 0, 0.0, self.value)
            start = torch.where(requested.abs() <= start.abs(), requested, start)
            self.origin.copy_(torch.where(changed, start, self.origin))
            self.goal.copy_(requested)
            self.age.copy_(torch.where(changed, 1, self.age + 1).clamp_max(21))
            ramp = torch.lerp(self.origin, requested, self.age.to(requested.dtype) / 21)
            self.value.copy_(torch.where(self.age == 21, requested, ramp))
            return self.value.clone(), (requested == 0).all(1)
        self.history = self.history.roll(1, dims=0)
        self.history[0].copy_(requested)
        value = (self.history * self.weights).sum(0)
        # Preserve exact constant commands. An incidental zero in a reversal is not a stop.
        fixed = (self.history == requested).all(0)
        value = torch.where(fixed, requested, value)
        stop = (self.history == 0).all(2).all(0)
        return value, stop


def motor_draws(cases, cfg, domain, kd, *, fixed_kd=None):
    """One fixed sample per case, keyed independently of candidate, batch order and PD frequency."""
    if domain not in DOMAINS:
        raise ValueError(domain)
    rows = []
    for case in cases:
        rng = np.random.default_rng([case["sample_seed"], 26])
        gain = rng.uniform(*cfg.PD_random_range, size=12)
        kp_scale, kd_scale = rng.uniform(0.85, 1.15, (2, 12)) * gain
        strength = rng.uniform(*cfg.motor_strength, size=12)
        bias = rng.uniform(*cfg.pos_bias_range, size=12)
        lag = int(rng.integers(0, 6)) * 5
        if domain not in ("gains", "varied"):
            kp_scale.fill(1)
            kd_scale.fill(1)
        if domain != "varied":
            strength.fill(1)
            bias.fill(0)
        rows.append(
            dict(
                case_id=case["id"],
                kp=(cfg.stiffness * kp_scale).tolist(),
                # Keep every draw aligned across tasks even when the leg controller fixes Kd.
                kd=(kd * kd_scale).tolist() if fixed_kd is None else [fixed_kd] * 12,
                strength=strength.tolist(),
                bias=bias.tolist(),
                lag_ms=lag if domain in ("delay", "varied") else 0,
            )
        )
    return rows


def apply_motor_draws(motor, order, draws, physics_dt, *, initialize=False):
    """Install FL,FR,HL,HR motor draws. Clear reset writes only before the first policy step."""
    for name, dest in (
        ("kp", motor.random_stiffness),
        ("kd", motor.random_damping),
        ("strength", motor.motor_strength),
        ("bias", motor.pos_bias),
    ):
        dest[:, order] = dest.new_tensor([row[name] for row in draws])
    lag = torch.tensor(
        [round(row["lag_ms"] / (1000 * physics_dt)) for row in draws],
        device=motor.random_stiffness.device,
        dtype=torch.int32,
    )
    for buffer in (motor.positions_delay_buffer, motor.velocities_delay_buffer, motor.efforts_delay_buffer):
        if initialize:
            # The wrapper's reset wrote zero targets before the actor ran. Match
            # DelayBuffer's empty-history behavior (repeat the first real command).
            # Never clear surviving cases when a different env terminates.
            buffer.reset()
        buffer.set_time_lag(lag)
        if not torch.equal(buffer.time_lags, lag):
            raise RuntimeError("Leg delay did not match the evaluation protocol")
