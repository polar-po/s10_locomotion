"""Sensor-only wheel reference and stop state. No simulator or policy dependency.

The caller samples encoders immediately BEFORE every physics step. At the next
policy boundary the newest sample is therefore one physics period old. Policy
observations and action processing consume the same immutable reference snapshot.
"""

import math

import torch

WHEEL_REFERENCE_RULES = {
    "original": dict(wheel_entry=True, wheel_exit=True, displacement_exit=True),
    "posture_all": dict(wheel_entry=False, wheel_exit=True, displacement_exit=True),
    "posture_no_wheel_exit": dict(wheel_entry=False, wheel_exit=False, displacement_exit=True),
    "posture_no_displacement_exit": dict(wheel_entry=False, wheel_exit=True, displacement_exit=False),
    "posture_only": dict(wheel_entry=False, wheel_exit=False, displacement_exit=False),
}


class WheelReferenceController:
    MOVING, DECELERATION, HOLDING, RECOVERY = range(4)

    def __init__(self, q, physics_dt, delay_s, profile):
        steps = delay_s / physics_dt
        if steps < 1 or not math.isclose(steps, round(steps), abs_tol=1e-6):
            raise ValueError("Reference delay must be a positive integer multiple of physics_dt.")
        self.delay_steps = round(steps)
        self.profile = dict(profile)
        self.history = q[:, None, :].repeat(1, self.delay_steps, 1)
        self.reference = q.clone()
        self.hold = q.clone()
        self.state = torch.full((len(q),), self.DECELERATION, dtype=torch.long, device=q.device)
        self.ready_age = q.new_zeros(len(q))
        self.exit_age = q.new_zeros((len(q), 3))
        self.entries = torch.zeros_like(self.state)

    def reset(self, ids, q):
        self.history[ids] = q[:, None, :]
        self.reference[ids] = q
        self.hold[ids] = q
        self.state[ids] = self.DECELERATION
        self.ready_age[ids] = 0
        self.exit_age[ids] = 0
        self.entries[ids] = 0

    def sample_before_physics(self, q):
        if self.delay_steps > 1:
            self.history[:, :-1] = self.history[:, 1:].clone()
        self.history[:, -1] = q

    @property
    def holding(self):
        return self.state == self.HOLDING

    def entry_guard_flags(self, gait_settled, wheel_velocity, leg_velocity, gyro, roll_pitch):
        """Gait, wheel, leg, gyro XY/Z, tilt; also used by benchmark telemetry."""
        p = self.profile
        return torch.stack(
            (
                gait_settled,
                wheel_velocity.abs().amax(1) < p["entry_wheel_speed"],
                leg_velocity.abs().amax(1) < p["entry_leg_speed"],
                gyro[:, :2].norm(dim=1) < p["entry_gyro_xy"],
                gyro[:, 2].abs() < p["entry_gyro_z"],
                roll_pitch.abs().amax(1) < p["entry_tilt"],
            ),
            1,
        )

    def recovery_guard_flags(self, q, wheel_velocity, gyro):
        p = self.profile
        return torch.stack(
            (
                gyro.norm(dim=1) > p["exit_gyro"],
                wheel_velocity.abs().amax(1) > p["exit_wheel_speed"],
                (self.hold - q).abs().amax(1) > p["exit_displacement"],
            ),
            1,
        )

    def update(
        self,
        stop,
        gait_settled,
        q,
        wheel_velocity,
        leg_velocity,
        gyro,
        roll_pitch,
        dt,
        *,
        preparing=None,
        prepared_entry=None,
    ):
        p = self.profile
        was_holding = self.holding
        quiet = stop & self.entry_guard_flags(gait_settled, wheel_velocity, leg_velocity, gyro, roll_pitch).all(1)
        if preparing is not None:
            quiet &= ~preparing
        self.ready_age = torch.where(quiet & ~was_holding, self.ready_age + dt, 0.0)
        exit_signals = self.recovery_guard_flags(q, wheel_velocity, gyro)
        self.exit_age = torch.where(exit_signals & was_holding[:, None], self.exit_age + dt, 0.0)
        recover = (
            stop
            & was_holding
            & (
                (roll_pitch.abs().amax(1) > p["exit_tilt"])
                | (self.exit_age + 1e-7 >= q.new_tensor(p["exit_dwell_s"])).any(1)
            )
        )
        self.state[~stop] = self.MOVING
        self.state[stop & (self.state == self.MOVING)] = self.DECELERATION
        self.state[recover] = self.RECOVERY
        enter = stop & ~was_holding & (self.ready_age + 1e-7 >= p["entry_dwell_s"])
        if prepared_entry is not None:
            enter |= stop & ~was_holding & prepared_entry
        self.state[enter] = self.HOLDING
        self.hold[enter] = q[enter]
        self.entries += enter.long()
        self.ready_age[enter | recover | ~stop] = 0
        self.exit_age[~self.holding] = 0
        self.reference.copy_(torch.where(self.holding[:, None], self.hold, self.history[:, 0]))

    def mapping_observation(self, use_holding=True):
        hold = self.holding & use_holding
        return torch.stack((~hold, hold), 1).to(self.reference.dtype)


class PostureWheelReferenceController(WheelReferenceController):
    """Enter/re-enter Holding despite rolling wheels, with explicit exit guards.

    Selected by the command configuration and recorded in checkpoint contracts.
    Thresholds and dwell times are shared with the original controller.
    """

    def __init__(self, q, physics_dt, delay_s, profile, *, wheel_exit=True, displacement_exit=True):
        super().__init__(q, physics_dt, delay_s, profile)
        if not isinstance(wheel_exit, bool) or not isinstance(displacement_exit, bool):
            raise TypeError("Recovery guard switches must be booleans.")
        self.wheel_exit = wheel_exit
        self.displacement_exit = displacement_exit

    def entry_guard_flags(self, gait_settled, wheel_velocity, leg_velocity, gyro, roll_pitch):
        flags = super().entry_guard_flags(gait_settled, wheel_velocity, leg_velocity, gyro, roll_pitch)
        flags[:, 1] = True  # Wheel speed is diagnostic only, not an entry requirement.
        return flags

    def recovery_guard_flags(self, q, wheel_velocity, gyro):
        flags = super().recovery_guard_flags(q, wheel_velocity, gyro)
        flags[:, 1] &= self.wheel_exit
        flags[:, 2] &= self.displacement_exit
        return flags


def make_wheel_reference_controller(q, physics_dt, delay_s, profile, rule):
    """One controller selection for training, keyboard playback, and evaluation."""
    if rule not in WHEEL_REFERENCE_RULES:
        raise ValueError(f"Unknown wheel transition rule: {rule}")
    if rule == "original":
        return WheelReferenceController(q, physics_dt, delay_s, profile)
    selected = WHEEL_REFERENCE_RULES[rule]
    return PostureWheelReferenceController(
        q,
        physics_dt,
        delay_s,
        profile,
        wheel_exit=selected["wheel_exit"],
        displacement_exit=selected["displacement_exit"],
    )


class HoldingWheelHandover:
    """Interpolate the wheel P effort while damping uses the live velocity."""

    def __init__(self, reference, physics_dt, blend_s):
        self.dt = physics_dt
        self.blend_s = blend_s
        self.target = torch.zeros_like(reference)
        self.spring = torch.zeros_like(reference)
        self.spring_at_transition = torch.zeros_like(reference)
        self.age = reference.new_full((len(reference),), blend_s)
        self.previous_state = torch.full_like(self.age, -1, dtype=torch.long)

    def reset(self, ids):
        self.target[ids] = 0
        self.spring[ids] = 0
        self.spring_at_transition[ids] = 0
        self.age[ids] = self.blend_s
        self.previous_state[ids] = -1

    def update(self, controller, q, goal, kp, *, blend_recovery=False):
        state = controller.state
        holding = controller.holding
        was_holding = self.previous_state == controller.HOLDING
        recovering = (state == controller.RECOVERY) & blend_recovery
        entering = (holding & ~was_holding & (self.previous_state >= 0)) | (recovering & was_holding)
        self.spring_at_transition.copy_(torch.where(entering[:, None], self.spring, self.spring_at_transition))
        self.age.copy_(torch.where(entering, 0.0, (self.age + self.dt).clamp_max(self.blend_s)))
        self.age.masked_fill_(~(holding | recovering), self.blend_s)
        blend = self.age[:, None] / self.blend_s
        self.spring.copy_(torch.lerp(self.spring_at_transition, kp * (goal - q), blend))
        self.target.copy_(torch.where(blend >= 1, goal, q + self.spring / kp))
        self.previous_state.copy_(state)
        return self.target


class CommandGait:
    """Continuous diagonal clock; stop completes the ongoing swing before fading."""

    def __init__(self, q, profile, nominal_xy, filter_s, transition_s, confirmed_rest_s):
        self.profile = profile
        self.nominal = q.new_tensor(nominal_xy)
        self.filter_s, self.transition_s = filter_s, transition_s
        self.confirmed_rest_s = confirmed_rest_s
        self.phase = q.new_zeros(len(q))
        self.amplitude = q.new_zeros(len(q))
        self.frequency = q.new_full((len(q),), profile["frequency_range"][0])
        self.duty = q.new_full((len(q),), profile["preferred_duty"][0])
        self.feasible = torch.ones(len(q), dtype=torch.bool, device=q.device)
        self.rest_age = q.new_zeros(len(q))
        self.start_ready = torch.ones(len(q), dtype=torch.bool, device=q.device)

    def reset(self, ids):
        self.phase[ids] = 0
        self.amplitude[ids] = 0
        self.frequency[ids] = self.profile["frequency_range"][0]
        self.duty[ids] = self.profile["preferred_duty"][0]
        self.feasible[ids] = True
        self.rest_age[ids] = 0
        self.start_ready[ids] = True

    def update(self, command, stop, dt):
        from s10_locomotion.tasks.locomotion.config.s10.stage1.gait_scheduler import constrained_gait, stance_rate

        restart = ~stop & self.start_ready & (self.amplitude <= 0)
        # Either diagonal can start after confirmed rest. Phase changes are
        # hidden at zero amplitude; short interruptions keep the current phase.
        self.phase = torch.where(restart, (torch.rand_like(self.phase) >= 0.5).float() * 0.5, self.phase)
        self.start_ready &= stop
        frequency, duty, possible = constrained_gait(command, self.nominal, self.profile)
        alpha = 1 - math.exp(-dt / self.filter_s)
        candidate = torch.lerp(self.duty, duty, alpha)
        half = self.phase.remainder(0.5)
        safe = half < (torch.minimum(candidate, self.duty) - 0.5 - 1e-6)
        self.duty = torch.where(safe & ~stop, candidate, self.duty)
        self.frequency.lerp_(frequency, alpha)
        self.frequency.copy_(torch.minimum(self.frequency, (1 - self.duty) / self.profile["minimum_swing_s"]))
        self.feasible = possible & (
            self.frequency + 1e-5 >= self.duty * stance_rate(command, self.nominal, self.profile["half_travel_m"])
        )
        # Support is geometric in phase, independent of amplitude (including startup).
        double_support = half < self.duty - 0.5
        desired = (~stop | ~double_support).float()
        change = dt / self.transition_s
        self.amplitude += (desired - self.amplitude).clamp(-change, change)
        step = dt * self.frequency * torch.where(stop, 1.0, self.amplitude)
        step = torch.where(stop & ~double_support, torch.minimum(step, 0.5 - half), step)
        step = torch.where(stop & double_support, 0.0, step)
        self.phase = (self.phase + step).remainder(1)
        self.rest_age = torch.where(stop, self.rest_age + dt, 0.0)
        self.start_ready |= (self.rest_age >= self.confirmed_rest_s) & (self.amplitude <= 0)
