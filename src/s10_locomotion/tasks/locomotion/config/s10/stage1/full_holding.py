"""Sensor-only leg handover nested inside the existing wheel Holding state."""

import math

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

from s10_locomotion.actuator.PDActuator import RandomPDActuator


def wheel_x(q):
    """S10 URDF, body x from 12 leg encoders in FL/FR/HL/HR order.

    HipX rotates about x. HipY and knee rotate about -y with two 180 mm links.
    """
    hip, knee = q[:, 1::3], q[:, 2::3]
    x = 0.18 * (hip.sin() + (hip + knee).sin())
    return torch.cat((x[:, :2] + 0.2277, x[:, 2:] - 0.2277), 1)


def minimum_span(q):
    x = wheel_x(q)
    return (x[:, :2] - x[:, 2:]).amin(1)


class HoldingLegActuator(RandomPDActuator):
    """Latch at the output of the delay, including outstanding commands in flight."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.applied_target = torch.zeros_like(self.computed_effort)
        self.frozen = torch.zeros(self._num_envs, dtype=torch.bool, device=self._device)
        self._pending_reset_write = None

    def reset(self, env_ids):
        super().reset(env_ids)
        self.frozen[env_ids] = False
        self.applied_target[env_ids] = 0
        if hasattr(self, "last_torque"):
            self.last_torque[env_ids] = 0
            if hasattr(self, "reversals"):
                self.reversals.reset(env_ids)

    def compute(self, control_action, joint_pos, joint_vel):
        ids = self._pending_reset_write
        if ids is not None:
            # Explicit env.reset() writes the scene for sim.forward() without a
            # physics tick. No motor (including non-reset peers) advances here.
            # The first real target must seed all three delay buffers.
            self.computed_effort = self.computed_effort.clone()
            self.applied_effort = self.applied_effort.clone()
            self.computed_effort[ids] = 0
            self.applied_effort[ids] = 0
            control_action.joint_positions = None
            control_action.joint_velocities = None
            control_action.joint_efforts = self.applied_effort
            return control_action
        result = super().compute(control_action, joint_pos, joint_vel)
        if hasattr(self, "last_torque"):
            now = self.applied_effort
            limit = self.flip_limit
            flip = (now * self.last_torque < 0) & (now.abs() > limit) & (self.last_torque.abs() > limit)
            self.flip_count.add_(flip.sum())
            if hasattr(self, "reversals"):
                if hasattr(self.reversals, "sample_pd"):
                    self.reversals.sample_pd(flip, self, joint_pos, joint_vel)
                self.reversals.sample(flip, self.applied_target)
            self.last_torque.copy_(now)
        return result

    def _delayed_position(self, target):
        delayed = super()._delayed_position(target)
        # Continue feeding the buffer with the held target. Suppress stale inputs
        # at entry and preserve the normal hardware delay on release.
        self.applied_target.copy_(torch.where(self.frozen[:, None], self.applied_target, delayed))
        return self.applied_target


class HoldingLegAction(JointPositionAction):
    """Keep the most recently delivered target in both PD and policy feedback."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.motor = self._asset.actuators["joint"]
        if not isinstance(self.motor, HoldingLegActuator) or set(self.motor.joint_names) != set(self._joint_names):
            raise ValueError("Full Holding requires the twelve S10 leg motors.")
        self.order = [self.motor.joint_names.index(name) for name in self._joint_names]
        self.fixed_leg_kd = getattr(env.cfg, "fixed_leg_kd", None)
        if getattr(env.cfg, "stage1_revision", None) in (23, 24, 25, 26, 27, 28) and env.cfg.balanced_training:
            self.motor.last_torque = torch.zeros_like(self.motor.applied_target)
            self.motor.flip_limit = 20.0
            self.motor.flip_count = torch.zeros((), dtype=torch.long, device=self.motor.frozen.device)
            if env.cfg.stage1_revision in (25, 26, 27, 28):
                from s10_locomotion.drive_diagnostics import DetailedReversals, ReversalCounters, WalkReversals

                counter_type = {
                    25: ReversalCounters,
                    26: DetailedReversals,
                    27: WalkReversals,
                    28: WalkReversals,
                }[env.cfg.stage1_revision]
                if getattr(env.cfg, "stage2_revision", None) in (1, 3):
                    from ..stage2.metrics import ModeReversals

                    counter_type = ModeReversals
                self.motor.reversals = counter_type(self.motor.applied_target, self.order, env.cfg.sim.dt)
        self.held = torch.zeros_like(self.motor.frozen)
        self.previously_held = self.held.clone()
        self.previous_raw = torch.zeros_like(self.raw_actions)
        self.previous_target = torch.zeros_like(self.processed_actions)
        self.filter_gain = -math.expm1(-env.step_dt / env.cfg.full_hold["target_filter_s"])

    @property
    def applied_target(self):
        return self.motor.applied_target[:, self.order]

    def process_actions(self, actions):
        # V28 keeps the same draws as V27. Enforce the actual motor value
        # before both the diagnostic tags and the four PD ticks of this step.
        if self.fixed_leg_kd is not None:
            self.motor.random_damping.fill_(self.fixed_leg_kd)
        term = self._env.command_manager.get_term("base_velocity")
        h = term.full_hold
        self.previous_raw.copy_(self.raw_actions)
        self.previous_target.copy_(self.processed_actions)
        h.leg_action = self
        if hasattr(self.motor, "reversals"):
            self.motor.reversals.begin(term)
        self.previously_held.copy_(self.held)
        active_legs = getattr(h, "active_legs", False)
        if active_legs:
            self.held.zero_()
        else:
            self.held.copy_(h.active)
        self.motor.frozen.copy_(self.held)
        super().process_actions(actions)
        # PPO provides the behavior mean for this step. In deterministic play
        # the action itself is the mean. Never substitute a sampled future target.
        mean = actions if h.policy_mean is None else h.policy_mean
        h.policy_mean = None
        target = mean * self._scale + self._offset
        if self.cfg.clip is not None:
            target = target.clamp(self._clip[..., 0], self._clip[..., 1])
        # Filter the physical target and its conditional mean with identical
        # dynamics. PPO still scores the sampled action before this transform.
        # V21 takes the first command on entry and release without filtering.
        adjust = (term.controller.holding & ~h.active & (h.age > 0))[:, None]
        start, mean_start = self.previous_target, h.mean_target
        if active_legs:
            # V3 has no leg hand-off. The same filter runs uninterrupted through
            # stable entry, renewed adjustment and re-entry.
            adjust = (term.controller.holding & (h.wheel_age > 0))[:, None]
        elif h.smooth_enabled:
            # Full masks the actor. Its old conditional mean cannot seed this
            # transition. Anchor both filters at the last physically held target.
            resume = (term.controller.holding & h.slow_release)[:, None]
            start = torch.where(resume, h.target, start)
            mean_start = torch.where(resume, h.target, mean_start)
            adjust = adjust | resume
        gain = self.filter_gain
        if not active_legs and hasattr(h, "capture_fraction"):
            # Still actor-controlled until the latch. Keep a nonzero response
            # and cancel the taper if the guard fails or the command changes.
            gain = gain * (1 - 0.8 * h.capture_fraction[:, None])
        smooth = torch.lerp(start, self._processed_actions, gain)
        trend = torch.lerp(mean_start, target, gain)
        h.mean_target.copy_(torch.where(adjust, trend, target))
        requested = torch.where(adjust, smooth, self._processed_actions)
        self._processed_actions.copy_(torch.where(self.held[:, None], h.target, requested))
        self._raw_actions.copy_((self._processed_actions - self._offset) / self._scale)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        # The scene reset and gain randomization event have both run by now.
        if self.fixed_leg_kd is not None:
            self.motor.random_damping[env_ids] = self.fixed_leg_kd
        if getattr(self._env.cfg, "stage1_revision", None) in (27, 28):
            self.motor._pending_reset_write = slice(None) if env_ids is None else env_ids
        self.held[env_ids] = False
        self.previously_held[env_ids] = False
        self.motor.frozen[env_ids] = False
        self._processed_actions[env_ids] = 0
        self.previous_target[env_ids] = 0
        self.previous_raw[env_ids] = 0

    def apply_actions(self):
        super().apply_actions()
        # Automatic episode resets go straight here. A real command of
        # exactly zero is valid, so do not inspect the target values.
        self.motor._pending_reset_write = None


class FullHolding:
    """One independent latch per environment. Wheel ownership never changes here."""

    def __init__(self, q, dt, params):
        self.p = params
        self.dt = dt
        self.window = math.ceil(params["quiet_s"] / dt - 1e-7) + 1
        self.minimum = math.ceil(params["minimum_s"] / dt - 1e-7)
        self.release = math.ceil(params["release_s"] / dt - 1e-7)
        self.active = torch.zeros(len(q), device=q.device, dtype=torch.bool)
        self.entered = self.active.clone()
        self.released = self.active.clone()
        self.age = torch.zeros_like(self.active, dtype=torch.long)
        self.quiet = self.age.clone()
        self.exit_age = self.age.clone()
        # Enabled by V22/V23 and the explicit V21 release comparison.
        self.smooth_enabled = False
        self.trace_releases = False
        self.wheel_age = self.age.clone()
        self.slow_age = self.age.clone()
        self.slow_release = self.active.clone()
        self.release_causes = torch.zeros(len(q), 5, device=q.device, dtype=torch.bool)
        self.wheel_watch = q.new_zeros(len(q), 4)
        self.pose = q.new_zeros(len(q), 12)
        self.tilt = q.new_zeros(len(q), 2)
        self.target = self.pose.clone()
        self.mean_target = self.pose.clone()
        self.policy_mean = None
        self.leg_action = None
        self.history = q.new_zeros(self.window, len(q), 40)
        self.cursor = 0
        self.span = q.new_zeros(len(q))
        self.ready_motion = self.active.clone()
        self.checks = torch.zeros(len(q), 6, dtype=torch.bool, device=q.device)

    def reset(self, ids):
        for x in (
            self.active,
            self.entered,
            self.released,
            self.ready_motion,
            self.checks,
            self.age,
            self.quiet,
            self.exit_age,
            self.wheel_age,
            self.slow_age,
            self.slow_release,
            self.release_causes,
            self.wheel_watch,
            self.pose,
            self.tilt,
            self.target,
            self.mean_target,
            self.span,
        ):
            x[ids] = 0
        # The time cursor is shared. Requiring a fresh complete window per row
        # excludes all pre-reset or pre-release samples without clearing other rows.

    @property
    def seconds(self):
        return (self.wheel_age if self.smooth_enabled else self.age) * self.dt

    def advance(self, was_holding, holding, q, applied, *, gyro, leg_velocity, roll_pitch, wheels):
        p = self.p
        self.span.copy_(minimum_span(q))
        # Only intervals actually spent in Wheel Holding count, not the
        # observation at wheel capture or the final step of a preparation.
        adjusting = was_holding & holding & ~self.active
        stable = (
            (leg_velocity.abs().amax(1) <= p["joint_speed"])
            & (gyro[:, :2].norm(dim=1) <= p["gyro_xy"])
            & (gyro[:, 2].abs() <= p["gyro_z"])
            & (roll_pitch.abs().amax(1) <= p["max_tilt"])
        )
        if self.smooth_enabled:
            # Leg-only adjustments must not restart the noise or cost ramp.
            self.wheel_age.copy_(torch.where(was_holding & holding, self.wheel_age + 1, 0))
        self.age.copy_(torch.where(was_holding & holding, self.age + 1, 0))
        self.quiet.copy_(torch.where(adjusting & stable, self.quiet + 1, 0))
        self._entry_checks(adjusting, q, applied, gyro, leg_velocity, roll_pitch, wheels)
        # Relative to the settled encoders, NOT the loaded PD targets. Gross
        # disturbances and new commands already took priority in wheel_control.
        tilt_out = (roll_pitch - self.tilt).abs().amax(1) >= p["release_tilt"]
        joint_out = (q - self.pose).abs().amax(1) >= p["release_joint"]
        wheel_out = (wheels - self.wheel_watch).abs().amax(1) >= p["release_wheel"]
        gyro_out = gyro.norm(dim=1) >= p["release_gyro"]
        span_out = self.span < p["release_span_m"]
        other = tilt_out | wheel_out | gyro_out | span_out
        disturbed = joint_out | other
        if self.smooth_enabled or self.trace_releases:
            # Require a whole dwell with ONLY slow encoder drift. Mixed or urgent
            # events use the old immediate handover. A new command takes precedence.
            slow = self.active & holding & joint_out & ~other & stable
            if hasattr(self, "capture_fraction"):
                slow = self.active & holding & (joint_out | tilt_out) & ~(wheel_out | gyro_out | span_out) & stable
            self.slow_age.copy_(torch.where(slow, self.slow_age + 1, 0))
            causes = torch.stack((joint_out, tilt_out, wheel_out, gyro_out, span_out), dim=1)
            self.release_causes.copy_(causes & (self.active & holding)[:, None])
        self.exit_age.copy_(torch.where(self.active & holding & disturbed, self.exit_age + 1, 0))
        self.released.copy_(self.active & holding & (self.exit_age >= self.release))
        self.active.copy_(holding & ((self.active & ~self.released) | self.entered))
        if self.smooth_enabled or self.trace_releases:
            self.slow_release.copy_(self.released & (self.slow_age >= self.release))
        self.age.masked_fill_(self.released, 0)
        for saved, current in (
            (self.target, applied),
            (self.pose, q),
            (self.tilt, roll_pitch),
            (self.wheel_watch, wheels),
        ):
            saved.copy_(torch.where(self.entered[:, None], current, saved))

    def _entry_checks(self, adjusting, q, applied, gyro, leg_velocity, roll_pitch, wheels):
        p = self.p
        self.history[self.cursor].copy_(torch.cat((q, self.mean_target, applied, wheels), 1))
        self.cursor = (self.cursor + 1) % self.window
        lo, hi = torch.aminmax(self.history, dim=0)
        motion, trend, delivered, roll = (hi - lo).split((12, 12, 12, 4), 1)
        self.checks.copy_(
            torch.stack(
                (
                    self.quiet >= self.window,
                    motion.amax(1) <= p["joint_range"],
                    trend.amax(1) <= p["target_range"],
                    delivered.amax(1) <= p["target_range"],
                    (self.mean_target - applied).abs().amax(1) <= p["target_range"],
                    roll.amax(1) <= p["wheel_range"],
                ),
                1,
            )
        )
        self.ready_motion.copy_((self.age >= self.minimum) & self.checks.all(1))
        self.entered.copy_(self.ready_motion & (self.span >= p["min_span_m"]))


class LoadAwareFullHolding(FullHolding):
    """V23. IMU, encoders and the delayed PD command, without simulator effort or contact truth."""

    def __init__(self, q, dt, params):
        super().__init__(q, dt, params)
        self.smooth_enabled = True
        self.capture_steps = math.ceil(params["capture_s"] / dt - 1e-7)
        self.window_span = self.span.clone()
        self.capture_age = self.age.clone()
        self.capture_fraction = q.new_zeros(len(q))
        self.peak_load = q.new_zeros(len(q))
        self.state_time = q.new_zeros(len(q))
        self.history = q.new_zeros(self.window, len(q), 35)
        self.yaw_ok = self.active.clone()
        self.yaw_history = None
        self.trial_yaw = None
        if "gyro_z_rms" in params:
            self._enable_yaw_window(params["gyro_z_rms"])

    def enable_yaw_trial(self, rms_limit):
        """V26 evaluation only. Use the same signed-mean and RMS calculation as V27."""
        self._enable_yaw_window(rms_limit)
        self.trial_yaw = self.yaw_history

    def _enable_yaw_window(self, rms_limit):
        if not self.p["gyro_z"] < rms_limit < self.p["release_gyro"]:
            raise ValueError("Invalid Full Holding yaw RMS bound.")
        self.yaw_rms_limit = rms_limit
        self.yaw_history = self.history.new_zeros(self.history.shape[:2])

    def reset(self, ids):
        super().reset(ids)
        self.yaw_ok[ids] = False
        if self.yaw_history is not None:
            self.yaw_history[:, ids] = 0
        self.window_span[ids] = 0
        self.capture_age[ids] = 0
        self.capture_fraction[ids] = 0
        self.peak_load[ids] = 0
        self.state_time[ids] = 0

    def advance(self, was_holding, holding, *args, **kwargs):
        super().advance(was_holding, holding, *args, **kwargs)
        same = was_holding & holding & ~self.entered & ~self.released
        self.state_time.copy_(torch.where(same, self.state_time + self.dt, 0.0))

    def _entry_checks(self, adjusting, q, applied, gyro, leg_velocity, roll_pitch, wheels):
        p = self.p
        # Nominal effort estimate, never a measured or continuous motor rating.
        load = p["nominal_kp"] * (applied - q) - p["nominal_kd"] * leg_velocity
        self.peak_load.copy_(load.abs().amax(1))
        extra = torch.stack(
            (
                gyro[:, :2].square().sum(1),
                gyro[:, 2].square(),
                gyro.square().sum(1),
                roll_pitch.abs().amax(1),
                leg_velocity.abs().amax(1),
                self.span,
                self.peak_load,
            ),
            1,
        )
        self.history[self.cursor].copy_(torch.cat((q, wheels, load, extra), 1))
        if self.yaw_history is not None:
            self.yaw_history[self.cursor].copy_(gyro[:, 2])
        self.cursor = (self.cursor + 1) % self.window
        lo, hi = torch.aminmax(self.history, dim=0)
        ranges = hi - lo
        effort = self.history[:, :, 16:28]
        avg_sq = effort.square().mean(0)
        variance = (avg_sq - effort.mean(0).square()).clamp_min(0)
        gyro_sq = self.history[:, :, 28:30].mean(0)
        if self.yaw_history is None:
            self.yaw_ok.copy_(gyro_sq[:, 1] <= p["gyro_z"] ** 2)
        else:
            self.yaw_ok.copy_(
                (gyro_sq[:, 1] <= self.yaw_rms_limit**2) & (self.yaw_history.mean(0).abs() <= p["gyro_z"])
            )
        body = (
            (gyro_sq[:, 0] <= p["gyro_xy"] ** 2)
            & self.yaw_ok
            & (hi[:, 30] < p["release_gyro"] ** 2)
            & (hi[:, 31] <= p["max_tilt"])
        )
        joint = (ranges[:, :12].amax(1) <= p["joint_range"]) & (hi[:, 32] <= p["joint_speed"])
        self.checks.copy_(
            torch.stack(
                (
                    body,
                    joint,
                    avg_sq.amax(1) <= p["load_rms"] ** 2,
                    hi[:, 34] <= p["load_peak"],
                    variance.amax(1) <= p["load_std"] ** 2,
                    ranges[:, 12:16].amax(1) <= p["wheel_range"],
                ),
                1,
            )
        )
        # A complete new window is required after each reset, release or ownership change.
        self.ready_motion.copy_(adjusting & (self.age >= max(self.minimum, self.window)) & self.checks.all(1))
        self.window_span.copy_(lo[:, 33])
        ready = self.ready_motion & (self.window_span >= p["min_span_m"])
        self.capture_age.copy_(torch.where(ready, self.capture_age + 1, 0))
        self.capture_fraction.copy_((self.capture_age / self.capture_steps).clamp_max(1))
        self.entered.copy_(self.capture_age > self.capture_steps)


def holding_mapping(env):
    term = env.command_manager.get_term("base_velocity")
    if getattr(term.full_hold, "active_legs", False):
        wheel = term.controller.holding
        stable = term.full_hold.active
        return torch.stack((~wheel, wheel & ~stable, wheel & stable), dim=1).float()
    return torch.cat((term.controller.mapping_observation(), term.full_hold.active[:, None].float()), 1)
