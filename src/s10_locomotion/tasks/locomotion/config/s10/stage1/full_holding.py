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

    def reset(self, env_ids):
        super().reset(env_ids)
        self.frozen[env_ids] = False
        self.applied_target[env_ids] = 0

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
        self.held = torch.zeros_like(self.motor.frozen)
        self.previously_held = self.held.clone()
        self.previous_raw = torch.zeros_like(self.raw_actions)
        self.previous_target = torch.zeros_like(self.processed_actions)
        self.filter_gain = -math.expm1(-env.step_dt / env.cfg.full_hold["target_filter_s"])

    @property
    def applied_target(self):
        return self.motor.applied_target[:, self.order]

    def process_actions(self, actions):
        term = self._env.command_manager.get_term("base_velocity")
        h = term.full_hold
        self.previous_raw.copy_(self.raw_actions)
        self.previous_target.copy_(self.processed_actions)
        h.leg_action = self
        self.previously_held.copy_(self.held)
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
        if h.smooth_enabled:
            # Full masks the actor. Its old conditional mean cannot seed this
            # transition. Anchor both filters at the last physically held target.
            resume = (term.controller.holding & h.slow_release)[:, None]
            start = torch.where(resume, h.target, start)
            mean_start = torch.where(resume, h.target, mean_start)
            adjust = adjust | resume
        smooth = torch.lerp(start, self._processed_actions, self.filter_gain)
        trend = torch.lerp(mean_start, target, self.filter_gain)
        h.mean_target.copy_(torch.where(adjust, trend, target))
        requested = torch.where(adjust, smooth, self._processed_actions)
        self._processed_actions.copy_(torch.where(self.held[:, None], h.target, requested))
        self._raw_actions.copy_((self._processed_actions - self._offset) / self._scale)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.held[env_ids] = False
        self.previously_held[env_ids] = False
        self.motor.frozen[env_ids] = False
        self._processed_actions[env_ids] = 0
        self.previous_target[env_ids] = 0
        self.previous_raw[env_ids] = 0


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
        # Enabled only by V22 or the explicit V21 release comparison.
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


def holding_mapping(env):
    term = env.command_manager.get_term("base_velocity")
    return torch.cat((term.controller.mapping_observation(), term.full_hold.active[:, None].float()), 1)
