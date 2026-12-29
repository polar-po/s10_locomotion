"""Training-only motion and actuator statistics. No diagnostic signal enters control or PPO."""

import torch

MODES = ("move", "brake", "wheel", "recovery", "full")
JOINTS = tuple(f"{leg}_{joint}" for leg in ("fl", "fr", "hl", "hr") for joint in ("hipx", "hipy", "knee"))
TURN_GROUPS = ("pivot_left", "pivot_right", "forward_left", "forward_right", "reverse_left", "reverse_right")


class ReversalCounters:
    """Count consecutive 200 Hz torque sign changes in native actuator order."""

    def __init__(self, reference, order, dt):
        self.dt = dt
        self.mode_ids = torch.arange(5, device=reference.device)
        self.order = order
        self.contact_indices = torch.as_tensor(order, device=reference.device)
        self.last_target = torch.zeros_like(reference)
        self.last_flip = torch.zeros_like(reference, dtype=torch.bool)
        self.previous_mode = torch.full_like(reference[:, 0], -1, dtype=torch.long)
        self.mode = self.previous_mode.clone()
        self.near_transition = self.mode.bool().zero_()
        self.contact_start = torch.zeros_like(reference, dtype=torch.bool)
        self.last_contact = torch.zeros_like(reference[:, :4], dtype=torch.bool)
        self.known = self.near_transition.clone()
        self.axis = reference.new_zeros(12, dtype=torch.long)
        self.by_mode = reference.new_zeros((5, 2), dtype=torch.long)
        self.events = reference.new_zeros(4, dtype=torch.long)

    def clear(self):
        self.reset(slice(None))
        self.axis.zero_()
        self.by_mode.zero_()
        self.events.zero_()

    def reset(self, ids):
        self.last_target[ids] = 0
        self.last_flip[ids] = False
        self.known[ids] = False
        self.previous_mode[ids] = -1
        self.contact_start[ids] = False
        self.near_transition[ids] = False

    def begin(self, term):
        # Called once per policy interval before the four motor updates.
        mode = torch.where(term.full_hold.active, 4, torch.where(term.stop, term.controller.state, 0))
        self.mode.copy_(mode)
        self.near_transition.copy_((self.previous_mode >= 0) & (self.previous_mode != mode))
        self.previous_mode.copy_(mode)

    def contact(self, contact, valid):
        # Last measured 50 Hz onset. This identifies temporal proximity, not a cause.
        rise = contact & ~self.last_contact & (valid & self.known)[:, None]
        self.contact_start[:, self.contact_indices] = rise.repeat_interleave(3, dim=1)
        self.last_contact.copy_(contact)
        self.known.copy_(valid)

    def sample(self, flip, target):
        stable = (target - self.last_target).abs() <= 1e-5
        self.axis.add_(flip.sum(0))
        groups = self.mode[:, None] == self.mode_ids
        self.by_mode[:, 0].add_(groups.sum(0))
        self.by_mode[:, 1].add_((groups * flip.sum(1, keepdim=True)).sum(0))
        self.events.add_(
            torch.stack(
                (
                    (flip & stable).sum(),
                    (flip & self.last_flip).sum(),
                    (flip & self.near_transition[:, None]).sum(),
                    (flip & self.contact_start).sum(),
                )
            )
        )
        self.last_flip.copy_(flip)
        self.last_target.copy_(target)

    def counters(self):
        values = {f"flip_{name}": self.axis[i] for name, i in zip(JOINTS, self.order, strict=True)}
        for name, (samples, flips) in zip(MODES, self.by_mode, strict=True):
            values["flip_" + name] = flips
            values["ticks_" + name] = samples
        for key, value in zip(("fixed", "repeat", "transition", "contact"), self.events, strict=True):
            values["flip_" + key] = value
        return values


class MotionCounters:
    def __init__(self, env, live):
        fields = (
            "frames",
            "span",
            "skew",
            "width",
            "front",
            "rear",
            "vx_sq",
            "yaw_sq",
            "three_or_fewer",
            "hipx_sq",
            "roll_sq",
        )
        self.turn = torch.zeros((len(TURN_GROUPS), len(fields)), device=env.device, dtype=torch.float64)
        for name, cols in zip(TURN_GROUPS, self.turn.unbind(), strict=True):
            live.update({f"shape_{name}_{key}": v for key, v in zip(fields, cols.unbind(), strict=True)})
        self.walking = env.cfg.commands.base_velocity.walking
        if self.walking:
            keys = (
                "frames",
                "vy_sq",
                "support",
                "loaded",
                "spin",
                "speed",
                "swing",
                "free",
                "clearance",
                "diagonal",
                "stopping",
                "stopping_swing",
                "diagonal_match",
                "clearance_n",
            )
            self.walk = self.turn.new_zeros(len(keys))
            live.update({"walk_" + key: val for key, val in zip(keys, self.walk.unbind(), strict=True)})
        self.bounds = env.cfg.rewards.turn_geometry.params["width_bounds_m"]

    def sample(self, t, s, valid):
        from .sensor_measurements import tensor, wheel_longitudinal_geometry

        vx, vy, yaw = s["command"].unbind(1)
        active = valid & ~t.stop
        turn = active & (yaw.abs() >= 0.10)
        pivot = (vx.abs() < 0.05) & (vy.abs() < 0.05)
        centers = s["wheel_center_body_m"]
        a, b, c, d = wheel_longitudinal_geometry(centers)
        widths = centers[:, ::2, 1] - centers[:, 1::2, 1]
        lo, hi = self.bounds
        data = torch.stack(
            (
                torch.ones_like(vx),
                torch.minimum(a, b) < 0.36,
                torch.maximum(c, d) > 0.08,
                ((widths < lo) | (widths > hi)).any(1),
                *widths.unbind(1),
                (vx - s["velocity"][:, 0]).square(),
                (yaw - s["velocity"][:, 2]).square(),
                ~s["contact"].all(1),
                s["torque"][:, :12:3].square().mean(1),
                s["roll_pitch"][:, 0].square(),
            ),
            1,
        )
        group = torch.stack(
            [turn & direction & side for direction in (pivot, vx >= 0.05, vx <= -0.05) for side in (yaw > 0, yaw < 0)],
            1,
        )
        # A nonfinite observation on a terminated world must not contaminate other groups.
        finite = torch.isfinite(data).all(1, keepdim=True)
        self.turn.add_(group.float().T @ torch.where(finite, data, 0.0))
        if hasattr(self, "per_leg"):
            axes = s["torque"][:, :12:3].square()
            self.per_leg.add_(group.float().T @ torch.where(finite, axes, 0.0))
        if hasattr(self, "turn_support"):
            # Keep the existing contact definition and the reward's vertical load
            # criterion separate. Tangential forces can be large on a skid turn.
            load = s["turn_vertical_n"]
            contact_count = s["contact"].sum(1)
            loaded_count = (load >= self.min_load_n).sum(1)
            buckets = torch.stack(
                [bucket for count in (contact_count, loaded_count) for bucket in (count == 4, count == 3, count <= 2)],
                dim=1,
            )
            usable = finite & torch.isfinite(load).all(1, keepdim=True)
            self.turn_support.add_(group.float().T @ (buckets & usable).float())
        if self.walking:
            expected, _ = t.dynamic_gait_reference()
            moving = active & (t.gait_amplitude > 0)
            support = expected & moving[:, None]
            loaded = support & s["contact"]
            swing = ~expected & moving[:, None]
            spin = s["joint_velocity"][:, 12:].abs() * 0.081
            speed = tensor(t.robot.data.body_lin_vel_w)[:, t.wheel_ids, :2].norm(dim=2)
            gap = s["wheel_ground_clearance_approx_m"]
            clear = swing & torch.isfinite(gap)
            diagonal = swing.any(1)
            stopping = valid & t.stop & (t.gait_amplitude > 0)
            self.walk.add_(
                torch.stack(
                    (
                        moving.sum(),
                        torch.where(moving, (vy - s["velocity"][:, 1]).square(), 0).sum(),
                        support.sum(),
                        loaded.sum(),
                        torch.where(loaded, spin, 0).sum(),
                        torch.where(loaded, speed, 0).sum(),
                        swing.sum(),
                        (swing & ~s["contact"]).sum(),
                        torch.where(clear, gap, 0).sum(),
                        diagonal.sum(),
                        stopping.sum(),
                        (stopping & (~expected).any(1)).sum(),
                        (diagonal & (s["contact"] == expected).all(1)).sum(),
                        clear.sum(),
                    )
                )
            )


class DetailedReversals(ReversalCounters):
    """V26 training only. Keep one largest adjacent jump per rollout on device."""

    contexts = (
        "p_abs",
        "d_abs",
        "qd_abs",
        "d_larger",
        "clipped",
        "loaded",
        "delay_ms",
        "kp",
        "kd",
        "strength",
        "flat",
        "rough",
        "slope",
        "mixed",
        "unknown",
    )
    example_keys = (
        "jump",
        "axis",
        "before",
        "after",
        "p",
        "d",
        "qd",
        "target_delta",
        "delay_ms",
        "surface",
        "loaded",
        "clipped",
        "kp",
        "kd",
        "strength",
        "mode",
    )

    def __init__(self, reference, order, dt):
        super().__init__(reference, order, dt)
        self.sums = reference.new_zeros(len(self.contexts), dtype=torch.float64)
        self.example = reference.new_zeros(len(self.example_keys))
        self.axis_id = self.contact_indices.argsort().expand_as(reference)
        self.loaded = torch.zeros_like(reference, dtype=torch.bool)
        self.surface = torch.full_like(self.mode, 4)

    def reset(self, ids):
        super().reset(ids)
        self.loaded[ids] = False
        self.surface[ids] = 4

    def clear(self):
        super().clear()
        self.sums.zero_()
        self.example.zero_()

    def begin(self, term):
        super().begin(term)
        self.surface.copy_(term.surface)

    def contact(self, contact, valid):
        super().contact(contact, valid)
        self.loaded[:, self.contact_indices] = (contact & valid[:, None]).repeat_interleave(3, 1)

    def sample_pd(self, flip, motor, q, qd):
        # Same delayed setpoint, bias and randomized gains as RandomPDActuator.
        # P and D are pre-saturation. Before/after are actual applied torques.
        p = motor.random_stiffness * (motor.applied_target - (q + motor.pos_bias))
        d = motor.computed_effort - p
        now = motor.applied_effort
        clipped = (motor.computed_effort * motor.motor_strength - now).abs() > 1e-5
        delay = motor.positions_delay_buffer.time_lags[:, None] * (1000.0 * self.dt)
        surface = self.surface[:, None]
        kp, kd, strength = motor.random_stiffness, motor.random_damping, motor.motor_strength
        items = (
            p.abs(),
            d.abs(),
            qd.abs(),
            d.abs() > p.abs(),
            clipped,
            self.loaded,
            delay,
            kp,
            kd,
            strength,
            *(surface == i for i in range(5)),
        )
        self.sums.add_(torch.stack([torch.where(flip, v, 0).sum() for v in items]))
        jump = torch.where(flip, (now - motor.last_torque).abs(), 0.0)
        idx = jump.flatten().argmax().view(1)
        cols = (
            jump,
            self.axis_id,
            motor.last_torque,
            now,
            p,
            d,
            qd,
            motor.applied_target - self.last_target,
            delay,
            surface,
            self.loaded,
            clipped,
            kp,
            kd,
            strength,
            self.mode[:, None],
        )
        # No .item()/nonzero() synchronization in the 200 Hz motor path.
        row = torch.stack([v.expand_as(now).reshape(-1).gather(0, idx)[0] for v in cols])
        self.example.copy_(torch.where(row[0] > self.example[0], row, self.example))

    def counters(self):
        values = super().counters()
        values.update(zip(("flip_context_" + name for name in self.contexts), self.sums.unbind(), strict=True))
        return values

    def take_example(self):
        row = self.example.tolist()
        self.example.zero_()
        return dict(zip(("flip_example_" + k for k in self.example_keys), row, strict=True)) if row[0] else {}


class WalkReversals(DetailedReversals):
    """V27. Pair each motor sample with the last policy boundary, in native actuator order."""

    groups = (
        "reset",
        "running",
        "touchdown",
        "liftoff",
        "swing",
        "swing_free",
        "kp_low",
        "kp_high",
        "kd_low",
        "kd_high",
        "lag0",
        "lag5",
        "lag10",
        "lag15",
        "lag20",
        "lag25",
    )

    def __init__(self, reference, order, dt):
        super().__init__(reference, order, dt)
        self.lift = torch.zeros_like(self.loaded)
        self.tags = self.loaded.new_zeros((len(self.groups), *reference.shape))
        self.pending = reference.new_zeros(reference.shape, dtype=torch.int32)
        self.samples = reference.new_zeros((), dtype=torch.long)
        self.totals = self.samples.new_zeros((len(self.groups), 2))
        self.restart = self.loaded.new_zeros((2, len(reference)))
        self.jump = reference.new_zeros(len(reference))
        self.shock = reference.new_zeros((2, 2), dtype=torch.float64)
        self.zero_start = self.samples.clone()
        # Logical HL/HR knee indices mapped once into the native motor array.
        self.knees = self.contact_indices[8::3]
        self.knee_bins = self.samples.new_zeros((4, 2, 2))

    def reset(self, ids):
        super().reset(ids)
        self.lift[ids] = False
        # Pending PD ticks still belong to the completed interval. Do not
        # discard them when the scene resets a subset before the next begin().

    def clear(self):
        super().clear()
        for data in (
            self.tags,
            self.pending,
            self.samples,
            self.totals,
            self.restart,
            self.jump,
            self.shock,
            self.zero_start,
            self.knee_bins,
        ):
            data.zero_()

    def contact(self, contact, valid):
        fall = ~contact & self.last_contact & (valid & self.known)[:, None]
        self.lift[:, self.contact_indices] = fall.repeat_interleave(3, 1)
        super().contact(contact, valid)

    def _flush(self):
        # Reduce by group at 50 Hz. Snapshot tags remain fixed for all four PD
        # samples, even if contact, episode or motor randomization changes next.
        self.totals[:, 0].add_(self.tags.sum((1, 2), dtype=torch.int32) * self.samples)
        self.totals[:, 1].add_((self.tags * self.pending).sum((1, 2), dtype=torch.int32))
        self.shock[:, 0].add_(self.restart.sum(1) * (self.samples > 0))
        self.shock[:, 1].add_((self.restart * self.jump).sum(1))
        self.pending.zero_()
        self.samples.zero_()
        self.jump.zero_()

    def begin(self, term):
        self._flush()
        first = self.previous_mode < 0
        self.restart[0].copy_((self.previous_mode == 2) & ~term.stop)
        self.restart[1].copy_((self.previous_mode == 4) & ~term.stop)
        super().begin(term)
        support, _ = term.dynamic_gait_reference()
        swing = (~support & (term.gait_amplitude > 0)[:, None]).repeat_interleave(3, 1)
        self.tags[4, :, self.contact_indices] = swing
        motor = term.full_hold.leg_action.motor
        kp_low = motor.random_stiffness < term.full_hold.p["nominal_kp"]
        kd_low = motor.random_damping < term.full_hold.p["nominal_kd"]
        lag = motor.positions_delay_buffer.time_lags[:, None]
        self.tags[0].copy_(first[:, None])
        self.tags[1].copy_(~first[:, None])
        self.tags[2].copy_(self.contact_start)
        self.tags[3].copy_(self.lift)
        self.tags[5].copy_(self.tags[4] & ~self.loaded & self.known[:, None])
        self.tags[6:10].copy_(torch.stack((kp_low, ~kp_low, kd_low, ~kd_low)))
        for i in range(6):
            self.tags[10 + i].copy_(lag == i)

    def sample_pd(self, flip, motor, q, qd):
        super().sample_pd(flip, motor, q, qd)
        # Count exposure on the same 200 Hz tick as each reversal. Swing and
        # contact are the most recent policy-boundary observations (50 Hz).
        angle = q.index_select(1, self.knees).abs()
        kd = motor.random_damping.index_select(1, self.knees)
        free = self.tags[5].index_select(1, self.knees) & (self.mode == 0)[:, None] & ~self.tags[0, :, :1]
        valid = free & torch.isfinite(angle) & torch.isfinite(kd)
        high = kd >= 1.70
        extended = angle < torch.pi / 4
        bins = valid & torch.stack((~high & ~extended, ~high & extended, high & ~extended, high & extended))
        hits = bins & flip.index_select(1, self.knees)
        self.knee_bins.add_(torch.stack((bins, hits), -1).sum(1, dtype=torch.int32))
        zero = (motor.applied_target == 0).all(1)
        self.zero_start.add_((self.tags[0, :, 0] & zero & (self.samples == 0)).sum())
        self.pending.add_(flip)
        self.samples.add_(1)
        delta = (motor.applied_effort - motor.last_torque).abs().amax(1)
        self.jump.copy_(torch.maximum(self.jump, delta))

    def counters(self):
        self._flush()
        values = super().counters()
        values["reset_zero_leg_target"] = self.zero_start
        for name, row in zip(("low_bent", "low_open", "high_bent", "high_open"), self.knee_bins, strict=True):
            for leg, (ticks, hits) in zip(("hl", "hr"), row, strict=True):
                values[f"knee_bin_{leg}_{name}_ticks"] = ticks
                values[f"knee_bin_{leg}_{name}_hits"] = hits
        for label, (axes, flips) in zip(self.groups, self.totals, strict=True):
            values[f"exposure_{label}"] = axes
            values[f"reversals_{label}"] = flips
        for label, (count, total) in zip(("wheel", "full"), self.shock, strict=True):
            values[f"restart_{label}_count"] = count
            values[f"restart_{label}_jump_sum"] = total
        return values


class WalkLegDiagnostics:
    """Straight travel only. Never concatenate incomplete swings across commands or resets."""

    def __init__(self, reference, live):
        self.active = torch.zeros_like(reference, dtype=torch.bool)
        self.peak = torch.zeros_like(reference)
        self.last_command = reference.new_zeros((len(reference), 3))
        fields = ("frames", "outward", "hipx", "knee_abs", "hipx_sq", "swing", "free", "cycles", "valid", "peak", "low")
        self.totals = reference.new_zeros((2, len(fields), 4), dtype=torch.float64)
        for direction, row in zip(("forward", "backward"), self.totals.unbind(), strict=True):
            for name, legs in zip(fields, row.unbind(), strict=True):
                for leg, value in zip(("fl", "fr", "hl", "hr"), legs.unbind(), strict=True):
                    live[f"gait_leg_{direction}_{leg}_{name}"] = value

    def reset(self, ids):
        self.active[ids] = False
        self.peak[ids] = 0
        self.last_command[ids] = 0

    def sample(self, snapshot, q, direction, same, support, previous):
        command = snapshot["command"]
        continuous = (same & (command == self.last_command).all(1))[:, None]
        start = continuous & previous & ~support
        done = continuous & self.active & support
        measured = done & torch.isfinite(self.peak)
        swing = ~support
        outward = snapshot["wheel_lateral_outward_offset_m"]
        hipx, knee = q[:, ::3], q[:, 2::3].abs()
        torque_sq = snapshot["torque"][:, :12:3].square()
        posture = torch.stack((outward, hipx, knee, torque_sq), 1)
        good = torch.isfinite(posture).all(1)
        data = torch.cat(
            (
                good[:, None],
                torch.where(good[:, None], posture, 0.0),
                torch.stack(
                    (
                        swing,
                        swing & ~snapshot["contact"],
                        done,
                        measured,
                        torch.where(measured, self.peak, 0.0),
                        measured & (self.peak < 0.03),
                    ),
                    1,
                ),
            ),
            1,
        )
        masks = torch.stack((direction > 0, direction < 0))
        self.totals.add_((masks.to(data.dtype) @ data.flatten(1)).view_as(self.totals))
        # A missing plane anywhere in a swing invalidates that peak, not the
        # total cycle count. The landing frame belongs to the next stance.
        gap = snapshot["wheel_ground_clearance_approx_m"]
        self.peak.copy_(torch.where(start, gap, torch.maximum(self.peak, gap)))
        self.active.copy_(start | (continuous & self.active & swing))
        self.last_command.copy_(command)


class DetailedMotion(MotionCounters):
    """Per-leg turning load, Drive support distribution and Walk stance sweep."""

    def __init__(self, env, live):
        super().__init__(env, live)
        self.per_leg = self.turn.new_zeros((len(TURN_GROUPS), 4))
        for name, cols in zip(TURN_GROUPS, self.per_leg.unbind(), strict=True):
            for leg, val in zip(("fl", "fr", "hl", "hr"), cols.unbind(), strict=True):
                live[f"shape_{name}_{leg}_sq"] = val
        if not self.walking:
            self.min_load_n = env.cfg.rewards.turning_support.params["min_load_n"]
            fields = ("contact4", "contact3", "contact_le2", "loaded4", "loaded3", "loaded_le2")
            self.turn_support = self.turn.new_zeros((len(TURN_GROUPS), len(fields)))
            for name, cols in zip(TURN_GROUPS, self.turn_support.unbind(), strict=True):
                live.update({f"shape_{name}_{k}": v for k, v in zip(fields, cols.unbind(), strict=True)})
        if self.walking:
            lateral_fields = ("frames", "command", "actual", "error_sq", "vx_sq", "yaw_sq", "hipx_sq")
            self.lateral = self.turn.new_zeros((2, len(lateral_fields)))
            for side, row in zip(("left", "right"), self.lateral.unbind(), strict=True):
                live.update({f"lateral_{side}_{k}": v for k, v in zip(lateral_fields, row.unbind(), strict=True)})
            self.previous = torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.bool)
            self.started = torch.zeros_like(self.previous)
            self.direction = torch.zeros(env.num_envs, device=env.device)
            self.start_x = torch.zeros_like(self.previous, dtype=torch.float32)
            self.last_x = torch.zeros_like(self.start_x)
            self.legs = WalkLegDiagnostics(self.start_x, live)
            if getattr(env.cfg, "stage1_revision", None) == 28:
                p = env.cfg.rewards.posture.params
                self.knee_params = (p["knee_onset_rad"], p["knee_cost_per_leg"])
                names = ("move_frames", "below_fl", "below_fr", "below_hl", "below_hr", "extra_sum")
                self.knee_totals = self.turn.new_zeros(len(names))
                live.update({f"knee_{k}": v for k, v in zip(names, self.knee_totals.unbind(), strict=True)})
            self.walk_totals = {}
            for group in ("forward", "backward"):
                for key in ("frames", "cmd", "actual", "pitch_sq", "loaded", "absolute", "slip_n", "slip"):
                    self.walk_totals[group + "_" + key] = self.turn.new_zeros(())
                for leg in ("fl", "fr", "hl", "hr"):
                    for key in ("n", "sweep"):
                        self.walk_totals[group + "_" + leg + "_" + key] = self.turn.new_zeros(())
            live.update({"stride_" + key: v for key, v in self.walk_totals.items()})

    def reset(self, ids):
        if self.walking:
            self.previous[ids] = False
            self.started[ids] = False
            self.direction[ids] = 0
            self.legs.reset(ids)

    def sample(self, t, s, valid):
        if hasattr(t, "walk_requested"):
            # Stage2 logs independent Drive and transition totals. Keep this
            # inherited Walk report free of wheel-only and hand-off samples.
            valid = valid & t.walk_requested & ~t.transition_active
        super().sample(t, s, valid)
        if not self.walking:
            return
        from .sensor_measurements import tensor
        from .tasks.locomotion.config.s10.stage1.commands import pure_lateral
        from .tasks.locomotion.config.s10.stage1.signals import wheel_motion_diagnostics

        _, absolute, _ = wheel_motion_diagnostics(t.robot.data, t.wheel_ids, t.wheel_joint_ids)
        vx, vy, yaw = s["command"].unbind(1)
        # Count onset, but stop at command release. Keep the two directions separate.
        actual_vx, actual_vy, wz = s["velocity"].unbind(1)
        hipx_sq = s["torque"][:, :12:3].square().mean(1)
        data = torch.stack(
            (torch.ones_like(vy), vy, actual_vy, (actual_vy - vy).square(), actual_vx.square(), wz.square(), hipx_sq),
            dim=1,
        )
        lateral = valid & ~t.stop & pure_lateral(s["command"]) & torch.isfinite(data).all(1)
        sides = torch.stack((lateral & (vy > 0), lateral & (vy < 0)))
        self.lateral.add_(sides.float() @ torch.where(lateral[:, None], data, 0.0))
        x = s["wheel_center_body_m"][..., 0]
        straight = valid & ~t.stop & (vx.abs() >= 0.05) & (vy.abs() < 0.05) & (yaw.abs() < 0.10)
        straight &= (t.gait_amplitude >= 0.999) & torch.isfinite(x).all(1)
        direction = torch.where(straight, vx.sign(), 0.0)
        same = (direction != 0) & (direction == self.direction)
        support, _ = t.dynamic_gait_reference()
        q = tensor(t.robot.data.joint_pos)[:, t.leg_ids]
        self.legs.sample(s, q, direction, same, support, self.previous)
        if hasattr(self, "knee_totals"):
            from .tasks.locomotion.config.s10.stage1.rewards_v28 import knee_extension

            knee = q[:, 2::3]
            moving, deficit, cost = knee_extension(t, knee, *self.knee_params)
            usable = valid & moving & torch.isfinite(knee).all(1)
            below = (usable[:, None] & (deficit > 0)).sum(0)
            extra = torch.where(usable, cost, 0.0).sum()
            self.knee_totals.add_(torch.stack((usable.sum(), *below.unbind(), extra)))
        enter = same[:, None] & ~self.previous & support
        complete = same[:, None] & self.previous & ~support & self.started
        sweep = (self.start_x - self.last_x) * direction[:, None]
        slip = s["slip_approx"]
        for key, sign in (("forward", 1), ("backward", -1)):
            use = direction == sign
            loaded = support & s["contact"] & use[:, None]
            reliable = loaded & torch.isfinite(slip)
            values = dict(
                frames=use.sum(),
                cmd=torch.where(use, vx, 0.0).sum(),
                actual=torch.where(use, s["velocity"][:, 0], 0.0).sum(),
                pitch_sq=torch.where(use, s["roll_pitch"][:, 1].square(), 0.0).sum(),
                loaded=loaded.sum(),
                absolute=torch.where(loaded, absolute.abs() * 0.081, 0.0).sum(),
                slip_n=reliable.sum(),
                slip=torch.where(reliable, slip, 0.0).sum(),
            )
            done = complete & use[:, None]
            n = done.sum(0)
            total = torch.where(done, sweep, 0.0).sum(0)
            for i, leg in enumerate(("fl", "fr", "hl", "hr")):
                values[leg + "_n"], values[leg + "_sweep"] = n[i], total[i]
            for name, value in values.items():
                self.walk_totals[key + "_" + name].add_(value)
        self.start_x.copy_(torch.where(enter, x, self.start_x))
        self.started.copy_(enter | (same[:, None] & self.started & support))
        self.last_x.copy_(x)
        self.direction.copy_(direction)
        self.previous.copy_(support)
