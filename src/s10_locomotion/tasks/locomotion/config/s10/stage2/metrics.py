"""Stage2 rollout counters, separate from policy inputs, transitions and rewards."""

import torch

from s10_locomotion.drive_diagnostics import WalkReversals

MODES = ("Drive", "Walk", "DriveToWalk", "WalkToDrive")
DIRECTIONS = MODES[2:]


def groups(term):
    active = ~term.stop
    changing = term.transition_active & active
    stable = active & ~changing
    return torch.stack(
        (
            stable & ~term.walk_requested & (term.gait_amplitude <= 0),
            stable & term.walk_requested & (term.gait_amplitude >= 1 - 1e-6),
            changing & term.walk_requested,
            changing & ~term.walk_requested,
        )
    )


class ModeReversals(WalkReversals):
    """Assign all PD ticks to the locomotion command that produced the action."""

    def __init__(self, reference, order, dt):
        super().__init__(reference, order, dt)
        self.routes = self.tags.new_zeros((len(MODES), len(reference)))
        self.mode_totals = self.samples.new_zeros((len(MODES), 2))

    def begin(self, term):
        super().begin(term)  # flush previous interval first, including any terminal ticks
        self.routes.copy_(groups(term))

    def _flush(self):
        self.mode_totals[:, 0].add_(self.routes.sum(1) * self.samples * self.pending.shape[1])
        self.mode_totals[:, 1].add_((self.routes * self.pending.sum(1)).sum(1))
        super()._flush()

    def clear(self):
        super().clear()
        self.routes.zero_()
        self.mode_totals.zero_()

    def counters(self):
        values = super().counters()
        for mode, (ticks, flips) in zip(MODES, self.mode_totals, strict=True):
            values[f"unified/{mode}/axis_ticks"] = ticks
            values[f"unified/{mode}/flips"] = flips
        return values


class ModeMetrics:
    """State transitions occur after sampling the previous completed control interval."""

    def __init__(self, ref, dt, live, *, active_legs=False):
        def block(labels, names):
            buf = torch.zeros((len(labels), len(names)), dtype=torch.float64, device=ref.device)
            for label, row in zip(labels, buf.unbind(), strict=True):
                for name, cell in zip(names, row.unbind(), strict=True):
                    live[f"unified/{label}/{name}"] = cell
            return buf

        self.stable = None
        if active_legs:
            self.stable = block(
                ("Stable",),
                (
                    "frames",
                    "leg_speed_sq",
                    "leg_torque_sq",
                    "target_jump",
                    "jump_frames",
                    "anchored_frames",
                    "pose_drift_rad",
                    "over_release",
                ),
            )[0]
        self.dt = dt
        self.steps = round(2.0 / dt)
        self.motion = block(
            MODES,
            (
                "frames",
                "vx_sq",
                "vy_sq",
                "yaw_sq",
                "contact4",
                "contact_le2",
                "contact_match",
                "hipx_sq",
                "tilt_sq",
                "terrain",
                "turns",
                "turn_yaw_sq",
                "forward",
                "forward_sq",
                "backward",
                "backward_sq",
                "lateral",
                "lateral_sq",
            ),
        )
        self.transitions = block(
            DIRECTIONS,
            (
                "starts",
                "complete",
                "seconds",
                "aborted",
                "failed",
                "censored",
                "alive_2s",
                "lost_2s",
                "censored_2s",
                "peak_speed_error",
                "peak_yaw_error",
                "peak_tilt_rad",
                "peak_torque_nm",
                "peak_target_jump_rad",
                "peak_acceleration",
            ),
        )
        self.hold = block(
            (*MODES, "Interrupted", "Initial"),
            (
                "stops",
                "wheel",
                "full",
                "full_by_5s",
                "recovery",
                "returned",
                "start_drive",
                "start_walk",
            ),
        )
        self.pending = ref.new_zeros(len(ref), dtype=torch.bool)
        self.destination = self.pending.clone()
        self.age = torch.zeros_like(ref)
        self.peaks = ref.new_zeros((len(ref), 6))
        self.watch = ref.new_zeros((2, len(ref)), dtype=torch.long)
        self.last_vel = ref.new_zeros((len(ref), 12))
        self.last_target = self.last_vel.clone()
        self.known = self.pending.clone()
        self.has_moved = self.pending.clone()
        self.prev_stop = self.pending.clone()
        self.seen_wheel = self.pending.clone()
        self.seen_full = self.pending.clone()
        self.prev_recovery = self.pending.clone()
        self.stop_seconds = torch.zeros_like(ref)
        self.origin = torch.zeros_like(ref, dtype=torch.long)
        self.last_motion = self.origin.clone()
        self.command_index = self.origin.clone()
        self.stop_ids = torch.arange(len(self.hold), device=ref.device)[:, None]

    def reset(self, ids, terminated, real):
        # The simulator resets before the next command update. Keep timeouts
        # separate from falls, including during the 2 s follow-up period.
        dest, running = self.destination[ids], self.pending[ids] & real[ids]
        outcomes = torch.stack((dest, ~dest)) & running
        follow = (self.watch[:, ids] > 0) & real[ids]
        failed = terminated[ids]
        self.transitions[:, 4] += (outcomes & failed).sum(1)
        self.transitions[:, 5] += (outcomes & ~failed).sum(1)
        self.transitions[:, 7] += (follow & failed).sum(1)
        self.transitions[:, 8] += (follow & ~failed).sum(1)
        self.watch[:, ids] = 0
        for value in (
            self.pending,
            self.age,
            self.peaks,
            self.known,
            self.has_moved,
            self.prev_stop,
            self.seen_full,
            self.seen_wheel,
            self.prev_recovery,
            self.stop_seconds,
            self.origin,
            self.last_motion,
            self.command_index,
        ):
            value[ids] = 0

    def boundary(self, t):
        mode = t.mode
        previous = torch.stack((self.destination, ~self.destination))
        self.transitions[:, 3] += (previous & self.pending & mode.aborted).sum(1)
        self.pending &= ~mode.aborted
        self.destination.copy_(torch.where(mode.entered, mode.request, self.destination))
        dest = torch.stack((self.destination, ~self.destination))
        self.transitions[:, 0] += (dest & mode.entered).sum(1)
        immediate_stop = mode.entered & ~mode.active & ~mode.completed
        self.transitions[:, 3] += (dest & immediate_stop).sum(1)
        self.pending |= mode.entered & ~immediate_stop
        self.age.masked_fill_(mode.entered, 0)
        self.peaks.masked_fill_(mode.entered[:, None], 0)
        self.age += self.pending * self.dt
        done = dest & mode.completed & self.pending
        self.transitions[:, 1] += done.sum(1)
        self.transitions[:, 2] += (done * self.age).sum(1)
        self.transitions[:, 9:] += done.float() @ self.peaks
        self.transitions[:, 8] += (done & (self.watch > 0)).sum(1)
        self.watch.masked_fill_(done, self.steps)
        self.pending &= ~mode.completed

        # Only natural stops; never compare a prepared latch with a natural capture.
        natural = (t.scenario == 1) | (t.scenario == 2)
        stop = t.stop & natural
        onset = stop & ~self.prev_stop
        origin = torch.where(self.has_moved, self.last_motion, 5)
        self.origin.copy_(torch.where(onset, torch.where(immediate_stop, 4, origin), self.origin))
        self.stop_seconds.copy_(torch.where(onset, 0.0, self.stop_seconds + self.dt))
        self.seen_wheel &= ~onset
        self.seen_full &= ~onset
        recovery = t.controller.state == t.controller.RECOVERY
        wheel = stop & t.controller.holding & ~self.seen_wheel
        full = stop & t.full_hold.active & ~self.seen_full
        restart = self.prev_stop & ~t.stop
        values = torch.stack(
            (
                onset,
                wheel,
                full,
                full & (self.stop_seconds <= 5.00001),
                stop & recovery & ~self.prev_recovery,
                stop & t.controller.holding & self.prev_recovery,
                restart & ~mode.request,
                restart & mode.request,
            ),
            1,
        )
        self.hold += (self.stop_ids == self.origin).float() @ values.float()
        self.seen_wheel |= wheel
        self.seen_full |= full
        self.prev_recovery.copy_(recovery)
        self.prev_stop.copy_(stop)
        self.has_moved |= ~t.stop
        motion = torch.where(mode.active, 4, torch.where(mode.request, 1, 0))
        motion = torch.where(mode.completed, torch.where(mode.request, 2, 3), motion)
        # Attribute the stop following a completed switch until a new command is sampled.
        update = mode.active | mode.completed | restart | (self.command_index != t.command_counter)
        self.last_motion.copy_(torch.where(~t.stop & (update | (self.last_motion < 2)), motion, self.last_motion))
        self.command_index.copy_(t.command_counter)

    def sample(self, t, s, valid):
        self.transitions[:, 6] += ((self.watch == 1) & valid).sum(1)
        self.watch.sub_((valid & (self.watch > 0)).long())
        err = (s["command"] - s["velocity"]).abs()
        tilt = s["roll_pitch"].norm(dim=1)
        target = s["leg_pd_applied_rad"]
        velocity = s["joint_velocity"][:, :12]
        jump = (target - self.last_target).abs().amax(1)
        if self.stable is not None:
            h = t.full_hold
            stable = valid & h.active
            anchored = valid & h.first_stable_valid & t.controller.holding
            drift = (s["leg_position_rad"] - h.first_stable_pose).abs().amax(1)
            jumps = stable & self.known
            self.stable.add_(
                torch.stack(
                    (
                        stable.sum(),
                        torch.where(stable, velocity.square().mean(1), 0.0).sum(),
                        torch.where(stable, s["torque"][:, :12].square().mean(1), 0.0).sum(),
                        torch.where(jumps, jump, 0.0).sum(),
                        jumps.sum(),
                        anchored.sum(),
                        torch.where(anchored, drift, 0.0).sum(),
                        (anchored & (drift >= h.p["release_joint"])).sum(),
                    )
                )
            )
        acceleration = (velocity - self.last_vel).abs().amax(1) / self.dt
        peak = torch.stack(
            (
                err[:, :2].norm(dim=1),
                err[:, 2],
                tilt,
                s["torque"].abs().amax(1),
                jump * self.known,
                acceleration * self.known,
            ),
            1,
        )
        self.peaks.copy_(
            torch.where((valid & self.pending)[:, None], torch.maximum(self.peaks, peak.nan_to_num()), self.peaks)
        )
        self.last_target.copy_(target)
        self.last_vel.copy_(velocity)
        self.known.copy_(valid)
        expected, _ = t.dynamic_gait_reference()
        vx, vy, yaw = s["command"].unbind(1)
        turn = yaw.abs() >= 0.1
        straight = ~turn & (vy.abs() < 0.05)
        fwd, back = straight & (vx >= 0.05), straight & (vx <= -0.05)
        side = ~turn & (vx == 0) & (vy.abs() >= 0.05)
        sq = err.square()
        data = torch.stack(
            (
                torch.ones_like(vx),
                *sq.unbind(1),
                s["contact"].all(1),
                s["contact"].sum(1) <= 2,
                (s["contact"] == expected).all(1),
                s["torque"][:, :12:3].square().mean(1),
                tilt.square(),
                s["terrain_level"],
                turn,
                turn * sq[:, 2],
                fwd,
                fwd * sq[:, 0],
                back,
                back * sq[:, 0],
                side,
                side * sq[:, 1],
            ),
            1,
        )
        use = groups(t) & valid & torch.isfinite(data).all(1)
        self.motion += use.float() @ data.nan_to_num()
