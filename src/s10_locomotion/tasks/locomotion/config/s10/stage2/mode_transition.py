"""Batched intent, actuator hand-off and command bounds. No simulator state is used."""

import torch

from ..stage1.commands import stopped

DRIVE_LIMITS = (1.5, 0.0, 1.0)
WALK_LIMITS = (1.0, 0.25, 0.8)


class ModeTransition:
    """Keep the next requested mode separate from the mode exposed to the Actor at rest."""

    def __init__(self, command):
        self.target = torch.zeros_like(command[:, 0], dtype=torch.bool)
        self.request = self.target.clone()
        self.active = self.target.clone()
        self.entered = self.target.clone()
        self.completed = self.target.clone()
        self.aborted = self.target.clone()
        self.previous = torch.zeros_like(command)
        self.start = self.previous.clone()
        self.remaining = command[:, 0].new_zeros(len(command))
        self.drive = command.new_tensor(DRIVE_LIMITS)
        self.walk = command.new_tensor(WALK_LIMITS)

    def reset(self, ids, walk=False):
        self.target[ids] = walk
        self.request[ids] = walk
        self.previous[ids] = 0
        self.start[ids] = 0
        self.remaining[ids] = 0
        for flag in (self.active, self.entered, self.completed, self.aborted):
            flag[ids] = False

    def update(self, raw, gait, dt, feasible, extended=False, *, stop_request=None):
        """Resolve the command before advancing the single shared wheel/hold state machine.

        Drive to Walk first sheds command speed outside the gait workspace. Walk to
        Drive finishes any swing while the lateral component goes to zero. An explicit
        stop preempts both. A mode-only change at rest cannot move a leg or release PD.
        """
        # Evaluation ramps can cross zero without a stop request. Respect the
        # caller's separate stop signal for those transient sub-deadband samples.
        quiet = stopped(raw)
        stop = quiet if stop_request is None else stop_request
        shaped = quiet & ~stop
        moving = ~stopped(self.previous)
        drive = raw.clamp(-self.drive, self.drive) if not extended else raw * (self.drive > 0)
        # If only an unsupported y input arrives while parked, keep intent
        # queued rather than changing the Actor input in the middle of a hold.
        stop = stop | (~moving & ~self.target & stopped(drive) & ~shaped)
        changed = ~stop & (self.target != self.request)
        self.entered.copy_(changed & moving)
        self.aborted.copy_(self.active & (changed | stop))
        self.active.copy_((self.active & ~self.aborted) | self.entered)
        self.request.copy_(torch.where(stop, self.request, self.target))

        # During a faster-than-Walk entry, first approach the feasible projection
        # of the old Drive command. Never interpolate unrelated commands through zero.
        self.start.copy_(torch.where(changed[:, None], self.previous, self.start))
        entry, walk = feasible(torch.cat((self.start, raw)).clamp(-self.walk, self.walk)).chunk(2)
        if extended:
            # UI range extensions are explicit extrapolation experiments.
            walk = raw
        needs_slowdown = ((entry - self.start).abs() > 1e-5).any(1)
        needs_side_stop = self.start[:, 1].abs() > 1e-6
        ramp = self.entered & torch.where(self.request, needs_slowdown, needs_side_stop)
        self.remaining.copy_(torch.where(changed | stop, ramp.float(), self.remaining))
        self.remaining.sub_(dt / gait.transition_s).clamp_min_(0)
        self.remaining.masked_fill_(self.remaining < 1e-6, 0)
        decel = (self.remaining > 0) & self.request
        command = torch.where(self.request[:, None], walk, drive)
        # Limit Drive requests while the clock is still retiring. Avoid a yaw
        # or longitudinal surge before the last diagonal swing has finished.
        retiring = ~self.request & (gait.amplitude > 0)
        command[:, 1] += torch.where(~self.request, self.start[:, 1] * self.remaining, 0.0)
        # All three axes enter the same workspace projection, including the
        # fading lateral request in a combined turn.
        command = torch.where(retiring[:, None], feasible(command.clamp(-self.walk, self.walk)), command)
        command = torch.where(decel[:, None], torch.lerp(entry, self.start, self.remaining[:, None]), command)
        at_rest = stop | (stopped(command) & ~shaped)
        command.masked_fill_(at_rest[:, None], 0.0)
        self.aborted |= self.active & at_rest
        self.active &= ~at_rest
        self.remaining.masked_fill_(at_rest, 0)
        # This stop flag is for the gait only. It must never be passed to the wheel controller.
        retire_clock = at_rest | ~self.request | decel
        gait.update(command.masked_fill((retire_clock & (gait.amplitude <= 0))[:, None], 0.0), retire_clock, dt)
        reached = torch.where(self.request, gait.amplitude >= 1 - 1e-6, gait.amplitude <= 0)
        self.completed.copy_(self.active & reached & (self.remaining <= 0))
        self.active &= ~self.completed
        self.previous.copy_(command)
        return command, at_rest
