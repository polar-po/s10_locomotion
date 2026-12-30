"""Shared shaping of 50 Hz velocity requests for Stage2 and fixed-policy comparisons."""

import numpy as np
import torch

SHAPES = ("step", "ramp", "scurve", "accel_ramp")


ACCEL_SAMPLES = 21


class CommandShape:
    """Per-axis ramps span 21 samples. Symmetric shapes have 0.20 s group delay."""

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

    def sync_overridden_axes(self, mask, applied):
        """Resume acceleration from the delivered mode hand-off, never a hidden ramp."""
        for field in (self.value, self.goal, self.origin):
            field.copy_(torch.where(mask, applied, field))
        self.age.masked_fill_(mask, 0)

    def update(self, requested):
        if self.accel_only:
            # Per axis, pass braking immediately. Start increasing speed from
            # the current output, or from zero when the direction changes.
            changed = requested != self.goal
            start = torch.where(requested * self.value < 0, 0.0, self.value)
            start = torch.where(requested.abs() <= start.abs(), requested, start)
            self.origin.copy_(torch.where(changed, start, self.origin))
            self.goal.copy_(requested)
            self.age.copy_(torch.where(changed, 1, self.age + 1).clamp_max(ACCEL_SAMPLES))
            ramp = torch.lerp(self.origin, requested, self.age.to(requested.dtype) / ACCEL_SAMPLES)
            self.value.copy_(torch.where(self.age == ACCEL_SAMPLES, requested, ramp))
            return self.value.clone(), (requested == 0).all(1)
        self.history = self.history.roll(1, dims=0)
        self.history[0].copy_(requested)
        value = (self.history * self.weights).sum(0)
        # Preserve exact constant commands. An incidental zero in a reversal is not a stop.
        fixed = (self.history == requested).all(0)
        value = torch.where(fixed, requested, value)
        stop = (self.history == 0).all(2).all(0)
        return value, stop
