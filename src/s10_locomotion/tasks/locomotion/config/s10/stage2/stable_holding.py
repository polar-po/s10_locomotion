"""Sensor-defined stable phase with continuous leg policy authority."""

import torch

from ..stage1.full_holding import LoadAwareFullHolding


class StableHolding(LoadAwareFullHolding):
    """Use the V28 stability windows as labels. Never freeze the leg motors."""

    active_legs = True

    def __init__(self, q, dt, params):
        super().__init__(q, dt, params)
        self.first_stable_pose = self.pose.clone()
        self.first_stable_valid = self.active.clone()

    def reset(self, ids):
        super().reset(ids)
        self.first_stable_pose[ids] = 0
        self.first_stable_valid[ids] = False

    def advance(self, was_holding, holding, q, applied, **signals):
        super().advance(was_holding, holding, q, applied, **signals)
        # The guard compares against the latest entry. The reward keeps the
        # first settled stance until the wheels unlock, even on re-entry.
        capture = self.entered & ~self.first_stable_valid
        self.first_stable_pose.copy_(torch.where(capture[:, None], q, self.first_stable_pose))
        self.first_stable_valid.copy_((self.first_stable_valid | capture) & holding)
        self.first_stable_pose.masked_fill_(~holding[:, None], 0)
