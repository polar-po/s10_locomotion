"""Per-episode timing and streaming waveform selection for Walk diagnostics."""

from dataclasses import dataclass, field

import numpy as np
import torch

from .drive_diagnostics import JOINTS, MODES

SIDE = 20  # 100 ms of history and follow-up at 200 Hz
MIN_RUN = 4  # 4 consecutive sign changes on the same axis
KD_EDGE = 1.70
CONTACT_N = 3.0


class SegmentCounts:
    """Clip a run at either edge of the segment, without changing the raw detection."""

    def __init__(self, previous):
        self.run = torch.zeros_like(previous, dtype=torch.int32)
        self.total = self.run.new_zeros(12, dtype=torch.long)
        self.starts = self.total.clone()
        self.peak = self.total.clone()
        self.pairs = self.total.new_zeros(())

    def add(self, hit, valid):
        selected = hit & valid[:, None]
        self.run.add_(1).masked_fill_(~selected, 0)
        self.peak = torch.maximum(self.peak, self.run.amax(0))
        self.total.add_(selected.sum(0))
        self.starts.add_((self.run == 1).sum(0))
        self.pairs.add_(valid.sum())

    def summary(self):
        n = int(self.pairs)
        axes = {}
        for joint, hits, starts, longest in zip(
            JOINTS, self.total.tolist(), self.starts.tolist(), self.peak.tolist(), strict=True
        ):
            axes[joint] = dict(
                hits=hits,
                starts=starts,
                longest_run_ticks=longest,
                per_million_valid_pairs=hits * 1e6 / n if n else None,
            )
        return dict(hits=int(self.total.sum()), valid_pairs_per_axis=n, by_joint=axes)


def knee_masks(fields):
    """HL/HR on a planned moving swing with little force in the preceding physics interval."""
    q = fields["leg_q"][:, 8::3]
    high = fields["kd"][:, 8::3] >= KD_EDGE
    extended = q.abs() < torch.pi / 4
    force = fields["force_w"].reshape(-1, 4, 3)[:, 2:]
    moving = (fields["mode"].reshape(-1) == 0) & (fields["gait"][:, 1] > 0)
    free = moving[:, None] & fields["swing"][:, 2:].bool() & (force.square().sum(-1) <= CONTACT_N**2)
    return free, high, extended


class EpisodeStats:
    def __init__(self, previous):
        self.groups = {k: SegmentCounts(previous) for k in ("initial", "auto", "steady")}
        self.first = previous.new_zeros((2, 3), dtype=torch.long)
        self.bins = self.first.new_zeros((4, 2, 3))
        self.mode_ids = torch.arange(len(MODES), device=previous.device)
        self.by_mode = self.first.new_zeros((len(MODES), 1 + len(JOINTS)))

    def add(self, fields, age, episode, hit, onset):
        startup = (age > 0) & (age < SIDE)
        initial = episode == 0
        later = age >= SIDE
        self.groups["initial"].add(hit, startup & initial)
        self.groups["auto"].add(hit, startup & ~initial)
        self.groups["steady"].add(hit, later)
        mask = later[:, None] & (fields["mode"].reshape(-1, 1) == self.mode_ids)
        self.by_mode[:, 0].add_(mask.sum(0))
        self.by_mode[:, 1:].add_((mask[:, :, None] & hit[:, None, :]).sum(0))
        if "leg_target_before_delay" in fields:
            delivered = fields["leg_target"]
            zero = (delivered == 0).all(1)
            mismatch = (delivered - fields["leg_target_before_delay"]).abs().amax(1) > 1e-6
            first = torch.stack((initial, ~initial)) & (age == 0)
            self.first.add_(torch.stack((first, first & zero, first & mismatch), -1).sum(1))

        free, high, extended = knee_masks(fields)
        selected = (
            free
            & later[:, None]
            & torch.stack((~high & ~extended, ~high & extended, high & ~extended, high & extended))
        )
        self.bins.add_(torch.stack((selected, selected & hit[:, 8::3], selected & onset[:, 8::3]), -1).sum(1))

    def summary(self):
        parts = {key: group.summary() for key, group in self.groups.items()}
        first = {
            key: dict(samples=n, all_zero=zero, mismatch=mismatch)
            for key, (n, zero, mismatch) in zip(("initial", "auto"), self.first.tolist(), strict=True)
        }
        bins = {}
        for name, row in zip(("low_bent", "low_open", "high_bent", "high_open"), self.bins.tolist(), strict=True):
            bins[name] = {
                leg: dict(ticks=ticks, hits=hits, starts=starts)
                for leg, (ticks, hits, starts) in zip(("hl", "hr"), row, strict=True)
            }
        modes = {
            mode: dict(valid_pairs_per_axis=n, hits=sum(hits), by_joint=dict(zip(JOINTS, hits, strict=True)))
            for mode, (n, *hits) in zip(MODES, self.by_mode.tolist(), strict=True)
        }
        if sum(item["valid_pairs_per_axis"] for item in modes.values()) != parts["steady"]["valid_pairs_per_axis"]:
            raise RuntimeError("Unknown mode in 200 Hz trace")
        return dict(**parts, first_target=first, steady_knee_bins=bins, steady_by_mode=modes, startup_ticks=SIDE)


@dataclass
class Burst:
    """Only the open tail of an axis run must be extended after a ring wrap."""

    tick: int
    env: int
    axis: int
    episode: int
    length: int = 0
    ended: bool = False
    reason: str = ""
    chunks: list = field(default_factory=list)

    def extend(self, values, hits, episode_col, final):
        # Inputs start at tick-SIDE for the first block, then exactly where the previous block ended.
        boundary = np.flatnonzero(values[:, episode_col] != self.episode)
        if len(boundary):
            values, hits = values[: boundary[0]], hits[: boundary[0]]
        if not self.ended:
            part = hits[0 if self.chunks else SIDE :, self.axis]
            stops = np.flatnonzero(~part)
            self.ended = bool(len(stops))
            self.length += int(stops[0]) if self.ended else len(part)
        self.chunks.append((values, hits))
        if self.ended and sum(len(c[0]) for c in self.chunks) >= 2 * SIDE + self.length:
            self.reason = "complete"
        elif len(boundary):
            self.reason = "reset"
        elif final:
            self.reason = "end_of_trace"

    def arrays(self):
        size = 2 * SIDE + self.length
        return tuple(np.concatenate(parts, axis=0)[:size, None] for parts in zip(*self.chunks, strict=True))
