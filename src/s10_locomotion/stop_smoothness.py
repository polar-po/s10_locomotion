"""Actor-only spatial regularization. No extra action sample or environment observation."""

import torch

from .sensor_measurements import tensor
from .sensor_symmetry import HISTORY, STAGE2_FRAME_SIZE, SensorReflection

WEIGHT_KEY = "s10_settling_weight"
SENSORS = {"base_ang_vel": (0, 3), "projected_gravity": (3, 6), "joint_pos": (9, 25), "joint_vel": (25, 41)}


@torch.no_grad()
def settling_weight(term, p):
    """Snapshot before the action. Ground-truth speed is used only for scoring in training."""
    c = term.controller
    allowed = (
        term.stop
        & ((c.state == c.DECELERATION) | c.holding)
        & ~term.preparing
        & (term.pending_disturbance == 0)
        & ~term.full_hold.released
    )
    if not getattr(term.full_hold, "active_legs", False):
        allowed &= ~term.full_hold.active  # Legacy Full Holding has no actor-owned joints.
    if getattr(getattr(term, "cfg", None), "walking", False):
        allowed &= term.gait_amplitude <= 0
    speed = tensor(term.robot.data.root_lin_vel_w)[:, :2].norm(dim=1)
    gyro = tensor(term.robot.data.root_ang_vel_b).norm(dim=1)

    def fade(x, name):
        high = p["max_" + name]
        return ((high - x) / (high - p["quiet_" + name])).clamp(0, 1)

    ramp = ((term._settle_age - p["grace_s"]) / p["ramp_s"]).clamp(0, 1)
    return torch.where(allowed, ramp * fade(speed, "speed") * fade(gyro, "gyro"), 0.0)


class StopSmoothness:
    def __init__(self, cfg, device):
        self.p = dict(cfg.stop_smoothness)
        size = SensorReflection(cfg, device).frame_size
        if size not in (64, 68, STAGE2_FRAME_SIZE):
            raise ValueError("Expected full-holding observations with an optional trot clock.")
        self.amplitude = torch.zeros(size, device=device)
        for name, (start, end) in SENSORS.items():
            obs = getattr(cfg.observations.policy, name)
            self.amplitude[start:end] = obs.params["amplitude"] * obs.scale * self.p["noise_fraction"]
        self.amplitude = self.amplitude.repeat(HISTORY)
        # Do not consume the PPO or simulator RNG when evaluating the auxiliary branch.
        self.rng = torch.Generator(device=device).manual_seed(torch.initial_seed() ^ 0x533130)
        self.stats = torch.zeros((2, 3), device=device)

    def perturb(self, history):
        noise = torch.empty_like(history).uniform_(-1, 1, generator=self.rng)
        return history + noise * self.amplitude

    def loss(self, actor, obs):
        from .baseline_runner import NOISE_SCALE_KEY, PHASE_KEY

        phase = obs[PHASE_KEY].flatten()
        active = obs[NOISE_SCALE_KEY] > 0
        weights = obs[WEIGHT_KEY].flatten()
        rows = (weights > 0) & ((phase == 1) | (phase == 2)) & active.any(1)
        # Deterministic forward on a separate TensorDict. PhaseScaledActor only
        # updates its Gaussian on stochastic forward. The PPO batch is immutable.
        target = actor.output_distribution_params[0].detach()
        changed = obs.copy()
        changed["policy"] = self.perturb(obs["policy"])
        predicted = actor(changed, stochastic_output=False)
        err = (predicted - target).float().masked_fill(~active, 0)
        mse = err.square().sum(1) / active.sum(1).clamp_min(1)
        weighted = torch.where(rows, weights * mse, 0.0)
        with torch.no_grad():
            for i, state in enumerate((1, 2)):
                mask = rows & (phase == state)
                self.stats[i].add_(torch.stack((mask.sum(), (mse * mask).sum(), (weighted * mask).sum())))
        return weighted.sum() / rows.sum().clamp_min(1)

    def write_stats(self, output, distributed):
        if distributed:
            torch.distributed.all_reduce(self.stats)
        for name, (count, total, weighted) in zip(("Deceleration", "Holding"), self.stats.tolist(), strict=True):
            output[f"{name}/smooth_samples"] = count
            if count:
                output[f"{name}/smooth_mse"] = total / count
                output[f"{name}/smooth_weighted"] = weighted / count


@torch.no_grad()
def record_mean_changes(alg):
    """Rollout mean increments per active axis, excluding resets and ownership switches."""
    from .baseline_runner import NOISE_SCALE_KEY, PHASE_KEY, PHASES

    storage = alg.storage
    phase = storage.observations[PHASE_KEY].squeeze(-1)
    active = storage.observations[NOISE_SCALE_KEY] > 0
    valid = alg.learnable & active.any(-1)
    pairs = valid[1:] & valid[:-1] & ~storage.dones[:-1, :, 0].bool() & (phase[1:] == phase[:-1])
    delta = storage.distribution_params[0].diff(dim=0).square()
    axes = active[1:] & active[:-1]
    mse = delta.masked_fill(~axes, 0).sum(-1) / axes.sum(-1).clamp_min(1)
    stats = mse.new_zeros((len(PHASES), 2))
    stats.index_add_(0, phase[1:].flatten().long(), torch.stack((pairs, pairs * mse), -1).reshape(-1, 2))
    if alg.is_multi_gpu:
        torch.distributed.all_reduce(stats)
    for name, (count, total) in zip(PHASES, stats.tolist(), strict=True):
        alg.update_stats[f"{name}/mean_pairs"] = count
        if count:
            alg.update_stats[f"{name}/mean_delta_sq"] = total / count
