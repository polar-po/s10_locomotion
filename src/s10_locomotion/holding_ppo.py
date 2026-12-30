"""Feed-forward PPO for V21. GAE is computed upstream on the intact time axis.

The usual RSL-RL update uses one minibatch for both networks. Here the two
networks receive independent permutations so even the last, uneven batches
contain only samples on which their respective losses are defined.
"""

from types import SimpleNamespace

import torch
from torch import distributed as dist
from torch.nn.utils import clip_grad_norm_


def standardized(a):
    return (a - a.mean()) / (a.std(correction=int(a.numel() > 1)) + 1e-8)


class Stage2ModeStats:
    """Partition the original rollout by the mode seen when each action was sampled."""

    def __init__(self, policy, actor_rows, critic_rows, advantage, *, stable_holding=False):
        from .sensor_symmetry import STAGE2_FRAME_SIZE, STAGE2_MODE, STAGE2_STABLE

        latest = policy[:, -STAGE2_FRAME_SIZE:].detach()
        self.mode = latest[:, STAGE2_MODE]
        self.stable_holding = stable_holding
        self.totals = policy.new_zeros((2, 10 if stable_holding else 9), dtype=torch.float32)
        # Count distinct rollout rows once, before independent PPO permutations.
        self.totals[:, 0] = self.mode[actor_rows].sum(0)
        self.totals[:, 1] = self.mode[critic_rows].sum(0)
        self._sum(actor_rows, 2, advantage, advantage.square())
        if stable_holding:
            self._sum(actor_rows, 9, latest[actor_rows, STAGE2_STABLE])

    @torch.no_grad()
    def _sum(self, rows, start, *values):
        samples = torch.stack([value.flatten().float() for value in values], 1)
        self.totals[:, start : start + len(values)] += (self.mode[rows, :, None] * samples[:, None, :]).sum(0)

    def actor(self, rows, kl, entropy):
        self._sum(rows, 4, torch.ones_like(kl), kl, entropy)

    def critic(self, rows, squared_error):
        self._sum(rows, 7, torch.ones_like(squared_error), squared_error)

    def write(self, output, distributed):
        if distributed:
            dist.all_reduce(self.totals)
        for name, totals in zip(("Drive", "Walk"), self.totals.tolist(), strict=True):
            actor, critic, advantage, square, n_actor, kl, entropy, n_critic, error = totals[:9]
            prefix = f"Stage2/PPO/{name}/"
            output[prefix + "actor_rows"] = actor
            output[prefix + "critic_rows"] = critic
            output[prefix + "full_rows"] = critic - actor
            if self.stable_holding:
                output[prefix + "stable_actor_rows"] = totals[9]
            if actor:
                mean = advantage / actor
                output[prefix + "advantage_mean"] = mean
                output[prefix + "advantage_std"] = max(0.0, square / actor - mean**2) ** 0.5
            if n_actor:
                output[prefix + "kl"] = kl / n_actor
                output[prefix + "entropy"] = entropy / n_actor
            if n_critic:
                output[prefix + "critic_mse"] = error / n_critic


@torch.no_grad()
def adapt_lr(alg, old_params, new_params):
    kl = alg.actor.get_kl_divergence(old_params, new_params)
    if alg.schedule != "adaptive" or alg.desired_kl is None:
        return kl
    mean = kl.mean()
    if alg.is_multi_gpu:
        aggregate = torch.stack((kl.sum(), kl.new_tensor(kl.numel())))
        dist.all_reduce(aggregate)
        mean = aggregate[0] / aggregate[1]
    # Identical Gaussians can yield tiny negative KLs from cancellation.
    value = mean.item()
    if not -1e-6 <= value < float("inf"):
        raise FloatingPointError("Invalid active-action KL in the V21 PPO update.")
    if value > 2 * alg.desired_kl:
        alg.learning_rate = max(1e-5, alg.learning_rate / 1.5)
    elif 0 < value < 0.5 * alg.desired_kl:
        alg.learning_rate = min(1e-2, alg.learning_rate * 1.5)
    for group in alg.optimizer.param_groups:
        group["lr"] = alg.learning_rate
    return kl


def _sample_actor_gradients(alg, surrogate, weighted_smooth):
    """Measure two contributions before global clipping, without touching optimizer gradients."""
    params = tuple(p for p in alg.actor.parameters() if p.requires_grad)

    def vector(loss):
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        # The deterministic smoothness branch has no gradient on Gaussian std.
        return torch.cat(
            [g.flatten() if g is not None else p.new_zeros(p.numel()) for p, g in zip(params, grads, strict=True)]
        ).float()

    gradients = torch.stack((vector(surrogate), vector(weighted_smooth)))
    if alg.is_multi_gpu:
        dist.all_reduce(gradients)
        gradients.div_(dist.get_world_size())
    norms = gradients.norm(dim=1)
    product = torch.dot(gradients[0], gradients[1])
    ppo, smooth, dot = torch.cat((norms, product[None])).tolist()
    prefix = "Stage2/PPO/Gradient/"
    alg.update_stats[prefix + "surrogate_norm"] = ppo
    alg.update_stats[prefix + "smooth_norm"] = smooth
    if ppo and smooth:
        alg.update_stats[prefix + "cosine"] = max(-1.0, min(1.0, dot / (ppo * smooth)))


def update_holding(alg):
    from .baseline_runner import NOISE_SCALE_KEY

    if alg.rnd is not None:
        raise ValueError("V21 uses direct PPO without RND.")
    storage = alg.storage
    obs = storage.observations.flatten(0, 1)
    valid = alg.learnable.flatten()
    controlled = valid & (obs[NOISE_SCALE_KEY] > 0).any(-1)
    actor_rows = controlled.nonzero().flatten()
    critic_rows = valid.nonzero().flatten()
    alg.update_stats.update(
        actor_rows=len(actor_rows), critic_rows=len(critic_rows), full_rows=len(critic_rows) - len(actor_rows)
    )
    counts = torch.tensor([len(actor_rows), len(critic_rows)], device=alg.device)
    if alg.is_multi_gpu:
        dist.all_reduce(counts, op=dist.ReduceOp.MIN)
    n_actor, n_critic = counts.tolist()
    batches = min(alg.num_mini_batches, n_critic, n_actor or n_critic)
    totals = dict(value=0.0, surrogate=0.0, entropy=0.0)
    if alg.sensor_mirror is not None:
        totals["symmetry"] = 0.0
    smoother = getattr(alg, "smoother", None)
    if smoother is not None:
        totals["smoothness"] = 0.0
    if not batches:
        storage.clear()
        return dict(totals, update_skipped=1.0)

    values = storage.values.flatten(0, 1)
    returns = storage.returns.flatten(0, 1)
    adv = (returns - values)[actor_rows].flatten()
    modes = None
    sample_gradients = False
    if getattr(alg, "stage2", False):
        stable = getattr(alg, "stable_holding", False)
        modes = Stage2ModeStats(obs["policy"], actor_rows, critic_rows, adv, stable_holding=stable)
        if stable and n_actor and smoother is not None:
            # First minibatch every 25 updates. Reuse the graph and the existing perturbation.
            sample_gradients = getattr(alg, "_gradient_interval", 0) == 0
            alg._gradient_interval = (getattr(alg, "_gradient_interval", 0) + 1) % 25
    if n_actor and not alg.normalize_advantage_per_mini_batch:
        adv = standardized(adv)
    actions = storage.actions.flatten(0, 1)
    logp = storage.actions_log_prob.flatten()
    params = tuple(x.flatten(0, 1) for x in storage.distribution_params)
    for _ in range(alg.num_learning_epochs):
        actor_perm = torch.randperm(len(actor_rows), device=alg.device).tensor_split(batches)
        critic_perm = torch.randperm(len(critic_rows), device=alg.device).tensor_split(batches)
        for ia, ic in zip(actor_perm, critic_perm, strict=True):
            c = critic_rows[ic]
            with torch.amp.autocast(
                torch.device(alg.device).type, enabled=alg.use_mixed_precision, dtype=torch.bfloat16
            ):
                value = alg.critic(obs[c])
                error = (value - returns[c]).square()
                if modes is not None:
                    modes.critic(c, error)
                if alg.use_clipped_value_loss:
                    clipped = values[c] + (value - values[c]).clamp(-alg.clip_param, alg.clip_param)
                    error = torch.maximum(error, (clipped - returns[c]).square())
                v_loss = error.mean()
                loss = alg.value_loss_coef * v_loss
                totals["value"] += v_loss.detach()
                if n_actor:
                    a = actor_rows[ia]
                    batch = obs[a]
                    alg.actor(batch, stochastic_output=True)
                    ratio = (alg.actor.get_output_log_prob(actions[a]) - logp[a]).exp()
                    entropy_rows = alg.actor.output_entropy
                    entropy = entropy_rows.mean()
                    kl = adapt_lr(alg, tuple(x[a] for x in params), alg.actor.output_distribution_params)
                    if modes is not None:
                        modes.actor(a, kl, entropy_rows)
                    advantage = standardized(adv[ia]) if alg.normalize_advantage_per_mini_batch else adv[ia]
                    clipped_ratio = ratio.clamp(1 - alg.clip_param, 1 + alg.clip_param)
                    surrogate = torch.maximum(-advantage * ratio, -advantage * clipped_ratio).mean()
                    loss = loss + surrogate - alg.entropy_coef * entropy
                    totals["surrogate"] += surrogate.detach()
                    totals["entropy"] += entropy.detach()
                    if alg.sensor_mirror is not None:
                        mirror = alg.sensor_mirror.compute_loss(alg.actor, SimpleNamespace(observations=batch), len(a))
                        loss = loss + alg.sensor_mirror.mirror_loss_coeff * mirror
                        totals["symmetry"] += mirror.detach()
                    if smoother is not None:
                        smooth = smoother.loss(alg.actor, batch)
                        weighted_smooth = smoother.p["coefficient"] * smooth
                        loss = loss + weighted_smooth
                        totals["smoothness"] += smooth.detach()
            if sample_gradients:
                _sample_actor_gradients(alg, surrogate, weighted_smooth)
                sample_gradients = False
            alg.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if alg.is_multi_gpu:
                alg.reduce_parameters()
            if n_actor:
                clip_grad_norm_(alg.actor.parameters(), alg.max_grad_norm, error_if_nonfinite=True)
            clip_grad_norm_(alg.critic.parameters(), alg.max_grad_norm, error_if_nonfinite=True)
            alg.optimizer.step()

    if modes is not None:
        modes.write(alg.update_stats, alg.is_multi_gpu)
    # Full-only batches must not even decay Adam moments or alter actor normalization.
    if n_actor:
        alg.actor.update_normalization(obs[actor_rows])
    alg.critic.update_normalization(obs[critic_rows])
    storage.clear()
    return {key: float(value) / (batches * alg.num_learning_epochs) for key, value in totals.items()}
