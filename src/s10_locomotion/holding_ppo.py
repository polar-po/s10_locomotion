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


@torch.no_grad()
def adapt_lr(alg, old_params, new_params):
    kl = alg.actor.get_kl_divergence(old_params, new_params)
    if alg.schedule != "adaptive" or alg.desired_kl is None:
        return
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
    if not batches:
        storage.clear()
        return dict(totals, update_skipped=1.0)

    values = storage.values.flatten(0, 1)
    returns = storage.returns.flatten(0, 1)
    adv = (returns - values)[actor_rows].flatten()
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
                    entropy = alg.actor.output_entropy.mean()
                    adapt_lr(alg, tuple(x[a] for x in params), alg.actor.output_distribution_params)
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
            alg.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if alg.is_multi_gpu:
                alg.reduce_parameters()
            if n_actor:
                clip_grad_norm_(alg.actor.parameters(), alg.max_grad_norm, error_if_nonfinite=True)
            clip_grad_norm_(alg.critic.parameters(), alg.max_grad_norm, error_if_nonfinite=True)
            alg.optimizer.step()

    # Full-only batches must not even decay Adam moments or alter actor normalization.
    if n_actor:
        alg.actor.update_normalization(obs[actor_rows])
    alg.critic.update_normalization(obs[critic_rows])
    storage.clear()
    return {key: float(value) / (batches * alg.num_learning_epochs) for key, value in totals.items()}
