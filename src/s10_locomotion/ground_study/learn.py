"""Shared supervised models and losses, plus the offline CPU comparison."""

import copy
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .collect import atomic_text
from .data import make_data, read_manifest, window

MODELS = ("C", "D", "E")
EXTENDED_MODELS = (*MODELS, "F", "G", "H", "I", "R")
LOCAL_MODELS = ("G", "I", "J")
CONTACT_MODELS = ("E", "H", "I", "J")
UNCERTAINTY_MODELS = ("E", "G", "I")
FILTERED_MODELS = ("F", "G", "H", "I", "J")


class LocalResidual(nn.Module):
    """One shared predictor for four wheels. Read only causal sensor/FK channels."""

    def __init__(self, history):
        super().__init__()
        # Gravity, gyro, local q, qd, wheel qd, center, velocity, A normal and height residual.
        indices = [
            [
                *range(6),
                *range(6 + 3 * i, 9 + 3 * i),
                *range(18 + 3 * i, 21 + 3 * i),
                30 + i,
                *range(34 + 3 * i, 37 + 3 * i),
                *range(46 + 3 * i, 49 + 3 * i),
                58,
                59,
                60,
                61 + i,
            ]
            for i in range(4)
        ]
        self.register_buffer("channels", torch.tensor(indices), persistent=False)
        self.shared = nn.Sequential(
            nn.Linear(history * len(indices[0]), 64), nn.ELU(), nn.Linear(64, 32), nn.ELU(), nn.Linear(32, 4)
        )
        nn.init.normal_(self.shared[-1].weight, std=0.002)
        nn.init.zeros_(self.shared[-1].bias)

    def forward(self, x):
        history = x.unflatten(-1, (-1, 65))
        local = history[:, :, self.channels].transpose(1, 2).flatten(2)
        return self.shared(local)


def model_input(model, x):
    # R never sees an engineered channel, including at earlier history positions.
    return x.unflatten(-1, (-1, 65))[..., :34].flatten(-2) if model == "R" else x


def network(model, history):
    if model == "J":
        return LocalResidual(history)
    out = {"C": 12, "D": 8, "E": 20, "F": 8, "G": 16, "H": 12, "I": 20, "R": 12}[model]
    net = nn.Sequential(
        nn.Linear((34 if model == "R" else 65) * history, 256),
        nn.ELU(),
        nn.Linear(256, 128),
        nn.ELU(),
        nn.Linear(128, 64),
        nn.ELU(),
        nn.Linear(64, out),
    )
    nn.init.normal_(net[-1].weight, std=0.002)
    nn.init.zeros_(net[-1].bias)
    return net


def predict(model, raw, data, ids):
    """All predictions are causal. No target, terrain, episode or mode is consulted."""
    if model in ("C", "R"):
        return {"normal": F.normalize(raw.reshape(-1, 4, 3) + raw.new_tensor([0, 0, 1]), dim=-1)}
    suffix = "_b" if model in FILTERED_MODELS else ""
    base = data["base" + suffix][ids, None, :]
    roll, side = (data[key + suffix][ids] for key in ("roll", "side"))
    delta = raw[..., :2] if model == "J" else raw[:, :8].reshape(-1, 4, 2)

    def corrected(change):
        return F.normalize(base + (change[:, :, :1] * roll + change[:, :, 1:] * side), dim=-1)

    result = {"unweighted": corrected(delta)}
    if model == "J":
        # The hard choice is never used as a training target. Abstain to B
        # unless both the contact and expected improvement heads agree.
        contact, benefit = raw[..., 2], raw[..., 3]
        use = (contact > 0) & (benefit > 0)
        result.update(
            logit=contact,
            benefit=benefit,
            score=contact.sigmoid() * benefit.sigmoid(),
            selected=use,
            baseline=base.expand_as(result["unweighted"]),
            normal=torch.where(use[..., None], result["unweighted"], base),
        )
        return result
    if model not in (*UNCERTAINTY_MODELS, *CONTACT_MODELS):
        result["normal"] = result["unweighted"]
        return result
    gain = 1.0
    if model in CONTACT_MODELS:
        contact = raw[:, -4:]
        result["logit"] = contact
        gain = contact.sigmoid()[..., None]
    if model in UNCERTAINTY_MODELS:
        sigma = (raw[:, 8:16].reshape(-1, 4, 2) - 2.5).clamp(-5.5, 0.0).exp()
        result["sigma"] = sigma
        gain = gain / (1 + (sigma / np.deg2rad(8)) ** 2)
        result["basis"] = torch.stack((roll, side), dim=-2)
    result.update(score=gain.mean(-1), normal=corrected(delta * gain))
    return result


def objective(output, data, ids):
    mask = data["ok"][ids]
    target = torch.where(mask[..., None], data["target"][ids], 0.0)
    error = (output["normal"] - target).square().sum(-1)
    if "benefit" in output:
        # Train the correction even on abstained wheels. Only reliable loaded
        # wheels supervise improvement. Ground truth never selects a prediction.
        error = (output["unweighted"] - target).square().sum(-1)

        def angle(normal):
            chord = (normal.detach() - target).norm(dim=-1)
            return 2 * torch.asin((chord * 0.5).clamp(0, 1))

        better = angle(output["unweighted"]) + np.deg2rad(0.25) < angle(output["baseline"])
        error = error + 0.005 * F.binary_cross_entropy_with_logits(output["benefit"], better.float(), reduction="none")
    if "sigma" in output:
        diff = output["unweighted"] - target
        tangent = (diff[..., None, :] * output["basis"]).sum(-1)
        sigma = output["sigma"]
        nll = (0.5 * (tangent / sigma).square() + sigma.log()).sum(-1)
        error = error + 0.002 * nll
    loss = error[mask].sum() / mask.sum().clamp_min(1)
    if "logit" in output:
        known = data["contact_ok"][ids]
        cls = F.binary_cross_entropy_with_logits(output["logit"], data["contact"][ids].float(), reduction="none")
        loss = loss + 0.02 * (cls[known].sum() / known.sum().clamp_min(1))
    return loss


@torch.no_grad()
def evaluate(model, net, data, history):
    net.eval()
    groups = {}
    for ids in data["ids"].split(1024):
        output = predict(model, net(model_input(model, window(data, ids, history))), data, ids)
        for key, value in output.items():
            if key != "basis":
                groups.setdefault(key, []).append(value)
    return {k: torch.cat(v) for k, v in groups.items()}


def validation_error(output, data):
    ids = data["ids"]
    distance = (output["normal"] - data["target"][ids]).norm(dim=-1)
    degree = torch.rad2deg(2 * torch.asin((distance * 0.5).clamp(0, 1)))
    return float(degree[data["ok"][ids]].mean())


def train_model(model, datasets, args):
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    net = network(model, args.history)
    optimizer = torch.optim.AdamW(net.parameters(), lr=5e-4)
    train = datasets["train"]
    val = datasets["val"]
    ids = train["ids"]
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        net.train()
        for idx in ids[torch.randperm(len(ids), generator=generator)].split(512):
            out = predict(model, net(window(train, idx, args.history)), train, idx)
            loss = objective(out, train, idx)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        mae = validation_error(evaluate(model, net, val, args.history), val)
        if not np.isfinite(mae):
            raise ValueError(f"Non-finite {model} validation")
        if mae < best_loss:
            best_loss, best_epoch, best = mae, epoch, copy.deepcopy(net.state_dict())
        print(f"{model}  {epoch}/{args.epochs}  validation MAE {mae:.3f}°  best {best_loss:.3f}°", flush=True)
    net.load_state_dict(best)
    return net, best_loss, best_epoch


@torch.no_grad()
def forward_us(net, test, history):
    sample = window(test, test["ids"][:1], history)
    if not isinstance(net, LocalResidual) and net[0].in_features == history * 34:
        sample = model_input("R", sample)
    for _ in range(10):
        net(sample)
    start = time.perf_counter()
    for _ in range(200):
        net(sample)
    return (time.perf_counter() - start) * 5000


def train_all(args):
    from .report import comparison

    if not 1 <= args.threads <= 12 or args.epochs < 1 or not 1 <= args.history <= 100:
        raise ValueError("Invalid threads, epochs or history")
    plan, records = read_manifest(args.data)
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    sets = {}
    for split in ("train", "val", "test"):
        sets[split] = make_data(args.data, records, split, args.history)
        print(f"{split}  {len(sets[split]['ids'])} windows")
    mean = sets["train"]["x"].mean(0)
    std = sets["train"]["x"].std(0, unbiased=False).clamp_min(0.001)
    for data in sets.values():
        data["x"] = (data["x"] - mean) / std
    predictions = {}
    saved = {}
    for model in MODELS:
        net, mae, epoch = train_model(model, sets, args)
        torch.save(
            dict(
                model=model,
                weights=net.state_dict(),
                mean=mean,
                std=std,
                history=args.history,
                best_epoch=epoch,
                val_mae=mae,
                protocol=plan,
            ),
            args.output / f"{model}.pt",
        )
        predictions[model] = evaluate(model, net, sets["test"], args.history)
        saved[model] = dict(validation_mae=mae, epoch=epoch, forward_us=forward_us(net, sets["test"], args.history))
    atomic_text(
        args.output / "run.json",
        json.dumps(
            dict(
                models=saved,
                data=plan,
                training_seed=args.seed,
                epochs=args.epochs,
                history=args.history,
                threads=args.threads,
            ),
            indent=2,
        ),
    )
    report = comparison(sets["test"], predictions, saved)
    atomic_text(args.output / "report.md", report)
    print(report.split("## 세부")[0])
    print("상세 비교", args.output / "report.md")
