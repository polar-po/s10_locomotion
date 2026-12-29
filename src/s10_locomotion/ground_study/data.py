"""Build aligned, episode-bounded windows lazily. Evaluation holds out full batches."""

import json
from collections import defaultdict

import numpy as np
import torch

from .features import features
from .geometry import TYPES

TERRAINS = tuple(dict.fromkeys(TYPES))


def label_masks(load, geometry_ok, agree):
    """Return contact truth, class supervision mask, normal supervision mask."""
    if load.shape != geometry_ok.shape or load.shape != agree.shape or load.shape[-1] != 4:
        raise ValueError("Expected four aligned per-wheel labels")
    if geometry_ok.dtype.kind != "b" or agree.dtype.kind != "b":
        raise ValueError("Expected Boolean geometry and contact masks")
    if not np.isfinite(load).all() or (load < 0).any():
        raise ValueError("Invalid wheel load")
    contact = load > 3.0
    return contact, agree, geometry_ok & contact & agree


def read_manifest(folder):
    plan = json.loads((folder / "plan.json").read_text())
    ready = json.loads((folder / "ready.json").read_text())
    if plan != ready["plan"] or plan["version"] != 1 or plan["dt"] != 0.02:
        raise ValueError("Unknown or mismatched data contract")
    batches = ready["records"]
    names = [r["folder"] for r in batches]
    expected = ["probe"] + [f"batch_{i:03d}" for i in range(plan["batches"])]
    if names != expected or any(not r["passed"] for r in batches):
        raise ValueError("Incomplete collection")
    seeds = [c["sample_seed"] for r in batches for c in r["cases"]]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Training and evaluation need independent scenes")
    if [r["split"] for r in batches] != ["probe"] + ["train"] * (len(batches) - 3) + ["val", "test"]:
        raise ValueError("Bad split")
    return plan, batches[1:]


def episode_arrays(arrays, i, case, noise, history, episode, train):
    valid = arrays["valid"][:, i]
    n = int(valid.sum())
    if not valid[:n].all():
        raise ValueError("Discontinuous episode")
    if n < history:
        return None
    sensor = arrays["sensor"][:n, i]
    # Keep the measurement perturbations independent of the terrain generator.
    values = features(sensor, noise, np.random.SeedSequence([case["sample_seed"], 712]))
    load = arrays["load"][:n, i]
    if "agree" in arrays:
        agree = arrays["agree"][:n, i]
    elif "contact" in arrays:
        agree = arrays["contact"][:n, i] == (load > 3.0)
    else:
        agree = np.ones_like(load, dtype=bool)
    contact, known, ok = label_masks(load, arrays["label_ok"][:n, i], agree)
    target = np.where(ok[..., None], arrays["normal"][:n, i], 0.0)
    if not np.isfinite(target).all() or not np.allclose(np.linalg.norm(target[ok], axis=-1), 1.0, atol=1e-4):
        raise ValueError("Invalid contact targets")
    mode = arrays["mode"][:n, i]
    end = np.arange(n) >= history - 1
    # Keep all evaluation windows. Thin only training endpoints, never the history.
    if train:
        end &= (mode != 4) | (np.arange(n) % 5 == 0)
    values.update(
        target=target,
        ok=ok,
        contact=contact,
        contact_ok=known,
        mode=mode,
        terrain=np.full(n, TERRAINS.index(case["terrain"])),
        end=end,
        episode=np.full(n, episode),
        noise=np.full(n, noise),
    )
    if "support_points" in arrays and not train:
        plane, valid_plane = support_plane(arrays["support_points"][:n, i], ok, arrays["up_b"][:n, i])
        values.update(plane_target=plane, plane_ok=valid_plane)
    if "actor_noise" in arrays:
        values["actor_noise"] = arrays["actor_noise"][:n, i]
    return values


def make_data(root, records, split, history):
    rows = defaultdict(list)
    episode = 0
    for record in records:
        if record["split"] != split:
            continue
        with np.load(root / record["folder"] / "episodes.npz", allow_pickle=False) as f:
            arrays = {k: f[k] for k in ("sensor", "valid", "label_ok", "normal", "mode", "load")}
            if "contact" in f:
                arrays["contact"] = f["contact"]
            arrays["actor_noise"] = np.full(arrays["valid"].shape, record.get("policy_noise", False))
        if arrays["valid"].shape[1] != len(record["cases"]):
            raise ValueError("Episode count mismatch")
        for i, case in enumerate(record["cases"]):
            for noise in (0, 1):
                r = episode_arrays(arrays, i, case, noise, history, episode, split == "train")
                episode += 1
                if r is not None:
                    for key, value in r.items():
                        rows[key].append(value)
    return stack_rows(rows, split, history)


def stack_rows(rows, split, history):
    data = {}
    for k, v in rows.items():
        a = np.concatenate(v)
        data[k] = torch.from_numpy(a.astype(np.float32) if a.dtype.kind == "f" else a)
    if not data:
        raise ValueError(f"No windows in {split}")
    ids = data["end"].nonzero().flatten()
    if not len(ids) or not data["ok"][ids].any():
        raise ValueError(f"No labelled windows in {split}")
    if not torch.equal(data["episode"][ids], data["episode"][ids - history + 1]):
        raise ValueError("History crosses a reset")
    if not torch.isfinite(data["x"]).all():
        raise ValueError("Invalid features")
    data["ids"] = ids
    return data


def window(data, ids, history):
    return data["x"][ids[:, None] + torch.arange(1 - history, 1, device=ids.device)].flatten(1)


def support_plane(points, valid, up_b):
    """TLS reference through actual contact centroids, never an input or loss target."""
    count = valid.sum(1)
    center = np.where(valid[..., None], points, 0).sum(1) / np.maximum(count[:, None], 1)
    residual = np.where(valid[..., None], points - center[:, None], 0)
    eig, vec = np.linalg.eigh(residual.transpose(0, 2, 1) @ residual)
    normal = vec[:, :, 0]
    normal = np.where(((normal * up_b).sum(1) < 0)[:, None], -normal, normal)
    # Require spread in the second in-plane direction and an identifiable normal.
    ok = (count >= 3) & ((eig[:, 1] - eig[:, 0]) > 0.04**2)
    return normal, ok
