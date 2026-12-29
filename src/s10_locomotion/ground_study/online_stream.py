"""One-way simulator measurements, bounded histories and held-out episode capture."""

from collections import defaultdict

import numpy as np
import torch

from .collect import read_contacts, wheel_lookup
from .data import TERRAINS, episode_arrays, label_masks, stack_rows
from .features import StreamPlane, features
from .geometry import MODES
from .online_scene import MOTIONS, ROUND_STEPS, ROUNDS, TRAIN_TILES, reserved_tiles, split_size

HISTORY = 20
STEPS = 24


def perturb(action, std, full, wheel_locked, generator):
    # Action ordering is checked when binding the environment. Never actuate a locked channel.
    delta = torch.randn(action.shape, device=action.device, generator=generator).clamp(-2, 2) * std[:, None]
    delta[:, :12] *= (~full)[:, None]
    delta[:, 12:] *= (~wheel_locked)[:, None]
    return action + delta


def push(term):
    from ..sensor_measurements import tensor

    age = term._settle_age  # Time since this stop, independent of the preceding drive.
    due = (term.motion >= 4) & ~term.pushed & term.stop & (age >= term.push_after)
    # Prefer a loaded hold. Also exercise slow deceleration when it never arrives.
    ids = (due & ((term.controller.state == 2) | (age >= 3.5))).nonzero().flatten()
    if len(ids):
        vel = tensor(term.robot.data.root_vel_w)[ids].clone()
        u = torch.rand(len(ids), 3, device=vel.device)
        axis = (u[:, 0] * 5).long()
        axis += (axis >= 2).long()  # x/y translation or roll/pitch/yaw, never a vertical launch
        mag = torch.where(axis < 2, 0.32 + u[:, 1] * 0.45, 0.8 + u[:, 1] * 0.8)
        vel[torch.arange(len(ids), device=vel.device), axis] += mag * torch.where(u[:, 2] > 0.5, 1, -1)
        term.robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
        term.pushed[ids] = True
    return ids


class Stream:
    def __init__(self, wrapped, policy, grids, seed, stair_tiles=None):
        from ..tasks.locomotion.config.s10.stage1.sensor_control import wheel_action_slice

        self.wrapped = wrapped
        self.env = base = wrapped.unwrapped
        self.term = term = base.command_manager.get_term("base_velocity")
        self.manager = base.sim.physics_manager
        self.lookup = wheel_lookup(self.manager.get_model(), term.robot, term.wheel_ids, base.num_envs)
        if not np.isclose(base.step_dt, 0.02) or wheel_action_slice(base.action_manager) != slice(12, 16):
            raise ValueError("Expected S10 50 Hz and 12 + 4 actions")
        self.grids = grids
        self.stair_tiles = stair_tiles
        self.reserved = np.arange(base.num_envs) < 2 * split_size(base.num_envs)
        self.generator = torch.Generator(device=wrapped.device).manual_seed(seed + 59)
        self.policy = policy.eval().requires_grad_(False)
        self.obs = wrapped.get_observations()

    @torch.no_grad()
    def read(self):
        from isaaclab.utils.math import matrix_from_quat

        from ..sensor_measurements import tensor, wheel_contact_forces

        base, term = self.env, self.term
        action = perturb(
            self.policy(self.obs), term.probe_std, term.full_hold.active, term.controller.state == 2, self.generator
        )
        command = term.command.clone()
        pushed = push(term)
        self.obs, _, done, _ = self.wrapped.step(action)
        self.policy.reset(done)
        # Gym returns reset sensors alongside the preceding interval's contacts on done.
        valid = ~done.bool().reshape(-1).cpu().numpy()
        steps = base.episode_length_buf.cpu().numpy().copy()
        valid &= steps > 0
        tiles = base.scene.terrain.terrain_types.cpu().numpy().copy()
        if not np.array_equal(tiles >= TRAIN_TILES, self.reserved):
            raise RuntimeError("A robot crossed the train/evaluation split")
        origins = base.scene.env_origins.cpu().numpy()
        contact = read_contacts(
            self.manager.get_contacts(), self.lookup, origins, self.grids, tile_ids=tiles, stair_tiles=self.stair_tiles
        )
        d = term.robot.data
        rot = matrix_from_quat(tensor(d.root_quat_w)).cpu().numpy()
        sensed = (wheel_contact_forces(term).norm(dim=-1) > 3.0).cpu().numpy()
        sensors = torch.cat(
            (
                tensor(d.projected_gravity_b),
                tensor(d.root_ang_vel_b),
                tensor(d.joint_pos)[:, term.leg_ids],
                tensor(d.joint_vel)[:, term.leg_ids + term.wheel_joint_ids],
            ),
            1,
        )
        flags = (
            torch.stack(
                (
                    torch.where(term.full_hold.active, 4, term.controller.state),
                    term.measurement_noise,
                    term.motion,
                    term.sensor_noise_factor,
                    term.probe_std,
                ),
                1,
            )
            .cpu()
            .numpy()
        )
        did_push = np.zeros(len(tiles), bool)
        did_push[pushed.cpu().numpy()] = True
        return dict(
            sensor=sensors.cpu().numpy(),
            normal=(contact["normal_w"] @ rot).astype(np.float32),
            # Held-out scoring only. Neither side is used by Windows.build.
            support_points=(contact["point"] @ rot).astype(np.float32),
            up_b=rot[:, 2].copy(),
            sloped=contact["normal_w"][..., 2] < np.cos(np.deg2rad(3)),
            load=contact["load"],
            label_ok=contact["label_ok"] & sensed,
            valid=valid,
            step=steps,
            command=command.cpu().numpy(),
            tile=tiles,
            mode=flags[:, 0].astype(int),
            noise=flags[:, 1],
            motion=flags[:, 2].astype(int),
            actor_noise=flags[:, 3],
            explored=flags[:, 4] > 0,
            pushed=did_push,
            agree=sensed == (contact["load"] > 3),
            error=contact["mesh_check"][..., 0],
        )


def block(frames):
    return {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}


def check_labels(batch):
    valid = batch["valid"]
    contact, _, ok = label_masks(batch["load"], batch["label_ok"], batch["agree"])
    mask = valid[..., None] & contact
    ok = ok & valid[..., None]
    if not valid.any() or not mask.any():
        raise RuntimeError("No loaded wheels in rollout")
    ratio = ok.sum() / mask.sum()
    agreement = batch["agree"][valid].mean()
    median = np.median(batch["error"][mask])
    norm = np.linalg.norm(batch["normal"][ok], axis=-1)
    if (
        not np.isfinite(batch["normal"][ok]).all()
        or not np.isfinite(batch["sensor"][valid]).all()
        or not np.allclose(norm, 1.0, atol=1e-4)
        or ratio < 0.60
        or agreement < 0.90
        or not np.isfinite(median)
        or median > 4
    ):
        raise RuntimeError(f"Contact check failed {ratio=:.3f} {agreement=:.3f} {median=:.3f}")
    return dict(usable=float(ratio), agreement=float(agreement), median_deg=float(median))


class Capture:
    """Keep the first contiguous episode in each round on disjoint reserved robots."""

    def __init__(self, n, seed):
        self.n = n
        self.size = split_size(n)
        self.seed = seed
        self.rows = []

    def add(self, batch, limit):
        k = self.size * 2
        fields = (
            "tile",
            "step",
            "valid",
            "sensor",
            "normal",
            "load",
            "label_ok",
            "mode",
            "actor_noise",
            "pushed",
            "sloped",
            "agree",
            "motion",
            "command",
        )
        if "support_points" in batch:
            fields += ("support_points", "up_b")
        self.rows.append({key: batch[key][:limit, :k].copy() for key in fields})

    def finish(self):
        raw = {key: np.concatenate([r[key] for r in self.rows]) for key in self.rows[0]}
        self.rows.clear()
        sets, coverage = {}, {}
        for group, name in enumerate(("val", "test")):
            rows = defaultdict(list)
            stats = defaultdict(int)
            worlds = torch.arange(group * self.size, (group + 1) * self.size)
            for wave in range(ROUNDS):
                start = wave * (ROUND_STEPS + 1)
                if len(raw["valid"]) - start < HISTORY:
                    break
                if wave and raw["valid"][start - 1, worlds.numpy()].any():
                    raise ValueError("Missing forced reset between evaluation rounds")
                data = {
                    key: arr[start : start + ROUND_STEPS, group * self.size : (group + 1) * self.size]
                    for key, arr in raw.items()
                }
                data["valid"] = np.logical_and.accumulate(data["valid"], axis=0)
                valid = data["valid"]
                tiles = reserved_tiles(worlds, self.n, wave).numpy()
                if ((data["tile"] != tiles) & valid).any() or (
                    (data["step"] != np.arange(1, len(valid) + 1)[:, None]) & valid
                ).any():
                    raise ValueError("Reserved terrain assignment or episode continuity mismatch")
                for j, world in enumerate(worlds.tolist()):
                    episode = wave * self.n + world
                    seed = int(np.random.SeedSequence([self.seed, 723, episode]).generate_state(1)[0])
                    case = dict(terrain=TERRAINS[j % len(TERRAINS)], sample_seed=seed)
                    for noise in (0, 1):
                        sample = episode_arrays(data, j, case, noise, HISTORY, 2 * episode + noise, False)
                        if sample is not None:
                            for key, value in sample.items():
                                rows[key].append(value)
                end = valid.copy()
                end[: HISTORY - 1] = False
                stats["rounds"] += 1
                stats["episodes"] += int(end.any(0).sum())
                stats["actor_noisy_frames"] += int((end & (data["actor_noise"] > 0)).sum())
                stats["pushes"] += int((valid & data["pushed"]).sum())
                contact, known, ok = label_masks(data["load"], data["label_ok"], data["agree"])
                for count in range(5):
                    stats[f"support/{count}"] += int((end & known.all(-1) & (contact.sum(-1) == count)).sum())
                ambiguous = end[..., None] & known & contact & ~ok
                stats["ambiguous_normals"] += int(ambiguous.sum())
                step = data["tile"] % len(TERRAINS) == TERRAINS.index("step")
                stats["ambiguous_normals/step"] += int(ambiguous[step].sum())
                stats["contact_conflict"] += int((~known & end[..., None]).sum())
                for key, value in exposure(data, ok, end).items():
                    stats[key] += value
                for key, value in counts(data["mode"][end], MODES).items():
                    stats[f"mode/{key}"] += value
                for key, value in counts(data["motion"][0, end.any(0)], MOTIONS).items():
                    stats[f"episodes/{key}"] += value
            sets[name] = stack_rows(rows, name, HISTORY)
            coverage[name] = dict(stats)
        return sets, coverage


def counts(x, names):
    return dict(zip(names, np.bincount(x, minlength=len(names)).tolist(), strict=True))


def contact_counts(tile, ok, sloped, use):
    """Physical wheel samples, before doubling clean/noisy inputs for comparison."""
    kinds = tile % len(TERRAINS)
    result = {}
    for key, mask in (("loaded", ok), ("slope_gt3deg", ok & sloped)):
        values = np.bincount(kinds[use], weights=mask[use].sum(-1), minlength=len(TERRAINS))
        result.update({f"{key}/{name}": int(v) for name, v in zip(TERRAINS, values, strict=True)})
    return result


def exposure(batch, ok, use, seen=None):
    result = contact_counts(batch["tile"], ok, batch["sloped"], use)
    axes = np.abs(batch["command"]) > 0
    straight, turn = axes[..., 0], axes[..., -1]
    lateral = axes[..., 1] if axes.shape[-1] == 3 else np.zeros_like(turn)
    if lateral.any():
        result["command/lateral"] = int((use & lateral).sum())
    for name, selected in (
        ("straight", straight & ~turn),
        ("yaw", turn & ~straight),
        ("combined", straight & turn),
        ("stop", ~(straight | lateral | turn)),
    ):
        result[f"command/{name}"] = int((use & selected).sum())
    result["command/reverse"] = int((use & (batch["command"][..., 0] < 0)).sum())
    labelled = use & ok.any(-1)
    for key, value in counts(batch["mode"][labelled], MODES).items():
        result[f"labelled_mode/{key}"] = value
    for leg, value in zip(("FL", "FR", "HL", "HR"), ok[use].sum(0), strict=True):
        result[f"wheel/{leg}"] = int(value)
    # Count each episode only once per condition, even across 24-step blocks.
    hits = {name: labelled & (batch["mode"] == i) for i, name in enumerate(MODES)}
    slope = use & (ok & batch["sloped"]).any(-1)
    for name in ("step", "patch"):
        hits[name] = slope & ((batch["tile"] % len(TERRAINS)) == TERRAINS.index(name))
    flags = np.stack(list(hits.values()), axis=-1)
    if seen is None:
        # Capture supplies a single contiguous episode per world and round.
        totals = flags.any(0).sum(0)
    else:
        totals = np.zeros(len(hits), int)
        for i, now in enumerate(flags):
            seen[~batch["valid"][i] | (batch["step"][i] == 1)] = False
            totals += (now & ~seen).sum(0)
            seen |= now
    for name, value in zip(hits, totals, strict=True):
        result[f"episodes_with/{name}"] = int(value)
    return result


def gaps(stats):
    """Report absence rather than claiming that a sample count guarantees generalization."""
    return [
        k
        for k, v in stats.items()
        if not v
        and (
            k.startswith(("labelled_mode/", "command/", "wheel/", "loaded/"))
            or k in ("slope_gt3deg/step", "slope_gt3deg/patch")
        )
    ]


class Windows:
    """Carry just the last 19 sensor frames per world across rollout boundaries."""

    def __init__(self, n, seed, *, expanded=False, local=False):
        self.local = local
        self.plane = StreamPlane(n) if expanded or local else None
        self.rng = np.random.default_rng(seed)
        self.tail = np.zeros((n, HISTORY - 1, 65), np.float32)
        self.age = np.zeros(n, dtype=int)
        self.last_step = np.full(n, -1)
        self.last_tile = np.full(n, -1)
        self.last_noise = np.full(n, -1)
        self.seen = np.zeros((n, len(MODES) + 2), bool)
        self.totals = defaultdict(int)
        self.previous_known = np.zeros((n, 4), bool)
        self.previous_contact = np.zeros((n, 4), bool)

    def build(self, batch):
        t, n = batch["valid"].shape
        if n != len(self.tail) or not t:
            raise ValueError("Expected a non-empty block with fixed world order")
        valid = batch["valid"] & (batch["tile"] >= 0) & (batch["tile"] < TRAIN_TILES) & (batch["step"] > 0)
        contact, known, ok = label_masks(batch["load"], batch["label_ok"], batch["agree"])
        known = known & valid[..., None]
        ok = ok & valid[..., None]
        # No reset sensor or held-out measurement enters train-side feature processing.
        # Use a harmless pose for empty slots, never selected into a window.
        sensor = np.where(valid[..., None], batch["sensor"], 0.0)
        sensor[..., 2] = np.where(valid, sensor[..., 2], -1.0)
        values = features(sensor.reshape(-1, 34), batch["noise"].reshape(-1, 1), self.rng, include_filtered=False)
        eligible = np.zeros_like(valid)
        carry = np.zeros_like(valid)
        for j in range(t):
            step, tile, noise = (batch[k][j] for k in ("step", "tile", "noise"))
            continuous = (step == self.last_step + 1) & (tile == self.last_tile) & (noise == self.last_noise)
            carry[j] = valid[j] & (self.age > 0) & continuous
            self.totals["discontinuities"] += int((valid[j] & (self.age > 0) & ~continuous).sum())
            self.age = np.where(valid[j], np.where(continuous, self.age + 1, 1), 0)
            eligible[j] = self.age >= HISTORY
            self.last_step, self.last_tile, self.last_noise = step.copy(), tile.copy(), noise.copy()
        # Thin only endpoints, never individual frames inside the input history.
        keep = eligible & known.any(-1) & ((batch["mode"] != 4) | (self.rng.random((t, n)) < 0.20))
        if self.local:
            # Save scarce transition and partial support windows even during Full Holding.
            prev = np.concatenate((self.previous_contact[None], contact[:-1]), axis=0)
            prev_ok = np.concatenate((self.previous_known[None], known[:-1]), axis=0)
            change = (prev_ok & known & (contact != prev)).any(-1) & carry
            partial = known.all(-1) & (contact.sum(-1) < 4)
            extra = eligible & (change | partial)
            self.totals["retained_extra"] += int((extra & ~keep).sum())
            keep |= extra
        raw_ends = eligible[..., None] & known
        self.totals["negative_wheels"] += int((keep[..., None] & known & ~contact).sum())
        self.totals["contact_conflict"] += int((eligible[..., None] & ~known).sum())
        self.totals["ambiguous_normals"] += int((raw_ends & contact & ~ok).sum())
        self.totals["episodes"] += int((valid & (batch["step"] == 1)).sum())
        self.totals["eligible"] += int(eligible.sum())

        def append(values, prefix=None):
            a = values.reshape(t, n, -1).transpose(1, 0, 2)
            if a.dtype.kind == "f":
                a = a.astype(np.float32)
            if prefix is None:
                prefix = np.zeros((n, HISTORY - 1, a.shape[-1]), a.dtype)
            return np.concatenate((prefix, a), axis=1)

        x = append(values["x"], self.tail)
        self.tail = x[:, 1 - HISTORY :].copy()
        ids = np.flatnonzero(np.pad(keep.T, ((0, 0), (HISTORY - 1, 0))))
        data = dict(x=torch.from_numpy(x.reshape(-1, 65)), ids=torch.from_numpy(ids))
        for key, a, shape in (
            ("base", values["base"], (3,)),
            ("roll", values["roll"], (4, 3)),
            ("side", values["side"], (4, 3)),
            ("target", np.where(ok[..., None], batch["normal"], 0.0), (4, 3)),
            ("ok", ok, (4,)),
            ("contact", contact, (4,)),
            ("contact_ok", known, (4,)),
        ):
            data[key] = torch.from_numpy(append(a).reshape(-1, *shape))
        if self.plane is not None:
            filtered = self.plane.block(values["x"][:, :34], carry, values["base"])
            for name, arr in filtered.items():
                data[name] = torch.from_numpy(append(arr).reshape(-1, *arr.shape[1:]))
            # Count observed transitions adjacent in time, including block boundaries.
            # The endpoint must be sampled and both classifications must be known.
            before = np.concatenate((self.previous_contact[None], contact[:-1]), axis=0)
            pairs = known & np.concatenate((self.previous_known[None], known[:-1]), axis=0)
            change = pairs & (keep & carry)[..., None] & (before != contact)
            self.totals["contact_onset"] += int((change & contact).sum())
            self.totals["contact_loss"] += int((change & ~contact).sum())
            self.previous_known = known[-1].copy()
            self.previous_contact = contact[-1].copy()
            support = contact.sum(2)
            for i in range(5):
                self.totals[f"support/{i}"] += int((keep & known.all(2) & (support == i)).sum())
        for name, value in dict(
            frames=valid.sum(),
            windows=keep.sum(),
            pushes=(batch["pushed"] & valid).sum(),
            actor_noise=(batch["actor_noise"] > 0)[keep].sum(),
            sensor_noise=(batch["noise"] > 0)[keep].sum(),
            exploration=batch["explored"][keep].sum(),
            labels=ok[keep].sum(),
        ).items():
            self.totals[name] += int(value)
        for key, kinds in (("mode", MODES), ("motion", MOTIONS), ("tile", TERRAINS)):
            for name, value in counts(batch[key][keep] % len(kinds), kinds).items():
                self.totals[f"{key}/{name}"] += value
        for key, value in exposure(batch, ok, keep, self.seen).items():
            self.totals[key] += value
        return data
