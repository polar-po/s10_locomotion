"""Deterministic surfaces and independent checks on loaded Newton contacts."""

import numpy as np

from ..ground_plane import unit
from ..stop_recovery_cases import phase, surface_heights

SIZE = (16.0, 8.0)
X, Y = (np.linspace(-s / 2, s / 2, round(s / 0.1) + 1) for s in SIZE)
TYPES = (
    "flat",
    "flat",
    "grade",
    "grade",
    "grade",
    "cross",
    "cross",
    "cross",
    "rough",
    "rough",
    "rough",
    "rough",
    "v",
    "ridge",
    "patch",
    "patch",
    "step",
    "step",
    "wave",
    "wave",
)
PROBE = ("flat", "grade", "cross", "v", "ridge", "patch", "step", "rough")
MODES = ("Drive", "Deceleration", "Wheel Holding", "Recovery", "Full Holding")


def cases_for(seed, batch, probe=False):
    """Each batch has a new set of geometries, starts and commands."""
    result = []
    for i, kind in enumerate(PROBE if probe else TYPES):
        key = int(np.random.SeedSequence([seed, batch, i, int(probe)]).generate_state(1)[0])
        rng = np.random.default_rng(key)
        sign = (-1) ** (i + batch)
        deg = 15.0 if probe else sign * rng.uniform(4, 15)
        surface = dict(kind=kind, rough_m=0.0, wave_m=0.0)
        if kind == "grade":
            surface.update(slope_x_deg=deg)
        elif kind == "cross":
            surface.update(slope_y_deg=deg, slope_x_deg=0.0 if probe else rng.uniform(-6, 6))
        elif kind == "rough":
            surface.update(rough_m=rng.uniform(0.012, 0.045))
        elif kind == "wave":
            surface.update(wave_m=rng.uniform(0.015, 0.05))
        elif kind in ("v", "ridge"):
            surface.update(angle=abs(deg), rough_m=0.08)
        elif kind == "patch":
            surface.update(angle=deg, side=1 if probe else sign, rough_m=0.06)
        elif kind == "step":
            surface.update(height=0.035 if probe else sign * rng.uniform(0.02, 0.065), rough_m=0.07)
        offset = rng.uniform(-1, 1, 5) * [0.05, 0.03, 0.02, 0.02, 0.12] if not probe else np.zeros(5)
        speed = rng.uniform(0.35, 1.35)
        turn = rng.uniform(0.5, 1.25)
        profiles = [
            ("stop", 0, 0),
            ("forward", speed, 0),
            ("reverse", -speed, 0),
            ("turn_l", 0, turn),
            ("turn_r", 0, -turn),
            ("arc_l", 0.65, turn),
            ("arc_r", 0.65, -turn),
            ("restart", speed, 0),
            ("push", 0, 0),
            ("brake_push", 0.85, 0),
        ]
        label, v, w = profiles[(i + 3 * batch) % len(profiles)]
        phases = [phase(1), phase(4, (v, 0, w)), phase(8)]
        if label == "restart":
            phases.append(phase(10, (-0.5, 0, 0)))
        phases.append(phase(14))
        if probe:
            label, phases = "probe", [phase(3)]
        result.append(
            dict(
                id=f"b{batch:03d}_{i:02d}_{kind}",
                terrain=kind,
                profile=label,
                phases=phases,
                duration_s=phases[-1]["end_s"],
                sample_seed=key,
                surface=surface,
                initial_offset=offset.tolist(),
            )
        )
    return result


def heights(surface, seed):
    kind = surface["kind"]
    x, y = np.meshgrid(X, Y, indexing="ij")
    if kind in ("v", "ridge"):
        z = (1 if kind == "v" else -1) * np.abs(y) * np.tan(np.deg2rad(surface["angle"]))
        return z + x * np.tan(np.deg2rad(surface.get("slope_x_deg", 0.0)))
    if kind == "patch":
        if pitch := surface.get("pitch_m"):
            # Separate short ramps on alternating sides, with a flat gap.
            lane = np.floor((x + 0.1) / pitch)
            x = x - lane * pitch
            y = y * np.where(lane % 2 == 0, 1, -1)
        # One front wheel crosses a short ramp. Other three begin on level ground.
        ramp = np.clip(x - 0.1, 0, 0.4) * np.clip((0.9 - x) / 0.4, 0, 1)
        return ramp * np.clip(y * surface["side"] / 0.1, 0, 1) * np.tan(np.deg2rad(surface["angle"]))
    if kind == "step":
        if surface.get("vertical"):
            # Evaluation-only three risers. Row i is the tread starting at X[i].
            return surface["height"] * sum((x >= edge - 1e-7).astype(float) for edge in (0.0, 0.4, 0.8))
        # Treads separated by a finite 10 cm bevel, not an ideal vertical wall.
        if pitch := surface.get("pitch_m"):
            # Alternate up and down edges. The first 10 cm bevel stays at x=0.
            x = pitch / 2 + 0.05 - np.abs((x + pitch / 2 - 0.05) % (2 * pitch) - pitch)
        return surface["height"] * np.clip(x / 0.1, 0, 1)
    return surface_heights(surface, X, Y, seed)


def terrain_mesh(difficulty, cfg):
    import trimesh

    if not np.allclose(cfg.size, SIZE):
        raise ValueError("Wrong terrain tile size")
    xx, yy = np.meshgrid(X + SIZE[0] / 2, Y + SIZE[1] / 2, indexing="ij")
    h = heights(cfg.surface, cfg.sample_seed)
    if cfg.surface.get("vertical"):
        # Duplicate each riser's x at the two adjacent tread heights. Keep the
        # original grid for conservative spawning and contact lookup.
        edges = np.flatnonzero(np.diff(h[:, 0])) + 1
        h = np.insert(h, edges, h[edges - 1], axis=0)
        xx = np.insert(xx, edges, xx[edges], axis=0)
        yy = np.insert(yy, edges, yy[edges], axis=0)
    top = np.c_[xx.ravel(), yy.ravel(), h.ravel()]
    ids = np.arange(len(top)).reshape(h.shape)
    a, b, c, d = [v.ravel() for v in (ids[:-1, :-1], ids[1:, :-1], ids[:-1, 1:], ids[1:, 1:])]
    rim = np.r_[ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]]
    low = np.arange(len(rim)) + len(top)
    center = np.full_like(low, len(top) + len(low))
    bottom = h.min() - 0.08
    vertices = np.vstack([top, np.c_[top[rim, :2], np.full(len(rim), bottom)], [*np.divide(SIZE, 2), bottom]])
    nxt, low_next = np.roll(rim, -1), np.roll(low, -1)
    faces = np.vstack(
        [
            np.c_[a, b, c],
            np.c_[b, d, c],
            np.c_[rim, low, low_next],
            np.c_[rim, low_next, nxt],
            np.c_[center, low_next, low],
        ]
    )
    return [trimesh.Trimesh(vertices=vertices, faces=faces, process=False)], np.array([*np.divide(SIZE, 2), 0.0])


def triangle(grids, env, xy):
    """Height and upward normal at actual ground contact xy in tile coordinates."""
    coord = (xy + np.divide(SIZE, 2)) * 10
    cell = np.clip(np.floor(coord).astype(int), 0, np.array(grids.shape[1:]) - 2)
    i, j = cell.T
    u, v = (coord - cell).T
    a, b, c, d = [grids[env, i + di, j + dj] for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1))]
    lower = u + v <= 1
    dx = np.where(lower, b - a, d - c)
    dy = np.where(lower, c - a, d - b)
    height = np.where(lower, a + u * dx + v * dy, d + (u - 1) * dx + (v - 1) * dy)
    return height, unit(np.c_[-10 * dx, -10 * dy, np.ones_like(dx)])


def contact_targets(grids, wheel, points, normal, force, *, tile_ids=None, stair_tiles=None):
    """One row per loaded static-ground contact. Normals and forces point toward wheel.

    Sum normal loads and average the corresponding actual mesh normals. Discard
    edge contacts if geometry, position or significant component normals disagree.
    """
    count = len(grids if tile_ids is None else tile_ids) * 4
    if not all(np.isfinite(x).all() for x in (points, normal, force)):
        raise ValueError("Non-finite Newton contact")
    load = np.maximum(0.0, (force * normal).sum(1))
    tiles = wheel // 4 if tile_ids is None else tile_ids[wheel // 4]
    height, truth = triangle(grids, tiles, points[:, :2])
    ambiguous = np.zeros(len(points), dtype=bool)
    if stair_tiles is not None:
        stairs = stair_tiles[tiles]
        x = points[stairs, 0]
        ix = np.clip(np.floor((x + SIZE[0] / 2) * 10).astype(int), 0, len(X) - 1)
        height[stairs] = grids[tiles[stairs], ix, 0]
        truth[stairs] = [0.0, 0.0, 1.0]
        # Never assign a tread label to a vertical wall or to the shared edge.
        ambiguous[stairs] = (np.abs(x[:, None] - np.array([0.0, 0.4, 0.8])) < 0.003).any(1)
    err = np.rad2deg(np.arccos((unit(normal) * truth).sum(1).clip(-1, 1)))
    dz = np.abs(points[:, 2] - height)
    total = np.bincount(wheel, weights=load, minlength=count)
    significant = load > np.maximum(0.1, 0.05 * total[wheel])

    def average(values):
        sums = np.zeros((count, 3))
        np.add.at(sums, wheel, load[:, None] * values)
        return sums / np.maximum(total[:, None], 1e-8)

    mean_normal = unit(average(truth))
    disagree = (truth * mean_normal[wheel]).sum(1) < np.cos(np.deg2rad(5))
    outside = (np.abs(points[:, :2]) >= np.divide(SIZE, 2)).any(1)
    bad = significant & ((dz > 0.012) | (err > 8.0) | disagree | outside | ambiguous)
    supported = np.bincount(wheel[significant], minlength=count) > 0
    valid = (total > 3.0) & supported & (np.bincount(wheel[bad], minlength=count) == 0)
    worst = np.zeros((count, 2))
    np.maximum.at(worst, wheel[significant], np.c_[err, dz][significant])
    return dict(
        load=total.reshape(-1, 4),
        label_ok=valid.reshape(-1, 4),
        point=average(points).reshape(-1, 4, 3),
        normal_w=mean_normal.reshape(-1, 4, 3),
        mesh_check=worst.reshape(-1, 4, 2),
    )
