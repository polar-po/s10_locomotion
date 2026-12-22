"""Versioned, simulator-independent stop/recovery evaluation protocol."""

import copy
import hashlib
import json
import math
from itertools import groupby

import numpy as np

PROTOCOL = "s10_stop_recovery_4"
SURFACE_SEED_NAMESPACE = "s10_stop_recovery_1"
SHORT_STOP_PROFILES = ("forward_08_stop7", "backward_08_stop7")
TERRAINS = {
    "flat": {},
    "up8": {"slope_x_deg": 8.0},
    "down8": {"slope_x_deg": -8.0},
    "up15": {"slope_x_deg": 15.0},
    "down15": {"slope_x_deg": -15.0},
    "cross_left10": {"slope_y_deg": 10.0},
    "cross_right10": {"slope_y_deg": -10.0},
    "rough1cm": {"rough_m": 0.01},
    "rough3cm": {"rough_m": 0.03},
    "waves3cm": {"wave_m": 0.03},
}


def phase(end_s, command=(0.0, 0.0, 0.0)):
    return {"end_s": float(end_s), "command": list(command)}


def profiles():
    result = {"initial_stop": {"phases": [phase(120)]}}
    commands = {
        "forward_03": (0.3, 0, 0),
        "forward_08": (0.8, 0, 0),
        "forward_15": (1.5, 0, 0),
        "backward_08": (-0.8, 0, 0),
        "turn_left": (0, 0, 0.8),
        "turn_right": (0, 0, -0.8),
        "combined_left": (0.6, 0, 0.5),
        "combined_right": (0.6, 0, -0.5),
    }
    for name, command in commands.items():
        result[name] = {"phases": [phase(2), phase(8, command), phase(38)]}
    result["speed_change"] = {
        "phases": [phase(2), phase(5, (0.3, 0, 0)), phase(8, (1.0, 0, 0)), phase(10, (0.3, 0, 0)), phase(40)]
    }
    result["reverse_stop"] = {"phases": [phase(2), phase(6, (0.8, 0, 0)), phase(10, (-0.8, 0, 0)), phase(40)]}
    result["restart"] = {"phases": [phase(2), phase(8, (0.8, 0, 0)), phase(28), phase(34, (-0.3, 0, 0)), phase(64)]}
    for name, kind, vector in (
        ("push_forward", "linear_body", [0.3, 0, 0]),
        ("push_side", "linear_body", [0, 0.3, 0]),
        ("push_roll", "angular_body", [0.7, 0, 0]),
        ("push_pitch", "angular_body", [0, 0.7, 0]),
    ):
        result[name] = {
            "phases": [phase(50)],
            "impulse": {"kind": kind, "delta": vector, "earliest_s": 5.0, "deadline_s": 20.0, "holding_s": 1.0},
        }
    return result


def fixed_push(phases, time_s, kind, delta):
    return {"phases": phases, "impulse": {"scheduled_s": time_s, "kind": kind, "delta": delta}}


def all_profiles():
    result = profiles()
    for label in ("side", "roll"):
        impulse = dict(result["push_" + label]["impulse"], require_full=True, holding_s=0.5)
        result["full_push_" + label] = {"phases": [phase(50)], "impulse": impulse}
    result["initial_stop_600"] = {"phases": [phase(600)]}
    for name in SHORT_STOP_PROFILES:
        movement = result[name.removesuffix("_stop7")]["phases"][1]["command"]
        result[name] = {"phases": [phase(2), phase(8, movement), phase(15)]}
    for kind, axis, names, strengths in (
        ("linear_body", 0, ("forward", "backward"), (0.15, 0.45)),
        ("linear_body", 1, ("left", "right"), (0.15, 0.45)),
        ("angular_body", 0, ("roll_pos", "roll_neg"), (0.35, 1.05)),
        ("angular_body", 1, ("pitch_pos", "pitch_neg"), (0.35, 1.05)),
        ("angular_body", 2, ("yaw_pos", "yaw_neg"), (0.35, 1.05)),
    ):
        for direction, sign in zip(names, (1, -1), strict=True):
            for level, strength in zip(("weak", "strong"), strengths, strict=True):
                delta = [0.0] * 3
                delta[axis] = sign * strength
                result[f"fixed_{direction}_{level}"] = fixed_push([phase(35)], 6.0, kind, delta)
    for name, vx, yaw, when, kind, delta in (
        ("brake_push_side", 0.8, 0, 8.10, "linear_body", [0, 0.30, 0]),
        ("brake_push_pitch", -0.8, 0, 8.10, "angular_body", [0, -0.70, 0]),
        ("turn_stop_push_roll", 0, 0.8, 9.0, "angular_body", [-0.70, 0, 0]),
        ("combined_stop_push_forward", 0.6, -0.5, 11.0, "linear_body", [0.30, 0, 0]),
    ):
        result[name] = fixed_push([phase(2), phase(8, (vx, 0, yaw)), phase(38)], when, kind, delta)
    return result


def suite_profiles(suite):
    if suite == "standard":
        return tuple(profiles())
    if suite == "extended":
        optional = (*SHORT_STOP_PROFILES, "initial_stop_600", "full_push_side", "full_push_roll")
        return tuple(name for name in all_profiles() if name not in optional)
    return (
        "initial_stop",
        "forward_08",
        "reverse_stop",
        "turn_left",
        "restart",
        "push_side",
        "fixed_right_strong",
        "fixed_roll_pos_weak",
        "brake_push_side",
        "turn_stop_push_roll",
    )


def make_cases(terrains=None, selected_profiles=None, repeats=3, seed=42):
    terrain_names = list(TERRAINS) if terrains is None else list(terrains)
    available = all_profiles()
    profile_names = list(profiles()) if selected_profiles is None else list(selected_profiles)
    if repeats < 1 or not terrain_names or not profile_names:
        raise ValueError("Use nonempty terrain/profile selections and positive repeats.")
    if len(set(terrain_names)) != len(terrain_names) or len(set(profile_names)) != len(profile_names):
        raise ValueError("Duplicate terrain/profile selections are not allowed.")
    if set(terrain_names) - TERRAINS.keys() or set(profile_names) - available.keys():
        raise ValueError("Unknown terrain or profile.")
    cases = []
    for terrain in terrain_names:
        for profile in profile_names:
            for repeat in range(repeats):
                # Geometry and reset seed depend on terrain/repeat, not batch or
                # selection order. All command histories share the same surface.
                token = f"{SURFACE_SEED_NAMESPACE}/{seed}/{terrain}/{repeat}".encode()
                sample_seed = int.from_bytes(hashlib.sha256(token).digest()[:4], "little")
                offset = np.random.default_rng(sample_seed).uniform(-1, 1, 5) * [0.02, 0.02, 0.01, 0.01, 0.03]
                case = copy.deepcopy(available[profile])
                case.update(
                    id=f"{terrain}__{profile}__r{repeat}",
                    terrain=terrain,
                    surface=copy.deepcopy(TERRAINS[terrain]),
                    profile=profile,
                    repeat=repeat,
                    sample_seed=sample_seed,
                    initial_offset=offset.tolist(),
                    duration_s=case["phases"][-1]["end_s"],
                )
                cases.append(case)
    return cases


def command_at(case, time_s):
    for item in case["phases"]:
        if time_s < item["end_s"] - 1e-8:
            return np.asarray(item["command"], dtype=np.float32)
    return np.zeros(3, dtype=np.float32)


def batches(cases, size):
    if size < 1:
        raise ValueError("Batch size must be positive.")
    # Equal-duration cases together avoid simulating short tests for 120 seconds.
    ordered = sorted(cases, key=lambda case: (-case["duration_s"], case["id"]))
    result = []
    for _, group in groupby(ordered, key=lambda case: case["duration_s"]):
        items = list(group)
        result.extend(items[i : i + size] for i in range(0, len(items), size))
    return result


def protocol_digest(cases, seed, criteria):
    value = {"protocol": PROTOCOL, "cases": sorted(cases, key=lambda c: c["id"]), "seed": seed, "criteria": criteria}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def surface_heights(surface, x, y, sample_seed):
    """Height at a centered regular grid; no global RNG or simulator dependency."""
    from scipy.interpolate import RegularGridInterpolator

    xx, yy = np.meshgrid(x, y, indexing="ij")
    height = math.tan(math.radians(surface.get("slope_x_deg", 0))) * xx
    height += math.tan(math.radians(surface.get("slope_y_deg", 0))) * yy
    if surface.get("wave_m", 0):
        height += surface["wave_m"] * np.sin(2 * np.pi * xx / 2.0) * np.cos(2 * np.pi * yy / 2.0)
    if surface.get("rough_m", 0):
        axes = [np.linspace(axis[0], axis[-1], round(np.ptp(axis) / 0.2) + 1) for axis in (x, y)]
        rng = np.random.default_rng(sample_seed)
        coarse = rng.uniform(-surface["rough_m"], surface["rough_m"], (len(axes[0]), len(axes[1])))
        height += RegularGridInterpolator(axes, coarse)(np.stack((xx, yy), axis=-1))
    return height
