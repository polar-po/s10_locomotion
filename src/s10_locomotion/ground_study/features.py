"""Causal IMU/encoder processing, independent of contact targets and control."""

from collections import defaultdict

import numpy as np
from scipy.signal import lfilter

from ..ground_plane import cylinder_support, estimate_plane, unit, wheel_geometry
from ..ground_plane_evaluation import (
    GateStats,
    angle,
    iter_traces,
    percent,
    scoring_reference,
    sensor_inputs,
    statistic,
)


def smooth(series, alpha):
    """Causal EMA, initialized with first measurement of this episode."""
    out, _ = lfilter([alpha], [1.0, alpha - 1.0], series, axis=0, zi=(1 - alpha) * series[:1])
    return out


def baseline(q, g, gyro, qd, filtered):
    if filtered:
        # Keep pose lag short. The noisy rate term is used only for trust.
        q, g, gyro, qd = (smooth(s, a) for s, a in zip((q, g, gyro, qd), (0.70, 0.35, 0.28, 0.20), strict=True))
    return estimate_plane(q, g, gyro_b=gyro, qd=qd)


def compare_filters(folder):
    folders = [folder] if (folder / "batch_000").is_dir() else sorted(folder.glob("holding_*"))
    if not folders:
        raise ValueError(f"No stop traces found in {folder}")
    for candidate in folders:
        stats = defaultdict(GateStats)
        errors = defaultdict(list)
        for case, trace, nominal, dt in iter_traces(candidate):
            rot, ref = scoring_reference(case, trace)
            support = trace["diagnostic_contact"].sum(1) >= 3
            for noise in (0, 1):
                sensors = sensor_inputs(trace, nominal, noise, case["sample_seed"])
                for model in "AB":
                    est = baseline(*sensors, model == "B")
                    err = angle(rot.apply(est.normal_b), ref)
                    key = (model, noise)
                    stats[key].add(est.valid & (est.confidence >= 0.7), err, support, dt)
                    errors[key].extend(err[np.isfinite(err)])
        print(candidate.name, "모델 잡음 MAE° 신뢰% 통과중3점미만% 통과중오차>3°% 연속확인 지연중앙값s")
        for key, v in sorted(stats.items()):
            print(
                *key,
                statistic(errors[key]),
                v.rate,
                percent(v.unsupported, v.trusted),
                percent(v.inaccurate, v.scored),
                v.confirmation,
                statistic(v.delays, np.median),
            )


def features(sensor, noise, seed, *, include_filtered=True):
    """Return 65 channels, geometric references and tangent axes. No simulation labels."""
    if sensor.ndim != 2 or sensor.shape[1] != 34 or not np.isfinite(sensor).all():
        raise ValueError("Expected finite gravity, gyro, 12 joint positions and 16 joint rates")
    amplitude = np.repeat([0.05, 0.2, 0.01, 1.5], [3, 3, 12, 16])
    noisy = sensor + noise * amplitude * np.random.default_rng(seed).uniform(-1, 1, sensor.shape)
    g, gyro, q, qd = np.split(noisy, [3, 6, 18], axis=1)
    a = baseline(q, g, gyro, qd[:, :12], False)
    normal = np.where(a.valid[:, None], a.normal_b, -unit(g))
    center, axle = wheel_geometry(q)
    # Relative velocity in body axes. No absolute simulated wheel or base speed.
    vel = (wheel_geometry(q + 1e-5 * qd[:, :12])[0] - center) / 1e-5
    height = (center * normal[:, None]).sum(-1) - cylinder_support(normal, axle)
    residual = height - height.mean(1, keepdims=True)
    roll = unit(np.cross(axle, normal[:, None]))
    side = unit(np.cross(normal[:, None], roll))
    data = np.column_stack([noisy, center.reshape(len(q), 12), vel.reshape(len(q), 12), normal, residual])
    result = dict(
        x=data,
        base=normal,
        score_a=a.confidence,
        roll=roll,
        side=side,
        valid_a=a.valid,
    )
    # Only compute the causal B baseline on a single contiguous episode.
    if include_filtered:
        b = baseline(q, g, gyro, qd[:, :12], True)
        result.update(filtered=b.normal_b, score_b=b.confidence, **tangent_frame(b.normal_b, axle, normal))
    return result


def tangent_frame(normal, axle, fallback):
    """Filtered plane with a safe sensor-only fallback on degenerate fits."""
    base = np.where(np.isfinite(normal).all(1, keepdims=True), normal, fallback)
    roll = unit(np.cross(axle, base[:, None]))
    return dict(base_b=base, roll_b=roll, side_b=unit(np.cross(base[:, None], roll)))


class StreamPlane:
    """B's EMA state, one row per training world, independent of 24-step block boundaries."""

    def __init__(self, n):
        self.state = np.zeros((n, 34))
        self.alpha = np.repeat([0.35, 0.28, 0.70, 0.20], [3, 3, 12, 16])

    def block(self, noisy, carry, fallback):
        t, n = carry.shape
        smooth_rows = np.empty((t, n, 34))
        for j, reading in enumerate(noisy.reshape(t, n, 34)):
            self.state = np.where(carry[j, :, None], self.state + self.alpha * (reading - self.state), reading)
            smooth_rows[j] = self.state
        g, gyro, q, qd = np.split(smooth_rows.reshape(-1, 34), [3, 6, 18], axis=1)
        b = baseline(q, g, gyro, qd[:, :12], False)
        axle = wheel_geometry(noisy[:, 6:18])[1]
        return tangent_frame(b.normal_b, axle, fallback)
