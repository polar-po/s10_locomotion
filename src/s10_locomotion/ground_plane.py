"""S10 offline common-plane estimator. Inputs are only IMU and joint encoders.

Body coordinates, metres, radians. Last joint axis is FL/FR/HL/HR x HipX/HipY/Knee.
No simulation state, contact force, terrain reference, state machine or policy dependency.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlaneEstimate:
    normal_b: np.ndarray
    slope_deg: np.ndarray
    downhill_b: np.ndarray
    distance_m: np.ndarray
    residual_m: np.ndarray
    confidence: np.ndarray
    valid: np.ndarray
    spread_m: np.ndarray
    normal_speed_std_mps: np.ndarray | None


def confidence_score(spread_m, residual_m, normal_speed_std_mps=None):
    """Score valid geometry. Setting a penalty input to zero removes just that penalty."""
    score = np.clip((spread_m - 0.04) / 0.08, 0, 1) / (1 + (residual_m / 0.01) ** 2)
    if normal_speed_std_mps is not None:
        score /= 1 + (normal_speed_std_mps / 0.15) ** 2
    return score


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def wheel_geometry(q):
    """Exact centers and unsigned axle directions from S10.urdf."""
    q = np.asarray(q, dtype=float)
    if q.shape[-1:] != (12,):
        raise ValueError("Expected twelve leg encoder angles.")
    roll, hip, knee = np.moveaxis(q.reshape(*q.shape[:-1], 4, 3), -1, 0)
    lateral = np.array([1, -1, 1, -1])
    x = 0.2277 * np.array([1, 1, -1, -1]) + 0.18 * (np.sin(hip) + np.sin(hip + knee))
    y0 = (0.0779 + 0.045891) * lateral
    z0 = -0.18 * (np.cos(hip) + np.cos(hip + knee))
    c, s = np.cos(roll), np.sin(roll)
    y = 0.0574 * lateral + c * y0 + s * z0
    z = -s * y0 + c * z0
    axle = np.stack((np.zeros_like(c), c, -s), -1)
    return np.stack((x, y, z), -1), axle


def cylinder_support(normal, axles):
    """Support distance of the Stage1 wheel cylinder along a candidate normal."""
    axial = np.abs((axles * normal[..., None, :]).sum(-1)).clip(0, 1)
    return 0.081 * np.sqrt(1 - axial**2) + 0.0185 * axial


def estimate_plane(q, gravity_b, *, gyro_b=None, qd=None):
    """Stateless, vectorized estimate for one timestamp or a batch of samples.

    Confidence is a geometric consistency score, not a contact probability.
    During flight even four aligned encoders cannot prove support.
    """
    q = np.asarray(q, dtype=float)
    gravity_b = np.asarray(gravity_b, dtype=float)
    if gravity_b.shape != q.shape[:-1] + (3,):
        raise ValueError("Supply one projected gravity vector per encoder sample.")
    if (gyro_b is None) != (qd is None):
        raise ValueError("Provide both gyro_b and qd for velocity consistency.")
    finite = np.isfinite(q).all(-1) & np.isfinite(gravity_b).all(-1)
    q = np.where(finite[..., None], q, 0)
    up = -unit(np.where(finite[..., None], gravity_b, 0))
    centers, axles = wheel_geometry(q)
    points = centers
    # TLS fit, followed by two corrections for the different axle tilts.
    for _ in range(3):
        dx = points - points.mean(-2, keepdims=True)
        eig, vec = np.linalg.eigh(dx.swapaxes(-2, -1) @ dx / 4)
        normal = vec[..., 0]
        normal = np.where((normal * up).sum(-1, keepdims=True) < 0, -normal, normal)
        heights = cylinder_support(normal, axles)
        points = centers - heights[..., None] * normal[..., None, :]
    offsets = (points * normal[..., None, :]).sum(-1)
    distance = -offsets.mean(-1)
    residual = offsets.std(-1)
    grade_cos = (normal * up).sum(-1).clip(-1, 1)
    tangent = grade_cos[..., None] * normal - up
    slope = np.rad2deg(np.arccos(grade_cos))
    downhill = np.where((slope >= 0.5)[..., None], unit(tangent), np.nan)
    # A near-line of wheel centers or a nonplanar footprint cannot define a reliable plane.
    spread = np.sqrt(np.maximum(eig[..., 1], 0))
    valid = finite & (np.linalg.norm(up, axis=-1) > 0.99) & (distance > 0) & (spread > 0.04) & (grade_cos > 0.2)
    speed_std = None
    if qd is not None:
        qd, gyro_b = np.asarray(qd, dtype=float), np.asarray(gyro_b, dtype=float)
        if qd.shape != q.shape or gyro_b.shape != up.shape:
            raise ValueError("Sensor velocity layout differs from the pose layout.")
        valid &= np.isfinite(qd).all(-1) & np.isfinite(gyro_b).all(-1)
        # Translation cancels between wheels. Approximate relative normal speeds via FK.
        step = 1e-5
        q_next = q + step * np.where(valid[..., None], qd, 0.0)
        future = wheel_geometry(q_next)[0]
        velocity = (future - centers) / step + np.cross(np.where(valid[..., None], gyro_b, 0)[..., None, :], centers)
        rates = (velocity * normal[..., None, :]).sum(-1)
        speed_std = rates.std(-1)
    score = confidence_score(spread, residual, speed_std)
    return PlaneEstimate(
        np.where(valid[..., None], normal, np.nan),
        np.where(valid, slope, np.nan),
        np.where(valid[..., None], downhill, np.nan),
        np.where(valid, distance, np.nan),
        np.where(valid, residual, np.nan),
        np.where(valid, score, 0.0),
        valid,
        np.where(valid, spread, np.nan),
        np.where(valid, speed_std, np.nan) if speed_std is not None else None,
    )
