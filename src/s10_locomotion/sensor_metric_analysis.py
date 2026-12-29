"""Offline distributions/events for already recorded sensor traces; no simulation."""

import numpy as np


def finite_json(value):
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"samples": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "samples": int(values.size),
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def runs(mask, breaks):
    start = None
    for j in range(len(mask)):
        if start is not None and (not mask[j] or breaks[j]):
            yield start, j
            start = None
        if mask[j] and start is None:
            start = j
    if start is not None:
        yield start, len(mask)


def analyze_sensor_trace(rows, index, dt):
    """Case-specific summaries. Reset crossings split runs and never add distance."""
    command = rows["command_body"][:, index]
    velocity = rows["velocity_body"][:, index]
    position = rows["root_position"][:, index, :2]
    mode = rows["mode"][:, index].reshape(-1)
    reset_after = rows["reset"][:, index].astype(bool).reshape(-1)
    breaks = np.r_[False, reset_after[:-1]]
    stop = (np.linalg.norm(command[:, :2], axis=1) < 0.05) & (abs(command[:, 2]) < 0.10)
    if "trial_stop" in rows:
        stop = rows["trial_stop"][:, index].reshape(-1).astype(bool)
    linear = np.linalg.norm(command[:, :2], axis=1)
    yaw_active = abs(command[:, 2]) >= 0.10
    error = velocity - command
    groups = {
        "moving": ~stop,
        "forward": ~stop & (command[:, 0] >= 0.05) & ~yaw_active,
        "backward": ~stop & (command[:, 0] <= -0.05) & ~yaw_active,
        "pure_yaw": ~stop & (linear < 0.05) & yaw_active,
        "combined": ~stop & (linear >= 0.05) & yaw_active,
    }
    tracking = {}
    for name, mask in groups.items():
        tracking[name] = {"samples": int(mask.sum()), "seconds": float(mask.sum() * dt), "axes": {}}
        for j, axis in enumerate(("vx_mps", "vy_mps", "yaw_radps")):
            valid = mask & np.isfinite(error[:, j])
            tracking[name]["axes"][axis] = {
                "command_mean": float(command[valid, j].mean()) if valid.any() else None,
                "actual_mean": float(velocity[valid, j].mean()) if valid.any() else None,
                "bias": float(error[valid, j].mean()) if valid.any() else None,
                "rmse": float(np.sqrt(np.mean(error[valid, j] ** 2))) if valid.any() else None,
                "absolute_error": distribution(abs(error[valid, j])),
            }
    segments = []
    for start, end in runs(stop, breaks):
        points = position[start:end]
        displacement = np.linalg.norm(points - points[0], axis=1)
        hold_indices = np.flatnonzero(mode[start:end] == 2)
        ended_move = end < len(stop) and not breaks[end] and not stop[end]
        segments.append(
            {
                "start_s": start * dt,
                "duration_observed_s": (end - start) * dt,
                "end": "move_command"
                if ended_move
                else "reset"
                if end < len(stop) or reset_after[end - 1]
                else "trace_end",
                "completed": bool(ended_move),
                "first_holding_latency_s": float(hold_indices[0] * dt) if hold_indices.size else None,
                "final_observed_displacement_m": float(displacement[-1]),
                "max_observed_displacement_m": float(displacement.max()),
                "path_length_observed_m": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                "holding_fraction": float((mode[start:end] == 2).mean()),
                "recovery_fraction": float((mode[start:end] == 3).mean()),
            }
        )
    events = []
    for j in range(1, len(mode)):
        if breaks[j] or mode[j] == mode[j - 1]:
            continue
        event = {"time_s": j * dt, "from": int(mode[j - 1]), "to": int(mode[j])}
        if mode[j - 1] == 2 and mode[j] == 3:
            causes = rows.get("diagnostic_recovery_causes")
            event["causes"] = (
                [
                    name
                    for name, flag in zip(("gyro", "wheel", "displacement", "tilt"), causes[j, index], strict=True)
                    if flag
                ]
                if causes is not None
                else None
            )
        events.append(event)
    recovery = []
    for start, end in runs(mode == 3, breaks):
        returned = end < len(mode) and not breaks[end] and mode[end] == 2
        recovery.append(
            {
                "start_s": start * dt,
                "observed_s": (end - start) * dt,
                "end": "holding"
                if returned
                else "move_command"
                if end < len(mode) and not breaks[end]
                else "reset"
                if end < len(mode) or reset_after[end - 1]
                else "trace_end",
                "return_time_s": (end - start) * dt if returned else None,
            }
        )
    by_state = {}
    details = (
        "height",
        "mirror_error",
        "torque",
        "joint_velocity",
        "wheel_residual",
        "hold_error",
        "force_norm",
        "slip_approx",
        "support_wheels",
        "load_imbalance_fraction",
        "ground_plane_residual_m",
        "ground_slope_approx_deg",
        "body_ground_normal_angle_approx_deg",
    )
    for state, name in enumerate(("Moving", "Deceleration", "Holding", "Recovery")):
        mask = mode == state
        values = {
            "samples": int(mask.sum()),
            "seconds": float(mask.sum() * dt),
            "speed_mps": distribution(np.linalg.norm(velocity[mask, :2], axis=1)),
            "yaw_abs_radps": distribution(abs(velocity[mask, 2])),
            "tilt_abs_deg": distribution(np.rad2deg(abs(rows["roll_pitch"][mask, index]))),
        }
        for key in details:
            field = "diagnostic_" + key
            if field in rows:
                array = rows[field][mask, index]
                if array.ndim == 1:
                    values[key] = distribution(array)
                else:
                    values[key] = [distribution(array[:, j]) for j in range(array.shape[1])]
        by_state[name] = values
    # Fixed-evaluation response: command plateaus, interrupted plateaus stay censored.
    responses = []
    changes = np.r_[True, np.any(abs(np.diff(command, axis=0)) > 1e-6, axis=1)] | breaks
    starts = np.flatnonzero(changes)
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(command)
        for axis, name, tolerance in ((0, "vx_mps", 0.05), (2, "yaw_radps", 0.10)):
            if start == 0 or breaks[start] or abs(command[start, axis] - command[start - 1, axis]) <= 1e-6:
                continue
            good = abs(error[start:end, axis]) <= tolerance
            dwell = max(1, round(0.2 / dt))
            stable = (
                np.convolve(good.astype(int), np.ones(dwell, dtype=int), mode="valid") if len(good) >= dwell else []
            )
            reached = np.flatnonzero(np.asarray(stable) == dwell)
            direction = np.sign(command[start, axis] - command[start - 1, axis])
            responses.append(
                {
                    "start_s": start * dt,
                    "axis": name,
                    "target": float(command[start, axis]),
                    "tolerance": tolerance,
                    "required_dwell_s": dwell * dt,
                    "settling_time_s": float((reached[0] + dwell) * dt) if reached.size else None,
                    "overshoot": float(np.maximum(direction * error[start:end, axis], 0).max()),
                }
            )
    return finite_json(
        {
            "schema": "s10_sensor_trace_metrics_1",
            "tracking": tracking,
            "state": by_state,
            "stop_segments": segments,
            "transitions": events,
            "recovery_episodes": recovery,
            "fixed_command_responses": responses,
            "notes": "pre-action samples; terminal crossing excluded; slip/ground plane approximate; missing != zero",
        }
    )
