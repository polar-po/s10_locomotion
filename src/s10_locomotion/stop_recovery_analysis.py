"""Offline stop/recovery performance reports; never changes policy or control."""

import csv
import json
import math
from pathlib import Path

import numpy as np

from s10_locomotion.sensor_metric_analysis import analyze_sensor_trace, distribution, finite_json, runs
from s10_locomotion.stop_recovery_cases import walk_mode_at

CRITERIA = {"xy_speed_mps": 0.05, "yaw_rate_radps": 0.10, "gyro_xy_radps": 0.15, "dwell_s": 1.0}


def settling_latency(good, dt, dwell_s):
    """First confirmation time, not start of the qualifying interval."""
    count = max(1, math.ceil(dwell_s / dt - 1e-8))
    if len(good) < count:
        return None
    valid = np.convolve(np.asarray(good, dtype=int), np.ones(count, dtype=int), mode="valid")
    found = np.flatnonzero(valid == count)
    return float((found[0] + count) * dt) if found.size else None


def mean_or_none(values):
    values = [value for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(values)) if values else None


def mode_switches(rows, index, case, dt):
    """One row per scheduled user request, even when the first episode ended early."""
    n = int(rows["valid"][:, index].sum())
    switches = case["switch_at_s"]
    result = []
    for i, time_s in enumerate(switches):
        start = round(time_s / dt)
        end = min(n, round(switches[i + 1] / dt)) if i + 1 < len(switches) else n
        walk = walk_mode_at(case, time_s)
        row = dict(
            time_s=time_s,
            target="walk" if walk else "drive",
            observed=False,
            at_stop=None,
            motion_delay_s=None,
            actor_delay_s=None,
            gait_reached_s=None,
        )
        result.append(row)
        if start >= end or rows["walk_target"][start, index] != walk:
            continue
        row["observed"] = True
        moving = rows["mode"][start:end, index].reshape(-1) == 0
        row["at_stop"] = not bool(moving[0])
        if not moving.any():
            continue
        # A queued request may only take effect at the next start. Once that
        # motion ends, do not count a later restart as a completed transition.
        first = int(moving.argmax())
        stops = np.flatnonzero(~moving[first:])
        begin = start + first
        if stops.size:
            end = begin + int(stops[0])
        row["motion_delay_s"] = first * dt
        selected = rows["walk_requested"][begin:end, index] == walk
        if selected.any():
            row["actor_delay_s"] = (first + int(selected.argmax())) * dt
        amplitude = rows["gait"][begin:end, index, 1]
        reached = selected & ~rows["transition_active"][begin:end, index]
        reached &= amplitude >= 1 - 1e-6 if walk else amplitude <= 0
        if reached.any():
            row["gait_reached_s"] = (first + int(reached.argmax())) * dt
        window = slice(begin, min(end, begin + round(1 / dt)))
        error = rows["velocity_body"][window, index] - rows["command_body"][window, index]
        row.update(
            motion_window_s=len(error) * dt,
            xy_rmse_mps=float(np.sqrt((error[:, :2] ** 2).sum(1).mean())),
            yaw_rmse_radps=float(np.sqrt((error[:, 2] ** 2).mean())),
            tilt_peak_deg=float(np.rad2deg(abs(rows["roll_pitch"][window, index])).max()),
        )
    return finite_json(result)


def wheel_torque_metrics(waveform, index, physics_dt, policy_dt):
    """Applied torque on consecutive valid physics samples of the first episode."""
    result = {
        "transition_wheel_torque_step_max_nm": None,
        "holding_entry_wheel_torque_step_max_nm": None,
        "holding_to_recovery_wheel_torque_step_max_nm": None,
        "stop_wheel_torque_step_max_nm": None,
        "stop_wheel_torque_abs_max_nm": None,
    }
    if not waveform:
        return result
    torque = waveform["torque_applied"][:, index]
    mode = waveform["mode"][:, index].reshape(-1)
    valid = waveform["valid"][:, index] & np.isfinite(torque).all(axis=1)
    stopped = mode != 0
    step = np.max(np.abs(np.diff(torque, axis=0)), axis=1)
    adjacent = valid[:-1] & valid[1:]
    changes = np.flatnonzero(adjacent & (mode[:-1] != mode[1:]))
    transition = np.zeros_like(adjacent)
    holding_entry = np.zeros_like(adjacent)
    holding_to_recovery = np.zeros_like(adjacent)
    window = max(1, round(policy_dt / physics_dt))
    for start in changes:
        transition[start : start + window] = True
        if mode[start + 1] == 2:
            holding_entry[start : start + window] = True
        if mode[start] == 2 and mode[start + 1] == 3:
            holding_to_recovery[start : start + window] = True
    for key, samples in (
        ("transition_wheel_torque_step_max_nm", step[adjacent & transition]),
        ("holding_entry_wheel_torque_step_max_nm", step[adjacent & holding_entry & (mode[1:] == 2)]),
        ("holding_to_recovery_wheel_torque_step_max_nm", step[adjacent & holding_to_recovery & (mode[1:] == 3)]),
        ("stop_wheel_torque_step_max_nm", step[adjacent & stopped[:-1] & stopped[1:]]),
        ("stop_wheel_torque_abs_max_nm", abs(torque[valid & stopped])),
    ):
        if samples.size:
            result[key] = float(samples.max())
    return result


def full_load(torque, dt):
    """Only compare disjoint half-second windows in sufficiently long holds."""
    leg = torque[:, :12]
    result = {"leg_peak_abs_nm": float(abs(leg).max())}
    count = max(1, round(0.5 / dt))
    if len(leg) >= 2 * count:
        for name, window in (("first", leg[:count]), ("last", leg[-count:])):
            rms = np.sqrt(np.mean(window**2, axis=0))
            result[name + "_leg_rms_nm"] = float(np.sqrt(np.mean(rms**2)))
            result[name + "_worst_rms_nm"] = float(rms.max())
            result[name + "_worst_index"] = int(rms.argmax())
    return result


def release_metrics(trace, end, dt, full, stop, reset, gyro):
    """Snapshots are pre-action. The first response is recorded one tick later."""
    result = {}
    if "diagnostic_leg_release_causes" in trace:
        flags = trace["diagnostic_leg_release_causes"][end, 0]
        result["release_flags"] = "+".join(
            name for name, flag in zip(("joint", "tilt", "wheel", "gyro", "span"), flags, strict=True) if flag
        )
        result["slow_joint_only"] = bool(trace["diagnostic_leg_release_slow"][end, 0])
        result["first_step_filtered"] = bool(trace["diagnostic_leg_release_filtered"][end, 0])
    # Do not count a later stop command as successful re-latching.
    limit = end
    while limit < len(stop) and stop[limit] and not reset[limit]:
        if full[limit]:
            result["relatch_s"] = (limit - end) * dt
            break
        limit += 1
    result["observed_after_release_s"] = (limit - end) * dt
    if limit > end + 1:
        result["release_gyro_before_radps"] = float(np.linalg.norm(gyro[end]))
        result["release_gyro_next_radps"] = float(np.linalg.norm(gyro[end + 1]))
        for key, label in (
            ("diagnostic_leg_pd_applied_rad", "target_step_rad"),
            ("diagnostic_torque", "torque_step_nm"),
        ):
            if key in trace:
                before, after = trace[key][end : end + 2, 0, :12]
                result["release_" + label] = float(np.abs(after - before).max())
    return result


def turn_metrics(command, velocity, trace):
    selected = abs(command[:, 2]) >= 0.10
    if not selected.any() or "diagnostic_wheel_center_body_m" not in trace:
        return {}
    centers = trace["diagnostic_wheel_center_body_m"][selected, 0]
    x = centers[:, :, 0]
    span = (x[:, :2] - x[:, 2:]).min(axis=1)
    skew = abs(x[:, ::2] - x[:, 1::2]).max(axis=1)
    yaw_error = velocity[selected, 2] - command[selected, 2]
    metrics = {
        "turn_span_p05_m": float(np.quantile(span, 0.05)),
        "turn_span_under_030_fraction": float((span < 0.30).mean()),
        "turn_skew_p95_m": float(np.quantile(skew, 0.95)),
        "turn_yaw_rmse_radps": float(np.sqrt(np.mean(yaw_error**2))),
        "turn_leg_peak_nm": float(abs(trace["diagnostic_torque"][selected, 0, :12]).max()),
    }
    widths = centers[:, ::2, 1] - centers[:, 1::2, 1]
    for axle, width in zip(("front", "rear"), widths.T, strict=True):
        for percentile in (5, 50, 95):
            metrics[f"turn_{axle}_width_p{percentile:02d}_m"] = float(np.percentile(width, percentile))
    metrics["turn_width_outside_fraction"] = float(((widths < 0.28) | (widths > 0.45)).any(1).mean())
    metrics["turn_hipx_rms_nm"] = float(np.sqrt(np.mean(trace["diagnostic_torque"][selected, 0, :12:3] ** 2)))
    metrics["turn_vx_rmse_mps"] = float(np.sqrt(np.mean((velocity[selected, 0] - command[selected, 0]) ** 2)))
    if "diagnostic_contact" in trace:
        metrics["turn_four_support_fraction"] = float(trace["diagnostic_contact"][selected, 0].all(axis=1).mean())
    return metrics


def stable_posture_drift(q, held, stable, dt):
    """Keep the first observed pose through re-adjustments while the same wheel hold continues."""
    metrics = {"stable_leg_drift_peak_rad": None, "stable_leg_drift_observed_s": None}
    for seconds in (5, 30, 60):
        metrics[f"stable_leg_drift_{seconds}s_rad"] = None
    for left, right in runs(held, np.zeros_like(held)):
        entries = np.flatnonzero(stable[left:right])
        if not len(entries):
            continue
        start = left + entries[0]
        drift = np.abs(q[start:right] - q[start]).max(axis=1)
        metrics["stable_leg_drift_observed_s"] = max(metrics["stable_leg_drift_observed_s"] or 0, (len(drift) - 1) * dt)
        if len(drift) > 1:
            metrics["stable_leg_drift_peak_rad"] = max(metrics["stable_leg_drift_peak_rad"] or 0, float(drift.max()))
        for seconds in (5, 30, 60):
            offset = round(seconds / dt)
            if offset < len(drift):
                key = f"stable_leg_drift_{seconds}s_rad"
                metrics[key] = max(metrics[key] or 0, float(drift[offset]))
    return metrics


def analyze_case(rows, index, case, dt, event, outcome, criteria=None, *, active_legs=False):
    criteria = CRITERIA if criteria is None else criteria
    valid = np.asarray(rows["valid"][:, index], dtype=bool)
    n = int(valid.sum())
    if not valid[:n].all() or valid[n:].any():
        raise ValueError("Each case must contain a nonempty valid prefix of its first episode.")
    if n == 0:
        summary = {
            "case_id": case["id"],
            "terrain": case["terrain"],
            "profile": case["profile"],
            "repeat": case["repeat"],
            "outcome": outcome["status"],
            "observed_s": 0,
            "stop_segments": 0,
            "unsettled_segments": 0,
            "impulse_status": event["status"],
        }
        for key in (
            "stop_speed_rms_mps",
            "stop_max_displacement_m",
            "settling_confirm_max_s",
            "recovery_entries_per_stop_min",
            "impulse_settling_confirm_s",
        ):
            summary[key] = None
        return {
            "case": case,
            "outcome": outcome,
            "summary": summary,
            "stop_segments": [],
            "state_intervals": [],
            "impulse": event,
            "diagnostics": None,
        }
    trace = {key: value[:n, index : index + 1] for key, value in rows.items() if key not in ("time_s", "valid")}
    detail = analyze_sensor_trace(trace, 0, dt)
    command = trace["command_body"][:, 0]
    velocity = trace["velocity_body"][:, 0]
    position = trace["root_position"][:, 0, :2]
    mode = trace["mode"][:, 0].reshape(-1)
    reset = trace["reset"][:, 0].astype(bool).reshape(-1)
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    gyro = trace["diagnostic_gyro"][:, 0]
    leg_velocity = trace.get("diagnostic_joint_velocity")
    leg_velocity = leg_velocity[:, 0, :12] if leg_velocity is not None else None
    slope = np.tan(np.deg2rad([case.get("surface", {}).get(f"slope_{axis}_deg", 0) for axis in ("x", "y")]))
    gradient = np.linalg.norm(slope)
    downhill = -slope / gradient if gradient > 0 else None
    good = (
        (speed <= criteria["xy_speed_mps"])
        & (abs(velocity[:, 2]) <= criteria["yaw_rate_radps"])
        & (np.linalg.norm(gyro[:, :2], axis=1) <= criteria["gyro_xy_radps"])
        & ~reset
    )
    stop = (np.linalg.norm(command[:, :2], axis=1) < 0.05) & (abs(command[:, 2]) < 0.10)
    if "trial_stop" in trace:
        stop = trace["trial_stop"][:, 0].reshape(-1).astype(bool)
    yaw = trace["diagnostic_yaw"][:, 0].reshape(-1)
    full = trace.get("diagnostic_full_holding")
    if full is not None:
        full = full[:, 0].reshape(-1).astype(bool) & (mode == 2)
    segments, mask = [], np.zeros(n, dtype=bool)
    for start, end in runs(stop, np.zeros(n, dtype=bool)):
        startup = start == 0 and end * dt <= 2.0 + dt / 2 and len(case["phases"]) > 1
        if startup:
            continue
        mask[start:end] = True
        points = position[start:end]
        distance = np.linalg.norm(points - points[0], axis=1)
        holds = np.flatnonzero(mode[start:end] == 2)
        increments = np.diff(yaw[start:end])
        yaw_change = float(np.arctan2(np.sin(increments), np.cos(increments)).sum())
        before = velocity[max(0, start - math.ceil(1 / dt)) : start]
        ended_move = end < n and not stop[end]
        tail_start = max(start, end - math.ceil(5 / dt))
        tail_drift = position[end - 1] - position[tail_start]
        segments.append(
            {
                "start_s": start * dt,
                "observed_s": (end - start) * dt,
                "end": "move_command"
                if ended_move
                else "trace_end"
                if outcome["status"] == "completed"
                else outcome["status"],
                "holding_at_start": bool(mode[start] == 2),
                "first_holding_latency_s": float(holds[0] * dt) if holds.size else None,
                "settling_confirm_s": settling_latency(good[start:end], dt, criteria["dwell_s"]),
                "achieved_velocity_before_stop": before.mean(0).tolist() if len(before) else None,
                "command_before_stop": command[start - 1].tolist() if start else None,
                "speed_mps": distribution(speed[start:end]),
                "tail5_speed_mean_mps": mean_or_none(speed[tail_start:end]),
                "tail5_displacement_m": float(np.linalg.norm(tail_drift)),
                "tail5_downhill_m": float(tail_drift @ downhill) if downhill is not None else None,
                "final_displacement_m": float(distance[-1]),
                "max_displacement_m": float(distance.max()),
                "path_length_m": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
                "yaw_change_rad": yaw_change,
                "holding_fraction": float((mode[start:end] == 2).mean()),
                "recovery_fraction": float((mode[start:end] == 3).mean()),
                "quiet_fraction": float(good[start:end].mean()),
            }
        )
        if full is not None:
            latched = np.flatnonzero(full[start:end])
            segments[-1].update(
                first_full_latency_s=float(latched[0] * dt) if latched.size else None,
                full_holding_s=float(latched.size * dt),
                wheel_only_s=float((holds.size - latched.size) * dt),
            )
    recovery_events = [item for item in detail["transitions"] if item["from"] == 2 and item["to"] == 3]
    state_intervals = []
    intervals = {"Holding": mode == 2, "Recovery": mode == 3}
    if full is not None:
        intervals.update(WheelHolding=(mode == 2) & ~full & mask, FullHolding=full & mask)
    for name, selected in intervals.items():
        for start, end in runs(selected, np.zeros(n, dtype=bool)):
            points = position[start:end]
            distance = np.linalg.norm(points - points[0], axis=1)
            interval_torque = trace["diagnostic_torque"][start:end, 0]
            state_intervals.append(
                {
                    "state": name,
                    "start_s": start * dt,
                    "observed_s": (end - start) * dt,
                    "end_mode": int(mode[end]) if end < n else None,
                    "end_reason": "state_change" if end < n else outcome["status"],
                    "max_displacement_m": float(distance.max()),
                    "final_displacement_m": float(distance[-1]),
                    "speed_rms_mps": float(np.sqrt(np.mean(speed[start:end] ** 2))),
                    "leg_torque_rms_nm": float(np.sqrt(np.mean(interval_torque[:, :12] ** 2))),
                    "wheel_torque_rms_nm": float(np.sqrt(np.mean(interval_torque[:, 12:] ** 2))),
                    "hold_error_abs_max_rad": float(abs(trace["diagnostic_hold_error"][start:end, 0]).max()),
                    "wheel_residual_abs_max_rad": float(abs(trace["diagnostic_wheel_residual"][start:end, 0]).max()),
                }
            )
            if name in ("WheelHolding", "FullHolding"):
                slip = trace["diagnostic_slip_approx"][start:end, 0]
                spans = trace["diagnostic_full_span_m"][start:end, 0]
                state_intervals[-1].update(
                    min_span_m=float(spans.min()),
                    slip_mean_approx_mps=mean_or_none(slip[np.isfinite(slip)]),
                    downhill_m=float((points[-1] - points[0]) @ downhill) if downhill is not None else None,
                )
                if name == "FullHolding":
                    if (
                        not active_legs
                        and "diagnostic_leg_pd_applied_rad" in trace
                        and "diagnostic_full_target_rad" in trace
                    ):
                        delivered = trace["diagnostic_leg_pd_applied_rad"][start:end, 0]
                        latched = trace["diagnostic_full_target_rad"][start:end, 0]
                        state_intervals[-1]["latch_error_peak_rad"] = float(abs(delivered - latched).max())
                    state_intervals[-1]["wheel_since_full_peak_rad"] = float(
                        abs(trace["diagnostic_wheel_since_full_rad"][start:end, 0]).max()
                    )
                    state_intervals[-1].update(full_load(interval_torque, dt))
                    if end < n and mode[end] == 2 and mask[end] and not reset[end]:
                        state_intervals[-1]["end_reason"] = "stable_exit" if active_legs else "leg_release"
                        state_intervals[-1].update(release_metrics(trace, end, dt, full, mask, reset, gyro))
    causes = {
        name: sum(name in (item["causes"] or []) for item in recovery_events)
        for name in ("gyro", "wheel", "displacement", "tilt")
    }
    impulse = {
        **event,
        "settling_confirm_s": None,
        "recovery_entered": None,
        "holding_reentry_s": None,
        "peak3s_displacement_m": None,
        "peak3s_tilt_change_deg": None,
        "peak_window_observed_s": None,
    }
    if event["status"] == "applied":
        # The impulse is injected AFTER the action/snapshot at this boundary.
        # Start at the next observation; do not count the pre-impulse quiet row.
        start = int(round(event["time_s"] / dt)) + 1
        if start < n:
            # Restrict recovery measurements to this stop, before a new drive command.
            moves = np.flatnonzero(~stop[start:])
            end = start + moves[0] if moves.size else n
            peak_end = min(end, start + round(3.0 / dt))
            if peak_end > start:
                dist = np.linalg.norm(position[start:peak_end] - position[start - 1], axis=1)
                tilt = trace["roll_pitch"][:, 0]
                impulse["peak3s_displacement_m"] = float(dist.max())
                impulse["peak3s_tilt_change_deg"] = float(np.rad2deg(abs(tilt[start:peak_end] - tilt[start - 1])).max())
                impulse["peak_window_observed_s"] = (peak_end - start) * dt
            latency = settling_latency(good[start:end], dt, criteria["dwell_s"])
            impulse["settling_confirm_s"] = latency + dt if latency is not None else None
            entered = np.flatnonzero((mode[start:end] == 3) & (mode[start - 1 : end - 1] != 3))
            impulse["recovery_entered"] = bool(entered.size)
            if entered.size:
                holding = np.flatnonzero(mode[start + entered[0] : end] == 2)
                if holding.size:
                    impulse["holding_reentry_s"] = float((1 + entered[0] + holding[0]) * dt)
        impulse["survived_remaining_case"] = outcome["status"] == "completed"
    stop_s = float(mask.sum() * dt)
    hold_mask = mask & (mode == 2)
    torque = trace["diagnostic_torque"][:, 0]
    summary = {
        "case_id": case["id"],
        "terrain": case["terrain"],
        "profile": case["profile"],
        "repeat": case["repeat"],
        "outcome": outcome["status"],
        "termination_causes": ",".join(outcome.get("termination_causes", [])),
        "observed_s": n * dt,
        "stop_observed_s": stop_s,
        "stop_segments": len(segments),
        "settled_segments": sum(item["settling_confirm_s"] is not None for item in segments),
        "entered_holding_segments": sum(item["first_holding_latency_s"] is not None for item in segments),
        "settling_confirm_max_s": max(
            (s["settling_confirm_s"] for s in segments if s["settling_confirm_s"] is not None), default=None
        ),
        "unsettled_segments": sum(item["settling_confirm_s"] is None for item in segments),
        "holding_latency_max_s": max(
            (s["first_holding_latency_s"] for s in segments if s["first_holding_latency_s"] is not None), default=None
        ),
        "stop_speed_rms_mps": float(np.sqrt(np.mean(speed[mask] ** 2))) if mask.any() else None,
        "stop_yaw_rms_radps": float(np.sqrt(np.mean(velocity[mask, 2] ** 2))) if mask.any() else None,
        "stop_max_displacement_m": max((s["max_displacement_m"] for s in segments), default=None),
        "stop_path_length_m": sum(s["path_length_m"] for s in segments) if segments else None,
        "tail5_speed_mean_mps": mean_or_none([s["tail5_speed_mean_mps"] for s in segments]),
        "tail5_displacement_max_m": max((s["tail5_displacement_m"] for s in segments), default=None),
        "tail5_downhill_mean_m": mean_or_none([s["tail5_downhill_m"] for s in segments]),
        "stop_leg_speed_rms_radps": (
            float(np.sqrt(np.mean(leg_velocity[mask] ** 2))) if leg_velocity is not None and mask.any() else None
        ),
        "holding_leg_speed_rms_radps": (
            float(np.sqrt(np.mean(leg_velocity[hold_mask] ** 2)))
            if leg_velocity is not None and hold_mask.any()
            else None
        ),
        "holding_fraction_of_stop": float((mode[mask] == 2).mean()) if mask.any() else None,
        "recovery_fraction_of_stop": float((mode[mask] == 3).mean()) if mask.any() else None,
        "quiet_fraction_of_stop": float(good[mask].mean()) if mask.any() else None,
        "holding_to_recovery_count": len(recovery_events),
        "recovery_entries_per_stop_min": len(recovery_events) * 60 / stop_s if stop_s else None,
        "recovery_returned_count": sum(item["end"] == "holding" for item in detail["recovery_episodes"]),
        "recovery_censored_count": sum(item["end"] != "holding" for item in detail["recovery_episodes"]),
        "holding_interval_max_displacement_m": max(
            (item["max_displacement_m"] for item in state_intervals if item["state"] == "Holding"), default=None
        ),
        "max_abs_world_tilt_deg": float(np.rad2deg(abs(trace["roll_pitch"][:, 0])).max()),
        "stop_torque_rms_nm": float(np.sqrt(np.mean(torque[mask] ** 2))) if mask.any() else None,
        "stop_torque_abs_max_nm": float(abs(torque[mask]).max()) if mask.any() else None,
        "impulse_status": impulse["status"],
        "impulse_mode_before": impulse.get("mode_before"),
        "impulse_peak3s_displacement_m": impulse["peak3s_displacement_m"],
        "impulse_peak3s_tilt_change_deg": impulse["peak3s_tilt_change_deg"],
        "impulse_peak_window_observed_s": impulse["peak_window_observed_s"],
        "impulse_settling_confirm_s": impulse["settling_confirm_s"],
        "impulse_holding_reentry_s": impulse["holding_reentry_s"],
        **{f"recovery_cause_{key}_count": value for key, value in causes.items()},
    }
    if full is not None:
        summary.update(turn_metrics(command, velocity, trace))
        blocks = [s for s in state_intervals if s["state"] == "FullHolding"]
        for key in ("release_gyro_next_radps", "release_target_step_rad", "release_torque_step_nm"):
            summary[key] = max((s[key] for s in blocks if key in s), default=None)
        summary["release_responses"] = sum("release_gyro_next_radps" in s for s in blocks)
        summary["same_stop_relatches"] = sum("relatch_s" in s for s in blocks)
        summary.update(
            full_entered_segments=sum(s["first_full_latency_s"] is not None for s in segments),
            full_entries=len(blocks),
            full_holding_s=float((full & mask).sum() * dt),
            wheel_only_s=float(((mode == 2) & ~full & mask).sum() * dt),
            full_longest_s=max((s["observed_s"] for s in blocks), default=None),
            full_displacement_max_m=max((s["max_displacement_m"] for s in blocks), default=None),
            full_to_adjust=sum(s["end_reason"] in ("leg_release", "stable_exit") for s in blocks),
            full_to_recovery=sum(s["end_mode"] == 3 for s in blocks),
        )
        if active_legs:
            held = (mode == 2) & mask & ~reset
            summary.update(stable_posture_drift(trace["diagnostic_leg_position_rad"][:, 0], held, full, dt))
    return finite_json(
        {
            "case": case,
            "outcome": outcome,
            "summary": summary,
            "stop_segments": segments,
            "state_intervals": state_intervals,
            "impulse": impulse,
            "diagnostics": detail,
        }
    )


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def write_report(output, reports, metadata):
    output = Path(output)
    task = metadata.get("task", "")
    stable = metadata.get("stage2_revision") == 3 or "Stage2V3-" in task
    trial = metadata.get("trial_overrides", {})
    version = next((v for v in ("V28", "V27", "V26", "V25", "V24", "V23", "V22") if v in task), "V21")
    if "locomotion_mode" in metadata:
        version = "Stage2 V3" if stable else "Stage2 V1"
    if trial.get("v23_handover"):
        version = "V22 정책 + V23 인계"
    rows = [report["summary"] for report in reports]
    write_csv(output / "overview.csv", rows)
    write_csv(
        output / "stop_segments.csv",
        [{"case_id": report["case"]["id"], **item} for report in reports for item in report["stop_segments"]],
    )
    write_csv(output / "impulses.csv", [{"case_id": r["case"]["id"], **r["impulse"]} for r in reports])
    for state in ("Holding", "Recovery", "WheelHolding", "FullHolding"):
        write_csv(
            output / f"{state.lower()}_intervals.csv",
            [
                {"case_id": report["case"]["id"], **item}
                for report in reports
                for item in report["state_intervals"]
                if item["state"] == state
            ],
        )
    (output / "summary.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    grouped = []
    for terrain, profile in sorted({(row["terrain"], row["profile"]) for row in rows}):
        samples = [row for row in rows if (row["terrain"], row["profile"]) == (terrain, profile)]
        group = {
            "terrain": terrain,
            "profile": profile,
            "cases": len(samples),
            "completed_cases": sum(row["outcome"] == "completed" for row in samples),
            "failed_cases": sum(row["outcome"] != "completed" for row in samples),
        }
        for key in (
            "stop_speed_rms_mps",
            "stop_max_displacement_m",
            "settling_confirm_max_s",
            "recovery_entries_per_stop_min",
            "impulse_settling_confirm_s",
            "holding_leg_speed_rms_radps",
            "tail5_displacement_max_m",
            "tail5_downhill_mean_m",
            "transition_wheel_torque_step_max_nm",
            "holding_entry_wheel_torque_step_max_nm",
            "holding_to_recovery_wheel_torque_step_max_nm",
            "impulse_peak3s_displacement_m",
            "impulse_peak3s_tilt_change_deg",
        ):
            values = [row[key] for row in samples if row.get(key) is not None]
            group[f"{key}_mean"] = mean_or_none(values)
            group[f"{key}_cases"] = len(values)
            group[f"{key}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            group[f"{key}_max"] = max(values, default=None)
        group["unsettled_segments"] = sum(row["unsettled_segments"] for row in samples)
        group["impulses_applied"] = sum(row["impulse_status"] == "applied" for row in samples)
        group["impulses_settled"] = sum(row["impulse_settling_confirm_s"] is not None for row in samples)
        grouped.append(group)
    write_csv(output / "by_terrain_profile.csv", grouped)
    lines = [
        "# 정지·회복 평가",
        "",
        f"프로토콜: `{metadata['protocol']}` / 조건 해시: `{metadata['protocol_sha256']}`",
        f"정지 바퀴 제어: `{metadata.get('stop_controller', {}).get('name', 'baseline')}` / "
        f"다리 제어: `{metadata.get('leg_controller', 'actor')}`",
        "",
        f"검사 {len(rows)}개, 완료 {sum(r['outcome'] == 'completed' for r in rows)}개. "
        "완료는 시간 끝까지 관측했다는 뜻이며 정지/회복 성공 판정이 아니다.",
        "",
        "`overview.csv` → `by_terrain_profile.csv` → `stop_segments.csv`/`impulses.csv` 순서로 읽는다.",
        "",
        "- 실제 정착: XY 속도≤0.05m/s, |yaw 속도|≤0.10rad/s, gyro XY norm≤0.15rad/s를 1초 유지한 확인 시점.",
        "- Holding 진입과 실제 정착은 별도 지표다. 이후 재악화는 quiet 점유율·말미 속도·변위로 확인한다.",
        "- 미도달 시간은 null/빈칸이다. 평균 시간은 도달한 조건에 한정되므로 미도달/실패 수와 함께 읽는다.",
        "- startup 2초 정지는 이동 이력 검사에서 제외한다. initial_stop/외란 검사는 초기 정지부터 기록한다.",
        "- 외란이 있는 조건에서는 지정된 시각 또는 고정 유지 조건 충족 시 몸통 축 속도를 한 번 바꾼다.",
        "- 외란 미실시/회복 미진입은 회복 성공으로 세지 않는다. 최초 reset/영역 이탈/비유한 상태 후는 제외한다.",
        "- 적용 토크 전체에서 집계하고 사건 전후 발췌는 peak_windows.npz에 저장한다."
        if metadata.get("compact")
        else "- 바퀴 토크 변화는 physics.npz의 실제 적용 토크를 사용한다. 전환 직후 한 정책 주기를 포함한다.",
        "- 지면 법선/접촉점 미끄럼은 근사 진단이며, world 기울기는 경사면에서 0이 목표가 아니다.",
        "- 고정 명령뿐 아니라 각 정지 직전 1초의 실제 속도도 summary.json/stop_segments.csv에 남긴다.",
        "- 학습 전 명목 물성에서 고정된 동작 명령을 사용했다. 신경망의 자세 유지 성능은 학습 뒤 평가한다."
        if metadata.get("holding_check")
        else "- 평가 전용 조건의 고정 정책 결과다. 재학습 성능은 별도로 확인한다.",
        "",
        "| 지형 | 이력 | 완료/검사 | 미정착 구간 | 정지 RMS m/s | 최대 변위 평균 m | Recovery/분 평균 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    if "locomotion_mode" in metadata:
        lines[5:5] = [f"{version} 시작 모드는 {metadata['locomotion_mode']}입니다."]
        if stable:
            lines[5:5] = [
                f"명령 처리 방식은 `{metadata.get('command_shape', 'accel_ramp')}`입니다.",
                "V3의 full_* 및 FullHolding 기록은 Stable Holding을 뜻합니다. "
                "다리는 계속 액터가 제어하며 바퀴만 PD로 고정합니다.",
            ]
        switches = [{"case_id": r["case"]["id"], **s} for r in reports for s in r.get("mode_switches", ())]
        if switches:
            write_csv(output / "mode_switches.csv", switches)
            lines[5:5] = [
                "`mode_switches.csv`는 요청부터 첫 이동, Actor 모드 반영, 보행 진폭 도달까지의 시간을 기록합니다. "
                "미도달은 빈칸입니다. 추종 오차와 기울기는 첫 이동부터 최대 1초 동안 집계합니다.",
            ]
    if metadata.get("v26_trial"):
        lines[5:5] = [
            "전환 지표는 가공 전 요청 시점부터 command_changes.csv에 기록한다. "
            "기존 정지 지표의 시작은 제어기의 정지 진입 시점이다.",
            "큰 토크 반전은 인접한 두 토크의 부호가 다르고 두 절댓값이 모두 20 N·m를 넘을 때 센다. "
            "5 ms 공통 표본과 원래 주기별 집계를 함께 비교한다.",
        ]
    if any(trial.values()):
        settings = ", ".join(f"{k}={v}" for k, v in trial.items() if v)
        lines[5:5] = [f"- 평가 전용 변경 {settings}"]
    if "deceleration_noise" in metadata:
        lines[5:5] = [
            f"주행 후 감속 탐색 `{metadata['deceleration_noise']}`, "
            f"다리 `{metadata['deceleration_leg_std_scale']:g}×`, "
            f"바퀴 `{metadata['deceleration_wheel_std_scale']:g}×`."
        ]

    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    for row in grouped:
        lines.append(
            f"| {row['terrain']} | {row['profile']} | {row['completed_cases']}/{row['cases']} | "
            f"{row['unsettled_segments']} | "
            f"{fmt(row['stop_speed_rms_mps_mean'])} | {fmt(row['stop_max_displacement_m_mean'])} | "
            f"{fmt(row['recovery_entries_per_stop_min_mean'])} |"
        )
    if any("full_entries" in row for row in rows):
        final_name = "안정 유지" if stable else "다리 고정"
        phase = "안정" if stable else "고정"
        exit_name = "재조정" if stable else "다리 해제"
        lines.extend(
            (
                "",
                f"## {version} {final_name}",
                "",
                f"바퀴 Holding 전체 구간에는 {final_name} 구간이 포함된다. 아래 두 시간은 서로 겹치지 않는다. "
                "각 구간의 변위와 토크는 fullholding_intervals.csv에 기록한다.",
                "",
                f"| 조건 | {phase} 진입 / 정지 | 조정 s | {phase} s | 최장 {phase} s | 최대 {phase} 변위 m | "
                f"{exit_name} / Recovery |",
                "|---|---:|---:|---:|---:|---:|---:|",
            )
        )
        for row in rows:
            if "full_entries" in row:
                lines.append(
                    f"| {row['case_id']} | {row['full_entered_segments']} / {row['stop_segments']} | "
                    f"{row['wheel_only_s']:.2f} | {row['full_holding_s']:.2f} | {fmt(row['full_longest_s'])} | "
                    f"{fmt(row['full_displacement_max_m'])} | {row['full_to_adjust']} / {row['full_to_recovery']} |"
                )
        if stable:
            lines += [
                "",
                "### 첫 안정 자세에서 벗어난 각도와 제어권 검사",
                "",
                "바퀴 고정이 이어지는 동안 첫 안정 시점의 실제 다리 각도를 기준으로 삼는다. "
                "재조정과 안정 재진입도 포함한다. 각 시점은 12축과 관측 가능한 구간 중 최대 절댓값이다. "
                "기준 이후 표본이 없거나 해당 시간까지 도달하지 못한 값은 비워 둔다.",
                "",
                "물리 추적을 켜면 바퀴 고정과 상태의 일치 여부, 안정 중 바퀴 고정 여부, 다리 잠금 여부를 검사한다.",
                "",
                "| 조건 | 최장 관측 s | 5초 rad | 30초 rad | 60초 rad | 최대 rad | 제어권 불일치 / 검사 | 안정 표본 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for row in rows:
                values = " | ".join(
                    fmt(row.get(f"stable_leg_drift_{key}"))
                    for key in ("observed_s", "5s_rad", "30s_rad", "60s_rad", "peak_rad")
                )
                mismatches = row.get("ownership_mismatch_steps")
                lines.append(
                    f"| {row['case_id']} | {values} | {mismatches if mismatches is not None else '—'} / "
                    f"{row.get('ownership_checked_steps', '—')} | {row.get('stable_checked_steps', '—')} |"
                )
        if any(row.get("full_to_adjust") for row in rows):
            reentry = "안정 재진입" if stable else "재고정"
            lines += [
                "",
                "### 안정 유지에서 재조정으로 돌아간 직후" if stable else "### 다리 고정 해제 직후",
                "",
                "첫 제어 주기 뒤의 최대 변화량과 각속도 크기다. 새 명령과 리셋을 건너뛰지 않는다. "
                f"{reentry} 전에 기록이 끝날 수 있다. "
                "1초 이상 유지 시 앞뒤 0.5초 부하는 fullholding_intervals.csv에 있다.",
                "",
                f"| 조건 | 관측 / {exit_name} | 같은 정지 중 {reentry} | "
                "목표 변화 rad | 토크 변화 N·m | 각속도 rad/s |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for row in rows:
                if row.get("full_to_adjust"):
                    lines.append(
                        f"| {row['case_id']} | {row['release_responses']} / {row['full_to_adjust']} | "
                        f"{row['same_stop_relatches']} | {fmt(row['release_target_step_rad'])} | "
                        f"{fmt(row['release_torque_step_nm'])} | {fmt(row['release_gyro_next_radps'])} |"
                    )
        if any("turn_span_p05_m" in row for row in rows):
            lines += [
                "",
                "### 회전 명령 중 자세와 추종",
                "",
                "| 조건 | 전후 간격 p05 m | 0.30 m 미만 비율 | 좌우 어긋남 p95 m | yaw RMSE rad/s | 4점 지지 비율 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for row in rows:
                if "turn_span_p05_m" in row:
                    lines.append(
                        f"| {row['case_id']} | {fmt(row['turn_span_p05_m'])} | "
                        f"{fmt(row['turn_span_under_030_fraction'])} | "
                        f"{fmt(row['turn_skew_p95_m'])} | {fmt(row['turn_yaw_rmse_radps'])} | "
                        f"{fmt(row.get('turn_four_support_fraction'))} |"
                    )
        if any("turn_width_outside_fraction" in row for row in rows):
            lines += [
                "",
                "### 회전 시 차체 기준 바퀴 간격",
                "",
                "| 조건 | 앞 p05/50/95 m | 뒤 p05/50/95 m | 28~45 cm 이탈 비율 | Hip X RMS Nm | vx RMSE m/s |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for row in rows:
                if "turn_width_outside_fraction" not in row:
                    continue
                front, rear = (
                    " / ".join(fmt(row[f"turn_{axle}_width_p{p}_m"]) for p in ("05", "50", "95"))
                    for axle in ("front", "rear")
                )
                lines.append(
                    f"| {row['case_id']} | {front} | {rear} | {fmt(row['turn_width_outside_fraction'])} | "
                    f"{fmt(row['turn_hipx_rms_nm'])} | {fmt(row['turn_vx_rmse_mps'])} |"
                )
    if "wheel_friction" in metadata:
        lines[2:2] = [f"바퀴 형상 마찰계수 {metadata['wheel_friction']}, 반발계수 0. 접촉쌍의 유효 마찰은 별도다.", ""]
    if metadata.get("holding_trial"):
        lines[2:2] = [f"비교 조건 `{metadata['holding_trial']}`  {metadata['conditions']}", ""]
    if metadata.get("holding_check"):
        from s10_locomotion.stop_recovery_holding import append_holding_report

        append_holding_report(lines, rows, version)
    (output / "report.md").write_text("\n".join(lines) + "\n")


def write_diagnostic_plots(output, reports, maximum=6):
    """Plot the worst observed cases; raw traces for every case remain available."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    ranked = sorted(
        reports,
        key=lambda item: (
            item["summary"]["outcome"] != "completed",
            item["summary"]["recovery_entries_per_stop_min"] or 0,
            item["summary"]["stop_max_displacement_m"] or 0,
        ),
        reverse=True,
    )[:maximum]
    selected = {report["case"]["id"] for report in ranked}
    metadata = json.loads((output / "metadata.json").read_text())
    destination = output / "plots"
    destination.mkdir(exist_ok=True)
    for folder in sorted(output.glob("batch_*")):
        batch = json.loads((folder / "summary.json").read_text())
        indices = [i for i, report in enumerate(batch) if report["case"]["id"] in selected]
        if not indices:
            continue
        with np.load(folder / "trace.npz", allow_pickle=False) as archive:
            for index in indices:
                report = batch[index]
                valid = archive["valid"][:, index].astype(bool)
                times = np.arange(valid.sum()) * float(metadata["policy_dt"])
                if not len(times):
                    continue
                n = len(times)
                cmd, vel = (archive[key][:n, index] for key in ("command_body", "velocity_body"))
                fig, axes = plt.subplots(6, 1, figsize=(12, 12), sharex=True)
                for j, name in enumerate(("vx", "vy")):
                    axes[0].plot(times, vel[:, j], label=f"{name} actual")
                    axes[0].plot(times, cmd[:, j], "--", label=f"{name} cmd")
                    if "trial_stop" in archive:
                        axes[0].plot(times, archive["requested"][:n, index, j], ":", label=f"{name} request")
                axes[0].set_ylabel("body m/s")
                axes[1].plot(times, vel[:, 2], label="yaw actual")
                axes[1].plot(times, cmd[:, 2], "--", label="yaw cmd")
                axes[1].set_ylabel("body rad/s")
                state = archive["mode"][:n, index, 0]
                labels = ("Move", "Decel", "Hold", "Recover")
                if "diagnostic_full_holding" in archive:
                    full = archive["diagnostic_full_holding"][:n, index].reshape(-1)
                    state = np.where((state == 2) & full, 4, state)
                    phase = "Stable Hold" if metadata.get("stage2_revision") == 3 else "Full Hold"
                    labels = ("Move", "Decel", "Wheel Hold", "Recover", phase)
                axes[2].step(times, state, where="post", label="mode")
                axes[2].set_yticks(range(len(labels)), labels)
                for j, leg in enumerate(("FL", "FR", "HL", "HR")):
                    axes[3].plot(times, archive["diagnostic_hold_error"][:n, index, j], label=f"{leg} hold-q")
                    axes[3].plot(
                        times, archive["diagnostic_wheel_residual"][:n, index, j], "--", label=f"{leg} residual"
                    )
                axes[3].set_ylabel("wheel rad")
                for j, name in enumerate(("roll", "pitch")):
                    axes[4].plot(times, np.rad2deg(archive["roll_pitch"][:n, index, j]), label=name)
                axes[4].set_ylabel("world deg")
                torque = archive["diagnostic_torque"][:n, index]
                axes[5].plot(times, np.max(abs(torque[:, :12]), axis=1), label="leg max abs")
                axes[5].plot(times, np.max(abs(torque[:, 12:]), axis=1), label="wheel max abs")
                axes[5].set_ylabel("Nm")
                for ax in axes:
                    ax.grid(alpha=0.25)
                    ax.legend(loc="upper right", fontsize=7, ncol=4)
                    if report["impulse"]["status"] == "applied":
                        ax.axvline(report["impulse"]["time_s"], color="red", alpha=0.4)
                axes[-1].set_xlabel("simulation time [s]")
                fig.suptitle(report["case"]["id"] + " / " + report["outcome"]["status"])
                fig.tight_layout()
                fig.savefig(destination / (report["case"]["id"] + ".png"), dpi=120)
                plt.close(fig)
