"""저장된 고정 평가 trace의 축별·위상별·정지·전환 분석. 정책/물리를 실행하지 않습니다."""

import numpy as np
import torch

from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import axis_tracking


def _statistics(values):
    if not len(values):
        return None
    return {
        "samples": len(values),
        "rmse": np.sqrt(np.mean(values**2, axis=0)).tolist(),
        "bias": np.mean(values, axis=0).tolist(),
        "p95_absolute": np.quantile(np.abs(values), 0.95, axis=0).tolist(),
    }


def _heading(quaternions):
    w, x, y, z = np.moveaxis(quaternions, -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _phase_statistics(arrays, mask, window, i):
    expected = arrays["expected_contact"][:, i].astype(bool)
    contact = arrays["contact"][:, i].astype(bool)
    swing, stance = ~expected, expected
    scheduled_stance, scheduled_swing = stance[window].sum(0), swing[window].sum(0)
    stance_good = (stance & contact & mask[:, None]).sum(0)
    swing_good = (swing & ~contact & mask[:, None]).sum(0)
    error = arrays["clearance"][:, i] - arrays["swing_target"][:, i]
    swing_valid = swing & mask[:, None]
    clearance_rmse = [
        float(np.sqrt(np.mean(error[swing_valid[:, leg], leg] ** 2))) if swing_valid[:, leg].any() else None
        for leg in range(4)
    ]
    time = arrays["time"]
    duration = float(mask.sum() * np.median(np.diff(time))) if len(time) > 1 else 0
    frequencies, strides, touchdown = [], [], []
    for leg in range(4):
        # 실패·구간 경계 너머의 가짜 contact edge를 포함하지 않습니다.
        edge = contact[1:, leg] & ~contact[:-1, leg] & mask[1:] & mask[:-1]
        indices = np.where(edge)[0] + 1
        periods = np.diff(time[indices])
        frequencies.append(float(1 / periods.mean()) if len(periods) else None)
        positions = arrays.get("wheel_position")
        strides.append(
            float(np.linalg.norm(np.diff(positions[indices, i, leg, :2], axis=0), axis=-1).mean())
            if positions is not None and len(indices) >= 2
            else None
        )
        velocities = arrays.get("wheel_linear_velocity")
        touchdown.append(
            float(np.linalg.norm(velocities[indices, i, leg], axis=-1).mean())
            if velocities is not None and len(indices)
            else None
        )
    rolling = np.abs(arrays["wheel_speed"][:, i]) * 0.081
    contacting = contact & mask[:, None]
    observed_duty = contact[mask].mean(0) if mask.any() else None
    return {
        "stance_contact_rate_each": [
            float(a / b) if b else None for a, b in zip(stance_good, scheduled_stance, strict=True)
        ],
        "swing_contact_free_rate_each": [
            float(a / b) if b else None for a, b in zip(swing_good, scheduled_swing, strict=True)
        ],
        "stance_scheduled_samples_each": scheduled_stance.tolist(),
        "swing_scheduled_samples_each": scheduled_swing.tolist(),
        "swing_clearance_rmse_each_m": clearance_rmse,
        "observed_contact_frequency_each_hz": frequencies,
        "observed_contact_duty_each": observed_duty.tolist() if observed_duty is not None else None,
        "contact_duty_left_right_difference": (
            float(abs(observed_duty[[0, 2]].mean() - observed_duty[[1, 3]].mean()))
            if observed_duty is not None
            else None
        ),
        "contact_duty_front_rear_difference": (
            float(abs(observed_duty[:2].mean() - observed_duty[2:].mean())) if observed_duty is not None else None
        ),
        "touchdown_stride_each_m": strides,
        "touchdown_center_speed_each_mps": touchdown,
        "valid_duration_s": duration,
        "contact_wheel_speed_mean_mps": float(rolling[contacting].mean()) if contacting.any() else None,
        "contact_wheel_speed_max_mps": float(rolling[contacting].max()) if contacting.any() else None,
    }


def _stop_recovery(arrays, i, start, end, valid, dt, velocity_settling_time):
    """몸통 속도와 별개인 자세/형상 복원. 실패 이후·무효 지면 표본은 통과할 수 없습니다."""
    time = arrays["time"]
    window = (time >= start) & (time < end)
    valid = valid & arrays.get("recovery_valid", np.ones_like(arrays["done"], dtype=bool))[:, i]
    required = max(1, int(np.ceil(0.3 / dt - 1e-8)))
    result = {
        "hold_required_s": 0.3,
        "valid_samples": int(valid.sum()),
        "scheduled_samples": int(window.sum()),
        "error_by_elapsed_s": [],
    }
    ratios = {"posture": "recovery_posture_ratio", "geometry": "recovery_geometry_ratio"}
    for name, key in ratios.items():
        item = {
            "available": key in arrays,
            "settling_time_s": None,
            "remains_settled": None,
            "delay_after_velocity_settling_s": None,
        }
        if key in arrays:
            good = (arrays[key][:, i] <= 1) & valid
            indices = np.where(window)[0]
            for k in indices:
                hold = slice(k, k + required)
                if k + required <= len(time) and window[hold].all() and good[hold].all():
                    settling = float(time[k] - start)
                    item["settling_time_s"] = settling
                    item["remains_settled"] = bool(good[k : indices[-1] + 1].all())
                    if velocity_settling_time is not None:
                        item["delay_after_velocity_settling_s"] = max(0.0, settling - velocity_settling_time)
                    break
        result[name] = item
    for left in np.arange(start, end, 0.5):
        right = min(left + 0.5, end)
        scheduled = window & (time >= left) & (time < right)
        mask = valid & scheduled
        row = {
            "start_s": float(left - start),
            "end_s": float(right - start),
            "scheduled_samples": int(scheduled.sum()),
            "valid_samples": int(mask.sum()),
        }
        if mask.any():
            for name, key in ratios.items():
                if key in arrays:
                    values = arrays[key][mask, i]
                    row[f"{name}_ratio_mean"] = float(values.mean())
                    row[f"{name}_ratio_max"] = float(values.max())
                    row[f"{name}_pass_fraction"] = float((values <= 1).sum() / max(1, scheduled.sum()))
            if "posture_error_rad" in arrays:
                error = arrays["posture_error_rad"][mask, i]
                row["joint_error_rms_rad"] = float(np.sqrt(np.mean(error**2)))
                row["joint_error_max_rad"] = float(np.abs(error).max())
            if "geometry_xy_error" in arrays:
                error = arrays["geometry_xy_error"][mask, i]
                row["geometry_xy_error_mean_m"] = error.mean((0, 1)).tolist()
                row["geometry_xy_error_max_m"] = error.max((0, 1)).tolist()
        result["error_by_elapsed_s"].append(row)
    return result


def _transition(arrays, case, i, start, end, target, profile):
    time = arrays["time"]
    failed = arrays["done"][:, i].astype(bool)
    valid = (np.cumsum(failed) == 0) & (time >= start) & (time < end)
    scheduled = (time >= start) & (time < end)
    result = {
        "start_s": start,
        "end_s": end,
        "valid_samples": int(valid.sum()),
        "scheduled_samples": int(scheduled.sum()),
        "settling_time_s": None,
        "stopping_distance_m": None,
        "rise_time_s": None,
        "overshoot_ratio": None,
        "failed": bool(failed[scheduled].any()),
    }
    dt = float(np.median(np.diff(time)))
    if not valid.any():
        if np.allclose(target, 0):
            result["recovery"] = _stop_recovery(arrays, i, start, end, valid, dt, None)
        return result
    indices = np.where(valid)[0]
    velocity = arrays["velocity"][valid, i]
    command = np.broadcast_to(np.asarray(target, dtype=velocity.dtype), velocity.shape).copy()
    scores = axis_tracking(torch.as_tensor(command), torch.as_tensor(velocity), profile)
    good = scores["passed"].numpy()
    required = max(1, round(0.3 / dt))
    # 연속 0.3초 이상 유지한 첫 구간. 전체 남은 구간 유지 여부는 별도 출력합니다.
    for k in range(max(0, len(good) - required + 1)):
        if good[k : k + required].all():
            result["settling_time_s"] = float(time[indices[k]] - start)
            result["remains_settled"] = bool(good[k:].all() and valid.sum() == scheduled.sum())
            if np.allclose(target, 0) and "root_position" in arrays:
                xy = arrays["root_position"][indices[: k + 1], i, :2]
                result["stopping_distance_m"] = float(np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum())
            break
    active = np.abs(target) >= np.asarray(profile["deadband"])
    if active.any():
        ratios = velocity[:, active] / np.asarray(target)[active]
        reaches_low = np.where((ratios >= 0.1).all(1))[0]
        reaches_high = np.where((ratios >= 0.9).all(1))[0]
        if len(reaches_low) and len(reaches_high):
            result["rise_time_s"] = max(0.0, float((reaches_high[0] - reaches_low[0]) * dt))
        result["overshoot_ratio"] = float(np.maximum(ratios.max(0) - 1, 0).max())
    result["error"] = _statistics(velocity - command)
    result["invalid_contact_fraction"] = float((~arrays["contact"][valid, i].any(1)).mean())
    if np.allclose(target, 0):
        result["recovery"] = _stop_recovery(arrays, i, start, end, valid, dt, result["settling_time_s"])
    return result


def enrich_quality_summary(summary, cases, arrays, profile, transition=False):
    """공통 측정 기준을 구버전 trace에도 적용합니다. 기존 보고서는 덮어쓰지 않습니다."""
    time = arrays["time"]
    dt = float(np.median(np.diff(time)))
    for i, (row, case) in enumerate(zip(summary, cases, strict=True)):
        alive = np.cumsum(arrays["done"][:, i].astype(bool)) == 0
        windows = {
            "motion": (time >= 4) & (time < (8 if transition else 12)),
            "braking": time >= (19 if transition else 13),
        }
        for phase, window in windows.items():
            mask = window & alive
            scores = row[phase]
            scores["legacy_tracking_fraction"] = scores["tracking_fraction"]
            scores["quality_samples"] = int(mask.sum())
            scores["quality_scheduled_samples"] = int(window.sum())
            scores["axis_order"] = ["vx_yaw_aligned", "vy_yaw_aligned", "wz_world"]
            scores["tracking_fraction"] = 0.0
            scores["tracking_quality"] = 0.0
            if not mask.any():
                scores["gait_quality"] = _phase_statistics(arrays, mask, window, i)
                continue
            command, velocity = arrays["command"][mask, i], arrays["velocity"][mask, i]
            tracking = axis_tracking(torch.as_tensor(command), torch.as_tensor(velocity), profile)
            error = tracking["error"].numpy()
            active = tracking["active"].numpy()
            qualities = tracking["quality"].numpy()
            scores["tracking_fraction"] = float(tracking["passed"].sum() / max(1, window.sum()))
            scores["tracking_quality"] = float(qualities.mean(1).sum() / max(1, window.sum()))
            scores["active_quality_mean"] = float(qualities[active].mean()) if active.any() else None
            scores["inactive_quality_mean"] = float(qualities[~active].mean()) if (~active).any() else None
            scores["axis_error"] = _statistics(error)
            scores["active_axis_error"] = [_statistics(error[active[:, j], j]) for j in range(3)]
            scores["inactive_axis_error"] = [_statistics(error[~active[:, j], j]) for j in range(3)]
            scores["gait_quality"] = _phase_statistics(arrays, mask, window, i)
            ratios = arrays.get("support_ratios")
            wheel = np.abs(arrays["wheel_speed"][mask, i])
            functional = (np.linalg.norm(velocity[:, :2], axis=-1) <= 0.02) & (np.abs(velocity[:, 2]) <= 0.05)
            actuator = (wheel.max(1) * 0.081 <= 0.02) & (np.abs(arrays["qd"][mask, i, :12]).max(1) <= 0.1)
            scores["functional_stop_fraction"] = float(functional.sum() / max(1, window.sum()))
            scores["actuator_stop_fraction"] = float(actuator.sum() / max(1, window.sum()))
            scores["functional_stop_quality"] = float(np.mean(1 / (1 + (velocity / [0.02, 0.02, 0.05]) ** 2)))
            scores["functional_stop_quality"] *= mask.sum() / max(1, window.sum())
            scores["actuator_stop_quality"] = float(np.mean(1 / (1 + (wheel * 0.081 / 0.02) ** 2)))
            leg_quality = float(np.mean(1 / (1 + (arrays["qd"][mask, i, :12] / 0.1) ** 2)))
            scores["actuator_stop_quality"] = 0.5 * (scores["actuator_stop_quality"] + leg_quality)
            scores["actuator_stop_quality"] *= mask.sum() / max(1, window.sum())
            linear_size = (command[:, :2] ** 2).sum(1)
            linear_progress = (velocity[:, :2] * command[:, :2]).sum(1) / np.maximum(linear_size, 1e-6)
            yaw_progress = velocity[:, 2] * command[:, 2] / np.maximum(command[:, 2] ** 2, 1e-6)
            progress = np.minimum(
                np.where(linear_size >= 0.05**2, linear_progress, 1),
                np.where(np.abs(command[:, 2]) >= 0.1, yaw_progress, 1),
            )
            scores["directed_progress"] = float(np.minimum(progress, 1).sum() / max(1, window.sum()))
            runs = np.diff(np.r_[False, functional, False].astype(int))
            scores["functional_stop_longest_hold_s"] = float(
                (np.where(runs == -1)[0] - np.where(runs == 1)[0]).max(initial=0) * dt
            )
            scores["wheel_rpm_mean_each"] = (wheel.mean(0) * 60 / (2 * np.pi)).tolist()
            scores["wheel_rpm_max_each"] = (wheel.max(0) * 60 / (2 * np.pi)).tolist()
            scores["leg_joint_speed_p95_radps"] = float(np.quantile(np.abs(arrays["qd"][mask, i, :12]), 0.95))
            if ratios is not None:
                scores["posture_quality"] = float((1 / (1 + ratios[mask, i, 4:] ** 2)).mean())
                scores["posture_pass_fraction"] = float((ratios[mask, i, 4:] <= 1).all(1).sum() / max(1, window.sum()))
            if "root_position" in arrays:
                xy = arrays["root_position"][mask, i, :2]
                scores["xy_path_m"] = float(np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum())
                scores["xy_displacement_m"] = float(np.linalg.norm(xy[-1] - xy[0]))
                heading = np.unwrap(_heading(arrays["root_quaternion"][mask, i]))
                scores["heading_drift_rad"] = float(heading[-1] - heading[0])
            power = np.abs(arrays["torque"][mask, i] * arrays["qd"][mask, i])
            scores["mechanical_energy_j"] = {
                "legs": float(power[:, :12].sum() * dt),
                "wheels": float(power[:, 12:].sum() * dt),
            }
            for key in ("contact_slip_roll", "contact_slip_lateral"):
                if key in arrays:
                    contacts = arrays["contact"][mask, i].astype(bool)
                    values = arrays[key][mask, i][contacts]
                    scores[key] = _statistics(values)
            if "gait_phase_advance" in arrays:
                increments = arrays["gait_phase_advance"][:, i]
                completed, within, means = [], [], []
                buffer, advance = [], 0.0
                for k in np.where(mask)[0]:
                    if buffer and (
                        k != buffer[-1] + 1
                        or not np.array_equal(arrays["command"][k, i], arrays["command"][buffer[-1], i])
                    ):
                        buffer, advance = [], 0.0
                    buffer.append(k)
                    advance += float(increments[k])
                    if advance >= 1 - 1e-5:
                        segment = arrays["velocity"][buffer, i]
                        target = arrays["command"][buffer, i]
                        means.append((segment - target).mean(0))
                        within.append(np.sqrt(np.mean((segment - target) ** 2, axis=0)))
                        completed.append(segment.var(0))
                        buffer, advance = [], 0.0
                scores["completed_cycles"] = len(completed)
                scores["cycle_mean_error"] = _statistics(np.asarray(means))
                scores["cycle_internal_rmse_mean"] = np.mean(within, axis=0).tolist() if within else None
                scores["cycle_internal_variance_mean"] = np.mean(completed, axis=0).tolist() if completed else None
        events = [
            (2, 8 if transition else 12, case["command"]),
            (8 if transition else 12, 12 if transition else 16, (0, 0, 0)),
        ]
        if transition:
            events += [(12, 18, tuple(-v for v in case["command"])), (18, 22, (0, 0, 0))]
        row["transitions"] = [
            _transition(arrays, case, i, start, end, target, profile) for start, end, target in events
        ]
    return summary
