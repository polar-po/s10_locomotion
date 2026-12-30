"""Matched V26 trial diagnostics. Only first-episode data are eligible."""

import numpy as np

from .drive_diagnostics import JOINTS
from .stop_recovery_analysis import write_csv


def reversals(torque):
    a, b = torque[:-1], torque[1:]
    return (a * b < 0) & (abs(a) > 20) & (abs(b) > 20)


def first(mask, dt):
    hits = np.flatnonzero(mask)
    return float(hits[0] * dt) if len(hits) else None


def command_metrics(trace, dt):
    raw, cmd, velocity = (trace[k] for k in ("requested", "command_body", "velocity_body"))
    boundaries = np.flatnonzero((np.abs(np.diff(raw, axis=0)) > 1e-6).any(1)) + 1
    events = []
    for left, right in zip(boundaries, [*boundaries[1:], len(raw)] if len(boundaries) else [], strict=True):
        before, goal = raw[left - 1], raw[left]
        window = slice(left, right)
        speed = velocity[window]
        row = dict(time_s=float(left * dt), duration_s=float((right - left) * dt))
        row["command_reached_s"] = first((abs(cmd[window] - goal) < 1e-5).all(1), dt)
        for axis, name in enumerate(("vx", "vy", "yaw")):
            start, end = float(before[axis]), float(goal[axis])
            row[name + "_before"], row[name + "_goal"] = start, end
            if abs(end - start) <= 1e-6:
                continue
            progress = (speed[:, axis] - start) / (end - start)
            row[name + "_t90_s"] = first(progress >= 0.9, dt)
            row[name + "_overshoot"] = float(max(0, progress.max() - 1) * abs(end - start))
        # Local acceleration excludes initial spawn, is clipped by the next command change,
        # and is measured on body-frame velocities at the policy rate.
        end_tick = min(right, left + round(0.60 / dt) + 1)
        if end_tick > left + 1:
            accel = np.diff(velocity[left:end_tick], axis=0) / dt
            row["xy_acc_peak_mps2"] = float(np.linalg.norm(accel[:, :2], axis=1).max())
            row["yaw_acc_peak_radps2"] = float(abs(accel[:, 2]).max())
        if np.all(goal == 0):
            pos = trace["root_position"][window, :2]
            row["brake_displacement_m"] = float(np.linalg.norm(pos - pos[0], axis=1).max())
            row["wheel_s"] = first(trace["mode"][window].reshape(-1) == 2, dt)
            row["full_s"] = first(trace["diagnostic_full_holding"][window], dt)
        events.append(row)
    result = {}
    for axis, name in enumerate(("vx", "vy", "yaw")):
        result[name + "_raw_rmse"] = float(np.sqrt(np.mean((velocity[:, axis] - raw[:, axis]) ** 2)))
    for field in ("brake_displacement_m", "wheel_s", "full_s", "vx_t90_s", "vy_t90_s", "yaw_t90_s"):
        values = [r[field] for r in events if r.get(field) is not None]
        result["request_" + field + "_max"] = max(values, default=None)
        result["request_" + field + "_hits"] = len(values)
    for key in ("xy_acc_peak_mps2", "yaw_acc_peak_radps2"):
        result["change_" + key] = max((r[key] for r in events if key in r), default=None)
    result["request_stop_count"] = sum("brake_displacement_m" in r for r in events)
    if len(velocity) > 1:
        result["body_xy_acc_peak_mps2"] = float(np.linalg.norm(np.diff(velocity[:, :2], axis=0), axis=1).max() / dt)
        result["gyro_acc_peak_radps2"] = float(
            np.linalg.norm(np.diff(trace["diagnostic_gyro"], axis=0), axis=1).max() / dt
        )
    return result, events


def pd_metrics(wave, trace, draw, tick, dt):
    torque = wave["leg_torque_applied"]
    if not all(
        np.isfinite(wave[k]).all()
        for k in ("leg_p", "leg_d", "leg_qd", "leg_target", "leg_requested", "leg_torque_applied")
    ):
        raise ValueError("Non-finite leg PD samples within valid prefix")
    stride, ratio = round(0.005 / tick), round(dt / tick)
    flip = reversals(torque)
    # Common phase and 5 ms spacing in both arms. Keep native counts for fast chatter.
    fixed = reversals(torque[::stride])
    consecutive = flip[1:] & flip[:-1]
    delta = abs(np.diff(torque, axis=0))
    fixed_delta = abs(np.diff(torque[::stride], axis=0))
    where = np.argwhere(flip)
    strength = np.asarray(draw["strength"], dtype=torque.dtype)
    clipped = abs(wave["leg_requested"] * strength - torque) > 1e-5
    d_larger = abs(wave["leg_d"]) > abs(wave["leg_p"])
    age = len(torque) * tick
    mode = wave["mode"].reshape(-1)
    full = wave["full_holding"].reshape(-1)
    result = dict(
        native_flip_count=int(flip.sum()),
        initial_zero_leg_target=bool((wave["leg_target"][0] == 0).all()),
        native_flip_first_policy=int(flip[: ratio - 1].sum()),
        native_flip_after_first_policy=int(flip[ratio - 1 :].sum()),
        native_consecutive_pairs=int(consecutive.sum()),
        native_d_larger=int(d_larger[1:][flip].sum()),
        native_clipped=int(clipped[1:][flip].sum()),
        native_clipped_either=int((clipped[:-1] | clipped[1:])[flip].sum()),
        native_unmoved_target=int((abs(np.diff(wave["leg_target"], axis=0))[flip] <= 1e-5).sum()),
        flips_5ms=int(fixed.sum()),
        flips_5ms_per_s=float(fixed.sum() / age),
        flip_pairs_5ms=int((fixed[1:] & fixed[:-1]).sum()),
        peak_jump_5ms_nm=float(fixed_delta.max(initial=0)),
        native_peak_jump_nm=float(delta.max(initial=0)),
        leg_rms_nm=float(np.sqrt(np.mean(torque**2))),
        hipx_peak_nm=float(abs(torque[:, ::3]).max()),
        leg_acc_peak_radps2=float(abs(np.diff(wave["leg_qd"], axis=0)).max(initial=0) / tick),
        native_clipped_fraction=float(clipped.mean()),
        leg_delay_ms=draw["lag_ms"],
    )
    for i, name in enumerate(JOINTS):
        result["native_flip_" + name] = int(flip[:, i].sum())
    for number, name in enumerate(("move", "brake", "wheel", "recovery", "full")):
        mask = np.where(full, 4, mode) == number
        result["pd_seconds_" + name] = float(mask.sum() * tick)
        result["native_flip_" + name] = int(flip[mask[1:]].sum())
        result["leg_rms_nm_" + name] = float(np.sqrt(np.mean(torque[mask] ** 2))) if mask.any() else None
    # Thermal proxy per joint. No conversion to watts without a calibrated motor model.
    for j, name in enumerate(JOINTS):
        result["full_rms_nm_" + name] = float(np.sqrt(np.mean(torque[full, j] ** 2))) if full.any() else None
    if full.any():
        result["full_max_joint_rms_nm"] = max(result["full_rms_nm_" + name] for name in JOINTS)
    rows = []
    for i, joint in where:
        k, j = int(i + 1), int(joint)
        p = k // ratio
        row = dict(
            time_s=k * tick,
            joint=JOINTS[j],
            mode=int(mode[k]),
            full=bool(full[k]),
            previous_flip=bool(i and flip[i - 1, j]),
            jump_nm=float(delta[i, j]),
            kp=draw["kp"][j],
            kd=draw["kd"][j],
            lag_ms=draw["lag_ms"],
            bias=draw["bias"][j],
            strength=draw["strength"][j],
            contact_policy=bool(trace["diagnostic_contact"][p, j // 3]),
            policy_time_s=p * dt,
            actor=float(trace["action"][p, j]),
        )
        for at, prefix in ((k - 1, "before_"), (k, "after_")):
            row[prefix + "clipped"] = bool(clipped[at, j])
            for key in ("leg_p", "leg_d", "leg_torque_applied", "leg_requested", "leg_target", "leg_q", "leg_qd"):
                row[prefix + key] = float(wave[key][at, j])
        rows.append(row)
    # Also keep a control example if there were no large sign reversals.
    pick = np.where(flip, delta, 0) if rows else delta
    center = int(pick.max(1).argmax() + 1) if len(pick) else 0
    return result, rows, center


def record_study(output, reports, arrays, waveform, draws, tick, dt):
    events, changes, snippets = [], [], {}
    for i, report in enumerate(reports):
        n = int(arrays["valid"][:, i].sum())
        if not n:
            continue
        case_id = report["case"]["id"]
        trace = {k: v[:n, i] for k, v in arrays.items() if k != "time_s"}
        count = n * round(dt / tick)
        if count > len(waveform["valid"]) or not waveform["valid"][:count, i].all():
            raise ValueError("Invalid PD trace alignment")
        wave = {k: v[:count, i] for k, v in waveform.items() if k != "time_s"}
        summary, edges = command_metrics(trace, dt)
        report["summary"].update(summary)
        summary, flips, center = pd_metrics(wave, trace, draws[i], tick, dt)
        report["summary"].update(summary)
        events.extend(dict(case_id=case_id, **row) for row in flips)
        changes.extend(dict(case_id=case_id, **row) for row in edges)
        radius = round(0.10 / tick)
        window = slice(max(0, center - radius), center + radius + 1)
        snippets[case_id + "/t"] = np.arange(count)[window] * tick
        for key, array in wave.items():
            snippets[case_id + "/" + key] = array[window]
    write_csv(output / "torque_events.csv", events)
    write_csv(output / "command_changes.csv", changes)
    if snippets:
        np.savez_compressed(output / "peak_windows.npz", **snippets)


def study_summary(output, comparison, planned, version="V26"):
    """Summarize available cases, including failures. Null event times stay missing."""
    final_phase = "Stable" if version == "Stage2 V3" else "Full"
    lines = [
        f"# {version} 비교",
        "",
        "완료는 관측 종료까지 생존한 건수다. 정지 분모는 관측된 정지 구간이며 중간 종료는 따로 확인한다.",
        "토크 반전은 다리 12축 합계다. 반전 후 표본 시각으로 첫 20 ms 미만과 이후를 나눈다.",
        "첫 목표 0은 첫 PD 시점의 다리 12축 목표가 전부 0 rad였던 사례 수다.",
        "변위와 가속도는 각 케이스의 명령 전환별 최대값 중 중앙값이다. 지연과 미도달은 command_changes.csv에 남는다.",
        "",
        f"| 조건 | 관측/계획 | 완료 | 정지 | Wheel | {final_phase} | Recovery | 첫 목표 0 | 반전 첫 20 ms/이후 | "
        "반전 원본/5 ms | 연속 쌍 원본 | "
        "정지 변위 m | XY 가속도 m/s² | yaw 가속도 rad/s² |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in dict.fromkeys(row["candidate"] for row in comparison):
        rows = [r for r in comparison if r["candidate"] == label]

        def total(key, rows=rows):
            return sum(r.get(key) or 0 for r in rows)

        def median(key, rows=rows):
            values = [r[key] for r in rows if r.get(key) is not None]
            return f"{np.median(values):.3f}" if values else "—"

        complete = sum(r.get("outcome") == "completed" for r in rows)
        lines.append(
            f"| {label} | {len(rows)}/{planned} | {complete} | {total('stop_segments')} | "
            f"{total('entered_holding_segments')} | {total('full_entered_segments')} | "
            f"{total('holding_to_recovery_count')} | {total('initial_zero_leg_target')} | "
            f"{total('native_flip_first_policy')}/{total('native_flip_after_first_policy')} | "
            f"{total('native_flip_count')}/{total('flips_5ms')} | "
            f"{total('native_consecutive_pairs')} | {median('request_brake_displacement_m_max')} | "
            f"{median('change_xy_acc_peak_mps2')} | {median('change_yaw_acc_peak_radps2')} |"
        )
    (output / "study.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
