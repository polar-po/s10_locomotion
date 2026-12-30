"""Checkpoint-free V21 handover checks for the fixed stop evaluation environment."""

import numpy as np

from s10_locomotion.stop_recovery_cases import make_cases, phase

TASK = "Research-S10-Stage1V21-Drive"
TERRAINS = ("flat", "up8", "down8", "up15", "down15", "cross_left10", "cross_right10", "rough3cm")


def holding_cases(terrains, repeats, seed):
    # Use identical terrain, pose and time horizon for all four histories of each repeat.
    cases = []
    for name in ("steady", "adjust", "restart", "push_roll"):
        for case in make_cases(terrains or TERRAINS, ["initial_stop"], repeats, seed):
            case.update(
                id=f"{case['terrain']}__{name}__r{case['repeat']}",
                profile=name,
                phases=[phase(15)],
                duration_s=15.0,
                hipy_action=0.0 if name == "steady" else 0.04,
            )
            if name == "restart":
                case["phases"] = [phase(7), phase(9, (0.3, 0, 0)), phase(15)]
            if name == "push_roll":
                case["impulse"] = dict(
                    kind="angular_body",
                    delta=[0.7, 0, 0],
                    earliest_s=5.0,
                    deadline_s=8.0,
                    holding_s=0.5,
                    require_full=True,
                )
            cases.append(case)
    return cases


def scripted_action(term, amplitude):
    """Request a small motion while the wheels are held. Never set a controller state."""
    h = term.full_hold
    action = term.command.new_zeros((len(amplitude), 16))
    # Four HipY actions, scale 0.25 rad. Return to zero to challenge the Full Holding latch.
    adjust = term.controller.holding & ~h.active
    action[:, 1:12:3] = (amplitude * adjust * (h.seconds / 0.5).clamp(0, 1))[:, None]
    # Same open-loop wheel residual as check_sensor_control.py. No feedback from simulation truth.
    action[:, 12:] = -0.20 * term.command[:, :1].sign()
    return action


def stable_ownership_metrics(wave, index):
    """V3: wheel PD throughout Holding, actor legs even in the stable phase."""
    if not wave:
        return {}
    valid = wave["valid"][:, index].astype(bool)
    held = wave["mode"][:, index] == 2
    stable = wave["full_holding"][:, index].astype(bool)
    frozen = wave["legs_frozen"][:, index].astype(bool)
    wheels = wave["wheels_held"][:, index].astype(bool)
    mismatch = frozen | (held != wheels) | (stable & ~held)
    return {
        "ownership_checked_steps": int(valid.sum()),
        "stable_checked_steps": int((valid & stable).sum()),
        "ownership_mismatch_steps": int((valid & mismatch).sum()) if valid.any() else None,
    }


def handover_metrics(wave, index, decimation, event, physics_dt, outcome):
    """Measure only contiguous, valid physics substeps. Missing exposure stays unscored."""
    if not wave:
        return {}
    valid = wave["valid"][:, index].astype(bool)
    mode = wave["mode"][:, index]
    held = mode == 2
    full = wave["full_holding"][:, index].astype(bool)
    legs = wave["legs_frozen"][:, index].astype(bool)
    wheels = wave["wheels_held"][:, index].astype(bool)
    adjacent = valid[:-1] & valid[1:]
    held_pair = adjacent & held[:-1] & held[1:]
    entries = np.flatnonzero(held_pair & ~full[:-1] & full[1:])
    first_period = np.zeros_like(adjacent)
    for start in entries:
        first_period[start : start + decimation] = True
    first_period &= adjacent & full[1:]

    def peak(values):
        return float(np.abs(values).max()) if values.size and np.isfinite(values).all() else None

    finite = np.ones_like(valid)
    for key in ("leg_torque_applied", "torque_applied", "leg_target", "latched_target", "reference_used", "wheel_q"):
        finite &= np.isfinite(wave[key][:, index]).all(axis=1)
    result = {
        "ownership_mismatch_steps": int((valid & ((legs != full) | (wheels != held) | (full & ~held))).sum()),
        "nonfinite_steps": int((valid & ~finite).sum()),
        "wheel_reference_step_rad": peak(np.diff(wave["reference_used"][:, index], axis=0)[held_pair]),
        "full_latch_error_rad": peak((wave["leg_target"][:, index] - wave["latched_target"][:, index])[valid & full]),
        "full_to_moving": int((adjacent & full[:-1] & (mode[1:] == 0)).sum()),
        "full_after_moving": None,
        "push_full_result": None,
    }
    for group, key in (("leg", "leg_torque_applied"), ("wheel", "torque_applied")):
        delta = np.diff(wave[key][:, index], axis=0)
        result[f"full_entry_{group}_step_nm"] = peak(delta[first_period])
        result[f"restart_{group}_step_nm"] = peak(delta[adjacent & (mode[:-1] != 0) & (mode[1:] == 0)])
    # Compare the same first second of natural wheel hold before either case can freeze the legs.
    samples = round(1.0 / physics_dt)
    start = np.flatnonzero(valid & held)
    if start.size:
        window = slice(start[0], start[0] + samples)
        if (valid & held & ~full & finite)[window].sum() == samples:
            for group, key in (("leg", "leg_torque_applied"), ("wheel", "torque_applied")):
                torque = wave[key][window, index]
                result[f"adjust_{group}_rms_nm"] = float(np.sqrt(np.mean(np.square(torque, dtype=np.float64))))
            result["adjust_wheel_error_rad"] = peak(
                wave["wheel_q"][window, index] - wave["reference_used"][window, index]
            )
    moving = np.flatnonzero(valid & (mode == 0))
    if moving.size and valid[moving[-1] + 1 :].any():
        result["full_after_moving"] = bool((valid & full)[moving[-1] + 1 :].any())
    if event["status"] == "applied":
        # At injection the previous action has already been chosen. Inspect later controls only.
        after = valid & (wave["time_s"].reshape(-1) >= event["time_s"] - 1e-7)
        exits = np.flatnonzero(after & ~full)
        if outcome != "completed" or after.sum() < round(3 / physics_dt):
            result["push_full_result"] = "incomplete"
        elif not exits.size:
            result["push_full_result"] = "maintained"
        else:
            result["push_full_result"] = "returned" if (after & full)[exits[0] + 1 :].any() else "released"
    return result


def append_holding_report(lines, rows, version="V21"):
    def fmt(x):
        return "—" if x is None else f"{x:.5g}"

    lines.extend(
        [
            "",
            f"## {version} 학습 전 인계 검사",
            "",
            "기본 자세(steady)와 HipY 미세조정(adjust)을 동일한 지형·초기값에서 비교한다. "
            "restart는 7초부터 9초까지 전진 명령을 준다. "
            "push_roll은 5초에서 8초 사이에 전체 고정이 0.5초 이상 이어질 때만 외란을 준다.",
            "",
            "기준각 변화는 바퀴 고정이 이어진 구간에서의 최대 스텝 차이다. "
            "다리 오차는 저장 목표와 실제 적용 목표의 차이다. "
            "토크는 전체 고정 진입 직후 첫 제어 주기 내 연속 물리 스텝의 최대 변화량이다. "
            "빈칸(—)은 관측 기회 부족을 포함한다.",
            "불일치는 상태와 모터 제어권이 어긋난 물리 스텝 수다. 비유한 값도 별도로 확인한다. "
            "토크 변화량의 허용 한계는 아직 정하지 않았다.",
            "",
            "| 조건 | 종료 | 불일치 / 비유한 | 바퀴 기준각 Δ rad | 다리 오차 rad | 다리 / 바퀴 Δ Nm | 재출발·외란 |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in rows:
        status = "—"
        if r["profile"] == "push_roll":
            status = r.get("push_full_result") or r["impulse_status"]
        elif r["profile"] == "restart":
            status = "전체 고정에서 출발" if r.get("full_to_moving") else "전체 고정 출발 미관측"
            status += {True: " / 재고정", False: " / 재고정 미관측", None: ""}[r.get("full_after_moving")]
        lines.append(
            f"| {r['case_id']} | {r['outcome']} | {fmt(r.get('ownership_mismatch_steps'))} / "
            f"{fmt(r.get('nonfinite_steps'))} | {fmt(r.get('wheel_reference_step_rad'))} | "
            f"{fmt(r.get('full_latch_error_rad'))} | {fmt(r.get('full_entry_leg_step_nm'))} / "
            f"{fmt(r.get('full_entry_wheel_step_nm'))} | {status} |"
        )

    lines.extend(
        [
            "",
            "### 미세조정 중 부하",
            "",
            "첫 바퀴 고정부터 1초를 연속으로 관측한 조건만 수치를 표시한다. 같은 지형과 반복 번호끼리 비교한다. "
            "토크 RMS는 해당 관절 전체와 시간에 대해 계산한다. 각도 오차는 기준각 대비 최대 절댓값이다.",
            "",
            "| 조건 | 다리 RMS Nm | 바퀴 RMS Nm | 바퀴 오차 rad |",
            "|---|---:|---:|---:|",
        ]
    )
    for r in sorted(rows, key=lambda item: (item["terrain"], item["repeat"], item["profile"] != "steady")):
        if r["profile"] in ("steady", "adjust"):
            lines.append(
                f"| {r['case_id']} | {fmt(r.get('adjust_leg_rms_nm'))} | {fmt(r.get('adjust_wheel_rms_nm'))} | "
                f"{fmt(r.get('adjust_wheel_error_rad'))} |"
            )
