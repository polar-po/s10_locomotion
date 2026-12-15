"""v8의 고정된 Stage1 완료 표. 학습 표본 분포나 평균 리워드로 대체하지 않습니다."""

from collections import defaultdict

import numpy as np

GATE_SCHEMA = "s10_stage1_v8_gate_1"
GATE_THRESHOLDS = {
    "tracking_fraction": 0.80,
    "quiet_fraction": 0.80,
    "survival_fraction": 0.90,
    "gait_contact_match": 0.80,
    "swing_lift_fraction": 0.60,
    "contact_wheel_speed_mean": 0.05,
}


def gate_cases(walking, repeats=3):
    if repeats < 3:
        raise ValueError("v8 완료 평가는 조건별 최소 3회 반복합니다.")
    linear = (0.1, 0.3, 0.8) if walking else (0.1, 0.5, 1.5)
    yaw = (0.15, 0.3, 0.8) if walking else (0.2, 0.4, 1.0)
    specs = [("stop", (0.0, 0.0, 0.0))]
    for sign, name in ((1, "forward"), (-1, "backward")):
        specs += [(name, (sign * v, 0.0, 0.0)) for v in linear]
        for turn_sign, turn in ((1, "left"), (-1, "right")):
            specs += [(f"{name}_{turn}", (sign * v, 0.0, turn_sign * w)) for v in linear for w in yaw]
    specs += [(name, (0.0, 0.0, sign * w)) for sign, name in ((1, "left_turn"), (-1, "right_turn")) for w in yaw]
    if walking:
        specs += [
            (name, (0.0, sign * v, 0.0))
            for sign, name in ((1, "left_side"), (-1, "right_side"))
            for v in (0.05, 0.1, 0.25)
        ]
    terrains = [("flat", 0.0, 0.0), ("low_rough", 0.0, 0.005), ("low_rough", 0.0, 0.03)]
    terrains += [("slope", angle, 0.0) for angle in (3.0, 8.0, 15.0, -3.0, -8.0, -15.0)]
    return [
        dict(name=name, command=command, terrain=terrain, angle=angle, amplitude=amplitude, repeat=r)
        for terrain, angle, amplitude in terrains
        for name, command in specs
        for r in range(repeats)
    ]


def terrain_columns(cases):
    keys = [(c.get("terrain", "flat"), c["angle"], c.get("amplitude", 0.0)) for c in cases]
    unique = list(dict.fromkeys(keys))
    return unique, [unique.index(key) for key in keys]


def assign_evaluation_terrain(env, env_ids, columns):
    import torch

    from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import indices

    ids = indices(env, env_ids)
    terrain = env.scene.terrain
    terrain.terrain_levels[ids] = 0
    terrain.terrain_types[ids] = torch.tensor(columns, device=env.device)[ids]
    terrain.env_origins[ids] = terrain.terrain_origins[0, terrain.terrain_types[ids]]
    return {}


def assess_gate(summary, checkpoint_sha256, walking, learning_role, randomized=False):
    grouped = defaultdict(list)
    for row in summary:
        key = (row["name"], tuple(row["command"]), row["terrain"], row["angle"], row["amplitude"])
        grouped[key].append(row)
    required = {(c["name"], tuple(c["command"]), c["terrain"], c["angle"], c["amplitude"]) for c in gate_cases(walking)}
    if set(grouped) != required:
        raise ValueError("v8 완료 표의 명령/지형 조건이 누락되었거나 변경되었습니다.")
    results = []
    for key, rows in grouped.items():
        repeats = {r["repeat"] for r in rows}
        if len(rows) < 3 or len(repeats) != len(rows):
            raise ValueError("각 조건에 중복 없는 최소 3회 반복이 필요합니다.")
        motion = [r["motion"] for r in rows]
        braking = [r["braking"] for r in rows]
        survival = sum(r["first_reset_s"] is None for r in rows) / len(rows)
        tracking = float(np.mean([r["tracking_fraction"] for r in motion]))
        quiet = float(np.mean([r["quiet_fraction"] for r in braking]))
        motion_quiet = float(np.mean([r.get("quiet_fraction", 0.0) for r in motion]))
        failed = []
        for name, value in (
            ("survival_fraction", survival),
            ("tracking_fraction", tracking),
            ("quiet_fraction", quiet),
        ):
            if value < GATE_THRESHOLDS[name]:
                failed.append(name)
        if key[0] == "stop" and motion_quiet < GATE_THRESHOLDS["quiet_fraction"]:
            failed.append("motion_quiet_fraction")
        if walking and key[0] != "stop":
            contact = float(np.mean([r.get("gait_contact_match", 0) for r in motion]))
            lift = np.mean([r.get("swing_lift_fraction_each", [0] * 4) for r in motion], axis=0)
            rolling = float(np.mean([r.get("contact_wheel_speed_mean", float("inf")) for r in motion]))
            if contact < GATE_THRESHOLDS["gait_contact_match"]:
                failed.append("gait_contact_match")
            if float(np.min(lift)) < GATE_THRESHOLDS["swing_lift_fraction"]:
                failed.append("swing_lift_fraction")
            if rolling > GATE_THRESHOLDS["contact_wheel_speed_mean"]:
                failed.append("contact_wheel_speed_mean")
        results.append(
            dict(
                name=key[0],
                command=key[1],
                terrain=key[2],
                angle=key[3],
                amplitude=key[4],
                survival_fraction=survival,
                tracking_fraction=tracking,
                quiet_fraction=quiet,
                motion_quiet_fraction=motion_quiet,
                passed=not failed,
                failed=failed,
            )
        )
    return dict(
        schema=GATE_SCHEMA,
        status="completed",
        checkpoint_sha256=checkpoint_sha256,
        learning_role=learning_role,
        walking=walking,
        randomized=randomized,
        conditions=("randomized dynamics" if randomized else "nominal dynamics")
        + "; no observation noise/push; 3+ repeats per case",
        thresholds=dict(GATE_THRESHOLDS),
        passed=all(r["passed"] for r in results),
        cases=results,
    )


def validate_gate_report(report, walking, learning_role, revision=8):
    if revision in (15, 16):
        return validate_quality_gate(report, walking, learning_role, revision=revision)
    if revision in (9, 10, 101, 11, 12, 13, 14):
        return validate_capability_gate(report, walking, learning_role, revision)
    if revision != 8:
        raise ValueError("지원하지 않는 Stage1 gate 버전입니다.")
    required = {(c["name"], tuple(c["command"]), c["terrain"], c["angle"], c["amplitude"]) for c in gate_cases(walking)}
    cases = report.get("cases", [])
    actual = {(c["name"], tuple(c["command"]), c["terrain"], c["angle"], c["amplitude"]) for c in cases}
    if (
        report.get("schema") != GATE_SCHEMA
        or report.get("status") != "completed"
        or report.get("walking") != walking
        or report.get("learning_role") != learning_role
        or report.get("thresholds") != GATE_THRESHOLDS
        or actual != required
        or len(cases) != len(required)
    ):
        raise ValueError("v8 완료 평가의 역할·조건·기준이 현재 계약과 다릅니다.")
    if report.get("passed") is not True or any(c.get("passed") is not True or c.get("failed") for c in cases):
        raise ValueError("v8 완료 평가에 실패한 조건이 있습니다.")


CAPABILITY_GATE_SCHEMA = "s10_stage1_v9_gate_1"
CAPABILITY_GATE_THRESHOLDS = GATE_THRESHOLDS | {"support_fraction": 0.80, "terrain_exposure_fraction": 0.50}


def capability_gate_schema(revision):
    return {
        9: CAPABILITY_GATE_SCHEMA,
        10: "s10_stage1_v10_gate_2",
        101: "s10_stage1_v10_1_gate_1",
        11: "s10_stage1_v11_gate_1",
        12: "s10_stage1_v12_gate_1",
        13: "s10_stage1_v13_gate_1",
        14: "s10_stage1_v14_gate_1",
        15: "s10_stage1_v15_axis_phase_gate_1",
        16: "s10_stage1_v16_axis_phase_gate_1",
    }.get(revision)


def assess_capability_gate(summary, checkpoint_sha256, walking, learning_role, randomized=False, *, revision=9):
    """평지·요철의 정지 정확도와 경사의 안정 지지·제한된 드리프트를 평가합니다."""
    # 조건표·반복·생존·보행 검증은 기존 구현을 재사용합니다.
    if revision not in (9, 10, 101, 11, 12, 13, 14):
        raise ValueError("지원하지 않는 안정 지지 gate 버전입니다.")
    result = assess_gate(summary, checkpoint_sha256, walking, learning_role, randomized)
    for row in result["cases"]:
        key = (row["name"], tuple(row["command"]), row["terrain"], row["angle"], row["amplitude"])
        samples = [
            r for r in summary if (r["name"], tuple(r["command"]), r["terrain"], r["angle"], r["amplitude"]) == key
        ]
        support = float(np.mean([r["braking"].get("support_fraction", 0.0) for r in samples]))
        row["support_fraction"] = support
        if revision in (10, 101, 11, 12, 13, 14) and row["name"] == "stop" and row["terrain"] != "slope":
            motion_support = float(np.mean([r["motion"].get("support_fraction", 0.0) for r in samples]))
            row["motion_support_fraction"] = motion_support
            if motion_support < CAPABILITY_GATE_THRESHOLDS["support_fraction"]:
                row["failed"].append("motion_support_fraction")
        if row["terrain"] == "slope":
            row["failed"] = [name for name in row["failed"] if name not in ("quiet_fraction", "motion_quiet_fraction")]
            if row["name"] == "stop":
                row["failed"] = [name for name in row["failed"] if name != "tracking_fraction"]
                motion_support = float(np.mean([r["motion"].get("support_fraction", 0.0) for r in samples]))
                if motion_support < CAPABILITY_GATE_THRESHOLDS["support_fraction"]:
                    row["failed"].append("motion_support_fraction")
            exposure = float(np.mean([r["motion"].get("terrain_exposure_fraction", 0.0) for r in samples]))
            row["terrain_exposure_fraction"] = exposure
            if exposure < CAPABILITY_GATE_THRESHOLDS["terrain_exposure_fraction"]:
                row["failed"].append("terrain_exposure_fraction")
            if row["name"] == "stop":
                stop_exposure = float(np.mean([r["braking"].get("terrain_exposure_fraction", 0.0) for r in samples]))
                if stop_exposure < CAPABILITY_GATE_THRESHOLDS["terrain_exposure_fraction"]:
                    row["failed"].append("stop_terrain_exposure_fraction")
        if support < CAPABILITY_GATE_THRESHOLDS["support_fraction"]:
            row["failed"].append("support_fraction")
        row["passed"] = not row["failed"]
    result.update(
        schema=capability_gate_schema(revision),
        revision=revision,
        thresholds=dict(CAPABILITY_GATE_THRESHOLDS),
        passed=all(row["passed"] for row in result["cases"]),
        conditions=("randomized dynamics" if randomized else "nominal dynamics")
        + "; pyramid slope starts; flat/rough strict stop; slope four-contact support, "
        "tilt<=25deg, leg speed<=1rad/s, linear<=0.15m/s, yaw<=0.10rad/s; no noise/push",
    )
    if revision in (10, 101, 11, 12, 13, 14):
        result["conditions"] = (
            ("randomized dynamics" if randomized else "nominal dynamics")
            + "; adaptive_stop_1: terrain-adaptive posture/tilt/height/leg speed, "
            "four contacts and valid height rays; strict flat/rough motion, limited slope drift; "
            "support_ratio_p95 order: linear,yaw,wheel,leg_speed,posture,tilt,height; no noise/push"
        )
    return result


def validate_capability_gate(report, walking, learning_role, revision=9):
    required = {(c["name"], tuple(c["command"]), c["terrain"], c["angle"], c["amplitude"]) for c in gate_cases(walking)}
    cases = report.get("cases", [])
    actual = {(c["name"], tuple(c["command"]), c["terrain"], c["angle"], c["amplitude"]) for c in cases}
    if (
        report.get("schema") != capability_gate_schema(revision)
        or report.get("revision") != revision
        or report.get("status") != "completed"
        or report.get("walking") != walking
        or report.get("learning_role") != learning_role
        or report.get("thresholds") != CAPABILITY_GATE_THRESHOLDS
        or actual != required
        or len(cases) != len(required)
    ):
        raise ValueError(f"v{revision} 완료 평가의 역할·조건·기준이 현재 계약과 다릅니다.")
    if report.get("passed") is not True or any(c.get("passed") is not True or c.get("failed") for c in cases):
        raise ValueError(f"v{revision} 완료 평가에 실패한 조건이 있습니다.")


QUALITY_GATE_THRESHOLDS = CAPABILITY_GATE_THRESHOLDS | {
    "stance_contact_rate": 0.80,
    "swing_contact_free_rate": 0.60,
    "swing_clearance_rmse_m": 0.04,
}


def quality_gate_cases(walking, repeats=3):
    cases = gate_cases(walking, repeats)
    if walking:
        # v15의 최종 전후진 목표 1m/s도 완료 표에 포함합니다. yaw 범위는 유지합니다.
        for case in cases:
            command = list(case["command"])
            if abs(command[0]) == 0.8:
                command[0] = float(np.sign(command[0]))
            case["command"] = tuple(command)
    return cases


def assess_quality_gate(summary, checkpoint_sha256, walking, learning_role, randomized=False, *, revision=15):
    if revision not in (15, 16):
        raise ValueError("축별/위상별 완료 gate는 v15 전용입니다.")
    required = {
        (c["name"], tuple(c["command"]), c["terrain"], c["angle"], c["amplitude"]) for c in quality_gate_cases(walking)
    }
    grouped = defaultdict(list)
    for row in summary:
        grouped[(row["name"], tuple(row["command"]), row["terrain"], row["angle"], row["amplitude"])].append(row)
    if set(grouped) != required:
        raise ValueError("v15 완료 표의 명령/지형 조건이 누락되었거나 변경되었습니다.")
    results = []
    for key, rows in grouped.items():
        if len(rows) < 3 or len({r["repeat"] for r in rows}) != len(rows):
            raise ValueError("각 조건에 중복 없는 최소 3회 반복이 필요합니다.")
        failed, scores = [], {}
        checks = {
            "survival_fraction": np.mean([r["first_reset_s"] is None for r in rows]),
            "support_fraction": np.mean([r["braking"].get("support_fraction", 0) for r in rows]),
        }
        if key[0] != "stop":
            checks["tracking_fraction"] = np.mean([r["motion"]["tracking_fraction"] for r in rows])
        if key[2] != "slope":
            checks["quiet_fraction"] = np.mean([r["braking"]["quiet_fraction"] for r in rows])
        if key[0] == "stop":
            checks["motion_support_fraction"] = np.mean([r["motion"].get("support_fraction", 0) for r in rows])
            if key[2] != "slope":
                checks["motion_quiet_fraction"] = np.mean([r["motion"]["quiet_fraction"] for r in rows])
        if key[2] == "slope":
            checks["terrain_exposure_fraction"] = np.mean(
                [r["motion"].get("terrain_exposure_fraction", 0) for r in rows]
            )
        for name, value in checks.items():
            threshold = QUALITY_GATE_THRESHOLDS.get(name.replace("motion_", ""), 1)
            scores[name] = float(value)
            if not np.isfinite(value) or value < threshold:
                failed.append(name)
        if walking and key[0] != "stop":
            for field, threshold_name, maximum in (
                ("stance_contact_rate_each", "stance_contact_rate", False),
                ("swing_contact_free_rate_each", "swing_contact_free_rate", False),
                ("swing_clearance_rmse_each_m", "swing_clearance_rmse_m", True),
            ):
                values = [r["motion"].get("gait_quality", {}).get(field, [None] * 4) for r in rows]
                if any(len(v) != 4 or any(x is None or not np.isfinite(x) for x in v) for v in values):
                    failed.append(field)
                    continue
                mean = np.mean(values, axis=0)
                scores[field] = mean.tolist()
                if (
                    mean.max() > QUALITY_GATE_THRESHOLDS[threshold_name]
                    if maximum
                    else mean.min() < QUALITY_GATE_THRESHOLDS[threshold_name]
                ):
                    failed.append(field)
            rolling = np.mean([r["motion"].get("contact_wheel_speed_mean", float("inf")) for r in rows])
            if not np.isfinite(rolling) or rolling > QUALITY_GATE_THRESHOLDS["contact_wheel_speed_mean"]:
                failed.append("contact_wheel_speed_mean")
        results.append(
            dict(
                name=key[0],
                command=key[1],
                terrain=key[2],
                angle=key[3],
                amplitude=key[4],
                passed=not failed,
                failed=failed,
                **scores,
            )
        )
    return dict(
        schema=capability_gate_schema(revision),
        revision=revision,
        status="completed",
        walking=walking,
        learning_role=learning_role,
        checkpoint_sha256=checkpoint_sha256,
        randomized=randomized,
        conditions="axis-wise strict tracking; phase-normalized gait; adaptive slope support; 3+ repeats",
        thresholds=dict(QUALITY_GATE_THRESHOLDS),
        passed=all(c["passed"] for c in results),
        cases=results,
    )


def validate_quality_gate(report, walking, learning_role, revision=15):
    required = {
        (c["name"], tuple(c["command"]), c["terrain"], c["angle"], c["amplitude"]) for c in quality_gate_cases(walking)
    }
    rows = report.get("cases", [])
    actual = {(r["name"], tuple(r["command"]), r["terrain"], r["angle"], r["amplitude"]) for r in rows}
    if (
        report.get("schema") != capability_gate_schema(revision)
        or report.get("revision") != revision
        or report.get("status") != "completed"
        or report.get("walking") != walking
        or report.get("learning_role") != learning_role
        or report.get("thresholds") != QUALITY_GATE_THRESHOLDS
        or actual != required
        or len(rows) != len(required)
    ):
        raise ValueError("v15 완료 평가의 역할·조건·기준이 현재 계약과 다릅니다.")
    if report.get("passed") is not True or any(r.get("passed") is not True or r.get("failed") for r in rows):
        raise ValueError("v15 완료 평가에 실패한 조건이 있습니다.")
