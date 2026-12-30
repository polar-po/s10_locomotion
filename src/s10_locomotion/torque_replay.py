"""Check recorded 5 ms reversals and optionally replay a measured-base, unloaded S10 leg.

This is a conditional rigid-body approximation. It never starts Isaac Lab or loads a policy.
See docs/torque_replay.md for selection effects and assumptions.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .assets.paths import URDF_PATH

LEGS = ("fl", "fr", "hl", "hr")
JOINTS = tuple(f"{leg}_{joint}" for leg in LEGS for joint in ("hipx", "hipy", "knee"))
DT = 0.005
STEPS = 8
# (force evaluations per 5 ms, PD evaluations per 5 ms). Zero uses recorded torque.
ARMS = {
    "recorded_torque": (2, 0),
    "pd200_physics400": (2, 1),
    "hold_target": (2, 1),
    "pd200_physics200": (1, 1),
    "pd200_physics800": (4, 1),
    "pd200_physics1600": (8, 1),
    "pd400_physics800": (4, 2),
    "pd800_physics800": (4, 4),
    "pd400_physics400": (2, 2),
    "sat400_only": (2, 2),
    "d400_only": (2, 2),
    "p400_only": (2, 2),
    "p400_d200_physics400": (2, 2),
    "p200_d400_physics400": (2, 2),
}


def motor(q, v, target, kp, kd, bias, strength, t_n_vel, *, damping_velocity=None):
    """PDActuator._compute_pd with already delayed targets and zero desired leg velocity."""
    request = kp * (target - (q + bias)) - kd * (v if damping_velocity is None else damping_velocity)
    sat = 50.0 / (1.0 - t_n_vel)
    high = np.clip(sat * (1 - v / 25.76), 0, 50)
    low = np.clip(sat * (-1 - v / 25.76), -50, 0)
    return strength * np.clip(request, low, high)


def flips(tau, threshold):
    strong = abs(tau) > threshold
    return strong[1:] & strong[:-1] & (tau[1:] * tau[:-1] < 0)


def read_window(folder, row, joint):
    with np.load(folder / "bursts" / row["file"], allow_pickle=False) as archive:
        if int(archive["axis"]) != joint or int(archive["env_id"][0]) != int(row["env"]):
            raise ValueError(f"Index does not match {row['file']}")
        offsets = archive["offset_ms"]
        if np.count_nonzero(offsets == 0) != 1 or not np.all(np.diff(offsets) == 5):
            raise ValueError("Expected continuous 5 ms records")
        start = int(np.flatnonzero(offsets == 0)[0]) - 1
        count = int(row["run_ticks"])
        end = start + max(STEPS + 1, count + 2)
        if start < 0 or end > len(offsets) or count < 1:
            raise ValueError("Missing pre-onset or post-run sample")
        keys = [
            "valid",
            "force_valid",
            "force_w",
            "leg_q",
            "leg_qd",
            "leg_target",
            "leg_torque_applied",
            "kp",
            "kd",
            "bias",
            "strength",
            "t_n_vel",
            "wheel_q",
            "wheel_qd",
            "wheel_torque_applied",
            "root_quat_w",
            "root_lin_vel_b",
            "root_ang_vel_b",
            "episode",
        ]
        w = {key: archive[key][start:end, 0].astype(float) for key in keys}
    if not np.all(w["valid"]) or not np.all(w["episode"] == int(row["episode"])):
        raise ValueError("Invalid sample or episode boundary")
    if any(not np.isfinite(x).all() for x in w.values()):
        raise ValueError("Nonfinite input")
    return w


def observed(w, joint, count, threshold):
    """Pairs use k-1, k. Work uses torque at k and motion over k to k+1."""
    tau = w["leg_torque_applied"][:, joint]
    idx = np.arange(1, count + 1)
    if not np.all(flips(tau, threshold)[:count]):
        raise ValueError("Run length inconsistent with torque samples")
    v = w["leg_qd"][:, joint]
    q = w["leg_q"][:, joint]
    checked = motor(*(w[key] for key in ["leg_q", "leg_qd", "leg_target", "kp", "kd", "bias", "strength", "t_n_vel"]))
    residual = float(np.max(abs(checked - w["leg_torque_applied"])))
    if residual > 5e-4:
        raise ValueError(f"Recorded motor differs from reconstructed PD by {residual:.5g} Nm")
    return {
        "pairs": count,
        "fixed_target": int(np.sum(abs(np.diff(w["leg_target"][:, joint])[:count]) <= 1e-5)),
        "velocity_crossed": int(np.sum(v[idx] * v[idx - 1] < 0)),
        "opposes_initial_velocity": int(np.sum(tau[idx] * v[idx] < 0)),
        "positive_interval_work": int(np.sum(tau[idx] * (q[idx + 1] - q[idx]) > 0)),
        "pd_max_error_nm": residual,
    }


def load_model(pin, dyn, env):
    model = pin.buildModelFromUrdf(str(URDF_PATH), pin.JointModelFreeFlyer())
    names = [f"{leg}_{name}" for leg in LEGS for name in ("hipx", "hipy", "knee", "wheel")]
    if (
        list(dyn["body_names"]) != ["base_link", *names]
        or list(dyn["joint_names"]) != [f"{name}_joint" for name in names]
        or list(model.names)[2:] != list(dyn["joint_names"])
        or (model.nq, model.nv) != (27, 22)
    ):
        raise ValueError("Unexpected S10 joint or body layout")
    apply_parameters(pin, model, dyn, env)
    return model


def apply_parameters(pin, model, dyn, env):
    for i, mass in enumerate(dyn["body_mass"][env]):
        com = dyn["body_com_pos_b"][env, i].astype(float)
        inertia = dyn["body_inertia_raw"][env, i].astype(float)
        model.inertias[i + 1] = pin.Inertia(float(mass), com, (inertia + inertia.T) / 2)
    model.armature = np.r_[np.zeros(6), dyn["joint_armature"][env]]


def dofs(leg):
    return slice(6 + 4 * leg, 10 + 4 * leg)


def put_leg(q, leg, angles):
    i = 7 + 5 * leg
    q[i : i + 3] = angles[:3]
    q[i + 3 : i + 5] = np.cos(angles[3]), np.sin(angles[3])


def mirrored_sweep(pin, model, leg, angles, degrees=(-10, -20, -30, -45, -60, -90)):
    """Compare both sides within a single environment at the same mirrored pose."""
    q = pin.neutral(model)
    data = model.createData()
    rows = []
    for deg in degrees:
        row = {"knee_deg": deg}
        for side in (leg & ~1, leg | 1):
            pose = angles.copy()
            pose[2] = np.deg2rad(deg)
            if side != leg:
                pose[0] *= -1
            put_leg(q, side, pose)
            ids = dofs(side)
            block = pin.crba(model, data, q)[ids, ids]
            inv = np.linalg.inv(block)
            row[LEGS[side]] = {
                "free_kg_m2": float(1 / inv[2, 2]),
                "locked_kg_m2": float(block[2, 2]),
                "hipy_to_knee_per_kg_m2": float(inv[2, 1]),
            }
        rows.append(row)
    return rows


def inertia_reference(pin, dyn, leg):
    """Same -20 degree bend for all environments, independent of burst selection."""
    model = pin.buildModelFromUrdf(str(URDF_PATH), pin.JointModelFreeFlyer())
    model.armature = np.r_[np.zeros(6), np.median(dyn["joint_armature"], axis=0)]
    pose = np.zeros(4)
    sides = [LEGS[leg & ~1], LEGS[leg | 1]]
    nominal = mirrored_sweep(pin, model, leg, pose, (-20,))[0]
    n = len(dyn["body_mass"])
    samples = np.zeros((n, 2))
    for env in range(n):
        apply_parameters(pin, model, dyn, env)
        row = mirrored_sweep(pin, model, leg, pose, (-20,))[0]
        samples[env] = [row[side]["free_kg_m2"] for side in sides]
    return {
        "envs": n,
        "nominal": {s: nominal[s]["free_kg_m2"] for s in sides},
        "median": dict(zip(sides, np.median(samples, axis=0).tolist(), strict=True)),
    }


def unloaded(w, leg):
    # Row k+1 reports wheel contact after interval k. Low force does not rule out other contacts.
    force = w["force_w"][1 : STEPS + 1, 3 * leg : 3 * leg + 3]
    return bool(np.all(w["force_valid"][1 : STEPS + 1]) and np.all(np.linalg.norm(force, axis=1) < 3.0))


def simulate(pin, model, w, joint, arm, threshold):
    """Prescribe measured base twist and its finite difference, solve only the selected limb."""
    n, feedback = ARMS[arm]
    leg, axis = divmod(joint, 3)
    limb = slice(leg * 3, leg * 3 + 3)
    ids = dofs(leg)
    q = pin.neutral(model)
    v, a = np.zeros((2, model.nv))
    data = model.createData()
    omega = w["root_ang_vel_b"]
    base = np.c_[w["root_lin_vel_b"] - np.cross(omega, model.inertias[1].lever), omega]
    x = np.r_[w["leg_q"][0, limb], w["wheel_q"][0, leg]]
    u = np.r_[w["leg_qd"][0, limb], w["wheel_qd"][0, leg]]
    torque, speeds = [], []
    for k in range(STEPS):
        tau = np.r_[w["leg_torque_applied"][k, limb], w["wheel_torque_applied"][k, leg]]
        target = w["leg_target"][0 if arm == "hold_target" else k, limb]
        a[:6] = (base[k + 1] - base[k]) / DT
        r0, r1 = w["root_quat_w"][k : k + 2]
        if r0 @ r1 < 0:
            r1 = -r1
        x0, u0 = x[:3].copy(), u[:3].copy()
        for i in range(n):
            if feedback and i % (n // feedback) == 0:
                # Separate speed used by D from speed used by the torque-speed envelope.
                measured_q = x0 if arm in ("p200_d400_physics400", "d400_only", "sat400_only") else x[:3]
                measured_v = u0 if arm in ("p400_d200_physics400", "p400_only", "sat400_only") else u[:3]
                limit_v = u0 if arm in ("p400_only", "d400_only") else u[:3]
                tau[:3] = motor(
                    measured_q,
                    limit_v,
                    target,
                    w["kp"][k, limb],
                    w["kd"][k, limb],
                    w["bias"][k, limb],
                    w["strength"][k, limb],
                    w["t_n_vel"][k],
                    damping_velocity=measured_v,
                )
            torque.append(float(tau[axis]))
            t = i / n
            r = (1 - t) * r0 + t * r1
            q[3:7] = r / np.linalg.norm(r)
            put_leg(q, leg, x)
            v[:6] = base[k] + t * (base[k + 1] - base[k])
            v[ids] = u
            mass = pin.crba(model, data, q)[ids, ids].copy()
            bias = pin.rnea(model, data, q, v, a)[ids]
            u += (DT / n) * np.linalg.solve(mass, tau - bias)
            x += (DT / n) * u
        speeds.append(float(u[axis]))
    return {
        "flips_200hz": int(flips(np.asarray(torque[::n]), threshold).sum()),
        "flips_native": int(flips(np.asarray(torque), threshold).sum()),
        "peak_torque_nm": float(np.max(np.abs(torque))),
        "end_velocity_rad_s": speeds,
        "velocity_rmse_rad_s": float(np.sqrt(np.mean((speeds - w["leg_qd"][1 : STEPS + 1, joint]) ** 2))),
        "torque_nm": torque,
    }


def analyze(folder, joint_name, replay):
    meta = json.loads((folder / "metadata.json").read_text())
    if meta["physics_dt_s"] != DT or tuple(meta["leg_order"]) != JOINTS or tuple(meta["wheels"]) != LEGS:
        raise ValueError("Expected 200 Hz S10 torque burst data")
    joint = JOINTS.index(joint_name)
    leg = joint // 3
    threshold = float(meta["threshold_nm"])
    if replay:
        import pinocchio as pin

        with np.load(folder / "dynamics.npz", allow_pickle=False) as data:
            dyn = dict(data)
    cases = []
    with (folder / "bursts.csv").open() as f:
        rows = [row for row in csv.DictReader(f) if row["joint"] == joint_name and row["complete"] == "True"]
    for row in rows:
        w = read_window(folder, row, joint)
        case = {
            "file": row["file"],
            "env": int(row["env"]),
            "tick": int(row["tick"]),
            "observed": observed(w, joint, int(row["run_ticks"]), threshold),
            "wheel_force_below_3n": unloaded(w, leg),
        }
        if replay:
            model = load_model(pin, dyn, case["env"])
            angles = np.r_[w["leg_q"][0, 3 * leg : 3 * leg + 3], w["wheel_q"][0, leg]]
            case["inertia"] = mirrored_sweep(pin, model, leg, angles)
            if case["wheel_force_below_3n"]:
                case["observed_40ms_flips"] = int(flips(w["leg_torque_applied"][:STEPS, joint], threshold).sum())
                case["replay"] = {arm: simulate(pin, model, w, joint, arm, threshold) for arm in ARMS}
        cases.append(case)
    if not cases:
        raise ValueError(f"No complete saved bursts for {joint_name}")
    result = {"source": str(folder), "joint": joint_name, "threshold_nm": threshold, "cases": cases}
    if replay:
        result["reference_kg_m2_minus20"] = inertia_reference(pin, dyn, leg)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--joint", choices=JOINTS, default="hl_knee")
    parser.add_argument("--replay", action="store_true", help="Conditional unloaded leg replay and inertia sweep")
    parser.add_argument("--output", type=Path, help="Optional JSON, must not exist")
    args = parser.parse_args()
    result = analyze(args.source, args.joint, args.replay)
    cases = result["cases"]
    print(f"{args.joint} 저장된 연속 반전 {len(cases)}건, 양쪽 토크 절댓값 > {result['threshold_nm']:g} Nm")
    print(f"서로 다른 환경 {len({c['env'] for c in cases})}개")
    for key in cases[0]["observed"]:
        reduce = max if key == "pd_max_error_nm" else sum
        print(f"{key} {reduce(c['observed'][key] for c in cases):.6g}")
    if args.replay:
        kept = [c for c in cases if "replay" in c]
        print(f"조건부 근사 40 ms, 바퀴 힘 < 3 N {len(kept)}/{len(cases)}건. 접촉 및 전신 응답 제외")
        if kept:
            print(f"동일 구간 실측 반전 {sum(c['observed_40ms_flips'] for c in kept)}회")
            print("조건 200Hz반전합 내부반전합 속도RMSE중앙값/최댓값(rad/s) 최대토크(Nm)")
            for arm in ARMS:
                rows = [c["replay"][arm] for c in kept]
                errors = [r["velocity_rmse_rad_s"] for r in rows]
                print(
                    arm,
                    sum(r["flips_200hz"] for r in rows),
                    sum(r["flips_native"] for r in rows),
                    f"{np.median(errors):.3f}/{max(errors):.3f}",
                    f"{max(r['peak_torque_nm'] for r in rows):.3f}",
                )
        print("무릎각(°) 좌우 유효관성 중앙값(kg m²), 몸통 고정")
        for group in zip(*(c["inertia"] for c in cases), strict=True):
            print(
                group[0]["knee_deg"],
                *(
                    f"{leg} {np.median([r[leg]['free_kg_m2'] for r in group]):.7f}"
                    for leg in group[0]
                    if leg != "knee_deg"
                ),
            )
        ref = result["reference_kg_m2_minus20"]
        print(f"−20° 공칭 URDF와 armature 중앙값 {ref['nominal']}")
        print(f"−20° 전체 {ref['envs']}개 환경 중앙값 {ref['median']}")
    if args.output:
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        with args.output.open("x") as f:
            f.write(payload + "\n")
