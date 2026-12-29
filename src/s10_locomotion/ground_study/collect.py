"""Explicitly invoked V23 data collection. Each process owns one Isaac Lab scene."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .geometry import MODES, SIZE, cases_for, contact_targets, heights

DEFAULT_CHECKPOINT = "logs/rsl_rl/s10_stage1_drive_v23/2026-12-23_02-09-41_robust_hold_scratch/model_4999.pt"


def split_name(index, batches):
    return "probe" if index < 0 else "test" if index == batches - 1 else "val" if index == batches - 2 else "train"


def atomic_text(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    temp.replace(path)


def run_collection(args):
    import fcntl

    from ..validation.training_guard import active_training

    if not 3 <= args.batches <= 100 or args.seed < 0:
        raise ValueError("Choose 3..100 batches and a nonnegative seed")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    plan = dict(
        version=1,
        seed=args.seed,
        batches=args.batches,
        task=args.task,
        checkpoint=str(checkpoint),
        sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        dt=0.02,
    )
    with (root / ".collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "plan.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != plan:
                raise ValueError("Existing collection has a different configuration. Choose a new output folder.")
        else:
            if any(p != root / ".collector.lock" for p in root.iterdir()):
                raise FileExistsError("Choose an empty output folder")
            atomic_text(manifest, json.dumps(plan, indent=2))
        summaries = []
        for index in range(-1, 0 if args.probe_only else args.batches):
            tag = "probe" if index < 0 else f"batch_{index:03d}"
            directory = root / tag
            directory.mkdir(exist_ok=True)
            summary = directory / "summary.json"
            if not summary.exists():
                if active_training():
                    raise RuntimeError("주행 학습이 실행 중입니다. 학습 종료 후 같은 명령으로 수집을 재개하세요.")
                if shutil.disk_usage(root).free < 3 * 1024**3:
                    raise OSError("데이터 수집 공간 부족 (여유 3 GiB 미만)")
                command = [
                    sys.executable,
                    "-u",
                    str(Path(sys.argv[0]).resolve()),
                    "_worker",
                    "--task",
                    args.task,
                    "--checkpoint",
                    str(checkpoint),
                    "--seed",
                    str(args.seed),
                    "--index",
                    str(index),
                    "--output",
                    str(directory),
                    "--viz",
                    "none",
                ]
                log = directory / "worker.log"
                print(f"{tag} 시작  {log}", flush=True)
                with log.open("a") as stream:
                    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
                if result.returncode:
                    print("\n".join(log.read_text(errors="replace").splitlines()[-32:]), file=sys.stderr)
                    raise RuntimeError(f"{tag} failed. Inspect {log}. Rerun the same command to resume.")
            info = json.loads(summary.read_text())
            if not (directory / "episodes.npz").is_file() or not info["passed"]:
                raise RuntimeError(f"Invalid batch {directory}")
            info.update(folder=tag, split=split_name(index, args.batches))
            summaries.append(info)
            print(
                f"{tag}  {info['frames']} frames  유효 법선 {info['valid_normals']}/{info['contacts']}  "
                f"중앙 법선 차이 {info['median_deg']:.3f}°  {info['modes']}",
                flush=True,
            )
        if not args.probe_only:
            seeds = [c["sample_seed"] for batch in summaries for c in batch["cases"]]
            if len(seeds) != len(set(seeds)):
                raise ValueError("Repeated scenario seed")
            atomic_text(root / "ready.json", json.dumps(dict(plan=plan, records=summaries), indent=2))
            print(f"수집 완료  {root / 'ready.json'}")


def wheel_lookup(model, robot, wheel_ids, n):
    """Map rigid shapes to wheel slots via global body indices, not a clone stride."""
    body_ids = model.shape_body.numpy()
    view = robot._root_view
    shape_body = view.get_attribute("shape_body", model).numpy().reshape(n, -1)
    slot = np.full(len(model.body_label), -1, dtype=int)
    for leg, body in enumerate(robot.map_body_ids_to_backend(wheel_ids)):
        shapes = list(view.body_shapes[int(body)])
        if not shapes:
            raise ValueError("Wheel collision shape missing")
        columns = shape_body[:, shapes]
        if (columns < 0).any() or not (columns == columns[:, :1]).all():
            raise ValueError("Invalid per-wheel body map")
        slot[columns[:, 0]] = np.arange(n) * 4 + leg
    if (slot >= 0).sum() != 4 * n:
        raise ValueError("Expected four distinct wheel bodies per world")
    return np.where(body_ids < 0, -2, slot[body_ids])


def read_contacts(contacts, lookup, origins, grids, *, tile_ids=None, stair_tiles=None):
    from warp import to_torch

    k = int(contacts.rigid_contact_count.numpy()[0])
    if not 0 <= k <= contacts.rigid_contact_max or contacts.force is None:
        raise RuntimeError("Newton contact capacity or force channel unavailable")

    def read(x):
        return to_torch(x)[:k].cpu().numpy()

    s0, s1 = read(contacts.rigid_contact_shape0), read(contacts.rigid_contact_shape1)
    if any(((s < 0) | (s >= len(lookup))).any() for s in (s0, s1)):
        raise ValueError("Unknown rigid shape in Newton contact buffer")
    a, b = lookup[s0], lookup[s1]
    wheel_first = (a >= 0) & (b == -2)
    selected = wheel_first | ((a == -2) & (b >= 0))
    wheel = np.where(wheel_first, a, b)[selected]
    # Static terrain has no body transform. Newton normal is shape0 to shape1,
    # while the spatial wrench refers to shape0. Keep force acting on the wheel.
    first = wheel_first[selected, None]
    normal = read(contacts.rigid_contact_normal)[selected] * np.where(first, -1, 1)
    force = read(contacts.force)[selected, :3] * np.where(first, 1, -1)
    point = np.where(
        first, read(contacts.rigid_contact_point1)[selected], read(contacts.rigid_contact_point0)[selected]
    )
    return contact_targets(
        grids, wheel, point - origins[wheel // 4], normal, force, tile_ids=tile_ids, stair_tiles=stair_tiles
    )


def check_batch(arrays, cases, probe):
    valid = arrays["valid"]
    contact = arrays["contact"] & valid[..., None]
    usable = arrays["label_ok"] & valid[..., None]
    rates = usable.sum() / max(int(contact.sum()), 1)
    agreement = (arrays["contact"] == (arrays["load"] > 3))[valid].mean()
    med = float(np.median(arrays["mesh_check"][..., 0][contact])) if contact.any() else 180.0
    counts = {name: int((valid & (arrays["mode"] == i)).sum()) for i, name in enumerate(MODES)}
    checks = []
    for i, case in enumerate(cases):
        ok = usable[:, i]
        checks.append(dict(terrain=case["terrain"], count=int(ok.sum()), per_wheel=ok.sum(0).tolist()))
        if probe and case["terrain"] in ("flat", "grade", "cross", "v", "ridge", "patch", "step"):
            if (ok.sum(0) < 5).any():
                raise RuntimeError(f"Insufficient probe labels {checks[-1]}")
            normals = arrays["normal_w"][:, i]
            if case["terrain"] in ("flat", "grade", "cross"):
                slope = [np.tan(np.deg2rad(case["surface"].get(f"slope_{axis}_deg", 0))) for axis in "xy"]
                expected = np.array([-slope[0], -slope[1], 1.0])
                expected /= np.linalg.norm(expected)
                if np.min(normals[ok] @ expected) < np.cos(np.deg2rad(1.0)):
                    raise RuntimeError(f"Planar normal sign or magnitude mismatch: {case['terrain']}")
            ny = normals[:, :, 1][ok]
            if case["terrain"] in ("v", "ridge") and not (ny.min() < -0.1 and ny.max() > 0.1):
                raise RuntimeError("Opposing V normals not detected")
            if case["terrain"] == "patch" and not (normals[:, :, 0][ok] < -0.1).any():
                raise RuntimeError("Single-wheel ramp not detected")
    if not contact.any() or rates < 0.60 or med > 4 or agreement < 0.90 or (valid.sum(0) < 20).any():
        raise RuntimeError(f"Inspect label alignment {rates=:.3f} {med=:.3f} {agreement=:.3f} {checks}")
    return dict(
        passed=True,
        frames=int(valid.sum()),
        valid_normals=int(usable.sum()),
        contacts=int(contact.sum()),
        median_deg=med,
        sensor_agreement=float(agreement),
        modes=counts,
        checks=checks,
        cases=cases,
    )


def worker(args):
    from ..stop_recovery_evaluation import configure_evaluation, prepare
    from ..validation.training_guard import active_training

    if active_training():
        raise RuntimeError("Finish PPO before starting a simulator worker")
    cfg, agent = prepare(args)
    import gymnasium as gym
    import torch

    from isaaclab.app import launch_simulation
    from isaaclab.utils.math import matrix_from_quat

    from isaaclab_rl.entrypoints.common import close_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from ..sensor_evaluation import nominal_actuators
    from ..sensor_measurements import tensor, wheel_contact_forces
    from ..training import create_playback_runner
    from .geometry import terrain_mesh

    probe = args.index < 0
    cases = cases_for(args.seed, max(0, args.index), probe)
    n = len(cases)
    configure_evaluation(cfg, cases, args.seed + args.index + 1)
    gen = cfg.scene.terrain.terrain_generator
    gen.size = SIZE
    for tile in gen.sub_terrains.values():
        tile.function = terrain_mesh
        tile.convert_to_heightfield = False
        tile.size = SIZE
    cfg.observations.policy.enable_corruption = bool(not probe and args.index % 2)
    cfg.validate()
    grids = np.stack([heights(c["surface"], c["sample_seed"]) for c in cases])
    rows = []
    with launch_simulation(cfg, args):
        env = gym.make(args.task, cfg=cfg)
        try:
            base = env.unwrapped
            if not np.isclose(base.step_dt, 0.02):
                raise ValueError("Expected 50 Hz")
            if base.scene.terrain.terrain_types.tolist() != list(range(n)):
                raise RuntimeError("Terrain columns mismatch")
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
            runner = create_playback_runner(wrapped, agent)
            runner.load(str(args.checkpoint), map_location=wrapped.device)
            policy = runner.get_inference_policy(device=wrapped.device)
            nominal_actuators(base)
            term = base.command_manager.get_term("base_velocity")
            robot = term.robot
            d = robot.data
            manager = base.sim.physics_manager
            lookup = wheel_lookup(manager.get_model(), robot, term.wheel_ids, n)
            origins = base.scene.env_origins.cpu().numpy().copy()
            alive = np.ones(n, bool)
            obs = wrapped.get_observations()
            with torch.inference_mode():
                for step in range(round(cases[0]["duration_s"] / base.step_dt)):
                    action = policy(obs)
                    if step == round(5 / base.step_dt):
                        for i, c in enumerate(cases):
                            if c["profile"] in ("push", "brake_push") and alive[i]:
                                v = tensor(d.root_vel_w)[i : i + 1].clone()
                                v[:, 1 if c["profile"] == "push" else 3] += 0.55 if c["profile"] == "push" else 1.25
                                robot.write_root_velocity_to_sim_index(
                                    root_velocity=v, env_ids=torch.tensor([i], device=base.device)
                                )
                    obs, _, dones, _ = wrapped.step(action)
                    policy.reset(dones)
                    if dones.any():
                        nominal_actuators(base)
                    alive &= ~dones.bool().cpu().numpy().reshape(-1)
                    root = tensor(d.root_pos_w).cpu().numpy() - origins
                    alive &= (np.abs(root[:, :2]) < np.divide(SIZE, 2) - 0.65).all(1)
                    if not alive.any():
                        break
                    row = read_contacts(manager.get_contacts(), lookup, origins, grids)
                    rotation = matrix_from_quat(tensor(d.root_quat_w)).cpu().numpy()
                    row["normal"] = row["normal_w"] @ rotation
                    row["contact"] = (wheel_contact_forces(term).norm(dim=-1) > 3.0).cpu().numpy()
                    row["label_ok"] &= row["contact"]
                    row["valid"] = alive.copy()
                    row["mode"] = torch.where(term.full_hold.active, 4, term.controller.state).cpu().numpy().copy()
                    row["sensor"] = (
                        torch.cat(
                            (
                                tensor(d.projected_gravity_b),
                                tensor(d.root_ang_vel_b),
                                tensor(d.joint_pos)[:, term.leg_ids],
                                tensor(d.joint_vel)[:, term.leg_ids + term.wheel_joint_ids],
                            ),
                            1,
                        )
                        .cpu()
                        .numpy()
                    )
                    if not np.isfinite(row["sensor"][alive]).all():
                        raise ValueError("Nonfinite sensor")
                    rows.append(row)
        finally:
            close_env(env)
    if not rows:
        raise RuntimeError("All cases terminated before a valid frame")
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    info = check_batch(arrays, cases, probe)
    info["policy_noise"] = cfg.observations.policy.enable_corruption
    path = args.output / "episodes.npz"
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **{k: v.astype("f4") if v.dtype.kind == "f" else v for k, v in arrays.items()})
    os.replace(temp, path)
    atomic_text(args.output / "summary.json", json.dumps(info, indent=2))
