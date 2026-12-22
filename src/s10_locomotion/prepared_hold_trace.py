"""Record the V19 training-path handover at the actuator and physics boundaries."""

import argparse
import csv
import json
import math
import sys
from contextlib import ExitStack, redirect_stdout
from pathlib import Path

import numpy as np

from s10_locomotion.wheel_control import WheelReferenceController

TASK = "Research-S10-Stage1V19-Drive"
BEFORE_S, AFTER_S = 0.08, 0.30
NOISE_FOLLOWUP_S = 3.0
FIXED_DISTURBANCE_FOLLOWUP_S = 4.0
RECOVERY_RETURN_S = 1.0
RETURN_HOLD_S = 0.5
LEG_CHANGE_RAD, WHEEL_TORQUE_CHANGE_NM = 0.01, 0.5
CAUSES = ("gyro", "wheel_speed", "wheel_displacement", "tilt")
DISTURBANCES = ("none", "weak", "strong")
ANGULAR_DIRECTIONS = ("roll+", "roll-", "pitch+", "pitch-", "yaw+", "yaw-")
HOLDING, RECOVERY = WheelReferenceController.HOLDING, WheelReferenceController.RECOVERY


def load_config(args):
    import torch

    from isaaclab.terrains.height_field import HfTerrainBaseCfg

    from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

    from isaaclab_tasks.utils import resolve_task_config

    import s10_locomotion.tasks  # noqa: F401
    from s10_locomotion.baseline_runner import digest, prepare_playback_contract, restore_v19_profile
    from s10_locomotion.tasks.locomotion.config.s10.stage1.stop_training import StopTrainingCommand

    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=False, overrides=())
    checkpoint = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    infos = checkpoint.get("infos") or {}
    prepare_playback_contract(cfg, infos.get("s10_control_contract"))
    restore_v19_profile(cfg, infos)
    cfg.validate()
    state = infos.get("s10_distance_curriculum", {})
    levels, types = state.get("levels"), state.get("types")
    terrain = cfg.scene.terrain.terrain_generator.copy()
    # TerrainGenerator propagates these values before the runner saves its digest.
    for sub_terrain in terrain.sub_terrains.values():
        sub_terrain.size = terrain.size
        if isinstance(sub_terrain, HfTerrainBaseCfg):
            sub_terrain.horizontal_scale = terrain.horizontal_scale
            sub_terrain.vertical_scale = terrain.vertical_scale
            sub_terrain.slope_threshold = terrain.slope_threshold
    if (
        not isinstance(levels, torch.Tensor)
        or not isinstance(types, torch.Tensor)
        or levels.ndim != 1
        or not levels.numel()
        or levels.shape != types.shape
        or levels.dtype != torch.long
        or types.dtype != torch.long
        or (levels < 0).any()
        or (levels >= terrain.num_rows).any()
    ):
        raise ValueError("Checkpoint is missing valid training terrain assignments.")
    expected_types = torch.div(torch.arange(len(levels)), len(levels) / terrain.num_cols, rounding_mode="floor").long()
    if not torch.equal(types, expected_types):
        raise ValueError("Saved terrain columns do not match the training environment layout.")
    if state.get("generator_sha256") != digest(terrain.to_dict()) or state.get("events_sha256") != digest(
        cfg.events.to_dict()
    ):
        raise ValueError("Current terrain or domain randomization differs from the checkpoint.")
    cfg.scene.num_envs = len(levels)
    cfg.seed = agent.seed = args.seed
    if not issubclass(cfg.commands.base_velocity.class_type, StopTrainingCommand):
        raise ValueError("This trace requires the V19 training command source.")
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    metadata = {
        "task": TASK,
        "checkpoint": str(args.checkpoint),
        "iteration": checkpoint["iter"],
        "seed": args.seed,
        "num_envs": cfg.scene.num_envs,
        "training_noise": {
            "legs": cfg.leg_noise_scales,
            "deceleration": cfg.deceleration_noise_scale,
            "recovery_taper": cfg.recovery_noise_taper,
        }
        if cfg.balanced_training
        else None,
        "action_mode": args.action_mode,
        "physics_dt_s": cfg.sim.dt,
        "policy_dt_s": cfg.sim.dt * cfg.decimation,
        "before_s": BEFORE_S,
        "after_s": AFTER_S,
        "followup_s": args.followup_s,
        "holding_leg_noise_scale": args.holding_leg_noise_scale,
        "holding_leg_noise_for_s": args.holding_leg_noise_for_s,
        "recovery_leg_noise_scale": args.recovery_leg_noise_scale,
        "action_noise_seed": args.seed + 1
        if args.holding_leg_noise_scale is not None or args.recovery_leg_noise_scale is not None
        else None,
        "fixed_angular_disturbances": args.fixed_angular_disturbances,
        "fixed_disturbance_radps": cfg.commands.base_velocity.strong_disturbance[1]
        if args.fixed_angular_disturbances
        else None,
        "disturbance_gate_s": cfg.commands.base_velocity.disturbance_after_holding_s,
        "disturbance_observe_s": cfg.commands.base_velocity.disturbance_observe_s,
        "recovery_return_s": RECOVERY_RETURN_S,
        "return_hold_s": RETURN_HOLD_S if args.fixed_angular_disturbances else None,
        "gyro_exit_radps": cfg.commands.base_velocity.stop_profile["exit_gyro"],
        "wheel_torque_change_nm": WHEEL_TORQUE_CHANGE_NM,
        "leg_target_change_rad": LEG_CHANGE_RAD,
        "timing": "Targets/torques apply at start of physics interval; measured state is at its end.",
        "initialization": "Training reset on restored curriculum; first prepared episode per selected environment.",
    }
    return cfg, agent, metadata


def holding_action_sampler(
    policy, action_manager, device, seed, scale, duration_s, recovery_scale=None, native_scales=None
):
    """Use common Gaussian draws across candidates with a separate RNG from the environment."""
    import torch
    from rsl_rl.modules.distribution import GaussianDistribution

    distribution = policy.distribution
    if not isinstance(distribution, GaussianDistribution) or policy.is_recurrent:
        raise ValueError("The noise comparison requires V19's feed-forward Gaussian Actor.")
    dims = action_manager.action_term_dim
    leg_index = action_manager.active_terms.index("joint_pos")
    leg_offset = sum(dims[:leg_index])
    leg = slice(leg_offset, leg_offset + dims[leg_index])
    generator = torch.Generator(device=device).manual_seed(seed)

    def sample(obs, state, hold_age, after_disturbance=None):
        mean = policy(obs, stochastic_output=False)
        distribution.update(mean)
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator) * distribution.std
        reduced = state == HOLDING
        if duration_s is not None:
            reduced &= hold_age + 1e-6 < duration_s
        factor = torch.ones_like(hold_age)
        if native_scales is not None:
            factor, wheel_scale = native_scales()
            wheel_index = action_manager.active_terms.index("wheel")
            offset = sum(dims[:wheel_index])
            noise[:, offset : offset + dims[wheel_index]] *= wheel_scale[:, None]
        if scale is not None:
            factor = torch.where(reduced, scale, factor)
        if recovery_scale is not None:
            factor = torch.where((state == RECOVERY) & after_disturbance, recovery_scale, factor)
        noise[:, leg] *= factor[:, None]
        return mean + noise, factor

    return sample


def configure_angular_disturbances(term, ids, cleanup):
    """Assign one deterministic strong angular disturbance per initial prepared case."""
    import torch

    choice = torch.arange(len(ids), device=ids.device) % len(ANGULAR_DIRECTIONS)
    axes = torch.full_like(term.disturbance_kind, 3)
    signs = torch.ones_like(axes, dtype=torch.float32)
    axes[ids] = 3 + choice // 2
    signs[ids] = 1 - 2 * (choice % 2).float()
    eligible = torch.zeros_like(term.stop)
    eligible[ids] = True
    term.disturbance_kind.zero_()
    term.disturbance_kind[ids] = DISTURBANCES.index("strong")
    term.restart_on_recovery[ids] = False

    def fixed_directions(env_ids):
        return axes[env_ids], signs[env_ids]

    cleanup.callback(setattr, term, "_sample_disturbance_directions", term._sample_disturbance_directions)
    term._sample_disturbance_directions = fixed_directions
    return eligible, [ANGULAR_DIRECTIONS[index] for index in choice.tolist()]


def capture(
    wrapped,
    runner,
    checkpoint,
    action_mode,
    *,
    followup_s=AFTER_S,
    noise_scale=None,
    noise_for_s=None,
    action_noise_seed=43,
    recovery_noise_scale=None,
    fixed_angular=False,
):
    """Replay the prepared command path with frozen actor parameters."""
    import torch

    from s10_locomotion.sensor_measurements import tensor

    base = wrapped.unwrapped
    runner.load(
        str(checkpoint),
        load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False, "rnd": False},
        map_location=wrapped.device,
    )
    policy = runner.get_inference_policy(device=wrapped.device)
    term = base.command_manager.get_term("base_velocity")
    if base._physics_handles_decimation:
        raise RuntimeError("Substep tracing requires the external actuator updates used in V19 training.")
    ids = term.preparing.nonzero().flatten()
    actuators = term.robot.actuators
    info = {
        "env_ids": ids.tolist(),
        "terrain_levels": base.scene.terrain.terrain_levels[ids].tolist(),
        "terrain_columns": base.scene.terrain.terrain_types[ids].tolist(),
        "assigned_disturbance": [DISTURBANCES[k] for k in term.disturbance_kind[ids].tolist()],
        "leg_joint_order": actuators["joint"].joint_names,
        "wheel_joint_order": actuators["wheel"].joint_names,
    }
    if not len(ids):
        return info, {}, {}
    wheel_action = base.action_manager.get_term("wheel")
    wheel_names = [term.robot.joint_names[i] for i in wheel_action.joint_ids]
    spring_order = [wheel_names.index(name) for name in info["wheel_joint_order"]]
    data = term.robot.data
    start_tick = base._sim_step_counter
    frames, boundaries, targets = {}, {}, {}
    sampler = None
    if noise_scale is not None or recovery_noise_scale is not None:
        sampler = holding_action_sampler(
            policy,
            base.action_manager,
            wrapped.device,
            action_noise_seed,
            noise_scale,
            noise_for_s,
            recovery_noise_scale,
            native_scales=getattr(term, "action_noise_scales", None),
        )

    def save(sink, **fields):
        for name, value in fields.items():
            sink.setdefault(name, []).append(value)

    def watch_delay(compute, name):
        def watched(position):
            sent = position[ids]
            delayed = compute(position)
            targets[name] = sent, delayed[ids]
            return delayed

        return watched

    scene_update = base.scene.update

    def watch_physics(*args, **kwargs):
        scene_update(*args, **kwargs)
        tick = base._sim_step_counter - start_tick
        if tick != len(frames.get("tick", ())) + 1 or targets.keys() != {"joint", "wheel"}:
            raise RuntimeError("A V19 physics interval was missing its actuator targets or had an unexpected clock.")
        qd = tensor(data.joint_vel)[ids]
        save(
            frames,
            tick=tick,
            mode=term.controller.state[ids],
            preparing=term.preparing[ids],
            leg_command_rad=targets["joint"][0],
            leg_pd_target_rad=targets["joint"][1],
            leg_qd_radps=qd[:, actuators["joint"].joint_indices],
            leg_applied_nm=actuators["joint"].applied_effort[ids],
            wheel_pd_target_rad=targets["wheel"][1],
            wheel_qd_radps=qd[:, actuators["wheel"].joint_indices],
            wheel_applied_nm=actuators["wheel"].applied_effort[ids],
            wheel_spring_nm=wheel_action.holding_handover.spring[ids][:, spring_order],
            gyro_radps=tensor(data.root_ang_vel_b)[ids],
        )
        targets.clear()

    # Only these instances are instrumented. Read sensors after the scene has
    # published the post-physics state, never before the backend's scene update.
    with ExitStack() as cleanup, torch.inference_mode():
        pushed = None
        if fixed_angular:
            eligible, info["disturbance_direction"] = configure_angular_disturbances(term, ids, cleanup)
            info["assigned_disturbance"] = ["strong"] * len(ids)
            prepared = torch.zeros_like(eligible)
            pushed = torch.zeros_like(eligible)
        for name in ("joint", "wheel"):
            buffer = actuators[name].positions_delay_buffer
            cleanup.callback(setattr, buffer, "compute", buffer.compute)
            buffer.compute = watch_delay(buffer.compute, name)
        cleanup.callback(setattr, base.scene, "update", scene_update)
        base.scene.update = watch_physics
        obs = wrapped.get_observations()
        steps = math.ceil((term.cfg.preparation_timeout_s + followup_s) / base.step_dt) + 1
        for _ in range(steps):
            if sampler is None:
                if action_mode == "sampled" and hasattr(term, "action_noise_scales"):
                    obs = runner.alg.rollout_observations(obs)
                action = policy(obs, stochastic_output=action_mode == "sampled")
            else:
                action, factor = sampler(obs, term.controller.state, term.diagnostics.hold_age, pushed)
                save(boundaries, action_leg_noise_scale=factor[ids])
            action = action.masked_fill(term.preparing[:, None], 0.0)
            obs, _, dones, _ = wrapped.step(action)
            if fixed_angular:
                prepared |= term.prepared_entry
                eligible &= term.stop & ~dones.bool() & (term.preparing | prepared)
                term.disturbance_kind.masked_fill_(~eligible, 0)
                pushed = eligible & (pushed | (term.pending_disturbance > 0))
                save(boundaries, holding_ready_s=term.controller.ready_age[ids])
            save(
                boundaries,
                tick=base._sim_step_counter - start_tick,
                prepared_entry=term.prepared_entry[ids],
                mode=term.controller.state[ids],
                causes=term.diagnostics.last_causes[ids],
                reset=dones[ids].bool(),
                stop=term.stop[ids],
                pending_disturbance=term.pending_disturbance[ids],
            )

    def arrays(rows):
        return {
            name: np.asarray(values) if name == "tick" else torch.stack(values).cpu().numpy()
            for name, values in rows.items()
        }

    return info, arrays(frames), arrays(boundaries)


def followup_trial(boundaries, col, entry, dt, metadata):
    """Follow the first stop episode and attribute only observed native disturbances."""
    ticks = boundaries["tick"]
    times = (ticks - ticks[entry]) * dt
    mode = boundaries["mode"][:, col]
    reset = boundaries["reset"][:, col]
    stop = boundaries["stop"][:, col]
    disturbance = boundaries["pending_disturbance"][:, col]
    horizon = min(metadata["followup_s"], times[-1])

    def find(mask, start, deadline):
        end = np.searchsorted(times, min(horizon, deadline) + 1e-8, side="right")
        hits = np.flatnonzero(mask[start:end])
        return start + int(hits[0]) if len(hits) else None

    def exit_phase(start, deadline):
        return find(reset | ~stop | (mode != mode[start]), start + 1, deadline)

    def reason(index):
        if reset[index]:
            return "reset"
        if not stop[index]:
            return "restart"
        return {RECOVERY: "recovery", HOLDING: "returned"}.get(mode[index], "other_exit")

    first_exit = exit_phase(entry, horizon)
    hold_s = horizon if first_exit is None else times[first_exit]
    reached_gate = hold_s + 1e-8 >= metadata["disturbance_gate_s"]
    event = {
        "initial_hold_ms": float(hold_s * 1000),
        "initial_hold_end": "censored" if first_exit is None else reason(first_exit),
        "held_to_disturbance_gate": bool(reached_gate) if reached_gate or first_exit is not None else None,
    }
    stop_end = find(reset | ~stop, entry + 1, horizon)
    last_stop_tick = horizon if stop_end is None else times[stop_end - 1]
    pushed = find((disturbance > 0) & (mode == HOLDING), entry, last_stop_tick)
    if pushed is None:
        return event

    event.update(disturbance=DISTURBANCES[disturbance[pushed]], disturbance_at_ms=float(times[pushed] * 1000))
    deadline = times[pushed] + metadata["disturbance_observe_s"]
    response = exit_phase(pushed, deadline)
    if response is None:
        event["disturbance_outcome"] = "stayed_holding" if horizon + 1e-8 >= deadline else "censored"
        return event
    event["disturbance_outcome"] = reason(response)
    if reason(response) != "recovery":
        return event

    event["disturbance_recovery_ms"] = float((times[response] - times[pushed]) * 1000)
    deadline = times[response] + metadata["recovery_return_s"]
    resolved = exit_phase(response, deadline)
    if "holding_ready_s" in boundaries:
        end = np.searchsorted(times, min(horizon, deadline) + 1e-8, side="right") if resolved is None else resolved
        event["recovery_peak_ready_ms"] = float(boundaries["holding_ready_s"][response:end, col].max() * 1000)
    if resolved is None:
        event["disturbance_recovery_outcome"] = "no_return" if horizon + 1e-8 >= deadline else "censored"
    else:
        event["disturbance_recovery_outcome"] = reason(resolved)
        if event["disturbance_recovery_outcome"] == "returned":
            event["return_after_recovery_ms"] = float((times[resolved] - times[response]) * 1000)
            if (hold_s := metadata.get("return_hold_s")) is not None:
                hold_deadline = times[resolved] + hold_s
                fell_out = exit_phase(resolved, hold_deadline)
                if fell_out is not None:
                    event["post_return_hold_outcome"] = reason(fell_out)
                else:
                    event["post_return_hold_outcome"] = "held" if horizon + 1e-8 >= hold_deadline else "censored"
    return event


def aligned_trials(info, frames, boundaries, dt, gyro_limit, followup=None):
    """Align targets to interval start and gyro to interval end; cut at the first reset."""
    for col, env_id in enumerate(info["env_ids"]):
        reset = np.flatnonzero(boundaries["reset"][:, col])
        end = int(reset[0]) if len(reset) else len(boundaries["tick"])
        entry = np.flatnonzero(boundaries["prepared_entry"][:end, col] & (boundaries["mode"][:end, col] == HOLDING))
        event = {
            "env_id": env_id,
            "terrain_level": info["terrain_levels"][col],
            "terrain_column": info["terrain_columns"][col],
            "outcome": "reset_before_entry" if len(reset) else "no_prepared_entry",
        }
        if followup is not None:
            event["assigned_disturbance"] = info["assigned_disturbance"][col]
            if "disturbance_direction" in info:
                event["disturbance_direction"] = info["disturbance_direction"][col]
        if not len(entry):
            yield event, None
            continue
        i = int(entry[0])
        if followup is not None:
            event.update(followup_trial(boundaries, col, i, dt, followup))
        tick = boundaries["tick"][i]
        target_ms = (frames["tick"] - tick - 1) * dt * 1000
        state_ms = (frames["tick"] - tick) * dt * 1000
        keep = (target_ms >= -BEFORE_S * 1000 - 1e-8) & (state_ms <= AFTER_S * 1000 + 1e-8)
        if len(reset):
            keep &= frames["tick"] <= boundaries["tick"][end]
        trial = {key: values[keep, col] for key, values in frames.items() if key != "tick"}
        trial.update(target_ms=target_ms[keep], state_ms=state_ms[keep])
        event.update(outcome="held_in_window", entry_s=float(tick * dt))
        exit_boundary = np.flatnonzero(boundaries["mode"][i + 1 : end, col] != HOLDING)
        if len(exit_boundary):
            k = i + 1 + int(exit_boundary[0])
            elapsed = float((boundaries["tick"][k] - tick) * dt)
            if elapsed <= AFTER_S + 1e-8 and boundaries["mode"][k, col] == RECOVERY:
                flags = boundaries["causes"][k, col]
                cause = "+".join(name for name, active in zip(CAUSES, flags, strict=True) if active)
                event.update(outcome="recovery_in_window", recovery_ms=elapsed * 1000, recovery_causes=cause)
            elif elapsed <= AFTER_S + 1e-8:
                event.update(outcome="other_exit_in_window")
        if len(reset) and (boundaries["tick"][end] - tick) * dt < AFTER_S:
            event["reset_ms"] = float((boundaries["tick"][end] - tick) * dt * 1000)
            if event["outcome"] == "held_in_window":
                event["outcome"] = "reset_in_window"

        prior = np.flatnonzero(trial["target_ms"] < 0)
        held = (trial["target_ms"] >= 0) & (trial["mode"] == HOLDING)
        if len(exit_boundary):
            held &= trial["state_ms"] <= elapsed * 1000 + 1e-8
        if held.any():
            gyro = np.linalg.norm(trial["gyro_radps"], axis=1)
            hit = np.flatnonzero(held & (gyro > gyro_limit))
            if len(hit):
                event["gyro_over_limit_ms"] = float(trial["state_ms"][hit[0]])
            event["peak_gyro_holding_radps"] = float(gyro[held].max())
        if len(prior) and held.any():
            for key, label, threshold in (
                ("leg_command_rad", "leg_command", LEG_CHANGE_RAD),
                ("leg_pd_target_rad", "leg_pd_target", LEG_CHANGE_RAD),
                ("wheel_applied_nm", "wheel_torque_change", WHEEL_TORQUE_CHANGE_NM),
            ):
                delta = np.abs(trial[key] - trial[key][prior[-1]]).max(axis=1)
                hit = np.flatnonzero(held & (delta >= threshold))
                if len(hit):
                    event[f"{label}_ms"] = float(trial["target_ms"][hit[0]])
        yield event, trial


def write_plot(path, event, trial, gyro_limit):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times, measured = trial["target_ms"], trial["state_ms"]
    prior = np.flatnonzero(times < 0)
    if not len(prior):
        return
    base = prior[-1]
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(9, 8))
    for key, label in (("leg_command_rad", "Sent"), ("leg_pd_target_rad", "After delay")):
        axes[0].step(times, np.abs(trial[key] - trial[key][base]).max(axis=1), where="post", label=label)
    axes[0].set_ylabel("Max leg target Δ (rad)")
    axes[0].legend(loc="upper right")
    axes[1].plot(measured, np.abs(trial["leg_qd_radps"]).max(axis=1))
    axes[1].set_ylabel("Max leg speed (rad/s)")
    for key, label in (("leg_applied_nm", "Leg"), ("wheel_applied_nm", "Wheel")):
        axes[2].step(times, np.abs(trial[key] - trial[key][base]).max(axis=1), where="post", label=label)
    axes[2].set_ylabel("Max torque Δ (N·m)")
    axes[2].legend(loc="upper right")
    gyro = trial["gyro_radps"]
    for i, axis in enumerate("XYZ"):
        axes[3].plot(measured, gyro[:, i], label=axis)
    axes[3].plot(measured, np.linalg.norm(gyro, axis=1), color="black", label="Norm")
    axes[3].axhline(gyro_limit, linestyle=":", color="gray", label="Recovery threshold")
    axes[3].legend(loc="upper right", ncol=3)
    axes[3].set_ylabel("Body gyro (rad/s)")
    axes[3].set_xlabel("Time from Holding entry (ms)")
    for ax in axes:
        ax.axvline(0, linestyle="--", color="#087f5b")
        if "recovery_ms" in event:
            ax.axvline(event["recovery_ms"], linestyle="--", color="#c92a2a")
        ax.grid(alpha=0.2)
    fig.suptitle(f"V19 prepared Holding · environment {event['env_id']}")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_report(output, metadata, info, frames, boundaries):
    followup = metadata if metadata.get("followup_s", AFTER_S) > AFTER_S else None
    trials = list(
        aligned_trials(info, frames, boundaries, metadata["physics_dt_s"], metadata["gyro_exit_radps"], followup)
    )
    events = [event for event, _ in trials]
    (output / "metadata.json").write_text(json.dumps({**metadata, **info}, indent=2) + "\n", encoding="utf-8")
    if frames:
        np.savez_compressed(output / "trace.npz", **frames, **{f"boundary_{k}": v for k, v in boundaries.items()})
    fields = (
        "env_id",
        "terrain_level",
        "terrain_column",
        "outcome",
        "entry_s",
        "recovery_ms",
        "recovery_causes",
        "reset_ms",
        "leg_command_ms",
        "leg_pd_target_ms",
        "wheel_torque_change_ms",
        "gyro_over_limit_ms",
        "peak_gyro_holding_radps",
    )
    if followup is not None:
        fields += (
            "assigned_disturbance",
            "initial_hold_ms",
            "initial_hold_end",
            "held_to_disturbance_gate",
            "disturbance",
            "disturbance_at_ms",
            "disturbance_outcome",
            "disturbance_recovery_ms",
            "disturbance_recovery_outcome",
            "return_after_recovery_ms",
        )
    if metadata.get("fixed_angular_disturbances"):
        fields += ("disturbance_direction", "recovery_peak_ready_ms", "post_return_hold_outcome")
    with (output / "events.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(events)
    observed = [(event, trial) for event, trial in trials if trial is not None]
    recovered = [(event, trial) for event, trial in observed if "recovery_ms" in event]
    plot_set = sorted(recovered or observed, key=lambda item: item[0].get("recovery_ms", 0.0))
    if plot_set:
        write_plot(output / "handover.png", *plot_set[len(plot_set) // 2], metadata["gyro_exit_radps"])
    lines = [
        "# V19 준비 Holding 인계 진단",
        "",
        f"- 정책 행동 `{metadata['action_mode']}`, 체크포인트 iter {metadata['iteration']}",
        f"- 준비 대상 {len(events)}개 중 Holding 진입 {len(observed)}개, 300ms 이내 Recovery {len(recovered)}개",
        "- 목표각·토크는 물리 구간 시작 시점, 몸통 gyro·관절속도는 같은 구간 종료 시점이다.",
        "- 변화 시작은 진입 직전 물리 표본 대비 첫 임계값 통과다. 해제 이후 표본은 시작 시점 집계에서 제외한다.",
        f"- 다리 목표각 차이 {LEG_CHANGE_RAD:g} rad와 바퀴 적용 토크 차이 {WHEEL_TORQUE_CHANGE_NM:g} N·m는 비교용이다.",
        "- 시간 순서는 원인 후보를 보여준다. 같은 물리 구간의 변화만으로 두 원인을 분리하기는 어렵다.",
        "",
        "| 신호 | 관측 건수 | 진입 후 중앙값 ms |",
        "|---|---:|---:|",
    ]
    for key, label in (
        ("leg_command_ms", "다리 전송 목표각 변화"),
        ("leg_pd_target_ms", "다리 지연 후 목표각 변화"),
        ("wheel_torque_change_ms", "바퀴 적용 토크 변화"),
        ("gyro_over_limit_ms", "gyro 임계값 첫 초과"),
        ("recovery_ms", "Recovery 진입"),
    ):
        values = [event[key] for event in events if key in event]
        median = f"{np.median(values):.1f}" if values else "미관측"
        lines.append(f"| {label} | {len(values)} | {median} |")
    lines.extend(
        (
            "",
            "| 같은 Recovery 사례에서 비교 | gyro보다 먼저 관측 | 같은 시각 | gyro보다 나중 |",
            "|---|---:|---:|---:|",
        )
    )
    for key, label in (("leg_pd_target_ms", "다리 지연 후 목표각"), ("wheel_torque_change_ms", "바퀴 적용 토크")):
        delta = np.array(
            [
                event[key] - event["gyro_over_limit_ms"]
                for event, _ in recovered
                if key in event and "gyro_over_limit_ms" in event
            ]
        )
        lines.append(
            f"| {label} | {(delta < -1e-8).sum()} | {(np.abs(delta) <= 1e-8).sum()} | {(delta > 1e-8).sum()} |"
        )
    if followup is not None:
        lines.extend(followup_report(events, followup))
    if metadata.get("fixed_angular_disturbances"):
        lines.extend(fixed_angular_report(events, metadata))
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def followup_report(events, metadata):
    scale, duration = metadata["holding_leg_noise_scale"], metadata["holding_leg_noise_for_s"]
    gate_ms = 1000 * metadata["disturbance_gate_s"]
    gate_known = [event["held_to_disturbance_gate"] for event in events if "initial_hold_ms" in event]
    known = sum(value is not None for value in gate_known)
    attained = sum(value is True for value in gate_known)
    lines = ["", "## Holding 유지와 학습 외란"]
    if scale is not None:
        span = f"매 진입 후 {1000 * duration:g}ms" if duration is not None else "Holding 전체"
        lines.append(
            f"- 다리 탐색 표준편차 `{scale:g}×`, 적용 구간 {span}, 공통 행동 시드 {metadata['action_noise_seed']}"
        )
    lines.extend(
        (
            f"- 준비 Holding 첫 진입 뒤 최대 {metadata['followup_s']:g}초 관측",
            f"- 첫 Holding {gate_ms:g}ms 이상 유지 {attained}/{known}개, 판정 전 관측 종료 {len(gate_known) - known}개",
            f"- 외란 후 {metadata['disturbance_observe_s']:g}초 안의 Recovery를 집계한다."
            f" Recovery 복귀는 진입 후 {metadata['recovery_return_s']:g}초 안에 판정한다.",
            "- 복귀율의 분모는 복귀·미복귀·리셋이 확인된 건수다. 재출발과 관측 종료는 별도로 표시한다.",
            "",
            "| 외란 | 배정 | 실제 적용 | Holding 유지 | Recovery | 복귀/판정 | 재출발 | 관측 종료 | 리셋 | 기타 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        )
    )
    for strength, label in (("weak", "약"), ("strong", "강")):
        assigned = sum(event["assigned_disturbance"] == strength for event in events)
        applied = [event for event in events if event.get("disturbance") == strength]
        responses = [event["disturbance_outcome"] for event in applied]
        recoveries = [
            event["disturbance_recovery_outcome"] for event in applied if "disturbance_recovery_outcome" in event
        ]
        returned = recoveries.count("returned")
        resolved = returned + recoveries.count("no_return") + recoveries.count("reset")
        outcomes = responses + recoveries
        lines.append(
            f"| {label} | {assigned} | {len(applied)} | {responses.count('stayed_holding')} | "
            f"{responses.count('recovery')} | {returned}/{resolved} | {outcomes.count('restart')} | "
            f"{outcomes.count('censored')} | {outcomes.count('reset')} | {outcomes.count('other_exit')} |"
        )
    return lines


def fixed_angular_report(events, metadata):
    scale = metadata["recovery_leg_noise_scale"]
    action = "체크포인트의 탐색 배율" if metadata.get("training_noise") else "기본 탐색 배율"
    if metadata["action_mode"] == "mean":
        action = "평균 행동"
    elif scale is not None:
        action = f"다리 탐색 표준편차 `{scale:g}×`"
    lines = [
        "",
        "## 고정 각속도 외란 후 복귀",
        "",
        f"- 몸통 좌표계에서 지정 축에 {metadata['fixed_disturbance_radps']:g} rad/s를 한 번 더한다.",
        f"- 외란 이후 Recovery에 {action} 적용. 정지 명령을 이어서 복귀를 관측한다.",
        f"- 복귀 후 {metadata['return_hold_s']:g}초 동안 연속 Holding을 별도로 확인한다.",
        "",
        "| 방향 | 배정 | 외란 적용 | Recovery | Holding 복귀 | 복귀 후 유지 | 유지 미판정 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for direction in ANGULAR_DIRECTIONS:
        group = [event for event in events if event["disturbance_direction"] == direction]
        applied = sum("disturbance_at_ms" in event for event in group)
        recovered = sum(event.get("disturbance_outcome") == "recovery" for event in group)
        returned = sum(event.get("disturbance_recovery_outcome") == "returned" for event in group)
        held = sum(event.get("post_return_hold_outcome") == "held" for event in group)
        censored = sum(event.get("post_return_hold_outcome") == "censored" for event in group)
        lines.append(f"| {direction} | {len(group)} | {applied} | {recovered} | {returned} | {held} | {censored} |")
    return lines


def main(argv=None):
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--action-mode", choices=("sampled", "mean"), default="sampled")
    parser.add_argument(
        "--holding-leg-noise-scale", type=float, help="Scale Holding leg Gaussian std and use a separate action RNG."
    )
    parser.add_argument("--holding-leg-noise-for-s", type=float, help="Apply the scale for this long after each entry.")
    parser.add_argument(
        "--fixed-angular-disturbances",
        action="store_true",
        help="Assign one signed roll, pitch or yaw disturbance per prepared case and keep the stop command.",
    )
    parser.add_argument(
        "--recovery-leg-noise-scale", type=float, help="Scale leg Gaussian std in Recovery after a push."
    )
    parser.add_argument("--followup-s", type=float, help="Observation time after prepared Holding entry.")
    parser.add_argument(
        "--plan", action="store_true", help="Validate the checkpoint and print the protocol without physics."
    )
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    if not args.plan and args.output is None:
        parser.error("--output is required except for --plan.")
    scale, duration = args.holding_leg_noise_scale, args.holding_leg_noise_for_s
    if scale is not None and (args.action_mode != "sampled" or not 0 <= scale <= 1):
        parser.error("--holding-leg-noise-scale requires sampled actions and a number between 0 and 1.")
    if duration is not None and (scale is None or not math.isfinite(duration) or duration <= 0):
        parser.error("--holding-leg-noise-for-s requires a noise scale and a positive finite duration.")
    recovery = args.recovery_leg_noise_scale
    if recovery is not None and (
        not args.fixed_angular_disturbances or args.action_mode != "sampled" or not 0 <= recovery <= 1
    ):
        parser.error(
            "--recovery-leg-noise-scale requires fixed angular disturbances, sampled actions and a scale in [0, 1]."
        )
    if args.followup_s is None:
        if args.fixed_angular_disturbances:
            args.followup_s = FIXED_DISTURBANCE_FOLLOWUP_S
        else:
            args.followup_s = NOISE_FOLLOWUP_S if scale is not None else AFTER_S
    if not math.isfinite(args.followup_s) or args.followup_s < AFTER_S:
        parser.error(f"--followup-s must be finite and at least {AFTER_S:g} seconds.")
    if args.fixed_angular_disturbances and args.followup_s <= AFTER_S:
        parser.error("--fixed-angular-disturbances requires a follow-up longer than the handover window.")
    args.checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    with redirect_stdout(sys.stderr if args.plan else sys.stdout):
        cfg, agent, metadata = load_config(args)
    if args.plan:
        print(json.dumps(metadata, indent=2))
        return

    import gymnasium as gym

    from isaaclab.app import launch_simulation

    from isaaclab_rl.entrypoints.common import close_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from s10_locomotion.training import create_training_runner
    from s10_locomotion.validation.training_guard import active_training

    if active_training():
        parser.error("학습 중에는 별도 물리 평가를 시작하지 않습니다.")
    args.visualizer = ["none"] if args.visualizer is None else args.visualizer
    args.video, args.video_length, args.real_time = False, None, False
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    with launch_simulation(cfg, args):
        env = gym.make(TASK, cfg=cfg)
        try:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
            agent.device = wrapped.device
            runner = create_training_runner(wrapped, agent)
            info, frames, boundaries = capture(
                wrapped,
                runner,
                args.checkpoint,
                args.action_mode,
                followup_s=args.followup_s,
                noise_scale=scale,
                noise_for_s=duration,
                action_noise_seed=metadata["action_noise_seed"],
                recovery_noise_scale=recovery,
                fixed_angular=args.fixed_angular_disturbances,
            )
        finally:
            close_env(env)
    write_report(output, metadata, info, frames, boundaries)
    print(f"Holding 인계 진단: {output / 'report.md'}")
