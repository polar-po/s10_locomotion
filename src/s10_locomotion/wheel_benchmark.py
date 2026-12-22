"""Wheel-controller isolation, natural transitions, and sensor-guard checks.

Importing this module never creates a simulator. --plan is also simulation-free.
Forced-reference cases are diagnostics, never training or natural-FSM evidence.
"""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from s10_locomotion.wheel_control import WHEEL_REFERENCE_RULES as TRANSITION_RULES

MODES = ("Moving", "Deceleration", "Holding", "Recovery")
ENTRY_GUARDS = ("gait_settled", "wheel_speed", "leg_speed", "gyro_xy", "gyro_z", "tilt")
DURATION_S = 22.0
SETTLE_S = 2.0
SCENARIOS = (
    ("delayed_zero", "delayed", 0.0, None),
    ("delayed_pulse_small", "delayed", 0.10, None),
    ("delayed_pulse_large", "delayed", 0.30, None),
    ("fixed_hold_zero", "fixed", 0.0, None),
    ("fixed_hold_step", "fixed", 0.10, None),
    ("fixed_hold_push_small", "fixed", 0.0, (4.0, "linear_world_x", 0.05)),
    ("fixed_hold_push_large", "fixed", 0.0, (4.0, "linear_world_x", 0.30)),
    ("natural_stop", "natural", 0.0, None),
    ("natural_restart_slow", "natural", 0.10, None),
    ("natural_restart_fast", "natural", 0.30, None),
    ("natural_push_small", "natural", 0.0, (4.0, "linear_world_x", 0.05)),
    ("natural_push_large", "natural", 0.0, (4.0, "linear_world_x", 0.30)),
    ("natural_gyro_push", "natural", 0.0, (4.0, "angular_world_x", 0.70)),
    ("natural_initial_slow", "natural", 0.0, (2.0, "linear_world_x", 0.10)),
    ("natural_initial_fast", "natural", 0.0, (2.0, "linear_world_x", 0.50)),
    ("command_boundary", "natural", 0.0, None),
)
TRANSITION_STRESS_SCENARIOS = (
    ("natural_push_strong", "natural", 0.0, (4.0, "linear_world_x", 0.80)),
    ("natural_gyro_push_strong", "natural", 0.0, (4.0, "angular_world_x", 3.0)),
)


def benchmark_cases(angles=(0, 8, -8, 15, -15), repeats=1, learned=False, transition_suite=False):
    if repeats < 1 or not angles or any(not math.isfinite(a) or abs(a) >= 30 for a in angles):
        raise ValueError("Use positive repeats and finite terrain angles with abs(angle)<30 degrees.")
    return [
        dict(
            name=name,
            fixture=fixture,
            action_magnitude=magnitude,
            event=event,
            angle=float(angle),
            terrain="slope" if angle else "flat",
            amplitude=0.0,
            repeat=repeat,
            duration_s=DURATION_S,
        )
        for angle in angles
        for name, fixture, magnitude, event in SCENARIOS + (TRANSITION_STRESS_SCENARIOS if transition_suite else ())
        if not (learned or transition_suite) or fixture == "natural"
        for repeat in range(repeats)
    ]


def make_controller(q, physics_dt, delay_s, profile, rule="original"):
    """Compatibility wrapper for the shared controller factory."""
    from s10_locomotion.wheel_control import make_wheel_reference_controller

    return make_wheel_reference_controller(q, physics_dt, delay_s, profile, rule)


def stimulus(case, time_s):
    """Requested body command and SCRIPTED wheel residual, not speed tracking."""
    command = np.zeros(3, dtype=np.float32)
    action = 0.0
    name = case["name"]
    if "pulse" in name or "restart" in name:
        direction = 1 if 2 <= time_s < 6 else -1 if 10 <= time_s < 14 else 0
        command[0] = direction * (0.8 if name.endswith("fast") else 0.3)
        action = -direction * case["action_magnitude"]
    elif name == "fixed_hold_step" and 3 <= time_s < 4:
        action = case["action_magnitude"]  # +.02 rad at default action scale
    elif name == "command_boundary" and 2 <= time_s < 8:
        high = int(round((time_s - 2) * 100)) // 10 % 2
        command[0 if time_s < 6 else 2] = (0.055 if high else 0.045) if time_s < 6 else (0.11 if high else 0.09)
    elif name.startswith("natural_initial_") and time_s < 2:
        # Prevent Holding before injecting the initial velocity AT the stop request.
        command[0] = 0.3
    return command, action


def event_due(case, time_s, mode, already_applied):
    event = case["event"]
    if already_applied or event is None or time_s + 1e-7 < event[0]:
        return False
    # Holding disturbances wait for an ACTUAL natural entry; never force it.
    return not (case["fixture"] == "natural" and "push" in case["name"]) or mode == 2


def apply_reference_fixtures(controller, q, stop, latched, cases, time_s):
    """Override only explicitly marked isolation cases, BEFORE policy observation."""
    for i, case in enumerate(cases):
        if case["fixture"] == "natural":
            continue
        if case["fixture"] == "fixed" and time_s >= SETTLE_S:
            if not latched[i]:
                controller.hold[i] = q[i]
                latched[i] = True
            controller.state[i] = controller.HOLDING
            controller.reference[i] = controller.hold[i]
        else:
            controller.state[i] = controller.DECELERATION if stop[i] else controller.MOVING
            controller.reference[i] = controller.history[i, 0]
        controller.ready_age[i] = 0
        controller.exit_age[i] = 0


def child_arguments(argv, output, kp, kd, delay, rule=None):
    """Preserve launcher/device arguments across isolated sweep processes."""
    forwarded = []
    index = 0
    while index < len(argv):
        value = argv[index]
        if value == "--output":
            index += 2
            continue
        if rule is not None and value in ("--transition-rule", "--suite"):
            index += 2
            continue
        if value in ("--sweep", "--transition-sweep") or value.startswith("--output="):
            index += 1
            continue
        if rule is not None and value.startswith(("--transition-rule=", "--suite=")):
            index += 1
            continue
        forwarded.append(value)
        index += 1
    command = [
        *forwarded,
        "--output",
        str(output),
        "--wheel-stiffness",
        str(kp),
        "--wheel-damping",
        str(kd),
        "--reference-delay",
        str(delay),
    ]
    if rule is not None:
        command.extend(("--transition-rule", rule, "--suite", "transitions"))
    return command


def segments(mask):
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)


def finite_json(value):
    """Preserve failed/nonfinite diagnostics as null, never invalid JSON NaN."""
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def summarize(rows, physics, cases, dt):
    """Transitions cannot cross resets. Missing entry/recovery stays explicit."""
    from s10_locomotion.physics_diagnostics import spectrum_metrics

    summaries = []
    times = np.asarray(rows["time_s"]).reshape(-1)
    for i, case in enumerate(cases):
        mode = rows["mode"][:, i, 0].astype(int)
        reset = rows["reset"][:, i].astype(bool)
        valid = times >= SETTLE_S
        continuous = ~reset[:-1]
        all_changes = np.flatnonzero((mode[1:] != mode[:-1]) & continuous) + 1
        all_transitions = [
            dict(time_s=float(times[j]), before=MODES[mode[j - 1]], after=MODES[mode[j]]) for j in all_changes
        ]
        physics_steps = np.asarray(physics["control_step"]).reshape(-1).astype(int)
        applied = physics["applied_torque"][:, i]
        for j, transition in zip(all_changes, all_transitions, strict=True):
            before = np.flatnonzero(physics_steps == j - 1)
            after = np.flatnonzero(physics_steps == j)
            transition["applied_torque_boundary_jump_nm"] = (
                float(abs(applied[after[0]] - applied[before[-1]]).max()) if len(before) and len(after) else None
            )
            transition["target_induced_torque_jump_nm"] = float(abs(rows["torque_target_jump"][j, i]).max())
        transitions = [t for t in all_transitions if t["time_s"] >= SETTLE_S]
        command = rows["command_body"][:, i]
        stop = (np.linalg.norm(command[:, :2], axis=1) < 0.05) & (abs(command[:, 2]) < 0.10)
        stop_records = []
        # Cut a segment at a reset, even if the next command remains zero.
        for start, end in segments(stop & valid):
            cuts = [start, *(np.flatnonzero(reset[start : end - 1]) + start + 1).tolist(), end]
            for a, b in zip(cuts[:-1], cuts[1:], strict=True):
                entries = np.flatnonzero(mode[a:b] == 2)
                position = rows["root_position"][a:b, i, :2]
                stop_records.append(
                    dict(
                        start_s=float(times[a]),
                        end_s=float(times[b - 1] + dt),
                        holding_observed=bool(len(entries)),
                        first_holding_latency_s=float(entries[0] * dt) if len(entries) else None,
                        initial_speed_mps=float(np.linalg.norm(rows["velocity_body"][a, i, :2])),
                        max_displacement_m=float(np.linalg.norm(position - position[0], axis=1).max()),
                        path_length_m=float(np.linalg.norm(np.diff(position, axis=0), axis=1).sum()),
                        ended_in_reset=bool(reset[b - 1]),
                    )
                )
        recoveries = []
        for j in all_changes[mode[all_changes] == 3]:
            end = next((k for k in range(j, len(mode)) if reset[k] or not stop[k] or mode[k] == 2), None)
            returned = end is not None and mode[end] == 2 and not reset[end] and stop[end]
            recoveries.append(
                dict(
                    start_s=float(times[j]),
                    returned_to_holding=bool(returned),
                    return_latency_s=float(times[end] - times[j]) if returned else None,
                    outcome="returned"
                    if returned
                    else "reset"
                    if end is not None and reset[end]
                    else "new_move_command"
                    if end is not None and not stop[end]
                    else "not_returned_by_end",
                )
            )
        speed = np.linalg.norm(rows["velocity_body"][:, i, :2], axis=1)
        pvalid = np.asarray(physics["time_s"]).reshape(-1) >= SETTLE_S
        requested, applied = physics["requested_torque"][:, i], physics["applied_torque"][:, i]
        pdiff = np.diff(applied, axis=0)
        # Ignore reset discontinuities, including a reset in the preceding step.
        control_steps = physics_steps
        clean = pvalid[1:] & ~reset[control_steps[1:]] & ~reset[np.maximum(control_steps[1:] - 1, 0)]
        jump = np.abs(pdiff[clean])
        tail = np.asarray(physics["time_s"]).reshape(-1) >= times[-1] + dt - 2
        tail_clean = not reset[control_steps[tail]].any()
        tail_finite = bool(np.isfinite(physics["wheel_qd"][tail, i]).all())
        tail_spectrum = (
            spectrum_metrics(physics["wheel_qd"][tail, i], dt / (len(physics["time_s"]) / len(times)))
            if tail_clean and tail_finite
            else None
        )
        holding_indices = np.flatnonzero(mode == 2)
        holding_intervals = []
        for start, end in segments(mode == 2):
            cuts = [start, *(np.flatnonzero(reset[start : end - 1]) + start + 1).tolist(), end]
            for a, b in zip(cuts[:-1], cuts[1:], strict=True):
                holding_intervals.append(
                    dict(
                        start_s=float(times[a]),
                        duration_s=float((b - a) * dt),
                        net_displacement_m=float(
                            np.linalg.norm(rows["root_position"][b - 1, i, :2] - rows["root_position"][a, i, :2])
                        ),
                        ended_by="reset" if reset[b - 1] else MODES[mode[b]] if b < len(mode) else "end_of_test",
                    )
                )
        summary = dict(
            **case,
            evidence="natural_fsm" if case["fixture"] == "natural" else "forced_reference_isolation",
            resets=int(reset.sum()),
            state_fraction_after_settle={MODES[m]: float((mode[valid] == m).mean()) for m in range(4)},
            transition_counts={
                f"{a}->{b}": sum(t["before"] == a and t["after"] == b for t in transitions)
                for a in MODES
                for b in MODES
                if a != b
            },
            transitions=transitions,
            all_transitions=all_transitions,
            all_transition_counts={
                f"{a}->{b}": sum(t["before"] == a and t["after"] == b for t in all_transitions)
                for a in MODES
                for b in MODES
                if a != b
            },
            first_holding_time_s=float(times[holding_indices[0]]) if holding_indices.size else None,
            holding_intervals=holding_intervals,
            stop_segments=stop_records,
            recoveries=recoveries,
            stop_speed_mean_mps=float(speed[valid & stop].mean()) if (valid & stop).any() else None,
            stop_speed_max_mps=float(speed[valid & stop].max()) if (valid & stop).any() else None,
            whole_test_max_displacement_m=float(
                np.linalg.norm(rows["root_position"][:, i, :2] - rows["root_position"][0, i, :2], axis=1).max()
            )
            if not reset.any()
            else None,
            max_abs_tilt_deg=float(np.rad2deg(abs(rows["roll_pitch"][valid, i])).max()),
            wheel_speed_rms_radps=float(np.sqrt(np.mean(physics["wheel_qd"][pvalid, i] ** 2))),
            final_2s_wheel_speed_rms_radps=float(np.sqrt(np.mean(physics["wheel_qd"][tail, i] ** 2))),
            final_2s_velocity_spectrum={k: np.asarray(v).tolist() for k, v in tail_spectrum.items()}
            if tail_spectrum is not None
            else None,
            final_2s_spectrum_excluded_due_to_reset=not tail_clean,
            final_2s_spectrum_excluded_due_to_nonfinite=not tail_finite,
            nonfinite_physics_samples=int(
                (
                    ~np.isfinite(physics["wheel_qd"][:, i]).all(1)
                    | ~np.isfinite(requested).all(1)
                    | ~np.isfinite(applied).all(1)
                ).sum()
            ),
            requested_torque_peak_nm=float(abs(requested[pvalid]).max()),
            applied_torque_peak_nm=float(abs(applied[pvalid]).max()),
            whole_test_applied_torque_peak_nm=float(abs(applied).max()),
            whole_test_max_abs_tilt_deg=float(np.rad2deg(abs(rows["roll_pitch"][:, i])).max()),
            whole_test_torque_clipped_sample_fraction=float((abs(requested - applied) > 1e-5).mean()),
            torque_clipped_sample_fraction=float((abs(requested[pvalid] - applied[pvalid]) > 1e-5).mean()),
            applied_torque_step_max_nm=float(jump.max()) if jump.size else None,
            applied_torque_step_p99_nm=float(np.quantile(jump, 0.99)) if jump.size else None,
            target_induced_torque_jump_peak_nm=float(abs(rows["torque_target_jump"][valid, i]).max()),
            hip_abs_torque_mean_nm=float(abs(rows["hip_torque"][valid, i]).mean()),
        )
        waiting = valid & stop & (mode != 2)
        summary["entry_guard_rejection_fraction_while_waiting"] = (
            {
                name: float((~rows["entry_guard_ok"][waiting, i, k].astype(bool)).mean())
                for k, name in enumerate(ENTRY_GUARDS)
            }
            if waiting.any() and "entry_guard_ok" in rows
            else None
        )
        summaries.append(finite_json(summary))
    return summaries


def sensor_guard_checks(profile, delay_s, physics_dt, dt, rule="original"):
    """Actual controller with SYNTHETIC sensor signals; no physical-stability claim."""
    import torch

    results = []
    selected = TRANSITION_RULES[rule]

    def trial(name, key=None, value=0.0, holding=False, steps=None):
        c = make_controller(torch.zeros(1, 4), physics_dt, delay_s, profile, rule)
        x = dict(
            stop=torch.ones(1, dtype=torch.bool),
            gait_settled=torch.ones(1, dtype=torch.bool),
            q=torch.zeros(1, 4),
            wheel_velocity=torch.zeros(1, 4),
            leg_velocity=torch.zeros(1, 12),
            gyro=torch.zeros(1, 3),
            roll_pitch=torch.zeros(1, 2),
            dt=dt,
        )
        if holding:
            c.state.fill_(c.HOLDING)
        if key is not None:
            field, index = key
            x[field][:, index] = value
        for _ in range(steps or (math.ceil(profile["entry_dwell_s"] / dt) + 1)):
            c.update(**x)
        return int(c.state[0])

    entry_signals = (
        ("wheel", ("wheel_velocity", 0), "entry_wheel_speed"),
        ("leg", ("leg_velocity", 0), "entry_leg_speed"),
        ("gyro_xy", ("gyro", 0), "entry_gyro_xy"),
        ("gyro_z", ("gyro", 2), "entry_gyro_z"),
        ("tilt", ("roll_pitch", 0), "entry_tilt"),
    )
    for name, key, threshold in entry_signals:
        for factor, expected in ((0.99, 2), (1.01, 1)):
            if name == "wheel" and not selected["wheel_entry"]:
                expected = 2
            observed = trial(name, key, profile[threshold] * factor)
            results.append(
                dict(
                    name=f"entry_{name}_{factor}",
                    expected_mode=MODES[expected],
                    actual_mode=MODES[observed],
                    passed=observed == expected,
                )
            )
    exit_signals = (
        ("gyro", ("gyro", 0), "exit_gyro", profile["exit_dwell_s"][0]),
        ("wheel", ("wheel_velocity", 0), "exit_wheel_speed", profile["exit_dwell_s"][1]),
        ("displacement", ("q", 0), "exit_displacement", profile["exit_dwell_s"][2]),
        ("tilt", ("roll_pitch", 0), "exit_tilt", dt),
    )
    for name, key, threshold, dwell in exit_signals:
        for factor, expected in ((0.99, 2), (1.01, 3)):
            if (name == "wheel" and not selected["wheel_exit"]) or (
                name == "displacement" and not selected["displacement_exit"]
            ):
                expected = 2
            observed = trial(name, key, profile[threshold] * factor, True, math.ceil(dwell / dt))
            results.append(
                dict(
                    name=f"exit_{name}_{factor}",
                    expected_mode=MODES[expected],
                    actual_mode=MODES[observed],
                    passed=observed == expected,
                )
            )
        short_steps = math.ceil(dwell / dt) - 1
        if short_steps:
            observed = trial(name, key, profile[threshold] * 1.01, True, short_steps)
            results.append(
                dict(
                    name=f"exit_{name}_short_pulse",
                    expected_mode="Holding",
                    actual_mode=MODES[observed],
                    passed=observed == 2,
                )
            )
    entry_steps = math.ceil(profile["entry_dwell_s"] / dt)
    if entry_steps > 1:
        observed = trial("short_entry", steps=entry_steps - 1)
        results.append(
            dict(
                name="entry_short_dwell",
                expected_mode="Deceleration",
                actual_mode=MODES[observed],
                passed=observed == 1,
            )
        )
    # Alternating guard crossings must reset dwell, rather than accumulate time.
    c = make_controller(torch.zeros(1, 4), physics_dt, delay_s, profile, rule)
    state_history = []
    for step in range(max(20, 4 * entry_steps)):
        wheel_velocity = torch.full((1, 4), profile["entry_wheel_speed"] * (0.99 if step % 2 else 1.01))
        c.update(
            torch.ones(1, dtype=torch.bool),
            torch.ones(1, dtype=torch.bool),
            torch.zeros(1, 4),
            wheel_velocity,
            torch.zeros(1, 12),
            torch.zeros(1, 3),
            torch.zeros(1, 2),
            dt,
        )
        state_history.append(int(c.state[0]))
    # If entry dwell fits in one step, a single below-threshold reading legitimately enters.
    if entry_steps > 1:
        results.append(
            dict(
                name="entry_wheel_threshold_jitter",
                passed=(2 not in state_history) if selected["wheel_entry"] else (2 in state_history),
                wheel_entry_required=selected["wheel_entry"],
                modes=[MODES[m] for m in state_history],
            )
        )
    from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import effective_stop_command

    commands = torch.tensor([[0.049, 0, 0.099], [0.051, 0, 0], [0, 0, 0.101], [0.04, 0.04, 0]])
    actual_stop = effective_stop_command(commands).eq(0).all(1).tolist()
    results.append(
        dict(
            name="command_xy_norm_and_yaw_deadband",
            expected=[True, False, False, False],
            actual=actual_stop,
            passed=actual_stop == [True, False, False, False],
        )
    )
    return dict(
        source="synthetic_sensor_guard_checks_not_physics",
        transition_rule=rule,
        checks=results,
        all_passed=all(r["passed"] for r in results),
    )


def run(args, cfg, agent, cases, output):
    import gymnasium as gym
    import torch

    from isaaclab.app import launch_simulation

    from isaaclab_rl.entrypoints.common import close_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from s10_locomotion.baseline_runner import control_contract
    from s10_locomotion.sensor_diagnostics import control_snapshot
    from s10_locomotion.sensor_evaluation import configure_sensor_evaluation, nominal_actuators
    from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import SensorControlCommand, tensor
    from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import roll_pitch
    from s10_locomotion.training import create_playback_runner
    from s10_locomotion.wheel_control import WheelReferenceController

    class BenchmarkCommand(SensorControlCommand):
        def _resample_command(self, env_ids):
            self.requested[env_ids] = 0

        def _update_command(self):
            time_s = self._env.common_step_counter * self._env.step_dt
            self.set_command(np.stack([stimulus(c, time_s)[0] for c in cases]))
            super()._update_command()
            q = tensor(self.robot.data.joint_pos)[:, self.wheel_joint_ids]
            apply_reference_fixtures(self.controller, q, self.stop, self.fixture_latched, cases, time_s)

        def __init__(self, config, env):
            super().__init__(config, env)
            self.fixture_latched = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

        def reset(self, env_ids=None):
            from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import indices

            if hasattr(self, "fixture_latched"):
                self.fixture_latched[indices(self._env, env_ids)] = False
            return super().reset(env_ids)

    contract = control_contract(cfg)
    configure_sensor_evaluation(cfg, cases, args.seed)
    cfg.commands.base_velocity.class_type = BenchmarkCommand
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        schema="s10_wheel_transition_benchmark_1",
        task=args.task,
        seed=args.seed,
        source="trained_policy_natural_fsm" if args.checkpoint else "scripted_actions_nominal_leg_PD",
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
        benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        controller_sha256=hashlib.sha256(
            Path(sys.modules[WheelReferenceController.__module__].__file__).read_bytes()
        ).hexdigest(),
        transition_rule=args.transition_rule,
        transition_guards=TRANSITION_RULES[args.transition_rule],
        suite=args.suite,
        contract_note="control_contract includes the selected transition_rule; trained checkpoints must match it",
        policy_dt=cfg.sim.dt * cfg.decimation,
        physics_dt=cfg.sim.dt,
        control_contract=contract,
        cases=cases,
        conditions="nominal dynamics, sensor noise OFF, zero actuator delivery delay, battery midpoint",
        fixture_note="fixed/delayed cases override reference modes; natural cases never force entry",
        event_note="instantaneous root WORLD-axis velocity increment; not a sustained force/torque",
        interpretation="No automatic stability certificate. Scripted actions do not track command speed.",
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    guards = sensor_guard_checks(
        cfg.commands.base_velocity.stop_profile,
        cfg.commands.base_velocity.reference_delay_s,
        cfg.sim.dt,
        cfg.sim.dt * cfg.decimation,
        args.transition_rule,
    )
    (output / "guard_checks.json").write_text(json.dumps(guards, indent=2))
    if not guards["all_passed"]:
        raise RuntimeError(f"Sensor guard checks failed; see {output / 'guard_checks.json'}")
    args.visualizer = ["none"] if args.visualizer is None else args.visualizer
    args.video, args.video_length, args.real_time = False, None, False
    rows, physics, events = {}, {}, []

    def record(target, name, value):
        target.setdefault(name, []).append(value.detach().cpu().numpy().copy())

    with launch_simulation(cfg, args):
        env = gym.make(args.task, cfg=cfg)
        actuator = None
        try:
            base = env.unwrapped
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
            if not torch.equal(base.scene.terrain.terrain_types, torch.arange(len(cases), device=base.device)):
                raise RuntimeError("Benchmark terrain assignment differs from case order.")
            term = base.command_manager.get_term("base_velocity")
            action_term = base.action_manager.get_term("wheel")
            actuator = term.robot.actuators["wheel"]
            nominal_actuators(base)
            policy = None
            if args.checkpoint:
                runner = create_playback_runner(wrapped, agent)
                runner.load(str(args.checkpoint), map_location=wrapped.device)
                policy = runner.get_inference_policy(device=wrapped.device)
            control_step = 0

            def capture(before, after, qd, requested, applied, damping):
                record(physics, "time_s", torch.tensor([(base._sim_step_counter - 1) * cfg.sim.dt]))
                record(physics, "control_step", torch.tensor([control_step]))
                for name, value in dict(
                    wheel_qd=qd,
                    requested_torque=requested,
                    applied_torque=applied,
                    target=action_term.processed_actions,
                    reference_used=action_term.reference_used,
                    mode=term.controller.state,
                    wheel_q=tensor(term.robot.data.joint_pos)[:, term.wheel_joint_ids],
                ).items():
                    record(physics, name, value)

            actuator.diagnostic_callback = capture
            obs = wrapped.get_observations()
            applied_events = [False] * len(cases)
            with torch.inference_mode():
                for control_step in range(round(DURATION_S / base.step_dt)):
                    time_s = control_step * base.step_dt
                    changed = False
                    for i, case in enumerate(cases):
                        mode = int(term.controller.state[i])
                        if not event_due(case, time_s, mode, applied_events[i]):
                            continue
                        velocity = tensor(term.robot.data.root_vel_w)[i : i + 1].clone()
                        _, kind, delta = case["event"]
                        velocity[:, 0 if kind == "linear_world_x" else 3] += delta
                        term.robot.write_root_velocity_to_sim_index(
                            root_velocity=velocity, env_ids=torch.tensor([i], device=base.device)
                        )
                        applied_events[i] = changed = True
                        events.append(
                            dict(
                                case_index=i,
                                time_s=time_s,
                                kind=kind,
                                delta=delta,
                                mode_before=MODES[mode],
                                status="applied",
                            )
                        )
                    if changed:
                        base.obs_buf = base.observation_manager.compute(update_history=False)
                        obs = wrapped.get_observations()
                    record(rows, "time_s", torch.tensor([time_s]))
                    for name, value in control_snapshot(base).items():
                        record(rows, name, value)
                    data = term.robot.data
                    gyro = tensor(data.root_ang_vel_b)
                    wheel_qd = tensor(data.joint_vel)[:, term.wheel_joint_ids]
                    leg_qd = tensor(data.joint_vel)[:, term.leg_ids]
                    guard_args = (term.gait_amplitude <= 0, wheel_qd, leg_qd, gyro, roll_pitch(data))
                    entry_guards = term.controller.entry_guard_flags(*guard_args)
                    record(
                        rows,
                        "entry_guard_raw_ok",
                        WheelReferenceController.entry_guard_flags(term.controller, *guard_args),
                    )
                    record(
                        rows,
                        "recovery_signal",
                        term.controller.recovery_guard_flags(
                            tensor(data.joint_pos)[:, term.wheel_joint_ids], wheel_qd, gyro
                        ),
                    )
                    record(
                        rows,
                        "recovery_signal_raw",
                        WheelReferenceController.recovery_guard_flags(
                            term.controller, tensor(data.joint_pos)[:, term.wheel_joint_ids], wheel_qd, gyro
                        ),
                    )
                    record(rows, "held_q", term.controller.hold)
                    record(rows, "gyro", gyro)
                    record(rows, "leg_qd", leg_qd)
                    record(rows, "entry_guard_ok", entry_guards)
                    record(rows, "ready_age", term.controller.ready_age)
                    record(rows, "exit_age", term.controller.exit_age)
                    if policy is None:
                        action = torch.zeros(len(cases), 16, device=base.device)
                        action[:, 12:] = action.new_tensor([stimulus(c, time_s)[1] for c in cases])[:, None]
                    else:
                        action = policy(obs)
                    record(rows, "action", action)
                    obs, _, dones, _ = wrapped.step(action)
                    record(rows, "reset", dones)
                    jump = action_term.torque_target_jump.clone()
                    jump[dones.bool()] = 0
                    record(rows, "torque_target_jump", jump)
                    if dones.any():
                        nominal_actuators(base)
                    if policy is not None:
                        policy.reset(dones)
            for i, case in enumerate(cases):
                if case["event"] and not applied_events[i]:
                    events.append(dict(case_index=i, status="not_applied_no_holding_after_event_time"))
        finally:
            if actuator is not None and hasattr(actuator, "diagnostic_callback"):
                del actuator.diagnostic_callback
            close_env(env)
    arrays = {k: np.stack(v) for k, v in rows.items()}
    physical = {k: np.stack(v) for k, v in physics.items()}
    np.savez_compressed(output / "trace.npz", **arrays)
    np.savez_compressed(output / "physics.npz", **physical)
    (output / "events.json").write_text(json.dumps(events, indent=2))
    summary = summarize(arrays, physical, cases, metadata["policy_dt"])
    for i, row in enumerate(summary):
        row["events"] = [e for e in events if e["case_index"] == i]
        row["coverage"] = dict(
            holding_observed=row["first_holding_time_s"] is not None,
            recovery_observed=bool(row["recoveries"]),
            scheduled_event_applied=applied_events[i] if cases[i]["event"] else None,
        )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    lines = [
        "# Wheel PD / transition benchmark",
        "",
        f"Source: {metadata['source']}",
        f"Transition rule: {args.transition_rule}; {TRANSITION_RULES[args.transition_rule]}",
        "",
        "Forced reference cases are isolation diagnostics; no automatic pass/fail for physical stability.",
        "",
        "|Case|Slope °|Fixture|Resets|Hold fraction|Stop mean m/s|Peak torque Nm|Clipped fraction|",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        speed = r["stop_speed_mean_mps"]
        speed_text = "n/a" if speed is None else f"{speed:.4f}"
        torque_text = "n/a" if r["applied_torque_peak_nm"] is None else f"{r['applied_torque_peak_nm']:.3f}"
        lines.append(
            f"|{r['name']}|{r['angle']:g}|{r['fixture']}|{r['resets']}|"
            f"{r['state_fraction_after_settle']['Holding']:.3f}|"
            f"{speed_text}|{torque_text}|{r['torque_clipped_sample_fraction']:.3f}|"
        )
    lines.extend(("", "## Coverage gaps", ""))
    for r in summary:
        if r["fixture"] == "natural" and not r["coverage"]["holding_observed"]:
            lines.append(f"- {r['name']} at {r['angle']:g} degrees: Holding not observed.")
            reasons = r["entry_guard_rejection_fraction_while_waiting"]
            if reasons:
                lines.append(
                    "  Guard rejection fractions while waiting: "
                    + ", ".join(f"{name}={fraction:.3f}" for name, fraction in reasons.items())
                )
        if r["coverage"]["scheduled_event_applied"] is False:
            lines.append(f"- {r['name']} at {r['angle']:g} degrees: scheduled Holding disturbance NOT applied.")
        if r["nonfinite_physics_samples"]:
            lines.append(f"- {r['name']} at {r['angle']:g} degrees: NONFINITE physics samples recorded.")
    lines.extend(
        (
            "",
            "## Natural transitions including the first two seconds",
            "",
            "|Case|Slope °|First Holding s|Holding→Recovery|Recovery→Holding|Whole-test peak Nm|",
            "|---|---:|---:|---:|---:|---:|",
        )
    )
    for r in summary:
        if r["fixture"] != "natural":
            continue
        first = r["first_holding_time_s"]
        first_text = "not entered" if first is None else f"{first:.2f}"
        counts = r["all_transition_counts"]
        peak = r["whole_test_applied_torque_peak_nm"]
        peak_text = "n/a" if peak is None else f"{peak:.3f}"
        lines.append(
            f"|{r['name']}|{r['angle']:g}|{first_text}|{counts['Holding->Recovery']}|"
            f"{counts['Recovery->Holding']}|{peak_text}|"
        )
    (output / "report.md").write_text("\n".join(lines) + "\n")
    print(f"Wheel PD / transition results: {output}")


def main(argv=None):
    from isaaclab.app import add_launcher_args

    from isaaclab_tasks.utils import resolve_task_config

    from s10_locomotion.playback import validate_checkpoint_revision
    from s10_locomotion.validation.training_guard import active_training

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=[f"Research-S10-Stage1V17-{m}" for m in ("Drive", "Walk")],
        default="Research-S10-Stage1V17-Drive",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--angles", type=float, nargs="+", default=[0, 8, -8, 15, -15])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wheel-stiffness", type=float)
    parser.add_argument("--wheel-damping", type=float)
    parser.add_argument("--reference-delay", type=float)
    parser.add_argument(
        "--stop-profile", type=Path, help="JSON with selected stop_profile overrides; angles in radians"
    )
    sweep_group = parser.add_mutually_exclusive_group()
    sweep_group.add_argument("--sweep", action="store_true", help="Six serial gain/delay candidates")
    sweep_group.add_argument("--transition-sweep", action="store_true", help="Five serial transition-rule candidates")
    parser.add_argument(
        "--transition-rule",
        choices=tuple(TRANSITION_RULES),
        help="Default: the Task's selected rule; checkpoint must match",
    )
    parser.add_argument("--suite", choices=("pd", "transitions"), default="pd")
    parser.add_argument("--plan", action="store_true", help="Print plan only; no simulation or output files")
    add_launcher_args(parser)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    if args.checkpoint and (
        args.sweep
        or args.transition_sweep
        or args.stop_profile
        or any(v is not None for v in (args.wheel_stiffness, args.wheel_damping, args.reference_delay))
    ):
        parser.error("Trained checkpoints require their original controller; no gain/guard/delay overrides.")
    if args.sweep and any(v is not None for v in (args.wheel_stiffness, args.wheel_damping, args.reference_delay)):
        parser.error("Use --sweep OR explicit gain/delay overrides.")
    if args.transition_sweep and args.transition_rule is not None:
        parser.error("Use --transition-sweep OR a single --transition-rule.")
    if args.transition_sweep:
        args.suite = "transitions"
    # --plan stdout remains valid JSON despite the upstream resolver's info prints.
    with redirect_stdout(sys.stderr if args.plan else sys.stdout):
        cfg, agent = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=())
    if args.transition_rule is None:
        args.transition_rule = cfg.commands.base_velocity.transition_rule
    cfg.commands.base_velocity.transition_rule = args.transition_rule
    cfg.controller_variant = "C"
    wheel = cfg.scene.robot.actuators["wheel"]
    if args.wheel_stiffness is not None:
        wheel.stiffness = args.wheel_stiffness
    if args.wheel_damping is not None:
        wheel.damping = args.wheel_damping
    if args.reference_delay is not None:
        cfg.commands.base_velocity.reference_delay_s = args.reference_delay
    if args.stop_profile:
        changes = json.loads(args.stop_profile.read_text())
        if not isinstance(changes, dict) or changes.keys() - cfg.commands.base_velocity.stop_profile.keys():
            parser.error("--stop-profile must contain only known stop_profile keys.")
        cfg.commands.base_velocity.stop_profile = {**cfg.commands.base_velocity.stop_profile, **changes}
    cfg.validate()
    if args.checkpoint:
        validate_checkpoint_revision(args.checkpoint, cfg)
    try:
        cases = benchmark_cases(args.angles, args.repeats, bool(args.checkpoint), args.suite == "transitions")
    except ValueError as error:
        parser.error(str(error))
    candidates = [
        ("baseline", 10, 0.25, 0.005),
        ("kp5", 5, 0.25, 0.005),
        ("kp20", 20, 0.25, 0.005),
        ("kd0125", 10, 0.125, 0.005),
        ("kd05", 10, 0.5, 0.005),
        ("delay15ms", 10, 0.25, 0.015),
    ]
    if args.transition_sweep:
        candidates = [
            (rule, wheel.stiffness, wheel.damping, cfg.commands.base_velocity.reference_delay_s)
            for rule in TRANSITION_RULES
        ]
    if args.plan:
        print(
            json.dumps(
                dict(
                    task=args.task,
                    case_count=len(cases),
                    duration_s=DURATION_S,
                    learned_policy=bool(args.checkpoint),
                    cases=cases,
                    gains=dict(
                        kp=wheel.stiffness,
                        kd=wheel.damping,
                        reference_delay_s=cfg.commands.base_velocity.reference_delay_s,
                    ),
                    sweep_candidates=candidates if args.sweep else None,
                    transition_rule=args.transition_rule,
                    transition_guards=TRANSITION_RULES[args.transition_rule],
                    suite=args.suite,
                    transition_sweep_candidates=TRANSITION_RULES if args.transition_sweep else None,
                ),
                indent=2,
            )
        )
        return
    if args.output.exists():
        parser.error("Use a new output directory; existing results are never overwritten.")
    if active_training():
        parser.error("학습 중에는 별도 물리 검사를 시작하지 않습니다.")
    if args.sweep or args.transition_sweep:
        args.output.mkdir(parents=True, exist_ok=False)
        if args.transition_sweep:
            (args.output / "transition_sweep_plan.json").write_text(
                json.dumps(
                    dict(
                        task=args.task,
                        rules=TRANSITION_RULES,
                        candidates=candidates,
                        cases=cases,
                        stop_profile=cfg.commands.base_velocity.stop_profile,
                        seed=args.seed,
                    ),
                    indent=2,
                )
            )
        script = Path(__file__).resolve().parents[2] / "scripts" / "check_wheel_transitions.py"
        for name, kp, kd, delay in candidates:
            command = [
                sys.executable,
                str(script),
                *child_arguments(argv, args.output / name, kp, kd, delay, rule=name if args.transition_sweep else None),
            ]
            print(f"Running candidate {name}", flush=True)
            subprocess.run(command, check=True)
        fields = (
            "candidate",
            "kp",
            "kd",
            "delay_s",
            "name",
            "angle",
            "repeat",
            "fixture",
            "resets",
            "stop_speed_mean_mps",
            "wheel_speed_rms_radps",
            "final_2s_wheel_speed_rms_radps",
            "applied_torque_peak_nm",
            "torque_clipped_sample_fraction",
            "applied_torque_step_max_nm",
        )
        extra_fields = (
            (
                "first_holding_time_s",
                "holding_to_recovery_count",
                "recovery_to_holding_count",
                "whole_test_max_displacement_m",
                "whole_test_applied_torque_peak_nm",
                "whole_test_max_abs_tilt_deg",
                "whole_test_torque_clipped_sample_fraction",
                "scheduled_event_applied",
            )
            if args.transition_sweep
            else ()
        )
        with (args.output / "comparison.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields + extra_fields)
            writer.writeheader()
            for name, kp, kd, delay in candidates:
                for row in json.loads((args.output / name / "summary.json").read_text()):
                    entry = dict(candidate=name, kp=kp, kd=kd, delay_s=delay)
                    entry.update({k: row[k] for k in fields[4:]})
                    if args.transition_sweep:
                        counts = row["all_transition_counts"]
                        entry.update(
                            first_holding_time_s=row["first_holding_time_s"],
                            holding_to_recovery_count=counts["Holding->Recovery"],
                            recovery_to_holding_count=counts["Recovery->Holding"],
                            whole_test_max_displacement_m=row["whole_test_max_displacement_m"],
                            whole_test_applied_torque_peak_nm=row["whole_test_applied_torque_peak_nm"],
                            whole_test_max_abs_tilt_deg=row["whole_test_max_abs_tilt_deg"],
                            whole_test_torque_clipped_sample_fraction=row["whole_test_torque_clipped_sample_fraction"],
                            scheduled_event_applied=row.get("coverage", {}).get("scheduled_event_applied"),
                        )
                    writer.writerow(entry)
        print(f"Candidate comparison: {args.output / 'comparison.csv'}")
        return
    run(args, cfg, agent, cases, args.output)
