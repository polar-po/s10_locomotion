"""Explicitly invoked physical checks and fixed-command sensor-history evaluation.

Without --checkpoint: scripted wheel residuals and nominal leg PD, not a policy.
With --checkpoint: the same sensor controller, a trained policy, and research
commands. This module is never called by training or by CPU unit tests.
"""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints.common import close_env
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from isaaclab_tasks.utils import resolve_task_config

from s10_locomotion.baseline_runner import control_contract
from s10_locomotion.evaluation import InclineCfg
from s10_locomotion.playback import validate_checkpoint_revision
from s10_locomotion.research_cases import command_at, research_cases
from s10_locomotion.sensor_diagnostics import control_snapshot
from s10_locomotion.sensor_metric_analysis import analyze_sensor_trace
from s10_locomotion.tasks.locomotion.config.s10.stage1.events import TerrainSafeRootReset
from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import SensorControlCommand, tensor
from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import LowRoughTerrainCfg
from s10_locomotion.training import create_playback_runner
from s10_locomotion.validation.training_guard import active_training


class FixedSensorCommand(SensorControlCommand):
    def _resample_command(self, env_ids):
        self.requested[env_ids] = 0

    def _update_command(self):
        time_s = self._env.common_step_counter * self._env.step_dt
        self.set_command(np.stack([command_at(case, time_s) for case in self.cfg.fixed_cases]))
        super()._update_command()


def bench_cases(repeats=1):
    cases = []
    for angle in (0, 8, -8, 15, -15):
        for name, command, push in (
            ("stop", (0, 0, 0), False),
            ("move_stop_restart", (0.3, 0, 0), False),
            ("stop_push", (0, 0, 0), True),
        ):
            for repeat in range(repeats):
                cases.append(
                    dict(
                        name=name,
                        command=command,
                        angle=angle,
                        terrain="slope" if angle else "flat",
                        amplitude=0,
                        repeat=repeat,
                        profile="reverse",
                        duration_s=22,
                        push_s=10.0 if push else None,
                        push_delta_mps=0.12 if push else 0,
                    )
                )
    return cases


def configure_sensor_evaluation(cfg, cases, seed=42):
    cfg.validate()
    cfg.seed = seed
    cfg.scene.num_envs = len(cases)
    cfg.episode_length_s = max(case["duration_s"] for case in cases) + 10
    generator = cfg.scene.terrain.terrain_generator
    generator.size = (40.0, 8.0)
    generator.num_rows, generator.num_cols = 1, len(cases)
    generator.seed, generator.use_cache, generator.border_width = seed, False, 0
    generator.curriculum = True  # deterministic one environment per column
    generator.sub_terrains = {
        f"case_{i}": (
            LowRoughTerrainCfg(
                proportion=1 / len(cases),
                amplitude_range=(case["amplitude"], case["amplitude"]),
                noise_range=(-case["amplitude"], case["amplitude"]),
                noise_step=0.001,
                downsampled_scale=0.20,
                border_width=0.25,
            )
            if case["terrain"] == "low_rough"
            else InclineCfg(proportion=1 / len(cases), angle_degrees=case["angle"])
        )
        for i, case in enumerate(cases)
    }
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.curriculum.terrain_levels = None
    cfg.commands.base_velocity.class_type = FixedSensorCommand
    cfg.commands.base_velocity.fixed_cases = cases
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.enable_corruption = False
    # Keep configured actuator contract; override sampled motor DR at runtime.
    for name in list(vars(cfg.events)):
        if name not in ("randomize_reset_base", "randomize_reset_joints"):
            setattr(cfg.events, name, None)
    reset = cfg.events.randomize_reset_base
    reset.func = TerrainSafeRootReset
    reset.params = {"pose_range": {}, "velocity_range": {}}
    cfg.events.randomize_reset_joints.params["position_range"] = (0.0, 0.0)
    cfg.terminations.time_out = None


def nominal_actuators(env):
    """Remove sampled actuator DR without rewriting the saved policy contract."""
    for actuator in env.scene["robot"].actuators.values():
        actuator.random_stiffness.copy_(actuator.stiffness)
        actuator.random_damping.copy_(actuator.damping)
        actuator.motor_strength.fill_(1)
        actuator.pos_bias.zero_()
        # Keep the documented torque-speed model at the midpoint battery factor.
        actuator.t_n_vel.fill_(sum(actuator.cfg.t_n_vel_range) / 2)
        actuator._saturation_effort.copy_(actuator.actuator_effort_limit / (1 - actuator.t_n_vel))
        for buffer in (
            actuator.positions_delay_buffer,
            actuator.velocities_delay_buffer,
            actuator.efforts_delay_buffer,
        ):
            buffer.set_time_lag(0)


def summarize_sensor_trace(rows, cases, dt):
    result = []
    for i, case in enumerate(cases):
        command = rows["command_body"][:, i]
        velocity = rows["velocity_body"][:, i]
        stop = (np.linalg.norm(command[:, :2], axis=1) < 0.05) & (abs(command[:, 2]) < 0.10)
        reset = rows["reset"][:, i].astype(bool)
        position = rows["root_position"][:, i]
        # Stop displacement is measured within each contiguous, non-reset segment.
        origin, drift = None, []
        for j in range(len(stop)):
            if not stop[j] or (j and reset[j - 1]):
                origin = None
            if stop[j]:
                if origin is None:
                    origin = position[j, :2].copy()
                drift.append(float(np.linalg.norm(position[j, :2] - origin)))
        error = velocity - command
        result.append(
            {
                **case,
                "resets": int(reset.sum()),
                "coordinate_frame": "body",
                "tracking_rmse_vx_vy_yaw": np.sqrt(np.mean(error**2, axis=0)).tolist(),
                "tracking_rmse_units": ["m/s", "m/s", "rad/s"],
                "moving_tracking_rmse_vx_vy_yaw": np.sqrt(np.mean(error[~stop] ** 2, axis=0)).tolist()
                if (~stop).any()
                else None,
                "stop_speed_mean_mps": float(np.linalg.norm(velocity[stop, :2], axis=1).mean()) if stop.any() else None,
                "stop_segment_max_displacement_m": max(drift, default=None),
                "holding_fraction": float((rows["mode"][:, i, 0] == 2).mean()),
                "recovery_fraction": float((rows["mode"][:, i, 0] == 3).mean()),
                "max_abs_tilt_deg": float(np.rad2deg(abs(rows["roll_pitch"][:, i])).max()),
                "hip_abs_torque_mean_nm": float(abs(rows["hip_torque"][:, i]).mean()),
                "front_rear_width_mean_m": rows["width"][:, i].mean(axis=0).tolist(),
                "max_unclipped_torque_target_jump_nm": float(abs(rows["torque_target_jump"][:, i]).max()),
                "duration_s": len(stop) * dt,
                "diagnostics": analyze_sensor_trace(rows, i, dt),
            }
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=("Research-S10-Stage1V17-Drive", "Research-S10-Stage1V17-Walk", "Research-S10-Stage1V18-Drive"),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--variant", choices=("A", "B", "C"), default="C")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--category", choices=("tracking", "standing", "gait", "all"), default="all")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wheel-stiffness", type=float, default=None)
    parser.add_argument("--wheel-damping", type=float, default=None)
    parser.add_argument("--reference-delay", type=float, default=None)
    parser.add_argument("--physics-trace", action="store_true")
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.output.exists():
        parser.error("Use positive repeats and a new output directory.")
    if active_training():
        parser.error("학습 중에는 별도 물리 검사를 시작하지 않습니다.")
    if args.checkpoint is not None and any(
        value is not None for value in (args.wheel_stiffness, args.wheel_damping, args.reference_delay)
    ):
        parser.error("Gain/delay sweeps use scripted actions without a trained checkpoint.")
    cfg, agent = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=())
    cfg.controller_variant = args.variant
    if args.wheel_stiffness is not None:
        cfg.scene.robot.actuators["wheel"].stiffness = args.wheel_stiffness
    if args.wheel_damping is not None:
        cfg.scene.robot.actuators["wheel"].damping = args.wheel_damping
    if args.reference_delay is not None:
        cfg.commands.base_velocity.reference_delay_s = args.reference_delay
    cfg.validate()
    if args.checkpoint is not None:
        validate_checkpoint_revision(args.checkpoint, cfg)
    cases = (
        research_cases(cfg.commands.base_velocity.walking, repeats=args.repeats, category=args.category)
        if args.checkpoint
        else bench_cases(args.repeats)
    )
    metadata = {
        "schema": "s10_sensor_control_1",
        "task": args.task,
        "variant": args.variant,
        "transition_rule": cfg.commands.base_velocity.transition_rule,
        "seed": args.seed,
        "policy_dt": cfg.sim.dt * cfg.decimation,
        "physics_dt": cfg.sim.dt,
        "velocity_axes": ["vx_body_mps", "vy_body_mps", "yaw_body_radps"],
        "source": "trained_policy" if args.checkpoint else "scripted_actions_nominal_leg_PD",
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
        "conditions": (
            "nominal dynamics; no observation noise; zero actuator target delay; battery midpoint; scheduled push only"
        ),
        "control_contract": control_contract(cfg),
        "cases": cases,
        "interpretation": (
            "Numerical physical check, not a learned performance claim or automatic stability certificate."
        ),
    }
    configure_sensor_evaluation(cfg, cases, args.seed)
    args.visualizer = ["none"] if args.visualizer is None else args.visualizer
    args.video, args.video_length, args.real_time = False, None, False
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    rows, physics = {}, {}
    with launch_simulation(cfg, args):
        env = gym.make(args.task, cfg=cfg)
        try:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
            base = env.unwrapped
            expected = torch.arange(len(cases), device=base.device)
            if not torch.equal(base.scene.terrain.terrain_types, expected):
                raise RuntimeError("Benchmark terrain-column assignment differs from case order.")
            policy = None
            if args.checkpoint:
                runner = create_playback_runner(wrapped, agent)
                runner.load(str(args.checkpoint), map_location=wrapped.device)
                policy = runner.get_inference_policy(device=wrapped.device)
            nominal_actuators(base)
            term = base.command_manager.get_term("base_velocity")
            action_term = base.action_manager.get_term("wheel")
            actuator = base.scene["robot"].actuators["wheel"]

            def record(target, name, value):
                target.setdefault(name, []).append(value.detach().cpu().numpy().copy())

            def capture_physics(before, after, qd, requested, applied, damping):
                record(physics, "time_s", torch.tensor([(base._sim_step_counter - 1) * cfg.sim.dt]))
                record(physics, "wheel_q", tensor(term.robot.data.joint_pos)[:, term.wheel_joint_ids])
                for name, value in {
                    "wheel_qd": qd,
                    "requested_torque": requested,
                    "applied_torque": applied,
                    "reference_used": action_term.reference_used,
                    "target": action_term.processed_actions,
                    "position_mapping": action_term.position_mapping,
                    "episode_step": base.episode_length_buf,
                    "mode": term.controller.state,
                }.items():
                    record(physics, name, value)

            if args.physics_trace:
                actuator.diagnostic_callback = capture_physics
            obs = wrapped.get_observations()
            pushed = torch.zeros(len(cases), dtype=torch.bool, device=base.device)
            with torch.inference_mode():
                for step in range(round(max(c["duration_s"] for c in cases) / base.step_dt)):
                    time_s = step * base.step_dt
                    push = torch.tensor(
                        [c["push_s"] is not None and time_s >= c["push_s"] for c in cases], device=base.device
                    )
                    push &= ~pushed
                    if push.any():
                        ids = push.nonzero().flatten()
                        data = term.robot.data
                        velocity = tensor(data.root_vel_w)[ids].clone()
                        velocity[:, 0] += velocity.new_tensor([c["push_delta_mps"] for c in cases])[ids]
                        term.robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
                        pushed |= push
                        # A linear-velocity impulse changes privileged truth only
                        # at this instant. Do not advance the clock/FSM twice.
                        base.obs_buf = base.observation_manager.compute(update_history=False)
                        obs = wrapped.get_observations()
                    for name, value in control_snapshot(base).items():
                        record(rows, name, value)
                    if policy is not None:
                        action = policy(obs)
                    else:
                        action = torch.zeros(len(cases), 16, device=base.device)
                        # Open-loop equal wheel residual. No fitted or learned controller.
                        direction = torch.sign(term.command[:, 0])
                        action[:, 12:] = -0.20 * direction[:, None]
                    obs, _, dones, _ = wrapped.step(action)
                    record(rows, "reset", dones)
                    jump = action_term.torque_target_jump.clone()
                    jump[dones.bool()] = 0  # reset cleared the processed action
                    record(rows, "torque_target_jump", jump)
                    if dones.any():
                        nominal_actuators(base)
                    if policy is not None:
                        policy.reset(dones)
        finally:
            if "actuator" in locals() and hasattr(actuator, "diagnostic_callback"):
                del actuator.diagnostic_callback
            close_env(env)
    arrays = {name: np.stack(value) for name, value in rows.items()}
    np.savez_compressed(args.output / "trace.npz", **arrays)
    (args.output / "summary.json").write_text(
        json.dumps(summarize_sensor_trace(arrays, cases, metadata["policy_dt"]), indent=2)
    )
    if physics:
        np.savez_compressed(args.output / "physics.npz", **{k: np.stack(v) for k, v in physics.items()})
    print(f"Physical/evaluation results ({args.task}): {args.output}")
