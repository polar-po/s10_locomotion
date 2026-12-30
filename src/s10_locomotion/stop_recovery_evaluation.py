"""Batched, repeatable stop/recovery evaluation, separate from training/control."""

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import traceback
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path

import numpy as np

from s10_locomotion import stop_recovery_holding as bench
from s10_locomotion.stop_recovery_analysis import (
    CRITERIA,
    analyze_case,
    mode_switches,
    wheel_torque_metrics,
    write_csv,
    write_diagnostic_plots,
    write_report,
)
from s10_locomotion.stop_recovery_brake import (
    BLEND_S,
    HOLDING_BLEND_CONTROLLERS,
    LEG_CONTROLLERS,
    RECOVERY_GYRO_XY,
    RECOVERY_KP_SCALE,
    STOP_CONTROLLERS,
)
from s10_locomotion.stop_recovery_cases import (
    PROTOCOL,
    TERRAINS,
    all_profiles,
    batches,
    command_at,
    make_cases,
    protocol_digest,
    suite_profiles,
    surface_heights,
    walk_mode_at,
)

HOLD_TASKS = tuple(f"Research-S10-Stage1V{v}-Drive" for v in (21, 22, 23, 24, 25, 26))

RATE_TRIALS = {"obs_rate20": 0.020, "obs_rate40": 0.040}
WALK_TASK = "Research-S10-Stage1V25-Walk"
WALK_V26 = "Research-S10-Stage1V26-Walk"
WALK_V27 = "Research-S10-Stage1V27-Walk"
WALK_V28 = "Research-S10-Stage1V28-Walk"
WALK_TASKS = (WALK_TASK, WALK_V26, WALK_V27, WALK_V28)
UNIFIED_TASK = "Research-S10-Stage2V1-Unified"
UNIFIED_V3_TASK = "Research-S10-Stage2V3-Unified"
UNIFIED_TASKS = {UNIFIED_TASK: 1, UNIFIED_V3_TASK: 3}
SENSOR_TRIALS = {
    "obs_gyro": "base_ang_vel",
    "obs_gravity": "projected_gravity",
    "obs_position": "joint_pos",
    "obs_velocity": "joint_vel",
}

DECELERATION_NOISE = {
    "mean": (0.0, 0.0),
    "sampled": (0.5, 1.0),  # legacy comparison outside V19
    "legacy_sampled": (0.5, 1.0),
    "low_leg": (0.25, 1.0),
    "low_wheel": (0.5, 0.25),
}


def sampled_noise(cfg, infos):
    """Resolve phase-specific scales on a copy so the fixed evaluation map and command remain unchanged."""
    if cfg.stage1_revision not in (19, 20, 21, 22, 23, 24, 25, 26, 27, 28):
        return DECELERATION_NOISE["sampled"]
    from s10_locomotion.baseline_runner import V19_DECELERATION_SCALE, restore_v19_profile

    if infos is None:  # --plan without a checkpoint
        return (V19_DECELERATION_SCALE, V19_DECELERATION_SCALE)
    training = copy.deepcopy(cfg)
    restore_v19_profile(training, infos)
    if not training.balanced_training:
        return (1.0, 1.0)
    scale = training.deceleration_noise_scale
    return (training.leg_noise_scales[1], 1.0) if scale is None else (scale, scale)


def noise_scales(args, preset):
    if preset == "sampled":
        return getattr(args, "sampled_scales", DECELERATION_NOISE[preset])
    return DECELERATION_NOISE[preset]


def deceleration_action_sampler(policy, action_manager, device, seed, preset, scales=None):
    """Use matched Gaussian draws only during post-motion Deceleration."""
    import torch
    from rsl_rl.modules.distribution import GaussianDistribution

    from s10_locomotion.wheel_control import WheelReferenceController

    distribution = policy.distribution
    if not isinstance(distribution, GaussianDistribution) or policy.is_recurrent:
        raise ValueError("The deceleration comparison requires a feed-forward Gaussian Actor.")
    leg_scale, wheel_scale = scales if scales is not None else DECELERATION_NOISE[preset]
    by_term = {"joint_pos": leg_scale, "wheel": wheel_scale}
    factors = torch.tensor(
        [
            by_term.get(term, 0.0)
            for term, dim in zip(action_manager.active_terms, action_manager.action_term_dim, strict=True)
            for _ in range(dim)
        ],
        device=device,
    )
    generator = torch.Generator(device=device).manual_seed(seed)

    def sample(obs, state, stop, has_moved):
        mean = policy(obs)
        active = has_moved & stop & (state == WheelReferenceController.DECELERATION)
        distribution.update(mean)
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator) * distribution.std
        return torch.where(active[:, None], mean + factors * noise, mean), active & (preset != "mean")

    return sample


def holding_action_sampler(policy, term, device, seed, settings):
    """Inject action noise only while the actor owns the legs in Wheel Holding."""
    import torch
    from rsl_rl.modules.distribution import GaussianDistribution

    distribution = policy.distribution
    if not isinstance(distribution, GaussianDistribution) or policy.is_recurrent:
        raise ValueError("Holding noise requires a feed-forward Gaussian Actor.")
    generator = torch.Generator(device=device).manual_seed(seed)

    def sample(obs):
        mean = policy(obs)
        distribution.update(mean)
        h = term.full_hold
        h.policy_mean = mean[:, :12]
        lo, hi = settings["taper_start_s"], settings["taper_end_s"]
        fade = ((h.seconds - lo) / (hi - lo)).clamp(0, 1)
        scale = settings["start"] + fade * (settings["noise_floor"] - settings["start"])
        owned = term.controller.holding
        if not getattr(h, "active_legs", False):
            owned = owned & ~h.active
        scale = torch.where(owned, scale, 0.0)
        noise = torch.randn(mean[:, :12].shape, dtype=mean.dtype, device=device, generator=generator)
        action = mean.clone()
        action[:, :12] += noise * distribution.std[:, :12] * scale[:, None]
        return action, scale

    return sample


def configure_mode_sequence(cases, mode, switches, dt):
    """Store the actual policy ticks in the protocol and check each constant command/mode interval."""
    from s10_locomotion.tasks.locomotion.config.s10.stage2.mode_transition import DRIVE_LIMITS, WALK_LIMITS

    duration = min(case["duration_s"] for case in cases)
    if any(not 0 < t < duration for t in switches):
        raise ValueError("Each --switch-at time must be positive and inside every selected history.")
    ticks = [math.ceil((t - 1e-8) / dt) for t in switches]
    if any(b <= a for a, b in zip([0, *ticks], [*ticks, round(duration / dt)], strict=True)):
        raise ValueError("--switch-at requires increasing times on distinct policy steps before the end.")
    times = [tick * dt for tick in ticks]
    for case in cases:
        case.update(locomotion_mode=mode, switch_at_s=times)
        boundaries = {0.0, *times, *(p["end_s"] for p in case["phases"][:-1])}
        for t in sorted(boundaries):
            walk = walk_mode_at(case, t)
            limits = np.asarray(WALK_LIMITS if walk else DRIVE_LIMITS, dtype=np.float32)
            if np.any(np.abs(command_at(case, t)) > limits):
                name = "Walk" if walk else "Drive"
                raise ValueError(f"Protocol command exceeds {name} bounds at {t:g} s in {case['id']}.")


def evaluation_components(*, unified=False):
    """Import simulator-facing classes lazily; --help/analysis stay lightweight."""
    import trimesh

    from isaaclab.envs.mdp import reset_root_state_uniform
    from isaaclab.terrains import MeshPlaneTerrainCfg
    from isaaclab.utils import configclass
    from isaaclab.utils.math import quat_from_euler_xyz, quat_mul

    from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import SensorControlCommand, tensor

    def fixed_surface(difficulty, cfg):
        sx, sy = cfg.size
        x = np.linspace(-sx / 2, sx / 2, round(sx / 0.1) + 1)
        y = np.linspace(-sy / 2, sy / 2, round(sy / 0.1) + 1)
        xx, yy = np.meshgrid(x + sx / 2, y + sy / 2, indexing="ij")
        z = surface_heights(cfg.surface, x, y, cfg.sample_seed)
        vertices = np.column_stack((xx.ravel(), yy.ravel(), z.ravel()))
        ids = np.arange(len(x) * len(y)).reshape(len(x), len(y))
        a, b, c, d = (item.ravel() for item in (ids[:-1, :-1], ids[1:, :-1], ids[:-1, 1:], ids[1:, 1:]))
        # MJWarp compiles a MuJoCo asset even when Newton supplies contacts.
        # Close the ground below the original top, including for flat-only batches.
        rim = np.concatenate((ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]))
        bottom_z = float(z.min()) - 0.05
        bottom_rim = np.column_stack((vertices[rim, :2], np.full(len(rim), bottom_z)))
        bottom_ids = len(vertices) + np.arange(len(rim))
        bottom_center = len(vertices) + len(rim)
        next_rim, next_bottom = np.roll(rim, -1), np.roll(bottom_ids, -1)
        vertices = np.vstack((vertices, bottom_rim, [sx / 2, sy / 2, bottom_z]))
        faces = np.vstack(
            (
                np.column_stack((a, b, c)),
                np.column_stack((b, d, c)),
                np.column_stack((rim, bottom_ids, next_bottom)),
                np.column_stack((rim, next_bottom, next_rim)),
                np.column_stack((np.full(len(rim), bottom_center), next_bottom, bottom_ids)),
            )
        )
        return [trimesh.Trimesh(vertices=vertices, faces=faces, process=False)], np.array([sx / 2, sy / 2, 0.0])

    @configclass
    class StopTerrainCfg(MeshPlaneTerrainCfg):
        function = fixed_surface
        surface: dict = {}
        sample_seed: int = 42

    from s10_locomotion import stop_recovery_trials as studies
    from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import effective_stop_command

    if unified:
        from s10_locomotion.tasks.locomotion.config.s10.stage2.commands import UnifiedControl

        command_base = UnifiedControl
    else:
        command_base = SensorControlCommand

    class StopCommand(command_base):
        @staticmethod
        def _first_entry_rule(env_cfg):
            variant = getattr(env_cfg, "_v26_trial", None)
            if variant in studies.FULL_YAW_RMS:
                return "window"
            if variant == "original" or variant in studies.ENTRY:
                return variant
            return command_base._first_entry_rule(env_cfg)

        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            variant = getattr(env.cfg, "_v26_trial", None)
            if variant in studies.FULL_YAW_RMS:
                self.full_hold.enable_yaw_trial(studies.FULL_YAW_RMS[variant])
            # V3 already runs accel_ramp. Every explicit alternative below bypasses that filter.
            native = variant == "accel_ramp" and hasattr(self, "v3_command_filter")
            self.shape = (
                studies.CommandShape(self.requested, variant) if variant in studies.SHAPES and not native else None
            )

        def reset(self, env_ids=None):
            ids = slice(None) if env_ids is None else env_ids
            if self.shape is not None:
                self.shape.reset(ids)
            extras = super().reset(env_ids)
            if unified:
                # A fixed Walk trial starts in Walk, even for initial-stop-only cases.
                self.mode.reset(ids, walk=walk_mode_at(self.cfg.fixed_cases[0], 0.0))
            return extras

        def _resample_command(self, env_ids):
            self.requested[env_ids] = 0

        def _update_command(self):
            time_s = self._env.common_step_counter * self._env.step_dt
            if unified:
                self.set_walk_mode(walk_mode_at(self.cfg.fixed_cases[0], time_s))
            self.set_command(np.stack([command_at(case, time_s) for case in self.cfg.fixed_cases]))
            if self.shape is None:
                return super()._update_command()
            command, stop = self.shape.update(effective_stop_command(self.requested))
            if self.shape.accel_only and not unified:
                # UnifiedControl projects Walk only, after mode selection.
                command = self.feasible_command(command)
                self.shape.value.copy_(command)
            self.vel_command_b.copy_(command)
            self.stop.copy_(stop)
            self._advance_sensor_control()

    class StopReset(reset_root_state_uniform):
        def __call__(self, env, env_ids, pose_range, velocity_range):
            import torch

            robot = env.scene["robot"]
            default = tensor(robot.data.default_root_pose)[env_ids]
            cases = env.cfg.commands.base_velocity.fixed_cases
            types = env.scene.terrain.terrain_types[env_ids].tolist()
            offsets = default.new_tensor([cases[i]["initial_offset"] for i in types])
            xyz = default[:, :3].clone() + env.scene.env_origins[env_ids]
            xyz[:, :2] += offsets[:, :2]
            clearance = []
            for i in types:
                surface = cases[i]["surface"]
                slope = math.hypot(
                    *(math.tan(math.radians(surface.get(key, 0))) for key in ("slope_x_deg", "slope_y_deg"))
                )
                clearance.append(0.52 * slope + surface.get("rough_m", 0) + surface.get("wave_m", 0) + 0.02)
            xyz[:, 2] += xyz.new_tensor(clearance)
            quat = quat_mul(default[:, 3:7], quat_from_euler_xyz(*offsets[:, 2:].unbind(1)))
            robot.write_root_pose_to_sim_index(root_pose=torch.cat((xyz, quat), 1), env_ids=env_ids)
            robot.write_root_velocity_to_sim_index(
                root_velocity=tensor(robot.data.default_root_vel)[env_ids].clone(), env_ids=env_ids
            )

    return StopTerrainCfg, StopCommand, StopReset


def configure_evaluation(cfg, cases, seed, *, wheel_mu=None):
    from isaaclab.terrains import TerrainGeneratorCfg

    from s10_locomotion.baseline_runner import control_contract

    before = control_contract(cfg)
    unified = getattr(cfg, "stage2_revision", None) in UNIFIED_TASKS.values()
    if unified and len({(c.get("locomotion_mode", "drive"), tuple(c.get("switch_at_s", ()))) for c in cases}) != 1:
        raise ValueError("All cases in one batch must use the same Drive/Walk schedule.")
    Terrain, Command, Reset = evaluation_components(unified=unified)
    cfg.seed = seed
    cfg.scene.num_envs = len(cases)
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        seed=seed,
        size=(40.0, 8.0),
        num_rows=1,
        num_cols=len(cases),
        border_width=0.0,
        curriculum=True,
        use_cache=False,
        sub_terrains={
            case["id"]: Terrain(
                proportion=1 / len(cases), surface=copy.deepcopy(case["surface"]), sample_seed=case["sample_seed"]
            )
            for case in cases
        },
    )
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.commands.base_velocity.class_type = Command
    cfg.commands.base_velocity.fixed_cases = copy.deepcopy(cases)
    for name in vars(cfg.curriculum):
        setattr(cfg.curriculum, name, None)
    keep = {"randomize_reset_base", "randomize_reset_joints"}
    if wheel_mu is not None:
        from isaaclab.managers import SceneEntityCfg

        keep.add("randomize_rigid_body_material")
        cfg.events.randomize_rigid_body_material.params.update(
            asset_cfg=SceneEntityCfg("robot", body_names=[f"{leg}_wheel" for leg in ("fl", "fr", "hl", "hr")]),
            static_friction_range=(wheel_mu, wheel_mu),
            dynamic_friction_range=(wheel_mu, wheel_mu),
            restitution_range=(0.0, 0.0),
        )
    for name in vars(cfg.events):
        if name not in keep:
            setattr(cfg.events, name, None)
    cfg.events.randomize_reset_base.func = Reset
    cfg.events.randomize_reset_base.params = {"pose_range": {}, "velocity_range": {}}
    cfg.events.randomize_reset_joints.params["position_range"] = (0.0, 0.0)
    for group in (cfg.observations.policy, cfg.observations.critic):
        group.enable_corruption = False
    cfg.episode_length_s = max(case["duration_s"] for case in cases) + 10
    cfg.terminations.time_out = None
    cfg.terminations.terrain_out_of_bounds = None  # The case-local boundary is checked in run_batch.
    cfg.validate()
    if control_contract(cfg) != before:
        raise ValueError("Evaluation preparation changed the saved control contract.")


def verify_wheel_friction(base, term, expected):
    """Read back Newton wheel-shape coefficients, not an assumed effective contact coefficient."""
    import warp as wp

    robot = term.robot
    model = base.sim.physics_manager.get_model()
    view = robot._root_view
    mu = wp.to_torch(view.get_attribute("shape_material_mu", model)[:, 0])
    results = {}
    for name, body in zip(("fl", "fr", "hl", "hr"), robot.map_body_ids_to_backend(term.wheel_ids), strict=True):
        ids = list(view.body_shapes[body])
        if not ids:
            raise RuntimeError(f"No Newton shapes for {name} wheel.")
        samples = mu[:, ids].detach().cpu().numpy()
        if not np.isfinite(samples).all() or not np.allclose(samples, expected, atol=1e-5, rtol=0):
            raise RuntimeError(f"Newton {name} wheel friction differs from requested {expected}: {samples}")
        results[name] = samples.tolist()
    return results


def impulse_due(case, time_s, state, hold_since, status):
    impulse = case.get("impulse")
    if not impulse or status != "pending":
        return False
    if "scheduled_s" in impulse:
        return time_s + 1e-8 >= impulse["scheduled_s"]
    return bool(
        impulse["earliest_s"] <= time_s <= impulse["deadline_s"]
        and state == 2
        and hold_since is not None
        and time_s - hold_since + 1e-8 >= impulse["holding_s"]
    )


def run_batch(args, cfg, agent, cases, output):
    import gymnasium as gym
    import torch

    from isaaclab.app import launch_simulation
    from isaaclab.utils.math import quat_apply

    from isaaclab_rl.entrypoints.common import close_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from s10_locomotion.sensor_diagnostics import control_snapshot
    from s10_locomotion.sensor_evaluation import nominal_actuators
    from s10_locomotion.stop_recovery_brake import EvaluationWheelBrake, NominalStopLegs
    from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import tensor
    from s10_locomotion.training import create_playback_runner

    checking = getattr(args, "holding_check", False)
    solver_substeps = getattr(args, "solver_substeps", None)
    leg_kd = getattr(args, "leg_kd", None)
    v23_handover = getattr(args, "v23_handover", False)
    guard_noise = getattr(args, "guard_noise", 0.0)
    mu = getattr(args, "wheel_friction", [None])[0]
    if mu is None:
        configure_evaluation(cfg, cases, args.seed)
    else:
        configure_evaluation(cfg, cases, args.seed, wheel_mu=mu)
    trial = getattr(args, "holding_trial", [None])[0]
    if trial in SENSOR_TRIALS:
        cfg._evaluation_noise_sensor = SENSOR_TRIALS[trial]
    if trial in RATE_TRIALS:
        cfg._evaluation_rate_tau_s = RATE_TRIALS[trial]
    if trial in ("obs", "both") or trial in SENSOR_TRIALS or trial in RATE_TRIALS:
        cfg.observations.policy.enable_corruption = True
    from s10_locomotion import stop_recovery_trials as studies

    variant = getattr(args, "v26_trial", [None])[0]
    draws = None
    if variant:
        cfg._v26_trial = variant
        spec = studies.settings(variant, args.leg_domain)
        motor_cfg = cfg.scene.robot.actuators["joint"]
        original_timing = (cfg.sim.dt, cfg.decimation, cfg.sim.render_interval, motor_cfg.max_delay)
        if (cfg.sim.dt, cfg.decimation, motor_cfg.max_delay, motor_cfg.damping) != (0.005, 4, 5, 1.5):
            raise ValueError("Unexpected PD configuration for a fixed-policy trial")
        leg_kd = spec["nominal_leg_kd"]
        draws = studies.motor_draws(
            cases, motor_cfg, args.leg_domain, leg_kd, fixed_kd=getattr(cfg, "fixed_leg_kd", None)
        )
        solver_substeps = spec["substeps"]
        if variant == "pd400x2":
            cfg.sim.dt = spec["physics_dt"]
            cfg.decimation *= 2
            cfg.sim.render_interval *= 2
            motor_cfg.max_delay *= 2
        runtime_timing = (cfg.sim.dt, cfg.decimation, cfg.sim.render_interval, motor_cfg.max_delay)
    if solver_substeps:
        from s10_locomotion.physics_diagnostics import configure_solver_substeps, verify_solver_timing

        configure_solver_substeps(cfg, solver_substeps)
    output.mkdir(exist_ok=False)
    if draws is not None:
        write_json(output / "leg_parameters.json", draws)
    rows, physics = {}, {}

    def record(target, name, value):
        target.setdefault(name, []).append(value.detach().cpu().numpy().copy())

    events = [
        {
            "status": "pending",
            "trigger": (
                "full_holding"
                if case["impulse"].get("require_full")
                else "time"
                if "scheduled_s" in case["impulse"]
                else "holding"
            ),
            "scheduled_s": case["impulse"].get("scheduled_s"),
            "kind": case["impulse"]["kind"],
            "delta_body": case["impulse"]["delta"],
        }
        if case.get("impulse")
        else {"status": "not_requested"}
        for case in cases
    ]
    outcomes = [{"status": "completed", "time_s": case["duration_s"]} for case in cases]
    hold_since = [None] * len(cases)
    dt = cfg.sim.dt * cfg.decimation
    print(f"{output.name}: starting simulator", flush=True)
    with launch_simulation(cfg, args):
        env = gym.make(args.task, cfg=cfg)
        actuator = leg_action = None
        try:
            base = env.unwrapped
            if not torch.equal(base.scene.terrain.terrain_types, torch.arange(len(cases), device=base.device)):
                raise RuntimeError("Terrain columns do not match evaluation cases.")
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
            term = base.command_manager.get_term("base_velocity")
            if mu is not None:
                write_json(output / "wheel_friction.json", verify_wheel_friction(base, term, mu))
            if checking:
                amplitude = term.command.new_tensor([case["hipy_action"] for case in cases])
                policy = None
            else:
                runner = create_playback_runner(wrapped, agent)
                # Validate the original training contract, including the original
                # substep count. Only the evaluation runtime uses the override.
                if solver_substeps:
                    timing = verify_solver_timing(cfg, solver_substeps)
                    if variant:
                        timing.update(spec)
                        if not math.isclose(base.step_dt, dt) or not math.isclose(base.physics_dt, spec["physics_dt"]):
                            raise RuntimeError("Unexpected policy or actuator update rate")
                        runtime_motor = base.cfg.scene.robot.actuators["joint"]
                        (
                            base.cfg.sim.dt,
                            base.cfg.decimation,
                            base.cfg.sim.render_interval,
                            runtime_motor.max_delay,
                        ) = original_timing
                    write_json(output / "timing.json", timing)
                    base.cfg.sim.physics.num_substeps = 2
                try:
                    runner.load(str(args.checkpoint), map_location=wrapped.device)
                finally:
                    if solver_substeps:
                        if variant:
                            (
                                base.cfg.sim.dt,
                                base.cfg.decimation,
                                base.cfg.sim.render_interval,
                                runtime_motor.max_delay,
                            ) = runtime_timing
                        base.cfg.sim.physics.num_substeps = solver_substeps
                        verify_solver_timing(cfg, solver_substeps)
                policy = runner.get_inference_policy(device=wrapped.device)
            # Change only this evaluation instance, after contract validation.
            if hasattr(term, "full_hold"):
                term.full_hold.trace_releases = True
                if trial == "smooth":
                    term.full_hold.smooth_enabled = True
            hold_sampler = (
                holding_action_sampler(policy, term, wrapped.device, args.seed + 1, args.hold_scales)
                if trial in ("action", "both")
                else None
            )
            if v23_handover:
                from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v23 import install_handover_trial

                install_handover_trial(base, term, leg_kd)
            if guard_noise:
                term.guard_noise_scale = guard_noise

            def configure_motors(*, initialize=False):
                nominal_actuators(base)
                if leg_kd is not None:
                    base.scene["robot"].actuators["joint"].random_damping.fill_(leg_kd)
                    if hasattr(term.full_hold, "capture_fraction"):
                        term.full_hold.p["nominal_kd"] = leg_kd
                if draws is not None:
                    legs_term = base.action_manager.get_term("joint_pos")
                    studies.apply_motor_draws(
                        legs_term.motor, legs_term.order, draws, cfg.sim.dt, initialize=initialize
                    )

            configure_motors(initialize=True)
            preset = getattr(args, "deceleration_noise", [None])[0]
            sampler = (
                deceleration_action_sampler(
                    policy, base.action_manager, wrapped.device, args.seed + 1, preset, noise_scales(args, preset)
                )
                if preset is not None
                else None
            )
            action_term = base.action_manager.get_term("wheel")
            actuator = base.scene["robot"].actuators["wheel"]
            brake = None
            if args.stop_controller[0] != "baseline":
                brake = EvaluationWheelBrake(
                    args.stop_controller[0],
                    base,
                    action_term,
                    term,
                    recovery_kp=args.recovery_kp_scale,
                    gyro_xy=args.recovery_gyro_xy,
                    tilt_deg=args.recovery_tilt_deg,
                )
            position_brake = brake if brake is not None and brake.blends else None
            native_handover = getattr(action_term, "holding_handover", None)
            torque_blend = position_brake if position_brake is not None else native_handover
            legs = None
            if args.leg_controller[0] == "nominal_pd":
                legs = NominalStopLegs(base, base.action_manager.get_term("joint_pos"), term)
            alive = torch.ones(len(cases), dtype=torch.bool, device=base.device)
            has_moved = torch.zeros_like(alive)
            duration = torch.tensor([case["duration_s"] for case in cases], device=base.device)
            step = 0

            def capture(before, after, qd, requested, applied, damping):
                record(physics, "time_s", torch.tensor([(base._sim_step_counter - 1) * cfg.sim.dt]))
                record(physics, "valid", alive & (step * dt < duration))
                for name, value in {
                    "wheel_qd": qd,
                    "torque_requested": requested,
                    "torque_applied": applied,
                    "wheel_q": tensor(term.robot.data.joint_pos)[:, term.wheel_joint_ids],
                    "target": torque_blend.target if torque_blend is not None else action_term.processed_actions,
                    "reference_used": position_brake.reference
                    if position_brake is not None
                    else action_term.reference_used,
                    "mode": term.controller.state,
                }.items():
                    record(physics, name, value)
                if torque_blend is not None:
                    record(physics, "spring_torque_requested", torque_blend.spring)
                    record(physics, "damping_torque_requested", -damping * qd)
                    scale = position_brake.kp_scale if position_brake is not None else torch.ones_like(torque_blend.age)
                    fraction = (
                        torque_blend.age / BLEND_S if position_brake is not None else native_handover.blend_fraction()
                    )
                    record(physics, "requested_kp_scale", scale)
                    record(physics, "spring_blend_fraction", fraction)

                if leg_action is not None:
                    record(physics, "full_holding", term.full_hold.active)
                    record(physics, "wheels_held", action_term.held)
                    record(physics, "legs_frozen", leg_action.motor.frozen)
                    record(physics, "latched_target", term.full_hold.target)

            def capture_legs(before, after, qd, requested, applied, damping):
                record(physics, "leg_torque_applied", applied[:, leg_action.order])
                record(physics, "leg_target", leg_action.applied_target)
                order = leg_action.order
                derivative = damping * (after - qd)
                record(physics, "leg_q", tensor(term.robot.data.joint_pos)[:, term.leg_ids])
                record(physics, "leg_qd", qd[:, order])
                record(physics, "leg_d", derivative[:, order])
                record(physics, "leg_p", (requested - derivative)[:, order])
                record(physics, "leg_requested", requested[:, order])

            if args.physics_trace and hasattr(term, "full_hold"):
                leg_action = base.action_manager.get_term("joint_pos")
                leg_action.motor.diagnostic_callback = capture_legs
            if args.physics_trace:
                actuator.diagnostic_callback = capture
            obs = wrapped.get_observations()
            print(f"{output.name}: evaluating {len(cases)} cases", flush=True)
            with torch.inference_mode():
                for step in range(round(float(duration.max()) / dt)):
                    time_s = step * dt
                    active = alive & (time_s < duration - dt / 2)
                    snapshot = control_snapshot(base)
                    if isinstance(term.controller, studies.EntryWindow):
                        snapshot["trial_window_ticks"] = term.controller.good_ticks.clone()
                        snapshot["trial_stop_ticks"] = term.controller.stop_ticks.clone()
                    if variant in studies.SHAPES and "trial_stop" not in snapshot:
                        snapshot["trial_stop"] = term.stop.clone()
                    if legs is not None:
                        snapshot["leg_actor_weight"] = legs.actor_weight
                    finite = torch.isfinite(snapshot["velocity_body"]).all(1)
                    finite &= torch.isfinite(snapshot["root_position"]).all(1)
                    finite &= torch.isfinite(snapshot["roll_pitch"]).all(1)
                    relative = snapshot["root_position"][:, :2] - base.scene.env_origins[:, :2]
                    escaped = (relative.abs() > relative.new_tensor([19.4, 3.4])).any(1)
                    invalid = active & (~finite | escaped)
                    for i in invalid.nonzero().flatten().tolist():
                        outcomes[i] = {"status": "nonfinite" if not finite[i] else "escaped", "time_s": time_s}
                    alive &= ~invalid
                    active &= ~invalid
                    if not active.any():
                        if not rows:
                            record(rows, "time_s", torch.tensor([time_s]))
                            record(rows, "valid", active)
                            for name, value in snapshot.items():
                                record(rows, name, value)
                            record(rows, "reset", torch.zeros_like(active))
                            record(rows, "torque_target_jump", action_term.torque_target_jump)
                        break
                    record(rows, "time_s", torch.tensor([time_s]))
                    record(rows, "valid", active)
                    for name, value in snapshot.items():
                        record(rows, name, value)
                    if checking:
                        action = bench.scripted_action(term, amplitude)
                    elif hold_sampler is not None:
                        action, scale = hold_sampler(obs)
                        record(rows, "holding_action_scale", scale)
                    elif sampler is None:
                        action = policy(obs)
                    else:
                        has_moved |= active & ~term.stop
                        action, noisy = sampler(obs, term.controller.state, term.stop, has_moved & active)
                        record(rows, "deceleration_noise_active", noisy)
                    record(rows, "action", action)
                    # Sensor histories are not recomputed or advanced here.
                    # Impulses occur after this action was selected; the next
                    # normal observation exposes the resulting state to Actor.
                    for i, case in enumerate(cases):
                        if events[i]["status"] != "pending":
                            continue
                        state = int(term.controller.state[i])
                        require_full = case["impulse"].get("require_full", False)
                        if state != 2 or not active[i] or (require_full and not term.full_hold.active[i]):
                            hold_since[i] = None
                        elif hold_since[i] is None:
                            hold_since[i] = time_s
                        if not active[i] or not impulse_due(case, time_s, state, hold_since[i], events[i]["status"]):
                            continue
                        impulse = case["impulse"]
                        velocity = tensor(term.robot.data.root_vel_w)[i : i + 1].clone()
                        delta = velocity.new_tensor([impulse["delta"]])
                        delta = quat_apply(tensor(term.robot.data.root_quat_w)[i : i + 1], delta)
                        offset = 0 if impulse["kind"] == "linear_body" else 3
                        velocity[:, offset : offset + 3] += delta
                        term.robot.write_root_velocity_to_sim_index(
                            root_velocity=velocity, env_ids=torch.tensor([i], device=base.device)
                        )
                        events[i].update(
                            status="applied", time_s=time_s, mode_before=state, delta_world=delta[0].tolist()
                        )
                    obs, _, dones, extras = wrapped.step(action)
                    done = dones.bool()
                    record(rows, "reset", done)
                    record(rows, "torque_target_jump", action_term.torque_target_jump)
                    for i in (active & done).nonzero().flatten().tolist():
                        manager = getattr(base, "termination_manager", None)
                        causes = (
                            [name for name in manager.active_terms if bool(manager.get_term(name)[i])]
                            if manager
                            else []
                        )
                        outcomes[i] = {"status": "reset", "time_s": time_s + dt, "termination_causes": causes}
                    alive &= ~done
                    if policy is not None:
                        policy.reset(dones)
                    if done.any():
                        configure_motors()
        finally:
            if leg_action is not None and hasattr(leg_action.motor, "diagnostic_callback"):
                del leg_action.motor.diagnostic_callback
            if actuator is not None and hasattr(actuator, "diagnostic_callback"):
                del actuator.diagnostic_callback
            close_env(env)
    for i, event in enumerate(events):
        if event["status"] == "pending":
            event["status"] = (
                "not_applied_no_eligible_holding" if outcomes[i]["status"] == "completed" else "not_applied_case_failed"
            )
    arrays = {name: np.stack(values) for name, values in rows.items()}
    print(f"{output.name}: writing traces", flush=True)
    np.savez_compressed(output / "trace.npz", **arrays)
    waveform = {name: np.stack(values) for name, values in physics.items()}
    if physics and not getattr(args, "compact", False):
        np.savez_compressed(output / "physics.npz", **waveform)
    if leg_action is not None and arrays["valid"].any():
        expected = len(arrays["reset"]) * cfg.decimation
        if any(len(waveform.get(key, ())) != expected for key in ("torque_applied", "leg_torque_applied")):
            raise RuntimeError(
                f"Expected {expected} wheel and leg torque samples. Check actuator callbacks in {output}."
            )
    stable = getattr(cfg, "stage2_revision", None) == 3
    reports = [
        analyze_case(arrays, i, case, dt, events[i], outcomes[i], active_legs=stable) for i, case in enumerate(cases)
    ]
    for i, report in enumerate(reports):
        report["summary"].update(wheel_torque_metrics(waveform, i, cfg.sim.dt, dt))
        if stable:
            report["summary"].update(bench.stable_ownership_metrics(waveform, i))
        if cases[i].get("switch_at_s"):
            changes = mode_switches(arrays, i, cases[i], dt)
            report["mode_switches"] = changes
            report["summary"].update(
                mode_switches_planned=len(changes),
                mode_switches_observed=sum(row["observed"] for row in changes),
                gait_targets_reached=sum(row["gait_reached_s"] is not None for row in changes),
            )
        if checking:
            report["summary"].update(
                bench.handover_metrics(waveform, i, cfg.decimation, events[i], cfg.sim.dt, outcomes[i]["status"])
            )
    if variant:
        from s10_locomotion.stop_recovery_trial_metrics import record_study

        record_study(output, reports, arrays, waveform, draws, cfg.sim.dt, dt)
    write_json(output / "events.json", events)
    write_json(output / "summary.json", reports)
    print(f"Batch results: {output}")


def prepare(args):
    from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

    from isaaclab_tasks.utils import resolve_task_config

    import s10_locomotion.tasks  # noqa: F401
    from s10_locomotion.playback import validate_checkpoint_revision
    from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import SensorControlCommand

    cfg, agent = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=())
    if not issubclass(cfg.commands.base_velocity.class_type, SensorControlCommand) or (
        cfg.commands.base_velocity.walking and args.task not in (*WALK_TASKS, *UNIFIED_TASKS)
    ):
        raise ValueError("Select a sensor Drive task, V25–V28 Walk or Stage2 V1/V3 Unified.")
    cfg.validate()
    infos = validate_checkpoint_revision(args.checkpoint, cfg) if args.checkpoint is not None else None
    if any(t in ("action", "both") for t in getattr(args, "holding_trial", ())):
        from s10_locomotion.baseline_runner import restore_v19_profile

        training = copy.deepcopy(cfg)
        if infos is not None:
            restore_v19_profile(training, infos)
            if not training.balanced_training:
                raise ValueError("The Holding noise trial requires the saved training profile.")
        args.hold_scales = dict(start=training.leg_noise_scales[2])
        for key in ("taper_start_s", "taper_end_s", "noise_floor"):
            args.hold_scales[key] = training.settling_training[key]
    if "sampled" in getattr(args, "deceleration_noise", ()):
        args.sampled_scales = sampled_noise(cfg, infos)
    # Same installed RSL-RL compatibility conversion as keyboard playback.
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    return cfg, agent


def main(argv=None):
    from isaaclab.app import add_launcher_args

    from s10_locomotion.baseline_runner import control_contract
    from s10_locomotion.validation.training_guard import active_training

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task")
    parser.add_argument("--mode", choices=("drive", "walk"), help="Stage2 initial mode (default drive).")
    parser.add_argument(
        "--switch-at",
        type=float,
        nargs="+",
        default=[],
        metavar="SEC",
        help="Stage2 toggle times since case start, applied on the next policy tick at or after each time.",
    )
    parser.add_argument("--leg-kd", type=float, choices=(1.0, 1.5, 2.0), help="Diagnostic leg damping only.")
    parser.add_argument("--solver-substeps", type=int, choices=(2, 4), help="Newton substeps per 5 ms PD tick.")
    parser.add_argument(
        "--wheel-friction",
        type=float,
        nargs="+",
        default=[None],
        help="Evaluate fixed wheel-shape friction per candidate, with wheel restitution 0.",
    )
    parser.add_argument("--v23-handover", action="store_true", help="Evaluate V23 handover on a V22 actor.")
    parser.add_argument("--guard-noise", type=float, default=0.0, help="Guard sensor stress, fraction of actor noise.")
    parser.add_argument(
        "--holding-check",
        action="store_true",
        help="V21–V26 scripted pretraining physics check. No checkpoint. Defaults to 8 terrains x 4 histories.",
    )
    parser.add_argument(
        "--holding-trial",
        nargs="+",
        choices=("baseline", "smooth", "obs", "action", "both", *SENSOR_TRIALS, *RATE_TRIALS),
        default=[None],
        help="V21–V28 and Stage2 matched trials. smooth enables V22 handover on V21. obs adds policy sensor noise. "
        "action enables leg exploration during actor-controlled Holding (including V3 Stable Holding).",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--terrains", nargs="+", choices=tuple(TERRAINS))
    parser.add_argument("--profiles", nargs="+", choices=tuple(all_profiles()))
    parser.add_argument(
        "--suite",
        choices=("standard", "diagnostic", "extended"),
        default="standard",
        help="Select a history and impulse preset. --profiles overrides it.",
    )
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--physics-trace", action="store_true")
    from s10_locomotion import stop_recovery_trials as studies

    parser.add_argument("--v26-trial", nargs="+", choices=studies.TRIALS, default=[None])
    parser.add_argument(
        "--command-shape",
        nargs="+",
        choices=studies.SHAPES,
        dest="v26_trial",
        default=argparse.SUPPRESS,
        help="Override the task's velocity profile. Stage2 V3 already uses accel_ramp.",
    )
    parser.add_argument("--leg-domain", choices=studies.DOMAINS, default="nominal")
    parser.add_argument("--compact", action="store_true", help="Store peak PD windows and event rows.")
    parser.add_argument(
        "--stop-controller",
        nargs="+",
        choices=STOP_CONTROLLERS,
        default=["baseline"],
        help="Evaluate one or more wheel stop controllers with the same checkpoint and cases.",
    )
    parser.add_argument(
        "--leg-controller",
        nargs="+",
        choices=LEG_CONTROLLERS,
        default=["actor"],
        help="Compare Actor legs and stop-only nominal posture PD.",
    )
    parser.add_argument(
        "--deceleration-noise",
        nargs="+",
        choices=tuple(DECELERATION_NOISE),
        default=[None],
        help="Compare Gaussian noise during Deceleration after a movement command.",
    )
    parser.add_argument("--recovery-kp-scale", type=float, default=RECOVERY_KP_SCALE)
    parser.add_argument("--recovery-gyro-xy", type=float, default=RECOVERY_GYRO_XY)
    parser.add_argument(
        "--recovery-tilt-deg",
        type=float,
        default=0.0,
        help="Optional growing tilt away from the last settled attitude required by the gyro guard.",
    )
    parser.add_argument("--plan", action="store_true", help="Print protocol only; no physics or files")
    parser.add_argument("--worker-batch", type=int, help=argparse.SUPPRESS)
    add_launcher_args(parser)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    if args.holding_check:
        if (
            args.task not in (None, *HOLD_TASKS)
            or args.checkpoint is not None
            or args.profiles is not None
            or args.suite != "standard"
            or args.stop_controller != ["baseline"]
            or args.leg_controller != ["actor"]
            or args.deceleration_noise != [None]
            or args.holding_trial != [None]
        ):
            parser.error("--holding-check uses scripted V21–V26 Drive histories without a checkpoint.")
        args.task = args.task or bench.TASK
        args.physics_trace = True
    elif args.task is None:
        args.task = "Research-S10-Stage1V17-Drive"
    unified = args.task in UNIFIED_TASKS
    if unified:
        args.mode = args.mode or "drive"
    elif args.mode or args.switch_at:
        parser.error("--mode and --switch-at require a Stage2 V1/V3 Unified task.")
    if args.holding_trial != [None] and (
        args.task not in (*HOLD_TASKS, *WALK_TASKS, *UNIFIED_TASKS)
        or args.deceleration_noise != [None]
        or len(set(args.holding_trial)) != len(args.holding_trial)
        or ("smooth" in args.holding_trial and args.task != bench.TASK)
    ):
        parser.error("Use distinct V21–V28 Holding trials without deceleration noise. smooth requires V21.")
    if any(t in RATE_TRIALS for t in args.holding_trial) and args.task not in (
        *HOLD_TASKS[3:],
        *WALK_TASKS,
        *UNIFIED_TASKS,
    ):
        parser.error("Rate filter comparison requires V24–V28.")
    if any(t in SENSOR_TRIALS for t in args.holding_trial) and args.task not in (
        *HOLD_TASKS[1:],
        *WALK_TASKS,
        *UNIFIED_TASKS,
    ):
        parser.error("Single-channel noise requires V22 or newer Drive, or V25–V28 Walk.")
    if len(set(args.wheel_friction)) != len(args.wheel_friction) or any(
        v is not None and not (0 <= v < math.inf) for v in args.wheel_friction
    ):
        parser.error("Select distinct finite, nonnegative wheel friction values.")
    if args.holding_check and args.wheel_friction != [None]:
        parser.error("Use --wheel-friction with policy evaluation.")
    if args.v23_handover and (
        args.task != "Research-S10-Stage1V22-Drive" or args.holding_check or args.stop_controller != ["baseline"]
    ):
        parser.error("Use --v23-handover with the baseline V22 Drive policy.")
    if not 0 <= args.guard_noise <= 1 or (
        args.guard_noise and not (args.v23_handover or args.task in (*HOLD_TASKS[2:], *WALK_TASKS, *UNIFIED_TASKS))
    ):
        parser.error("Guard noise needs the V23–V28 controller and a factor in [0,1].")
    if args.v26_trial != [None]:
        if args.task not in (HOLD_TASKS[-1], WALK_V26, WALK_V27, WALK_V28, *UNIFIED_TASKS) or args.holding_check:
            parser.error("Fixed-policy trials require V26 Drive, V26–V28 Walk or Stage2 V1/V3 Unified.")
        if args.task in (WALK_V27, WALK_V28, *UNIFIED_TASKS) and any(v not in studies.SHAPES for v in args.v26_trial):
            parser.error("V27–V28 Walk and Stage2 keep saved holding and PD settings. Choose a command shape only.")
        if args.task != WALK_V26 and any(v in studies.FULL_YAW_RMS for v in args.v26_trial):
            parser.error("The full yaw comparison is only available for V26 Walk.")
        if (
            args.leg_kd is not None
            or args.solver_substeps
            or args.deceleration_noise != [None]
            or len(set(args.v26_trial)) != len(args.v26_trial)
            or any(x not in (None, "baseline", "obs") for x in args.holding_trial)
        ):
            parser.error("Use distinct trial choices with baseline or obs, without separate solver/Kd/noise overrides.")
        args.physics_trace = True
    elif args.compact or args.leg_domain != "nominal":
        parser.error("--compact and --leg-domain require --command-shape or --v26-trial.")
    if args.leg_kd is not None or args.solver_substeps:
        if args.holding_check or args.task not in (*HOLD_TASKS[1:], WALK_V26):
            parser.error("PD diagnostics require a V22–V26 Drive or V26 Walk actor.")
        args.physics_trace = True
    if args.repeats is None:
        args.repeats = 1 if args.holding_check else 3
    if args.batch_size is None:
        args.batch_size = 8 if args.holding_check else 16
    if args.repeats < 1 or not 1 <= args.batch_size <= 64:
        parser.error("Use positive repeats and batch size 1..64.")
    if any(
        len(set(names)) != len(names) for names in (args.stop_controller, args.leg_controller, args.deceleration_noise)
    ):
        parser.error("Select each controller or deceleration noise setting at most once.")
    if not 0.0 <= args.recovery_kp_scale < 1.0:
        parser.error("--recovery-kp-scale must be in [0, 1).")
    if not math.isfinite(args.recovery_gyro_xy) or args.recovery_gyro_xy <= 0:
        parser.error("--recovery-gyro-xy must be finite and positive.")
    if not 0.0 <= args.recovery_tilt_deg < 90.0:
        parser.error("--recovery-tilt-deg must be in [0, 90).")
    if not args.plan and args.output is None:
        parser.error("--output is required except for --plan.")
    if not args.plan and args.checkpoint is None and not args.holding_check:
        parser.error("--checkpoint is required for policy evaluation.")
    if args.checkpoint is not None:
        args.checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    if args.output is not None:
        args.output = args.output.expanduser().resolve()
    with redirect_stdout(sys.stderr if args.plan else sys.stdout):
        cfg, agent = prepare(args)
    from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import HoldingWheelAction

    candidates = [
        candidate_settings(wheel, legs, args, noise, trial, mu, variant)
        for wheel, legs, noise, trial, mu, variant in product(
            args.stop_controller,
            args.leg_controller,
            args.deceleration_noise,
            args.holding_trial,
            args.wheel_friction,
            args.v26_trial,
        )
    ]
    if args.worker_batch is not None and len(candidates) != 1:
        parser.error("A worker requires exactly one evaluation candidate.")
    has_full_hold = getattr(cfg, "stage1_revision", None) in (21, 22, 23, 24, 25, 26, 27, 28)
    if has_full_hold and args.leg_controller != ["actor"]:
        if args.task == UNIFIED_V3_TASK:
            parser.error(
                "Stage2 V3 keeps actor control of the legs during Stable Holding. Select --leg-controller actor."
            )
        parser.error("V21–V28 use the built-in leg PD handover. Select --leg-controller actor.")
    if issubclass(cfg.actions.wheel.class_type, HoldingWheelAction) and args.stop_controller != ["baseline"]:
        parser.error("This checkpoint already uses wheel Holding control. Evaluate it with --stop-controller baseline.")
    if any(name != "baseline" for name in args.stop_controller) and cfg.controller_variant != "C":
        parser.error("Experimental stop controllers require the original variant C wheel action.")
    if (
        any(name in ("fixed_pd", "soft_pd", "soft_reanchor_pd") for name in args.stop_controller)
        and args.recovery_gyro_xy <= cfg.commands.base_velocity.stop_profile["entry_gyro_xy"]
    ):
        parser.error("--recovery-gyro-xy must exceed the existing Holding entry threshold.")
    if args.holding_check:
        cases = bench.holding_cases(args.terrains, args.repeats, args.seed)
        candidates[0].update(candidate="holding_check", leg_controller="scripted")
    else:
        chosen = args.profiles or suite_profiles(args.suite)
        if unified and args.switch_at and args.profiles is None:
            chosen = [name for name in chosen if name != "forward_15"]
        elif (args.task in WALK_TASKS or args.mode == "walk") and args.profiles is None:
            chosen = [name for name in chosen if name != "forward_15"] + ["lateral_left", "lateral_right"]
        cases = make_cases(args.terrains, chosen, args.repeats, args.seed)
        if unified:
            try:
                configure_mode_sequence(cases, args.mode, args.switch_at, cfg.sim.dt * cfg.decimation)
            except ValueError as exc:
                parser.error(str(exc))
    for case in cases:
        if (case.get("impulse") or {}).get("require_full") and not has_full_hold:
            parser.error("A Full Holding impulse requires V21 through V28.")
        for item in case["phases"]:
            for value, limits in zip(
                item["command"],
                (
                    cfg.commands.base_velocity.ranges.lin_vel_x,
                    cfg.commands.base_velocity.ranges.lin_vel_y,
                    cfg.commands.base_velocity.ranges.ang_vel_z,
                ),
                strict=True,
            ):
                if not limits[0] <= value <= limits[1]:
                    parser.error(f"Protocol command exceeds this task's bounds: {case['id']}.")
    chunks = batches(cases, args.batch_size)
    metadata = {
        "protocol": PROTOCOL,
        "trial_overrides": dict(
            leg_kd=args.leg_kd,
            solver_substeps=args.solver_substeps,
            v23_handover=args.v23_handover,
            guard_noise=args.guard_noise,
        ),
        "protocol_sha256": protocol_digest(cases, args.seed, CRITERIA),
        "task": args.task,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
        "control_contract": control_contract(cfg),
        "criteria": CRITERIA,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "policy_dt": cfg.sim.dt * cfg.decimation,
        "physics_dt": cfg.sim.dt,
        "physics_trace": args.physics_trace,
        "conditions": (
            "nominal dynamics, battery midpoint, observation noise/target delay off; "
            "mean action outside post-motion Deceleration; matched action noise seed"
            if args.deceleration_noise != [None]
            else "nominal dynamics, battery midpoint, observation noise/target delay off; mean action"
        ),
        "reset": (
            "default joints; deterministic x/y ±.02m, roll/pitch ±.01rad, yaw ±.03rad; conservative floor clearance"
        ),
        "impulse_timing": (
            "after action selection, before physics; normal history update only, no immediate re-observation"
        ),
        "case_count": len(cases),
        "batch_count": len(chunks),
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                *sorted(Path(__file__).parent.glob("stop_recovery_*.py")),
                Path(__file__).with_name("command_shape.py"),
            ]
        },
        "cases": cases,
    }
    if args.v26_trial != [None]:
        metadata["compact"] = args.compact
        metadata["leg_delay_initialization"] = "empty_history_repeat_first_command_v1"
        metadata["conditions"] = "See trial settings for each candidate."
    if args.holding_trial != [None]:
        metadata["conditions"] = "See the conditions recorded for each Holding trial."
    if args.holding_check:
        metadata.update(
            protocol=f"s10_v{cfg.stage1_revision}_holding_check_1",
            holding_check=True,
            conditions="scripted actions, nominal dynamics, battery midpoint, observation noise/target delay off",
        )
    metadata = json.loads(json.dumps(metadata, default=str))
    if args.plan:
        print(
            json.dumps(
                {
                    **metadata,
                    "candidates": candidates,
                    "total_cases": len(cases) * len(candidates),
                    "total_batches": len(chunks) * len(candidates),
                },
                indent=2,
            )
        )
        return
    if active_training():
        parser.error("학습 중에는 별도 물리 평가를 시작하지 않습니다.")
    args.visualizer = ["none"] if args.visualizer is None else args.visualizer
    args.video, args.video_length, args.real_time = False, None, False
    if args.worker_batch is not None:
        saved = json.loads((args.output / "metadata.json").read_text())
        if saved != {**metadata, **candidates[0]}:
            parser.error("Worker protocol/checkpoint differs from parent metadata.")
        if not 0 <= args.worker_batch < len(chunks):
            parser.error("Invalid worker batch index.")
        run_batch(args, cfg, agent, chunks[args.worker_batch], args.output / f"batch_{args.worker_batch:03d}")
        return

    if len(candidates) == 1:
        run_candidate(args.output, candidates[0], argv, chunks, metadata)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(
            args.output / "metadata.json",
            {
                **metadata,
                "candidates": candidates,
            },
        )
        comparison = []
        try:
            for candidate in candidates:
                run_candidate(args.output / candidate["candidate"], candidate, argv, chunks, metadata)
        finally:
            for candidate in candidates:
                for batch in sorted((args.output / candidate["candidate"]).glob("batch_*/summary.json")):
                    comparison.extend(
                        {
                            **candidate,
                            **report["summary"],
                            "stop_controller": candidate["stop_controller"]["name"],
                            "spring_blend_s": candidate["stop_controller"].get("spring_blend_s"),
                            "recovery_blend_s": candidate["stop_controller"].get("recovery_blend_s"),
                            "recovery_gyro_axes": candidate["stop_controller"].get("recovery_gyro_axes"),
                            "recovery_kp_scale": candidate["stop_controller"].get("recovery_kp_scale"),
                            "recovery_gyro_xy_radps": candidate["stop_controller"].get("recovery_gyro_xy_radps"),
                            "recovery_tilt_deg": candidate["stop_controller"].get("recovery_tilt_deg"),
                        }
                        for report in json.loads(batch.read_text())
                    )
            write_csv(args.output / "comparison.csv", sorted(comparison, key=lambda row: row["case_id"]))
            if args.v26_trial != [None] and comparison:
                from s10_locomotion.stop_recovery_trial_metrics import study_summary

                version = f"Stage2 V{cfg.stage2_revision}" if unified else f"V{cfg.stage1_revision}"
                study_summary(args.output, comparison, len(cases), version=version)


def candidate_settings(wheel, legs, args, noise=None, trial=None, mu=None, variant=None):
    brake = {"name": wheel}
    if wheel in HOLDING_BLEND_CONTROLLERS:
        brake["spring_blend_s"] = BLEND_S
        if wheel == "holding_blend_xy_pd":
            brake["recovery_gyro_axes"] = "roll_pitch"
        if wheel == "holding_blend_recovery_pd":
            brake["recovery_blend_s"] = BLEND_S
    elif wheel in ("fixed_pd", "soft_pd", "soft_reanchor_pd"):
        brake.update(
            recovery_gyro_xy_radps=args.recovery_gyro_xy,
            recovery_tilt_deg=args.recovery_tilt_deg,
            spring_blend_s=BLEND_S,
            recovery_kp_scale=1.0 if wheel == "fixed_pd" else args.recovery_kp_scale,
        )
    label = wheel if legs == "actor" else f"{wheel}__{legs}"
    candidate = {"candidate": label, "stop_controller": brake, "leg_controller": legs}
    if noise is not None:
        leg_scale, wheel_scale = noise_scales(args, noise)
        candidate.update(
            candidate=f"{label}__decel_{noise}",
            deceleration_noise=noise,
            deceleration_leg_std_scale=leg_scale,
            deceleration_wheel_std_scale=wheel_scale,
        )
    if trial is not None:
        candidate.update(candidate=f"holding_{trial}", holding_trial=trial)
        sensors = "policy sensor noise on" if trial in ("obs", "both") else "sensor noise off"
        if trial in SENSOR_TRIALS:
            sensors = "policy noise only on " + SENSOR_TRIALS[trial]
        if trial in RATE_TRIALS:
            sensors = f"policy noise on, Wheel Holding actor gyro and encoder rate EMA {RATE_TRIALS[trial]} s"
        actions = "mean action"
        if trial in ("action", "both"):
            actions = "nominal-group leg exploration only during Wheel Holding"
            if getattr(args, "task", None) == UNIFIED_V3_TASK:
                actions += " (includes Stable Holding)"
            candidate["holding_action_scales"] = args.hold_scales
        handover = "V22 slow-release override" if trial == "smooth" else "native release"
        if getattr(args, "task", None) == UNIFIED_V3_TASK:
            handover = "wheel PD with continuous leg actor control"
        if getattr(args, "v23_handover", False):
            handover = "V23 handover on V22 policy"
        candidate["conditions"] = f"nominal dynamics, battery midpoint, delay off, {sensors}, {actions}, {handover}"
    if mu is not None:
        candidate["wheel_friction"] = mu
        candidate["candidate"] += f"__mu_{mu}"
    if variant:
        from s10_locomotion.stop_recovery_trials import settings

        candidate.update(settings(variant, args.leg_domain))
        candidate["candidate"] += f"__{variant}"
        sensors = "actor noise on" if trial == "obs" else "actor noise off"
        version = (
            f"Stage2 V{UNIFIED_TASKS[args.task]}"
            if args.task in UNIFIED_TASKS
            else args.task.split("Stage1")[-1].split("-")[0]
        )
        candidate["conditions"] = (
            f"{version} {variant}, {sensors}, "
            f"mean actor, leg domain {args.leg_domain}, "
            f"PD {candidate['pd_hz']} Hz, integration {candidate['integration_hz']} Hz"
        )
        if args.task in (WALK_V28, *UNIFIED_TASKS):
            candidate["conditions"] += f", fixed leg Kd {candidate['nominal_leg_kd']}"
    if getattr(args, "task", None) in UNIFIED_TASKS:
        candidate["locomotion_mode"] = args.mode
        if args.task == UNIFIED_V3_TASK:
            candidate.update(
                stage2_revision=3,
                command_shape=variant or "accel_ramp",
                final_holding_phase="Stable Holding",
                stable_leg_control="actor",
            )
    return candidate


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def run_candidate(output, candidate, argv, chunks, metadata):
    name = candidate["candidate"]
    output.mkdir(parents=True, exist_ok=False)
    metadata = {**metadata, **candidate}
    write_json(output / "metadata.json", metadata)
    log_dir = output / "worker_logs"
    log_dir.mkdir()
    reports = []
    status = {"status": "running", "completed_batches": 0, "planned_batches": len(chunks)}
    try:
        script = Path(__file__).resolve().parents[2] / "scripts/evaluate_stop_recovery.py"
        for i, chunk in enumerate(chunks):
            log = log_dir / f"batch_{i:03d}.log"
            status.update(active_batch=i, phase="worker", worker_log=str(log.relative_to(output)))
            write_json(output / "status.json", status)
            print(f"{name} {i + 1}/{len(chunks)}: {len(chunk)} cases → {log}", flush=True)
            command = [
                sys.executable,
                "-u",
                "-X",
                "faulthandler",
                str(script),
                *argv,
                "--output",
                str(output),
                "--worker-batch",
                str(i),
            ]
            if not metadata.get("holding_check"):
                command.extend(
                    (
                        "--stop-controller",
                        candidate["stop_controller"]["name"],
                        "--leg-controller",
                        candidate["leg_controller"],
                    )
                )
            if "v26_trial" in candidate:
                command.extend(("--v26-trial", candidate["v26_trial"]))
            if "wheel_friction" in candidate:
                command.extend(("--wheel-friction", str(candidate["wheel_friction"])))
            if "holding_trial" in candidate:
                command.extend(("--holding-trial", candidate["holding_trial"]))
            if "deceleration_noise" in candidate:
                command.extend(("--deceleration-noise", candidate["deceleration_noise"]))
            with log.open("w", encoding="utf-8") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
            status["phase"] = "report"
            batch = json.loads((output / f"batch_{i:03d}" / "summary.json").read_text())
            if [report["case"]["id"] for report in batch] != [case["id"] for case in chunk]:
                raise RuntimeError(f"Unexpected cases in batch {i:03d}. See {log}.")
            reports.extend(batch)
            status["completed_batches"] += 1
            write_report(output, reports, metadata)
        status.update(active_batch=None, phase="plots", worker_log=None)
        write_json(output / "status.json", status)
        write_diagnostic_plots(output, reports)
        status.update(status="complete", phase="complete")
    except BaseException as exc:
        status.update(status="interrupted_or_failed", error_type=type(exc).__name__, error=str(exc))
        if isinstance(exc, subprocess.CalledProcessError):
            status["worker_returncode"] = exc.returncode
        (output / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"{name}: {status['phase']} failed. See {output / 'failure.log'}", file=sys.stderr, flush=True)
        raise
    finally:
        write_json(output / "status.json", status)
    print(f"정지·회복 평가: {output / 'report.md'}")
