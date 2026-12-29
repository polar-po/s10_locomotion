"""Frozen Walk rollouts with the training command source and 5 ms motor traces."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .drive_diagnostics import JOINTS, MODES
from .torque_windows import DT, LIMIT, SIDE, ReversalWindows, write_json

TASK = "Research-S10-Stage1V27-Walk"
V28_TASK = "Research-S10-Stage1V28-Walk"
V28_CONDITIONS = {
    "A": "V28 학습 조건 유지, 다리 12축 Kd 1.5 고정",
    "STRESS": "동일한 V28 정책에서 다리 12축 Kd도 V27처럼 무작위로 적용",
}
CONDITIONS = {
    "A": "학습 분포와 상태별 행동 탐색 유지",
    "B": "행동 탐색만 제거하고 평균 행동 사용",
    "C": "링크·몸통 질량과 관성 편차만 제거, COM 편차 유지",
    "D": "다리 Kp·Kd만 명목값으로 고정, 강도·지연·영점·배터리 편차 유지",
    "KD": "다리 Kd만 1.5로 고정, Kp와 나머지 학습 조건 유지",
    "KP": "다리 Kp만 80으로 고정, Kd와 나머지 학습 조건 유지",
    "E": "액터 센서 관측 잡음만 제거",
    "F": "평균 행동, 센서 잡음 및 모터·질량·관성·COM·마찰 편차 제거. 지형·스폰·명령·외란 시나리오 유지",
}
FIX_KP = ("D", "F", "KP")
FIX_KD = ("D", "F", "KD")


def set_condition(cfg, condition):
    # Preserve the event schedule and its draws. These overrides are diagnostic only.
    if condition in ("C", "F"):
        events = cfg.events
        events.randomize_rigid_body_mass.params["mass_distribution_params"] = (1.0, 1.0)
        events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (0.0, 0.0)
        events.randomize_rigid_body_inertia.params["inertia_distribution_params"] = (1.0, 1.0)
    if condition in ("E", "F"):
        cfg._evaluation_noise_sensor = "none"
    if condition == "F":
        events.randomize_com_positions.params["com_range"] = {axis: (0.0, 0.0) for axis in "xyz"}
        events.randomize_rigid_body_material.params.update(
            static_friction_range=(0.8, 0.8), dynamic_friction_range=(0.8, 0.8), restitution_range=(0.0, 0.0)
        )


def prepare(args):
    from isaaclab.terrains.height_field import HfTerrainBaseCfg

    from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

    from isaaclab_tasks.utils import resolve_task_config

    import s10_locomotion.tasks  # noqa: F401

    from .baseline_runner import digest, prepare_playback_contract, restore_v19_profile, training_profile

    cfg, agent = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=False, overrides=())
    revision = cfg.stage1_revision
    conditions = V28_CONDITIONS if revision == 28 else CONDITIONS
    with args.checkpoint.open("rb") as stream:
        saved = torch.load(stream, weights_only=False, map_location="cpu")
        if revision == 28:
            stream.seek(0)
            checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    infos = saved["infos"]
    prepare_playback_contract(cfg, infos["s10_control_contract"])
    restore_v19_profile(cfg, infos)
    cfg.validate()
    if not cfg.balanced_training or digest(training_profile(cfg)) != infos[f"s10_v{revision}_training_mix"]:
        raise ValueError(f"V{revision} training profile mismatch")
    if cfg.sim.dt != DT or cfg.decimation != 4 or not cfg.observations.policy.enable_corruption:
        raise ValueError("Expected training sensor path with 5 ms motors and a 20 ms policy")
    state = infos["s10_distance_curriculum"]
    levels, types = state["levels"], state["types"]
    terrain = cfg.scene.terrain.terrain_generator.copy()
    for sub in terrain.sub_terrains.values():
        sub.size = terrain.size
        if isinstance(sub, HfTerrainBaseCfg):
            sub.horizontal_scale = terrain.horizontal_scale
            sub.vertical_scale = terrain.vertical_scale
            sub.slope_threshold = terrain.slope_threshold
    if state["generator_sha256"] != digest(terrain.to_dict()) or state["events_sha256"] != digest(cfg.events.to_dict()):
        raise ValueError("Training terrain or events have changed since the checkpoint")
    n = levels.numel()
    expected = torch.div(torch.arange(n), n / terrain.num_cols, rounding_mode="floor").long()
    if (
        levels.shape != (n,)
        or not n
        or levels.dtype != torch.long
        or types.dtype != torch.long
        or (levels < 0).any()
        or (levels >= terrain.num_rows).any()
        or not torch.equal(expected, types)
    ):
        raise ValueError("Invalid saved terrain assignment")
    cfg.scene.num_envs = n
    cfg.seed = agent.seed = args.seed
    set_condition(cfg, args.condition)
    nominal = cfg.scene.robot.actuators["joint"]
    if revision == 28 and cfg.fixed_leg_kd != 1.5:
        raise ValueError("Expected V28 training Kd=1.5")
    if (revision == 28 or args.condition in ("KD", "KP")) and (nominal.stiffness != 80.0 or nominal.damping != 1.5):
        raise ValueError("Expected nominal leg Kp=80 and Kd=1.5")
    fixed_kd = args.condition in FIX_KD or (revision == 28 and args.condition == "A")
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    meta = dict(
        task=args.task,
        revision=revision,
        checkpoint=str(args.checkpoint),
        iteration=int(saved["iter"]),
        num_envs=n,
        condition=args.condition,
        description=conditions[args.condition],
        fixed_leg_gains={
            "kp": float(nominal.stiffness) if args.condition in FIX_KP else None,
            "kd": float(nominal.damping) if fixed_kd else None,
        },
        action_mode="mean" if args.condition in ("B", "F") else "sampled",
        seed=args.seed,
        policy_steps=args.steps,
        physics_dt_s=DT,
        policy_dt_s=DT * 4,
        side_ticks=SIDE,
        threshold_nm=LIMIT,
        max_events=args.max_events,
        leg_order=JOINTS,
        modes=MODES,
        wheels=["fl", "fr", "hl", "hr"],
        events_sha256=digest(cfg.events.to_dict()),
        checkpoint_events_sha256=state["events_sha256"],
        terrain_sha256=state["generator_sha256"],
        policy_updates=0,
        skip_nonintegrated_leg_write=True,
        initial_state="saved terrain assignments, fresh episodes and startup draws",
    )
    if revision == 28:
        meta["checkpoint_sha256"] = checkpoint_sha256
    return cfg, agent, saved, meta


def select_v28_damping(leg, condition):
    """Leave the native V28 action intact or expose both underlying reset draws."""
    if condition not in V28_CONDITIONS or leg.fixed_leg_kd != 1.5:
        raise ValueError("Expected the unmodified V28 leg action before the diagnostic")
    if condition == "STRESS":
        leg.fixed_leg_kd = None


def restore(runner, saved, meta):
    """Verify the *runtime* recipe separately from the original validated in prepare()."""
    from .baseline_runner import digest, validate_contract
    from .tasks.locomotion.config.s10.stage1.rewards_v26 import start_schedule

    env = runner.env.unwrapped
    terrain = env.scene.terrain
    infos = saved["infos"]
    state = infos["s10_distance_curriculum"]
    validate_contract(env.cfg, infos["s10_control_contract"])
    if (
        digest(env.cfg.events.to_dict()) != meta["events_sha256"]
        or digest(terrain.cfg.terrain_generator.to_dict()) != meta["terrain_sha256"]
        or not torch.equal(terrain.terrain_types.cpu(), state["types"])
        or terrain.terrain_levels.shape != state["levels"].shape
    ):
        raise ValueError("Unexpected runtime event or terrain layout")
    # C/F intentionally have a different startup event recipe. Never feed altered
    # checkpoint metadata to the training runner or resume its optimizer.
    runner.alg.load(saved, {"actor": True, "critic": True, "optimizer": False, "rnd": False}, strict=True)
    runner.alg.eval_mode()
    if meta["task"] == V28_TASK:
        select_v28_damping(env.action_manager.get_term("joint_pos"), meta["condition"])
    runner.current_learning_iteration = int(saved["iter"]) + 1
    terrain.terrain_levels.copy_(state["levels"])
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    env.scene.env_origins[:] = terrain.env_origins
    env.episode_length_buf.zero_()
    runner.env.reset()
    start_schedule(env, runner.current_learning_iteration, runner.cfg["num_steps_per_env"])
    term = env.command_manager.get_term("base_velocity")
    term.coverage.start(meta["policy_steps"])
    env.episode_length_buf.zero_()
    runner.env.reset()
    # Start accounting after all setup, without discarding the planned spawn.
    # Both tasks skip the non-integrated scene write at the leg actuator itself.
    motor = env.action_manager.get_term("joint_pos").motor
    motor.reversals.clear()
    motor.flip_count.zero_()
    motor.last_torque.zero_()
    if not torch.equal(terrain.terrain_levels.cpu(), state["levels"]):
        raise RuntimeError("Initial reset changed the saved terrain assignment")
    return term


def motor_condition(base, condition):
    if condition not in FIX_KP and condition not in FIX_KD:
        return
    if condition == "F":
        from .sensor_evaluation import nominal_actuators

        nominal_actuators(base)
    # There are two gain draws (actuator and reset event). Use nominal constants
    # rather than copying the already randomized stiffness and damping tensors.
    motor = base.scene["robot"].actuators["joint"]
    nominal = base.cfg.scene.robot.actuators["joint"]
    if condition in FIX_KP:
        motor.random_stiffness.fill_(float(nominal.stiffness))
    if condition in FIX_KD:
        motor.random_damping.fill_(float(nominal.damping))


def save_dynamics(output, term):
    from .sensor_measurements import tensor

    robot = term.robot
    data = robot.data
    arrays = {
        "body_mass": tensor(data.body_mass),
        "body_inertia_raw": tensor(data.body_inertia).reshape(term._env.num_envs, -1, 3, 3),
        "body_com_pos_b": tensor(data.body_com_pos_b),
        "joint_armature": tensor(data.joint_armature),
    }
    for key, value in arrays.items():
        if value.shape[0] != term._env.num_envs or not torch.isfinite(value).all():
            raise RuntimeError(f"Invalid startup dynamics: {key} {value.shape}")
    np.savez_compressed(
        output / "dynamics.npz",
        body_names=np.asarray(robot.body_names),
        joint_names=np.asarray(robot.joint_names),
        **{k: v.cpu().numpy() for k, v in arrays.items()},
    )


class MotorTrace:
    """Pair both actuator callbacks at the same pre-integration state."""

    def __init__(self, term, windows):
        self.term, self.windows = term, windows
        self.leg = term._env.action_manager.get_term("joint_pos")
        self.motor = self.leg.motor
        self.wheel = term.robot.actuators["wheel"]
        device = term.device
        self.order = torch.as_tensor(self.leg.order, device=device)
        self.leg_ids = torch.as_tensor(term.leg_ids, device=device)
        self.wheel_ids = torch.as_tensor(term.wheel_joint_ids, device=device)
        names = [term.robot.joint_names[i] for i in term.wheel_joint_ids]
        self.wheel_order = torch.tensor([self.wheel.joint_names.index(name) for name in names], device=device)
        if tuple(term.robot.joint_names[i] for i in term.leg_ids) != tuple(f"{key}_joint" for key in JOINTS):
            raise ValueError("Unexpected logical joint order")
        if self.motor.flip_limit != LIMIT:
            raise ValueError("Unexpected native torque reversal threshold")
        self.pending = {}
        self.gain_min = torch.full((3, 12), torch.inf, device=device)
        self.gain_max = torch.full_like(self.gain_min, -torch.inf)

    def attach(self, stack):
        for actuator, hook in ((self.motor, self.capture_legs), (self.wheel, self.capture_wheels)):
            if hasattr(actuator, "diagnostic_callback"):
                raise RuntimeError("Another motor recorder is active")
            actuator.diagnostic_callback = hook
            stack.callback(delattr, actuator, "diagnostic_callback")

    def begin(self, action, mean):
        t = self.term
        terrain = t._env.scene.terrain
        support, _ = t.dynamic_gait_reference()
        self.policy = {
            "action": action,
            "mean": mean,
            "command": t.command,
            "preparing": t.preparing,
            "gait": torch.stack((t.phase, t.gait_amplitude, t.gait_frequency, t.gait_duty), 1),
            "swing": ~support & (t.gait_amplitude > 0)[:, None],
            "terrain": torch.stack((terrain.terrain_levels, terrain.terrain_types), 1),
        }

    def capture_wheels(self, before, after, qd, requested, applied, damping):
        self._pair("wheel", (qd[:, self.wheel_order], applied[:, self.wheel_order]))

    def capture_legs(self, before, after, qd, requested, applied, damping):
        # Measure the motor inputs on every physics tick, also after partial resets.
        gains = torch.stack((self.motor.random_stiffness, damping, self.motor.motor_strength))
        low, high = torch.aminmax(gains, dim=1)
        self.gain_min = torch.minimum(self.gain_min, low)
        self.gain_max = torch.maximum(self.gain_max, high)
        derivative = damping * (after - qd)
        self._pair("joint", (qd, requested, applied, derivative))

    def gain_summary(self):
        return {
            name: {
                "min": min(low),
                "max": max(high),
                "varying_axes": sum(lo != hi for lo, hi in zip(low, high, strict=True)),
            }
            for name, low, high in zip(
                ("kp", "kd", "strength"), self.gain_min.tolist(), self.gain_max.tolist(), strict=True
            )
        }

    def _pair(self, key, values):
        from .sensor_measurements import tensor, wheel_contact_forces

        if key in self.pending:
            raise RuntimeError(f"Duplicate {key} callback at tick {self.windows.tick}")
        self.pending[key] = values
        if len(self.pending) < 2:
            return
        qd, request, torque, derivative = self.pending.pop("joint")
        wheel_qd, wheel_torque = self.pending.pop("wheel")
        term, motor = self.term, self.motor
        data = term.robot.data
        q = tensor(data.joint_pos)
        order = self.order
        self.windows.push(
            dict(
                **self.policy,
                mode=motor.reversals.mode,
                leg_q=q[:, self.leg_ids],
                leg_qd=qd[:, order],
                leg_target=motor.applied_target[:, order],
                leg_target_before_delay=self.leg.processed_actions,
                leg_p=(request - derivative)[:, order],
                leg_d=derivative[:, order],
                leg_torque_applied=torque[:, order],
                leg_requested=request[:, order],
                force_w=wheel_contact_forces(term),
                wheel_q=q[:, self.wheel_ids],
                wheel_qd=wheel_qd,
                wheel_torque_applied=wheel_torque,
                root_quat_w=tensor(data.root_quat_w),
                root_lin_vel_b=tensor(data.root_lin_vel_b),
                root_ang_vel_b=tensor(data.root_ang_vel_b),
                kp=motor.random_stiffness[:, order],
                kd=motor.random_damping[:, order],
                bias=motor.pos_bias[:, order],
                strength=motor.motor_strength[:, order],
                delay_ticks=motor.positions_delay_buffer.time_lags,
                t_n_vel=motor.t_n_vel,
                wheel_t_n_vel=self.wheel.t_n_vel,
            )
        )


def motion_summary(coverage):
    """Measure tracking and posture over all eligible frames, including no-event episodes."""
    total = coverage.values.sum((1, 2)).cpu().tolist()
    seconds = total[coverage.fields["move_seconds"]]
    values = {"move_seconds": seconds}
    if seconds > 0:
        for name in ("vx", "yaw"):
            values[f"{name}_rmse"] = (total[coverage.fields[f"{name}_square_seconds"]] / seconds) ** 0.5
    for direction in ("forward", "backward"):
        for leg in ("hl", "hr"):
            key = f"{direction}_{leg}"
            prefix = "gait_leg_" + key + "_"
            count = int(coverage.live[prefix + "frames"])
            values[key + "_frames"] = count
            if count:
                values[key + "_knee_abs_deg"] = np.degrees(float(coverage.live[prefix + "knee_abs"]) / count)
                values[key + "_hipx_rms_nm"] = (float(coverage.live[prefix + "hipx_sq"]) / count) ** 0.5
    return values


def rollout(runner, term, args, meta):
    wrapped = runner.env
    windows = ReversalWindows(
        args.output,
        wrapped.num_envs,
        wrapped.device,
        args.max_events,
        args.seed,
        sample_controls=meta["fixed_leg_gains"]["kd"] is None,
    )
    trace = MotorTrace(term, windows)
    alg = runner.alg
    with ExitStack() as hooks, torch.inference_mode():
        trace.attach(hooks)
        obs = wrapped.get_observations().to(runner.device)
        for step in range(1, args.steps + 1):
            motor_condition(wrapped.unwrapped, args.condition)
            # Reuse the training path for phase-dependent exploration, preparation
            # and Full Holding's conditional mean. Never collect PPO storage.
            sampled = alg.act(obs)
            mean = alg.transition.distribution_params[0].masked_fill(term.preparing[:, None], 0.0)
            action = mean if args.condition in ("B", "F") else sampled
            trace.begin(action, mean)
            obs, _, done, _ = wrapped.step(action)
            alg.transition.clear()
            obs = obs.to(runner.device)
            if windows.tick != 4 * step or trace.pending:
                raise RuntimeError(f"Motor clock mismatch at policy step {step}: {windows.tick} ticks")
            windows.reset_done(done)
            if step == 1 or step % 100 == 0 or step == args.steps:
                observed = trace.gain_summary()
                for name, target in meta.get("fixed_leg_gains", {}).items():
                    if target is not None and (observed[name]["min"] != target or observed[name]["max"] != target):
                        raise RuntimeError(f"{args.condition} {name} changed during rollout: {observed[name]}")
                if meta.get("task") == V28_TASK:
                    for name in ("kp", "kd", "strength"):
                        if meta["fixed_leg_gains"].get(name) is None and observed[name]["varying_axes"] != 12:
                            raise RuntimeError(
                                f"{args.condition} expected variation on all 12 {name} axes: {observed[name]}"
                            )
                if step in (1, args.steps) and (args.condition in ("KD", "KP") or meta.get("task") == V28_TASK):
                    print(
                        f"{args.condition} 실제 적용 범위  "
                        + "  ".join(f"{name} {v['min']:.4f}~{v['max']:.4f}" for name, v in observed.items()),
                        flush=True,
                    )
                hits = int(windows.total.sum())
                print(
                    f"{args.condition} {step}/{args.steps}  반전 {hits:,}  HL Knee {int(windows.total[8]):,}"
                    f"  100ms 이후 {int(windows.segments.groups['steady'].total.sum()):,}"
                    f"  첫 반전 저장 {len(windows.rows)}",
                    flush=True,
                )
                if hits != int(trace.motor.flip_count) or int(windows.nonfinite):
                    raise RuntimeError("Invalid values or inconsistent native motor count")
        counters = trace.motor.reversals.counters()
        counters["large_torque_flips"] = trace.motor.flip_count
        expected = windows.tick * wrapped.num_envs * len(JOINTS)
        if int(counters["exposure_reset"] + counters["exposure_running"]) != expected:
            raise RuntimeError("Native exposure includes missing or extra motor ticks")
        native = {
            k: int(v)
            for k, v in counters.items()
            if k.startswith(("flip_", "knee_bin_", "reversals_", "exposure_", "large_", "reset_zero_leg_target"))
            and not k.startswith(("flip_context_", "flip_example_"))
        }
        return windows.finish(native, dict(meta, motion=motion_summary(term.coverage), leg_gain_ranges=observed))


def main(argv=None):
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--task", choices=(TASK, V28_TASK), default=TASK)
    parser.add_argument("--condition", choices=list(CONDITIONS | V28_CONDITIONS), default="A")
    parser.add_argument("--steps", type=int, default=1200, help="50 Hz control steps, no PPO updates")
    parser.add_argument("--max-events", type=int, default=96, help="Post-startup first-onset window budget")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plan", action="store_true", help="Validate metadata and configuration without simulation")
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    conditions = V28_CONDITIONS if args.task == V28_TASK else CONDITIONS
    if args.condition not in conditions:
        parser.error(f"{args.task} supports conditions {', '.join(conditions)}")
    if args.steps <= 0 or args.max_events <= 0 or args.seed < 0:
        parser.error("Use positive steps and max-events, and a nonnegative seed")
    args.checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    cfg, agent, saved, meta = prepare(args)
    if args.plan:
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return
    import gymnasium as gym

    from isaaclab.app import launch_simulation

    from isaaclab_rl.entrypoints.common import close_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from .training import create_training_runner

    args.visualizer = ["none"] if args.visualizer is None else args.visualizer
    args.video, args.video_length, args.real_time = False, None, False
    if args.output is None:
        args.output = Path("results") / f"v{meta['revision']}_torque_{args.condition}_{datetime.now():%Y%m%d_%H%M%S}"
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    print(
        f"V{meta['revision']} {args.condition} · {meta['description']} · {meta['num_envs']}개 환경\n{args.output}",
        flush=True,
    )
    write_json(args.output / "metadata.json", meta)
    with launch_simulation(cfg, args):
        env = gym.make(args.task, cfg=cfg)
        try:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
            agent.device = wrapped.device
            runner = create_training_runner(wrapped, agent)
            term = restore(runner, saved, meta)
            save_dynamics(args.output, term)
            result = rollout(runner, term, args, meta)
        finally:
            close_env(env)
    print(f"진단 완료  반전 {result['native']['large_torque_flips']:,}건 · 저장 {result['windows']}개")
    print(args.output / "report.md")
