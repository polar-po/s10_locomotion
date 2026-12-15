"""정해진 명령·평면 경사에서 저장된 S10 정책을 정량 평가합니다. 학습하지 않습니다."""

import argparse
import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import trimesh

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.managers import CurriculumTermCfg, EventTermCfg
from isaaclab.terrains import MeshPlaneTerrainCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    handle_deprecated_rsl_rl_cfg,
)

from isaaclab_tasks.utils import resolve_task_config

import s10_locomotion.tasks  # noqa: F401
from s10_locomotion.playback import validate_checkpoint_revision
from s10_locomotion.tasks.locomotion.config.s10.stage1.commands import (
    Stage1VelocityCommand,
    Stage1VelocityCommandCfg,
    gait_reference,
    trot_reference,
)
from s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum import KinematicVelocityCommand, UnifiedVelocityCommand
from s10_locomotion.research_cases import CATEGORIES, command_at, research_cases
from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import (
    planar_velocity,
    roll_pitch,
    wheel_ground,
    yaw_velocity,
)
from s10_locomotion.training import create_playback_runner
from s10_locomotion.validation.training_guard import active_training


def inclined_floor(difficulty, cfg):
    angle = math.radians(cfg.angle_degrees)
    sx, sy = cfg.size
    mesh = trimesh.creation.box(extents=(sx / math.cos(angle), sy, 0.2))
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-angle, (0, 1, 0)))
    mesh.apply_translation((sx / 2, sy / 2, -0.1 / math.cos(angle)))
    return [mesh], np.array((sx / 2, sy / 2, 0.0))


@configclass
class InclineCfg(MeshPlaneTerrainCfg):
    function = inclined_floor
    angle_degrees: float = 0.0


class EvaluationVelocityCommand(Stage1VelocityCommand):
    def _resample_command(self, env_ids):
        self.is_heading_env[env_ids] = False

    def _update_command(self):
        if not hasattr(self, "evaluation_targets"):
            self.evaluation_targets = torch.tensor(self.cfg.evaluation_targets, device=self.device)
        t = self._env.common_step_counter * self._env.step_dt
        if getattr(self.cfg, "evaluation_transition", False):
            if t < 2:
                factor, age = 0.0, t
            elif t < 8:
                factor, age = min((t - 2) / 0.3, 1.0), t - 2
            elif t < 12:
                factor, age = max(1 - (t - 8) / 0.3, 0.0), t - 8
            elif t < 18:
                factor, age = -min((t - 12) / 0.3, 1.0), t - 12
            else:
                factor, age = -max(1 - (t - 18) / 0.3, 0.0), t - 18
        elif t < 2:
            factor, age = 0.0, t
        elif t < 12:
            factor, age = min((t - 2) / 0.3, 1.0), t - 2
        else:
            factor, age = max(1 - (t - 12) / 0.3, 0.0), t - 12
        self.vel_command_b[:] = self.evaluation_targets * factor
        self.target[:] = self.vel_command_b
        self.segment_age.fill_(age)
        self._advance_gait()


@configclass
class EvaluationCommandCfg(Stage1VelocityCommandCfg):
    class_type: type = EvaluationVelocityCommand
    evaluation_targets: tuple = ()


class KinematicEvaluationCommand(KinematicVelocityCommand):
    """v15의 clock/관측/보상 계약을 유지하고 명령과 지형 배정만 고정합니다."""

    _resample_command = EvaluationVelocityCommand._resample_command
    _update_command = EvaluationVelocityCommand._update_command

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.episode_duration.fill_(60)

    def assign_tasks(self, ids):
        # 저장된 sampler의 자동 배정으로 고정 benchmark의 지형 열을 덮어쓰지 않습니다.
        pass


class UnifiedEvaluationCommand(UnifiedVelocityCommand):
    _resample_command = EvaluationVelocityCommand._resample_command
    _update_command = EvaluationVelocityCommand._update_command

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.episode_duration.fill_(65)

    def assign_tasks(self, ids):
        pass


def research_update_command(self):
    t = self._env.common_step_counter * self._env.step_dt
    requested = self.command.new_tensor(np.stack([command_at(c, t) for c in self.cfg.research_cases]))
    changed = (requested != self.target).any(1)
    self.segment_age = torch.where(changed, 0., self.segment_age + self._env.step_dt)
    self.vel_command_b.copy_(requested)
    self.target.copy_(requested)
    self._advance_gait()


class ResearchEvaluationCommand(EvaluationVelocityCommand):
    _update_command = research_update_command


class ResearchKinematicEvaluationCommand(KinematicEvaluationCommand):
    _update_command = research_update_command

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.episode_duration.fill_(65)


class ResearchUnifiedEvaluationCommand(UnifiedEvaluationCommand):
    _update_command = research_update_command


def configure_research(cfg, cases):
    """Reuse the fixed planar terrain evaluation, including its safe root reset."""
    from s10_locomotion.tasks.locomotion.config.s10.stage1.events import TerrainSafeRootReset
    from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import LowRoughTerrainCfg

    generator = cfg.scene.terrain.terrain_generator
    generator.size = (48., 8.)
    for key, case in zip(generator.sub_terrains, cases, strict=True):
        if case["terrain"] == "low_rough":
            a = case["amplitude"]
            generator.sub_terrains[key] = LowRoughTerrainCfg(
                proportion=1/len(cases), amplitude_range=(a,a), noise_range=(-a,a),
                noise_step=0.001, downsampled_scale=0.2, border_width=0.25)
    cfg.events.randomize_reset_base.func = TerrainSafeRootReset
    params = cfg.events.randomize_reset_base.params
    params["pose_range"]["z"] = (0.03, 0.03)
    command = cfg.commands.base_velocity
    command.research_cases = tuple(cases)
    command.class_type = (ResearchUnifiedEvaluationCommand if cfg.stage1_revision == 16
                          else ResearchKinematicEvaluationCommand if cfg.stage1_revision == 15
                          else ResearchEvaluationCommand)
    cfg.episode_length_s = 65


def research_pre_step(record, base, term, robot, policy, obs):
    d = robot.data
    record("research_command", term.command)
    t = base.common_step_counter * base.step_dt
    record("research_requested", term.command.new_tensor(np.stack([command_at(c,t) for c in term.cfg.research_cases])))
    record("research_velocity", torch.cat((planar_velocity(d), yaw_velocity(d)[:, None]), -1))
    record("research_root_position", d.root_link_pos_w.torch)
    record("research_angles", roll_pitch(d)*180/math.pi)
    record("research_wheel_speed", d.joint_vel.torch[:, term.wheel_joint_ids])
    record("research_joint_error", d.joint_pos.torch[:, term.leg_ids] - d.default_joint_pos.torch[:, term.leg_ids])
    pos = d.body_link_pos_w.torch[:, term.wheel_ids]
    rel = pos - d.root_link_pos_w.torch[:, None]
    quat = d.root_link_quat_w.torch[:,None].expand(-1,4,-1)
    local = quat_apply_inverse(quat.reshape(-1,4),rel.reshape(-1,3)).reshape(-1,4,3)
    record("research_foot_body", local)
    record("research_width", torch.stack((local[:,0,1]-local[:,1,1],local[:,2,1]-local[:,3,1]),-1))
    ground = wheel_ground(base, term.wheel_ids)
    record("research_ground", ground)
    record("research_height", d.root_link_pos_w.torch[:,2]-ground.mean(1))
    record("research_clearance", d.body_pos_w.torch[:,term.wheel_ids,2]-ground-0.081)
    forces = base.scene["contact_forces"].data.net_forces_w_history.torch[:,:,term.contact_ids]
    record("research_contact", forces.norm(dim=-1).amax(1)>3)
    record("research_foot_world", pos)
    hits = base.scene["height_scanner"].data.ray_hits_w.torch
    record("research_ground_valid", (torch.isfinite(hits).all(-1)&(hits.abs().amax(-1)<1e6)).float().mean(1))
    if hasattr(policy, "estimate_velocity"):
        record("research_estimate", policy.estimate_velocity(obs))
        record("research_truth", obs["velocity_target"])


def evaluation_clearance(env, term, normal, ground_reference=False):
    """기존 평면 기준을 보존하고 새 평가는 학습과 같은 바퀴별 실제 지면 기준을 선택합니다."""
    data = env.scene["robot"].data
    if ground_reference:
        return data.body_pos_w.torch[:, term.wheel_ids, 2] - wheel_ground(env, term.wheel_ids) - 0.081
    position = data.body_link_pos_w.torch[:, term.wheel_ids]
    return ((position - env.scene.env_origins[:, None]) * normal[:, None]).sum(-1) - 0.081


def cases_for(walking, repeats=2, fast=False):
    if fast and walking:
        raise ValueError("고속 명령 묶음은 Drive 전용입니다.")
    yaw = 0.3 if walking else 0.4
    specs = [
        ("stop", (0, 0, 0)),
        ("forward_slow", (0.1, 0, 0)),
        ("forward", (0.3, 0, 0)),
        ("backward", (-0.3, 0, 0)),
        ("left_turn", (0, 0, yaw)),
        ("right_turn", (0, 0, -yaw)),
    ]
    specs += (
        [("left_side", (0, 0.1, 0)), ("right_side", (0, -0.1, 0))]
        if walking
        else [("forward_left", (0.3, 0, yaw)), ("forward_right", (0.3, 0, -yaw))]
    )
    if fast:
        specs = [
            ("forward", (0.3, 0, 0)),
            ("forward_08", (0.8, 0, 0)),
            ("forward_12", (1.2, 0, 0)),
            ("backward_12", (-1.2, 0, 0)),
            ("fast_left", (0.8, 0, 0.4)),
            ("fast_right", (0.8, 0, -0.4)),
        ]
    return [dict(angle=a, name=n, command=c, repeat=r) for a in (0, 3, 5, 8) for n, c in specs for r in range(repeats)]


def evaluation_incline_columns(cases):
    """One equally weighted configuration per fixed benchmark column."""
    if not cases:
        raise ValueError("evaluation cases cannot be empty")
    configs = {}
    for column, case in enumerate(cases):
        angle = case["angle"]
        label = "flat" if angle == 0 else f"slope_{angle}"
        if label in configs:
            label = f"{label}_column_{column}"
        configs[label] = InclineCfg(proportion=1 / len(cases), angle_degrees=angle)
    return configs


def configure_evaluation(cfg, cases, randomized=False, seed=42, fast=False, stage1_gate=False, transition=False):
    cfg.seed = seed
    cfg.scene.num_envs = len(cases)
    cfg.episode_length_s = 60
    generator = cfg.scene.terrain.terrain_generator
    if cfg.stage1_revision in (10, 101, 11, 12, 13, 14, 15, 16) and not stage1_gate:
        from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg

        from s10_locomotion.tasks.locomotion.config.s10.stage1.events import TerrainSafeRootReset

        # 별도 평면 경사 평가는 높이장 지형이 아니므로 기존 평면 경사 리셋을 선택합니다.
        generator = TerrainGeneratorCfg(
            **{key: value for key, value in vars(generator).items() if key in vars(TerrainGeneratorCfg())}
        )
        generator.class_type = TerrainGenerator
        cfg.scene.terrain.terrain_generator = generator
        cfg.events.randomize_reset_base.func = TerrainSafeRootReset
        cfg.events.randomize_reset_base.params = {
            key: value
            for key, value in cfg.events.randomize_reset_base.params.items()
            if key in {"pose_range", "velocity_range"}
        }
    generator.size = (48.0 if fast else 24.0, 8.0)
    generator.num_rows, generator.num_cols = 1, len(cases)
    generator.border_width, generator.seed, generator.use_cache = 0, seed, False
    # Each environment has its own terrain column. The reset and support
    # reward index sub_terrains by that column, not by the unique slope kind.
    # Match the configuration list to the actual column order.
    generator.sub_terrains = evaluation_incline_columns(cases)
    generator.curriculum = True
    if stage1_gate:
        from s10_locomotion.stage1_gate import terrain_columns
        from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import LowRoughTerrainCfg

        variants, _ = terrain_columns(cases)
        generator.size = (40.0, 16.0)
        generator.num_cols = len(variants)
        generator.sub_terrains = {
            f"case_{i}": (
                LowRoughTerrainCfg(
                    proportion=1 / len(variants),
                    amplitude_range=(amplitude, amplitude),
                    noise_range=(-amplitude, amplitude),
                    noise_step=0.001,
                    downsampled_scale=0.20,
                    border_width=0.25,
                )
                if terrain == "low_rough"
                else InclineCfg(proportion=1 / len(variants), angle_degrees=angle)
            )
            for i, (terrain, angle, amplitude) in enumerate(variants)
        }
        if cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14, 15, 16):
            from isaaclab.terrains import HfPyramidSlopedTerrainCfg

            generator.size = (40.0, 40.0)  # 학습과 같은 정사각형 경사 프로필을 사용합니다.
            for i, (terrain, angle, _) in enumerate(variants):
                if terrain == "slope":
                    gradient = math.tan(math.radians(abs(angle)))
                    generator.sub_terrains[f"case_{i}"] = HfPyramidSlopedTerrainCfg(
                        proportion=1 / len(variants),
                        slope_range=(gradient, gradient),
                        inverted=angle < 0,
                        platform_width=2.0,
                        border_width=0.25,
                    )
            if cfg.stage1_revision == 9:
                cfg.events.randomize_reset_base.params["slope_start_probability"] = 1.0
            else:
                from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import RepeatedPyramidTerrainCfg

                for i, (terrain, _angle, _) in enumerate(variants):
                    if terrain == "slope":
                        previous = generator.sub_terrains[f"case_{i}"]
                        generator.sub_terrains[f"case_{i}"] = RepeatedPyramidTerrainCfg(
                            proportion=previous.proportion,
                            slope_range=previous.slope_range,
                            inverted=previous.inverted,
                            platform_width=2.0,
                            cell_size=8.0,
                            border_width=0.0,
                        )
                    elif terrain == "flat":
                        generator.sub_terrains[f"case_{i}"] = MeshPlaneTerrainCfg(proportion=1 / len(variants))
                # 40m 지도 중앙(8m 셀의 정상)에서 -X로 2m: +X 방향의 실제 경사면입니다.
                cfg.events.randomize_reset_base.params["fixed_xy"] = (-2.0, 0.0)
    cfg.scene.terrain.max_init_terrain_level = 0
    cfg.scene.terrain.physics_material.static_friction = 1.0
    cfg.scene.terrain.physics_material.dynamic_friction = 1.0
    cfg.curriculum.forward_speed = None
    if stage1_gate:
        from s10_locomotion.stage1_gate import assign_evaluation_terrain, terrain_columns

        cfg.curriculum.forward_speed = CurriculumTermCfg(
            func=assign_evaluation_terrain, params={"columns": tuple(terrain_columns(cases)[1])}
        )
    command = EvaluationCommandCfg()
    for name, value in vars(cfg.commands.base_velocity).items():
        if name != "class_type":
            setattr(command, name, value)
    command.evaluation_targets = tuple(tuple(c["command"]) for c in cases)
    if transition:
        command.evaluation_transition = True
    if cfg.stage1_revision == 16:
        command.class_type = UnifiedEvaluationCommand
    elif cfg.stage1_revision == 15:
        command.class_type = KinematicEvaluationCommand
    command.curriculum_enabled = False
    command.resampling_time_range = (1000.0, 1000.0)
    cfg.commands.base_velocity = command
    cfg.observations.policy.enable_corruption = False
    cfg.events.randomize_push_robot = None
    cfg.events.randomize_reset_base.params["pose_range"] = {
        axis: (0.0, 0.0) for axis in ("x", "y", "roll", "pitch", "yaw")
    }
    if not randomized:
        cfg.scene.terrain.physics_material.restitution = 0.0
        for name, term in list(vars(cfg.events).items()):
            if isinstance(term, EventTermCfg) and term.mode == "startup" and name != "randomize_rigid_body_material":
                setattr(cfg.events, name, None)
        cfg.events.randomize_rigid_body_material.params.update(
            static_friction_range=(0.8, 0.8), dynamic_friction_range=(0.8, 0.8), restitution_range=(0, 0)
        )
        cfg.events.randomize_actuator_gains = None
        cfg.events.randomize_reset_joints.params["position_range"] = (0, 0)
        for actuator in cfg.scene.robot.actuators.values():
            actuator.motor_strength = actuator.PD_random_range = (1, 1)
            actuator.pos_bias_range = (0, 0)
            actuator.min_delay = actuator.max_delay = 0
            actuator.t_n_vel_range = (0.35, 0.35)
    elif cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14, 15, 16):
        # 평가 시작 시에는 아직 체크포인트의 진행도가 복원되지 않았습니다.
        # randomized 평가는 명시적으로 최종 모터 랜덤화 범위를 사용합니다.
        params = cfg.events.randomize_actuator_gains.params
        for key in tuple(params):
            if key.startswith("initial_"):
                params[key] = params[key.replace("initial_", "final_")]


def summarize(cases, arrays, yaw_floor=0.10, support_metrics=False, transition=False):
    """전체 예정 구간을 분모로 평가합니다. 첫 실패 이후 재시작 샘플은 성공으로 세지 않습니다."""
    result = []
    times = arrays["time"]
    for i, case in enumerate(cases):
        failed = arrays["done"][:, i].astype(bool)
        valid = np.cumsum(failed) == 0
        row = dict(case)
        row["first_reset_s"] = float(times[np.where(failed)[0][0]]) if failed.any() else None
        for phase, window in (
            ("motion", (times >= 4) & (times < (8 if transition else 12))),
            ("braking", times >= (19 if transition else 13)),
        ):
            mask = window & valid
            scores = {
                "scheduled_samples": int(window.sum()),
                "valid_samples": int(mask.sum()),
                "tracking_fraction": 0.0,
                "quiet_fraction": 0.0,
            }
            if mask.any():
                vel, cmd = arrays["velocity"][mask, i], arrays["command"][mask, i]
                error = np.linalg.norm(vel[:, :2] - cmd[:, :2], axis=-1)
                yaw_error = np.abs(vel[:, 2] - cmd[:, 2])
                good = error <= np.maximum(0.05, 0.2 * np.linalg.norm(cmd[:, :2], axis=-1))
                good &= yaw_error <= np.maximum(yaw_floor, 0.2 * np.abs(cmd[:, 2]))
                quiet = (np.linalg.norm(vel[:, :2], axis=-1) <= 0.02) & (np.abs(vel[:, 2]) <= 0.05)
                quiet &= np.abs(arrays["wheel_speed"][mask, i]).max(axis=-1) * 0.081 <= 0.02
                contact = arrays["contact"][mask, i]
                scores.update(
                    tracking_fraction=float(good.sum() / window.sum()),
                    quiet_fraction=float(quiet.sum() / window.sum()),
                    velocity_mean=vel.mean(0).tolist(),
                    velocity_std=vel.std(0).tolist(),
                    linear_error_mean=float(error.mean()),
                    yaw_error_mean=float(yaw_error.mean()),
                    front_rear_width_mean=arrays["width"][mask, i].mean(0).tolist(),
                    hipx_abs_mean=float(np.abs(arrays["q"][mask, i][:, [0, 3, 6, 9]]).mean()),
                    contact_slip_mean=float(arrays["contact_slip"][mask, i][contact].mean()) if contact.any() else None,
                    wheel_torque_abs_p95=float(np.quantile(np.abs(arrays["torque"][mask, i, 12:]), 0.95)),
                    gait_contact_match=float((contact == arrays["expected_contact"][mask, i]).mean()),
                )
                if "geometry_xy_error" in arrays:
                    scores["geometry_xy_error_mean_m"] = arrays["geometry_xy_error"][mask, i].mean((0, 1)).tolist()
                    scores["stance_length_mean_m"] = float(arrays["stance_length"][mask, i].mean())
                    scores["absolute_wheel_axis_radps_mean"] = float(
                        np.abs(arrays["absolute_wheel_axis_speed"][mask, i]).mean()
                    )
                    positions = arrays["root_position"][mask, i, :2]
                    scores["xy_displacement_m"] = float(np.linalg.norm(positions[-1] - positions[0]))
                    scores["xy_path_m"] = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
                    if mask.sum() >= 2:
                        scores["yaw_rate_integral_rad"] = float(np.trapezoid(vel[:, 2], times[mask]))
                if support_metrics:
                    supported = contact.all(axis=-1)
                    supported &= np.abs(arrays["angles"][mask, i]).max(axis=-1) <= 25.0
                    supported &= np.abs(arrays["qd"][mask, i, :12]).max(axis=-1) <= 1.0
                    supported &= np.linalg.norm(vel[:, :2], axis=-1) <= 0.15
                    supported &= np.abs(vel[:, 2]) <= 0.10
                    if "adaptive_support" in arrays:
                        supported = arrays["adaptive_support"][mask, i].astype(bool)
                        scores["support_quality_mean"] = float(arrays["support_quality"][mask, i].mean())
                        scores["support_ratio_p95"] = np.quantile(
                            arrays["support_ratios"][mask, i], 0.95, axis=0
                        ).tolist()
                    scores["support_fraction"] = float(supported.sum() / window.sum())
                    if "ground_span" in arrays:
                        exposed = arrays["ground_span"][mask, i] > 0.002
                        scores["terrain_exposure_fraction"] = float(exposed.sum() / window.sum())
                expected = arrays["expected_contact"][mask, i].astype(bool)
                swing = ~expected
                scores["swing_lift_fraction_each"] = ((swing & ~contact).sum(0) / np.maximum(1, swing.sum(0))).tolist()
                scores["contact_wheel_speed_mean"] = float(
                    (np.abs(arrays["wheel_speed"][mask, i]) * contact).sum() * 0.081 / max(1, contact.sum())
                )
                if "velocity_estimate_b" in arrays:
                    # 두 값 모두 action 직전의 동일 관측 시점에서 기록합니다.
                    estimate = arrays["velocity_estimate_b"][mask, i]
                    truth = arrays["velocity_true_b_before_action"][mask, i]
                    estimation_error = estimate - truth
                    scores["velocity_estimator"] = {
                        "rmse_xyz": np.sqrt(np.mean(estimation_error**2, axis=0)).tolist(),
                        "bias_xyz": estimation_error.mean(axis=0).tolist(),
                    }
            row[phase] = scores
        result.append(row)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        required=True,
        choices=[
            f"Research-S10-{stage}-{mode}" for stage in ("Stage1", "Stage1V6", "Stage1V7") for mode in ("Drive", "Walk")
        ]
        + [f"Research-S10-Stage1V7-{mode}-Oracle" for mode in ("Drive", "Walk")]
        + [
            f"Research-S10-Stage1V{'10_1' if revision == 101 else revision}-{mode}-{role}"
            for revision in (8, 9, 10, 101, 11, 12, 13)
            for mode in ("Drive", "Walk")
            for role in ("Teacher", "Student")
        ]
        + [f"Research-S10-Stage1V{revision}-{mode}" for revision in (14, 15, 16) for mode in ("Drive", "Walk")],
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("legacy", "research"), default="legacy")
    parser.add_argument("--category", choices=CATEGORIES, default="all")
    parser.add_argument("--research-detail", action="store_true")
    parser.add_argument("--long-stop", action="store_true")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--randomized", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--stage1-gate", action="store_true", help="v8의 고정 명령·요철·양방향 경사 완료 평가")
    parser.add_argument("--quality-benchmark", action="store_true", help="같은 축별 기준으로 v13/v14/v15 trace 비교")
    parser.add_argument("--transition-benchmark", action="store_true", help="22초 출발·정지·반대 방향 재출발 평가")
    parser.add_argument("--physics-dt", type=float, help="진단 전용 물리 스텝; policy dt 20ms 유지")
    parser.add_argument("--wheel-damping", type=float, help="진단 전용 nominal wheel D")
    parser.add_argument("--pd-dt", type=float, help="진단 전용 PD 주기; 토크 영차 유지")
    parser.add_argument("--solver-substeps", type=int, help="진단 전용 Newton 내부 적분 횟수")
    parser.add_argument("--joint-physics-trace", action="store_true", help="16개 관절 전체 물리 스텝 계측")
    parser.add_argument("--physics-trace", action="store_true", help="모든 wheel PD compute의 동일 시점 계측")
    parser.add_argument("--control-sweep", action="store_true", help="정지/직진/회전 및 고속 진단 명령")
    add_launcher_args(parser)
    args = parser.parse_args(argv)
    research = args.suite == "research"
    if research and (args.stage1_gate or args.fast or args.transition_benchmark or args.quality_benchmark):
        parser.error("research suite is separate from legacy/gate options")
    if args.repeats is None:
        args.repeats = 3 if args.stage1_gate or research else 2
    if args.repeats < 1 or args.output.exists():
        parser.error("repeats는 양수여야 하며 output은 새 경로여야 합니다.")
    if args.transition_benchmark and args.stage1_gate:
        parser.error("전환 진단과 정상 상태 완료 gate는 별도로 실행하세요.")
    if active_training():
        parser.error("학습이 실행 중이므로 평가를 시작하지 않습니다.")
    args.visualizer, args.video, args.video_length, args.real_time = ["none"], False, None, False
    cfg, agent = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=())
    validate_checkpoint_revision(args.checkpoint, cfg)
    if args.stage1_gate:
        from s10_locomotion.stage1_gate import gate_cases

        if cfg.stage1_revision not in (8, 9, 10, 101, 11, 12, 13, 14, 15, 16) or args.fast or args.repeats < 3:
            parser.error("--stage1-gate는 v8~v16, repeats>=3, --fast 없는 고정 평가입니다.")
        if cfg.stage1_revision in (15, 16):
            from s10_locomotion.stage1_gate import quality_gate_cases

            cases = quality_gate_cases(cfg.commands.base_velocity.walking, args.repeats)
        else:
            cases = gate_cases(cfg.commands.base_velocity.walking, args.repeats)
    elif research:
        if cfg.stage1_revision not in (5, 15, 16):
            parser.error("research suite currently supports V5/V15/V16")
        cases = research_cases(cfg.commands.base_velocity.walking, args.repeats, args.category,
                               args.research_detail, args.long_stop)
    else:
        cases = cases_for(cfg.commands.base_velocity.walking, args.repeats, args.fast)
    sampled_pd = args.pd_dt is not None or args.joint_physics_trace
    if sampled_pd and args.physics_trace:
        parser.error("전체 관절 계측과 기존 wheel-only 계측은 별도로 실행하세요.")
    diagnostic = (args.physics_dt is not None or args.wheel_damping is not None
                  or args.physics_trace or args.control_sweep or sampled_pd
                  or args.solver_substeps is not None)
    if diagnostic and (cfg.stage1_revision != 15 or args.stage1_gate or args.fast):
        parser.error("제어 진단은 v15의 일반 평가만 지원합니다. 완료 gate와 분리하세요.")
    if research and diagnostic:
        parser.error("research suite keeps existing physics; use separate control diagnostics")
    if args.control_sweep:
        from s10_locomotion.physics_diagnostics import sweep_cases

        cases = sweep_cases(cfg.commands.base_velocity.walking, args.repeats)
    configure_evaluation(cfg, cases, args.randomized, args.seed, args.fast, args.stage1_gate, args.transition_benchmark)
    if research:
        configure_research(cfg, cases)
    hold_steps = 1
    if diagnostic:
        from s10_locomotion.physics_diagnostics import configure_control_variant

        hold_steps = configure_control_variant(cfg, args.physics_dt, args.wheel_damping, args.pd_dt)
    if args.solver_substeps is not None:
        from s10_locomotion.physics_diagnostics import configure_solver_substeps

        if getattr(args, "physics", None):
            parser.error("solver substep 비교에서는 launcher physics override를 사용할 수 없습니다.")
        configure_solver_substeps(cfg, args.solver_substeps)
    from s10_locomotion.physics_diagnostics import solver_timing

    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    agent.algorithm.symmetry_cfg = None
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        task=args.task,
        revision=cfg.stage1_revision,
        velocity_source=getattr(cfg, "velocity_source", "none"),
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        seed=args.seed,
        randomized=args.randomized,
        cases=cases,
        status="started",
        dt=0.02,
        physics_dt=float(cfg.sim.dt),
        pd_dt=float(cfg.sim.dt) * hold_steps,
        pd_hold_steps=hold_steps,
        **solver_timing(cfg),
        joint_physics_trace=args.joint_physics_trace,
        decimation=int(cfg.decimation),
        wheel_damping=float(cfg.scene.robot.actuators["wheel"].damping),
        physics_trace=args.physics_trace,
        created_at=datetime.now(UTC).isoformat(),
        evaluation_duration_s=22 if args.transition_benchmark else 16,
        conditions="uniform slopes; world-level initial body; 2s settle + 10s command + 4s stop; no noise/push",
        source_sha256={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.rglob("*.py"))
        },
    )
    if research:
        metadata.update(suite="research", schema="s10_research_1", dt=float(cfg.sim.dt)*cfg.decimation,
                        evaluation_duration_s=max(c["duration_s"] for c in cases),
                        conditions="fixed planar slopes, low rough, nominal initial pose, scheduled push only; pre-action trace",
                        scheduler_profile=getattr(cfg.commands.base_velocity,"gait_scheduler",None),
                        training_ranges=[cfg.commands.base_velocity.ranges.lin_vel_x,
                                         cfg.commands.base_velocity.ranges.lin_vel_y,
                                         cfg.commands.base_velocity.ranges.ang_vel_z])
    if args.transition_benchmark:
        metadata["conditions"] = (
            "2s departure; 8s stop; 12s reversed-command restart; 18s stop; 22s total; no noise/push"
        )
    if args.stage1_gate:
        metadata["conditions"] = (
            "v8 gate: flat/5-30mm rough/slopes +/-3,8,15deg; full command matrix; "
            "2s settle + 10s command + 4s stop; no observation noise/push; "
            + ("randomized dynamics" if args.randomized else "nominal dynamics")
        )
        if cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14, 15, 16):
            metadata["conditions"] = metadata["conditions"].replace(
                "v8 gate:", f"v{cfg.stage1_revision} gate: pyramid slope starts;"
            )
            metadata["conditions"] += (
                "; slope support recovery replaces strict slope braking; slope angles are generator parameters"
            )
    (output / "environment.json").write_text(json.dumps(cfg.to_dict(), indent=2, default=str))
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    started = time.monotonic()
    try:
        with launch_simulation(cfg, args):
            env = gym.make(args.task, cfg=cfg)
            sampled = None
            try:
                wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
                base = env.unwrapped
                if args.solver_substeps is not None:
                    from s10_locomotion.physics_diagnostics import verify_solver_timing

                    metadata["runtime_solver_timing"] = verify_solver_timing(cfg, args.solver_substeps)
                    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
                runner = create_playback_runner(wrapped, agent)
                runner.load(str(args.checkpoint.resolve()), map_location=wrapped.device)
                policy = runner.get_inference_policy(device=wrapped.device)
                term, robot = base.command_manager.get_term("base_velocity"), base.scene["robot"]
                device, count = base.device, len(cases)
                if research and hasattr(term,"nominal_xy"):
                    metadata["nominal_wheel_xy"] = term.nominal_xy.detach().cpu().tolist()
                theta = torch.tensor([c["angle"] for c in cases], device=device) * math.pi / 180
                normal = torch.stack((-torch.sin(theta), torch.zeros_like(theta), torch.cos(theta)), dim=-1)
                if args.stage1_gate:
                    from s10_locomotion.stage1_gate import terrain_columns

                    expected_types = torch.tensor(terrain_columns(cases)[1], device=device)
                else:
                    expected_types = torch.arange(count, device=device)
                assert torch.equal(base.scene.terrain.terrain_types, expected_types)
                term.phase[:] = torch.tensor([0.5 * (c["repeat"] % 2) for c in cases], device=device)
                base.obs_buf = base.observation_manager.compute()
                obs, rows = wrapped.get_observations(), {}
                wheel_trace = None
                if args.physics_trace:
                    from s10_locomotion.physics_diagnostics import WheelPhysicsTrace

                    wheel_trace = WheelPhysicsTrace(base, cases, output, float(cfg.sim.dt))
                    wheel_trace.attach()
                if sampled_pd:
                    from s10_locomotion.sampled_pd import SampledPDEvaluation

                    sampled = SampledPDEvaluation(
                        base, cases, output, cfg.sim.dt, hold_steps,
                        22 if args.transition_benchmark else 16, args.joint_physics_trace,
                    )

                def record(name, value):
                    rows.setdefault(name, []).append(value.detach().cpu().numpy().copy())

                with torch.inference_mode():
                    duration = metadata["evaluation_duration_s"] if research else (22 if args.transition_benchmark else 16)
                    pushed = torch.zeros(count, dtype=torch.bool, device=device)
                    for step in range(round(duration / base.step_dt)):
                        if research:
                            research_pre_step(record, base, term, robot, policy, obs)
                        cmd = term.command.clone()
                        if cfg.stage1_revision in (15, 16):
                            expected, target_height = gait_reference(term)
                        else:
                            expected, target_height = trot_reference(
                                term.phase, term.gait_amplitude, term.cfg.duty_factor, term.cfg.foot_clearance
                            )
                        if research or cfg.stage1_revision in (15, 16) or args.quality_benchmark or args.transition_benchmark:
                            increment = getattr(
                                term, "phase_increment", base.step_dt * term.cfg.gait_frequency * term.gait_amplitude
                            )
                            record("gait_phase_advance", increment)
                            record(
                                "gait_frequency_hz",
                                getattr(term, "gait_frequency", torch.full_like(term.phase, term.cfg.gait_frequency)),
                            )
                            record(
                                "gait_duty",
                                getattr(term, "gait_duty", torch.full_like(term.phase, term.cfg.duty_factor)),
                            )
                        action = policy(obs)
                        if hasattr(policy, "estimate_velocity"):
                            record("velocity_estimate_b", policy.estimate_velocity(obs))
                            record("velocity_true_b_before_action", obs["velocity_target"])
                        if wheel_trace is not None:
                            wheel_trace.begin_policy_step(step)
                        if sampled is not None:
                            sampled.begin_policy_step(step)
                        if research:
                            # Apply known velocity impulse after pre-action records, before integration.
                            # Same root velocity API as the existing disturbance event.
                            t = step * base.step_dt
                            mask = torch.tensor([c["push_s"] is not None and t >= c["push_s"] for c in cases],
                                                device=device) & ~pushed
                            delta = torch.zeros(count, 2, device=device)
                            if mask.any():
                                ids = mask.nonzero().flatten()
                                delta[ids,0] = torch.tensor([c["push_delta_mps"] for c in cases], device=device)[ids]
                                v = robot.data.root_vel_w.torch[ids].clone()
                                v[:,:2] += delta[ids]
                                robot.write_root_velocity_to_sim_index(root_velocity=v, env_ids=ids)
                                pushed |= mask
                            record("research_push_delta_world", delta)
                        obs, _, dones, _ = wrapped.step(action)
                        if sampled is not None:
                            sampled.end_policy_step(dones)
                        if wheel_trace is not None:
                            wheel_trace.end_policy_step(dones)
                        policy.reset(dones)
                        d = robot.data
                        pos, quat = (
                            d.body_link_pos_w.torch[:, term.wheel_ids],
                            d.body_link_quat_w.torch[:, term.wheel_ids],
                        )
                        axis = quat_apply(
                            quat.reshape(-1, 4), quat.new_tensor([0, -1, 0]).expand(count * 4, 3)
                        ).reshape(count, 4, 3)
                        wheel_normal = normal[:, None].expand(-1, 4, -1).clone()
                        if cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14, 15, 16) and args.stage1_gate:
                            from s10_locomotion.tasks.locomotion.config.s10.stage1.events import pyramid_height_offset

                            configs = list(base.scene.terrain.cfg.terrain_generator.sub_terrains.values())
                            for column, terrain_cfg in enumerate(configs):
                                if not hasattr(terrain_cfg, "slope_range"):
                                    continue
                                selected = base.scene.terrain.terrain_types == column
                                local_xy = pos[selected, :, :2] - base.scene.env_origins[selected, None, :2]
                                h = base.scene.env_origins[selected, None, 2]
                                derivatives = []
                                for offset in ((0.05, 0), (0, 0.05)):
                                    delta = local_xy.new_tensor(offset)
                                    derivatives.append(
                                        (
                                            pyramid_height_offset(local_xy + delta, h, terrain_cfg)
                                            - pyramid_height_offset(local_xy - delta, h, terrain_cfg)
                                        )
                                        / 0.1
                                    )
                                normals = torch.stack(
                                    (-derivatives[0], -derivatives[1], torch.ones_like(h).expand_as(derivatives[0])), -1
                                )
                                wheel_normal[selected] = normals / normals.norm(dim=-1, keepdim=True)
                        projected = wheel_normal - axis * (axis * wheel_normal).sum(-1, keepdim=True)
                        radius = -0.081 * projected / projected.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        angular = d.body_ang_vel_w.torch[:, term.wheel_ids]
                        linear = d.body_link_lin_vel_w.torch[:, term.wheel_ids]
                        point = linear + torch.linalg.cross(angular, radius)
                        slip = point - wheel_normal * (point * wheel_normal).sum(-1, keepdim=True)
                        if cfg.stage1_revision in (15, 16) or args.quality_benchmark or args.transition_benchmark:
                            direction = torch.linalg.cross(axis, wheel_normal)
                            direction /= direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                            lateral = torch.linalg.cross(wheel_normal, direction)
                            record("contact_slip_roll", (slip * direction).sum(-1))
                            record("contact_slip_lateral", (slip * lateral).sum(-1))
                        relative = pos - d.root_link_pos_w.torch[:, None]
                        root_quat = d.root_link_quat_w.torch[:, None].expand(-1, 4, -1)
                        local = quat_apply_inverse(root_quat.reshape(-1, 4), relative.reshape(-1, 3)).reshape(
                            count, 4, 3
                        )
                        forces = base.scene["contact_forces"].data.net_forces_w_history.torch[:, :, term.contact_ids]
                        for name, value in {
                            "action": action,
                            "command": cmd,
                            "done": dones,
                            "velocity": torch.cat((planar_velocity(d), yaw_velocity(d)[:, None]), -1),
                            "q": d.joint_pos.torch[:, term.leg_ids + term.wheel_joint_ids],
                            "qd": d.joint_vel.torch[:, term.leg_ids + term.wheel_joint_ids],
                            "wheel_speed": d.joint_vel.torch[:, term.wheel_joint_ids],
                            "wheel_target": robot.actuators.target_command.velocity.torch[:, term.wheel_joint_ids],
                            "torque": robot.actuators.applied_effort.torch[:, term.leg_ids + term.wheel_joint_ids],
                            "root_position": d.root_link_pos_w.torch,
                            "root_quaternion": d.root_link_quat_w.torch,
                            "wheel_position": pos,
                            "wheel_axis": axis,
                            "wheel_linear_velocity": linear,
                            "wheel_angular_velocity": angular,
                            "contact_force": forces[:, -1],
                            "contact_slip": slip.norm(dim=-1),
                            "contact": forces.norm(dim=-1).amax(dim=1) > 3,
                            "expected_contact": expected,
                            "swing_target": target_height,
                            "clearance": evaluation_clearance(
                                base,
                                term,
                                normal,
                                cfg.stage1_revision in (15, 16) or args.quality_benchmark or args.transition_benchmark,
                            ),
                            "width": torch.stack(
                                (local[:, 0, 1] - local[:, 1, 1], local[:, 2, 1] - local[:, 3, 1]), -1
                            ),
                            "angles": roll_pitch(d) * 180 / math.pi,
                        }.items():
                            record(name, value)
                        if cfg.stage1_revision in (10, 101, 11, 12, 13, 14, 15, 16):
                            from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import (
                                nominal_wheel_xy_tensor,
                            )

                            nominal = nominal_wheel_xy_tensor(term, local)
                            record("geometry_xy_error", (local[..., :2] - nominal).abs())
                            record("stance_length", local[:, :2, 0].mean(1) - local[:, 2:, 0].mean(1))
                            record("absolute_wheel_axis_speed", (angular * axis).sum(-1))
                        if cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14, 15, 16):
                            ground = wheel_ground(base, term.wheel_ids)
                            record("ground_span", ground.amax(1) - ground.amin(1))
                        if getattr(term.cfg, "support_profile", None):
                            from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import adaptive_support_state

                            support = adaptive_support_state(base, ground=ground)
                            record("adaptive_support", support["supported"])
                            record("support_quality", support["quality"])
                            record("support_ratios", support["ratios"])
                            if cfg.stage1_revision in (15, 16) or args.quality_benchmark or args.transition_benchmark:
                                from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import (
                                    stop_recovery_state,
                                )

                                for name, value in stop_recovery_state(base, support, ground).items():
                                    record(name, value)
                        if (step + 1) % 100 == 0:
                            print(f"Evaluation {step + 1}/{round(duration / base.step_dt)}, elapsed={time.monotonic() - started:.1f}s", flush=True)
                if wheel_trace is not None:
                    wheel_trace.save()
                if sampled is not None:
                    sampled.save()
                arrays = {k: np.stack(v) for k, v in rows.items()}
                arrays["time"] = (np.arange(len(arrays["done"])) + 1) * base.step_dt
                if "velocity_estimate_b" in arrays:
                    arrays["estimation_time"] = np.arange(len(arrays["done"])) * base.step_dt
                if research:
                    arrays["research_time"] = np.arange(len(arrays["done"])) * base.step_dt
                if not all(np.isfinite(v).all() for v in arrays.values()):
                    raise RuntimeError("측정에 NaN/Inf가 있습니다.")
                np.savez_compressed(output / "trace.npz", **arrays)
                if research:
                    from s10_locomotion.research_analysis import summarize_research
                    summary = summarize_research(metadata, arrays)
                else:
                    summary = summarize(
                        cases,
                        arrays,
                        yaw_floor=0.05 if cfg.stage1_revision in (8, 9, 10, 101, 11, 12, 13, 14, 15, 16) else 0.10,
                        support_metrics=cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14, 15, 16),
                        transition=args.transition_benchmark,
                    )
                if not research and (cfg.stage1_revision in (15, 16) or args.quality_benchmark or args.transition_benchmark):
                    import copy

                    from s10_locomotion.quality_metrics import enrich_quality_summary
                    from s10_locomotion.tasks.locomotion.config.s10.stage1.env_cfg_v15 import (
                        KinematicVelocityCommandCfg,
                    )

                    quality = enrich_quality_summary(
                        copy.deepcopy(summary),
                        cases,
                        arrays,
                        KinematicVelocityCommandCfg().tracking_profile,
                        args.transition_benchmark,
                    )
                    (output / "quality_summary.json").write_text(json.dumps(quality, indent=2, allow_nan=False))
                    if cfg.stage1_revision in (15, 16):
                        summary = quality
                (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
                if args.stage1_gate:
                    from s10_locomotion.stage1_gate import assess_gate

                    if cfg.stage1_revision in (15, 16):
                        from s10_locomotion.stage1_gate import assess_quality_gate

                        assess_gate = assess_quality_gate
                    elif cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14):
                        from s10_locomotion.stage1_gate import assess_capability_gate

                        assess_gate = assess_capability_gate
                    gate = assess_gate(
                        summary,
                        metadata["checkpoint_sha256"],
                        cfg.commands.base_velocity.walking,
                        cfg.learning_role,
                        args.randomized,
                        **(
                            {"revision": cfg.stage1_revision}
                            if cfg.stage1_revision in (9, 10, 101, 11, 12, 13, 14, 15, 16)
                            else {}
                        ),
                    )
                    (output / "gate.json").write_text(json.dumps(gate, indent=2, allow_nan=False))
                    print(
                        f"Stage1 gate: {'PASS' if gate['passed'] else 'FAIL'} "
                        f"({sum(c['passed'] for c in gate['cases'])}/{len(gate['cases'])} conditions)"
                    )
                metadata.update(
                    status="completed",
                    elapsed_seconds=time.monotonic() - started,
                    total_resets=int(arrays["done"].sum()),
                )
            finally:
                if sampled is not None:
                    sampled.close()
                env.close()
    except BaseException as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Completed: {output}")
