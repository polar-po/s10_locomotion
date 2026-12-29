"""최고속도 예외가 없는 명령, 이동 시 trot, 성능 기반 승급입니다."""

from __future__ import annotations

import math

import torch

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils import configclass

from s10_locomotion.tasks.locomotion.mdp.base_velocity_command import UniformVelocityCommand

from .signals import (
    contact_wheel_speed,
    gait_scores,
    planar_velocity,
    roll_pitch,
    tracking_tolerances,
    wheel_ground,
    yaw_velocity,
)


def indices(env, env_ids):
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)


def stopped(command):
    # m/s와 rad/s를 하나의 norm에 섞지 않습니다. 제자리 회전은 정지가 아닙니다.
    return (command[:, :2].norm(dim=1) < 0.05) & (command[:, 2].abs() < 0.10)


def pure_lateral(command):
    """Pure side steps have zero longitudinal and yaw requests in the Walk sampler."""
    vx, vy, yaw = command.unbind(1)
    return (vx == 0) & (vy.abs() >= 0.05) & (yaw == 0)


def effective_stop_command(command):
    """All three axes are zero only inside the joint XY/yaw stop deadband."""
    return torch.where(stopped(command)[:, None], torch.zeros_like(command), command)


def trot_reference(phase, amplitude, duty=0.60, clearance=0.05, smooth=False):
    """FL, FR, HL, HR 순서의 접촉 목표와 바퀴 하단 여유 높이입니다."""
    offsets = phase.new_tensor([0.0, 0.5, 0.5, 0.0])
    leg_phase = (phase[:, None] + offsets) % 1.0
    contact = (leg_phase < duty) | (amplitude[:, None] <= 0)
    swing = ((leg_phase - duty) / (1.0 - duty)).clamp(0, 1)
    arc = torch.sin(math.pi * swing)
    height = clearance * amplitude[:, None] * (arc.square() if smooth else arc)
    return contact, height


def gait_reference(term):
    if hasattr(term, "dynamic_gait_reference"):
        return term.dynamic_gait_reference()
    return trot_reference(
        term.phase,
        term.gait_amplitude,
        term.cfg.duty_factor,
        term.cfg.foot_clearance,
        smooth=getattr(term.cfg, "smooth_swing", False),
    )


def gait_period_steps(term):
    """고정 주기는 기존 정수, 가변 주기는 환경별 정수 tensor를 반환합니다."""
    frequency = getattr(term, "gait_frequency", term.cfg.gait_frequency)
    if isinstance(frequency, torch.Tensor):
        return (1 / (frequency * term._env.step_dt)).round().long().clamp_min(1)
    return max(1, round(1 / (frequency * term._env.step_dt)))


def gait_stance_time(term):
    return getattr(term, "gait_duty", term.cfg.duty_factor) / getattr(term, "gait_frequency", term.cfg.gait_frequency)


class Stage1VelocityCommand(UniformVelocityCommand):
    """현재 상한에서만 샘플링합니다. 0단계 명령·보상 전역 상태를 사용하지 않습니다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.initial = torch.tensor(cfg.initial_ranges, device=self.device)
        self.final = torch.tensor(
            [cfg.ranges.lin_vel_x, cfg.ranges.lin_vel_y, cfg.ranges.ang_vel_z], device=self.device
        )
        self.progress = cfg.initial_progress
        self.yaw_progress = cfg.initial_yaw_progress if cfg.advanced_curriculum else cfg.initial_progress
        self.disturbance_progress = cfg.initial_disturbance_progress
        self.transition_progress = 0.0
        self.rest_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.target = torch.zeros_like(self.vel_command_b)
        self.ramp_start = torch.zeros_like(self.vel_command_b)
        self.ramp_age = torch.zeros(self.num_envs, device=self.device)
        self.ramp_duration = torch.full_like(self.ramp_age, cfg.ramp_time)
        self.segment_age = torch.zeros_like(self.ramp_age)
        self.phase = torch.zeros_like(self.ramp_age)
        self.rest_age = torch.zeros_like(self.ramp_age)
        self.start_ready = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.gait_amplitude = torch.zeros_like(self.ramp_age)
        self.step_count = torch.zeros_like(self.ramp_age)
        self.moving_steps = torch.zeros_like(self.ramp_age)
        self.stopped_steps = torch.zeros_like(self.ramp_age)
        self.standing_good_steps = torch.zeros_like(self.ramp_age)
        self.walking_steps = torch.zeros_like(self.ramp_age)
        self.walking_good_steps = torch.zeros_like(self.ramp_age)
        self.swing_steps = torch.zeros_like(self.ramp_age)
        self.stance_steps = torch.zeros_like(self.ramp_age)
        self.traversed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.near_limit_steps = torch.zeros_like(self.ramp_age)
        self.near_limit_good = torch.zeros_like(self.ramp_age)
        self.distance = torch.zeros_like(self.ramp_age)
        self.target_distance = torch.zeros_like(self.ramp_age)
        self.window = torch.zeros(8, device=self.device)
        self.last_window = torch.zeros(4, device=self.device)
        self.advanced_counts = {
            name: torch.zeros_like(self.ramp_age)
            for name in (
                "linear_steps",
                "linear_good",
                "yaw_steps",
                "yaw_good",
                "exposure_steps",
                "forward_steps",
                "backward_steps",
                "turn_steps",
                "combined_steps",
                "sideways_steps",
                "left_steps",
                "right_steps",
            )
        }
        self.advanced_window = torch.zeros(6, device=self.device)
        self.last_advanced = torch.zeros(2, device=self.device)
        self.bad_windows = [0, 0]
        self.metric_denominators = {}
        for group in ("forward", "backward", "turn", "combined", "sideways", "left", "right"):
            for metric in ("tracking_pass", "linear_pass", "yaw_pass"):
                key = f"{group}_{metric}"
                self.metrics[key] = torch.zeros_like(self.ramp_age)
                self.metric_denominators[key] = f"{group}_steps"
        self.metrics["stop_wheel_speed"] = torch.zeros_like(self.ramp_age)
        for name in (
            "stop_drift",
            "standing_pass",
            "tracking_pass",
            "trot_contact_match",
            "posture_error",
            "knee_flip",
            "base_height",
            "height_error",
            "roll_deg",
            "pitch_deg",
            "max_hipx",
            "max_joint_error",
            "wheel_speed",
            "standing_contacts",
            "invalid_height_rays",
            "walking_pass",
            "swing_lift",
            "stance_contact",
            "contact_wheel_speed",
        ):
            self.metrics[name] = torch.zeros_like(self.ramp_age)
        self.leg_ids = self.robot.find_joints(env.cfg.leg_joint_names, preserve_order=True)[0]
        self.knee_ids = self.robot.find_joints(env.cfg.knee_joint_names, preserve_order=True)[0]
        self.wheel_joint_ids = self.robot.find_joints(env.cfg.wheel_joint_names, preserve_order=True)[0]
        self.wheel_ids = self.robot.find_bodies(["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"], preserve_order=True)[
            0
        ]
        self.contact_ids = env.scene["contact_forces"].find_bodies(
            ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"], preserve_order=True
        )[0]
        for leg in ("fl", "fr", "hl", "hr"):
            counter = f"{leg}_swing_steps"
            self.advanced_counts[counter] = torch.zeros_like(self.ramp_age)
            for metric in ("clearance", "height_error", "lift_fraction"):
                key = f"{leg}_swing_{metric}"
                self.metrics[key] = torch.zeros_like(self.ramp_age)
                self.metric_denominators[key] = counter
        for axis in ("x", "y"):
            self.metrics[f"error_vel_{axis}"] = torch.zeros_like(self.ramp_age)

    @property
    def limits(self):
        yaw = self.yaw_progress if self.cfg.advanced_curriculum else self.progress
        progress = self.initial.new_tensor([self.progress, self.progress, yaw])
        return self.initial + progress[:, None] * (self.final - self.initial)

    def _resample_command(self, env_ids):
        ids = indices(self._env, env_ids)
        count = len(ids)
        bounds = self.limits
        sample = torch.rand(count, 3, device=self.device)
        sample = bounds[:, 0] + sample * (bounds[:, 1] - bounds[:, 0])
        slot = torch.rand(count, device=self.device)
        # v5 일반 에피소드: 정지20/제자리회전20/병진30/복합30%.
        # 기존 정책용 분기는 제자리회전10/병진40%를 유지합니다.
        sample[slot < 0.20] = 0
        turn_end = 0.40 if self.cfg.improved_control else 0.30
        sample[(slot >= 0.20) & (slot < turn_end), :2] = 0
        sample[(slot >= turn_end) & (slot < 0.70), 2] = 0
        if self.cfg.advanced_curriculum:
            # 복합 명령의 1/4은 현재 상한 근처를 경험합니다. 최종 상한을 미리 넣지 않습니다.
            corner = (slot >= 0.70) & (torch.rand(count, device=self.device) < 0.25)
            signs = torch.where(torch.rand(count, 2, device=self.device) < 0.5, -1.0, 1.0)
            fraction = 0.70 + 0.30 * torch.rand(count, 2, device=self.device)
            sample[corner, 0] = (signs[:, 0] * fraction[:, 0] * bounds[0, 1])[corner]
            sample[corner, 2] = (signs[:, 1] * fraction[:, 1] * bounds[2, 1])[corner]
        if self.cfg.walking:
            # 병진 명령 중 일부는 순수 횡보행으로 학습합니다.
            lateral = (slot >= turn_end) & (slot < turn_end + 0.10)
            sample[lateral, 0] = 0
        linear_speed = sample[:, :2].norm(dim=1, keepdim=True)
        sample[:, :2] *= (bounds[0, 1] / linear_speed.clamp_min(1e-6)).clamp(max=1.0)
        sample[:, :2] *= linear_speed >= 0.05
        sample[:, 2] *= sample[:, 2].abs() >= 0.10
        if self.cfg.improved_control:
            sample[self.rest_episode[ids]] = 0
        self.ramp_start[ids] = self.vel_command_b[ids]
        self.target[ids] = sample
        # v4 외란 연동 전환을 보존하고, v5는 별도 전환 진행도로 10→30%를 경험합니다.
        probability = (
            self.cfg.initial_abrupt_probability
            + (self.cfg.abrupt_probability - self.cfg.initial_abrupt_probability) * self.disturbance_progress
            if self.cfg.advanced_curriculum
            else self.cfg.abrupt_probability * self.progress
        )
        abrupt = torch.rand(count, device=self.device) < probability
        duration = self.cfg.ramp_time
        if self.cfg.improved_control:
            probability = 0.10 + 0.20 * self.transition_progress
            abrupt = torch.rand(count, device=self.device) < probability
            duration = self.cfg.ramp_time + (0.10 - self.cfg.ramp_time) * self.transition_progress
        self.ramp_duration[ids] = torch.where(abrupt, 0.0, duration)
        self.ramp_age[ids] = 0
        self.segment_age[ids] = 0
        self.is_heading_env[ids] = False

    def _advance_gait(self):
        active = (~stopped(self.vel_command_b)).float() if self.cfg.walking else torch.zeros_like(self.phase)
        if self.cfg.advanced_curriculum and self.cfg.walking:
            restart = (active > 0) & self.start_ready
            # 재출발 한 번에 한 번만 고릅니다. 짧은 0/이동 입력은 위상을 재선택하지 않습니다.
            chosen = (torch.rand(self.num_envs, device=self.device) >= 0.5).float() * 0.5
            self.phase = torch.where(restart, chosen, self.phase)
            self.rest_age = torch.where(active > 0, 0.0, self.rest_age + self._env.step_dt)
            self.start_ready = torch.where(active > 0, False, self.start_ready)
        change = self._env.step_dt / self.cfg.gait_transition_time
        self.gait_amplitude += (active - self.gait_amplitude).clamp(-change, change)
        self.phase = (self.phase + self._env.step_dt * self.cfg.gait_frequency * self.gait_amplitude) % 1.0
        if self.cfg.advanced_curriculum:
            self.start_ready |= (self.rest_age >= self.cfg.confirmed_rest_time) & (self.gait_amplitude <= 0)
        else:
            self.phase[self.gait_amplitude <= 0] = 0
        self.is_standing_env[:] = stopped(self.vel_command_b)

    def _update_command(self):
        self.ramp_age += self._env.step_dt
        self.segment_age += self._env.step_dt
        alpha = (self.ramp_age / self.ramp_duration.clamp_min(1e-6)).clamp(max=1)
        self.vel_command_b[:] = torch.lerp(self.ramp_start, self.target, alpha[:, None])
        self._advance_gait()

    def _update_metrics(self):
        data = self.robot.data
        velocity = planar_velocity(data)
        yaw_rate = yaw_velocity(data)
        speed = self.vel_command_b[:, :2].norm(dim=1)
        error = (velocity - self.vel_command_b[:, :2]).norm(dim=1)
        yaw_error = (yaw_rate - self.vel_command_b[:, 2]).abs()
        valid_step = self._env.episode_length_buf > 0
        is_stopped = stopped(self.vel_command_b)
        settled = (self.segment_age > self.cfg.ramp_time + 0.5) & valid_step
        moving = (~is_stopped) & settled
        standing = is_stopped & settled
        linear_tolerance, yaw_tolerance = tracking_tolerances(self.vel_command_b)
        good = (error <= linear_tolerance) & (yaw_error <= yaw_tolerance)
        near = moving & (self.vel_command_b[:, 0] >= 0.80 * self.limits[0, 1])
        self.moving_steps += moving
        self.stopped_steps += standing
        self.near_limit_steps += near
        self.target_distance += speed * moving * self._env.step_dt
        # 이동 방향으로 진행한 거리입니다. 왕복 명령에서도 순변위로 오판하지 않습니다.
        direction = self.vel_command_b[:, :2] / speed[:, None].clamp_min(1e-6)
        self.distance += (velocity * direction).sum(dim=1) * moving * self._env.step_dt
        # 실제 타일 경계 통과를 기억합니다. 중앙 평탄부에서 흔들리는 것으로 승급하지 않습니다.
        relative = data.root_pos_w.torch[:, :2] - self._env.scene.env_origins[:, :2]
        half_size = relative.new_tensor(self._env.scene.terrain.cfg.terrain_generator.size) * 0.5
        self.traversed |= (relative.abs() > half_size).any(dim=1) & valid_step
        self.step_count += valid_step
        self.metrics["error_vel_xy"] += error * valid_step
        component_error = (velocity - self.vel_command_b[:, :2]).abs()
        self.metrics["error_vel_x"] += component_error[:, 0] * valid_step
        self.metrics["error_vel_y"] += component_error[:, 1] * valid_step
        self.metrics["error_vel_yaw"] += yaw_error * valid_step
        self.metrics["stop_drift"] += velocity.norm(dim=1) * standing
        self.metrics["tracking_pass"] += good * moving
        q = data.joint_pos.torch
        reference = data.default_joint_pos.torch
        joint_error = (q[:, self.leg_ids] - reference[:, self.leg_ids]).abs()
        posture_error = joint_error.mean(dim=1)
        self.metrics["posture_error"] += posture_error * valid_step
        signs = q.new_tensor([1.0, 1.0, -1.0, -1.0])
        self.metrics["knee_flip"] += (q[:, self.knee_ids] * signs < 0).any(dim=1) & valid_step
        forces = self._env.scene["contact_forces"].data.net_forces_w_history.torch
        contact = forces[:, :, self.contact_ids].norm(dim=-1).amax(dim=1) > 3.0
        ground = wheel_ground(self._env, self.wheel_ids)
        height = data.root_pos_w.torch[:, 2] - ground.mean(dim=1)
        angles = roll_pitch(data).abs()
        hits = self._env.scene["height_scanner"].data.ray_hits_w.torch
        valid_rays = torch.isfinite(hits).all(dim=-1) & (hits.abs().amax(dim=-1) < 1e6)
        standing_good = good & (posture_error < 0.15) & (angles.amax(dim=1) < math.radians(5))
        standing_good &= joint_error.amax(dim=1) < 0.30
        standing_good &= joint_error.reshape(-1, 4, 3)[:, :, 0].amax(dim=1) < 0.15
        standing_good &= (height - 0.40).abs() < 0.03
        standing_good &= contact.all(dim=1)
        standing_good &= valid_rays.float().mean(dim=1) >= 0.90
        if self.cfg.improved_control:
            standing_good &= velocity.norm(dim=1) <= 0.02
            standing_good &= yaw_rate.abs() <= 0.05
            standing_good &= angles.amax(1) <= math.radians(3)
            standing_good &= joint_error.reshape(-1, 4, 3)[:, :, 0].amax(1) <= 0.08
            standing_good &= data.joint_vel.torch[:, self.wheel_joint_ids].abs().amax(1) * 0.081 <= 0.02
        if getattr(self.cfg, "support_profile", None):
            from .signals import adaptive_support_state

            standing_good = adaptive_support_state(self._env, contact, ground)["supported"]
        self.standing_good_steps += standing_good & standing
        self.metrics["standing_pass"] += standing_good & standing
        self.metrics["standing_contacts"] += contact.float().mean(dim=1) * standing
        self.metrics["base_height"] += height * valid_step
        self.metrics["height_error"] += (height - 0.40).abs() * valid_step
        self.metrics["roll_deg"] += torch.rad2deg(angles[:, 0]) * valid_step
        self.metrics["pitch_deg"] += torch.rad2deg(angles[:, 1]) * valid_step
        self.metrics["max_hipx"] += q[:, self.leg_ids].reshape(-1, 4, 3)[:, :, 0].abs().amax(dim=1) * valid_step
        self.metrics["max_joint_error"] += joint_error.amax(dim=1) * valid_step
        self.metrics["wheel_speed"] += data.joint_vel.torch[:, self.wheel_joint_ids].abs().mean(dim=1) * valid_step
        invalid = (~valid_rays).float().mean(dim=1)
        self.metrics["invalid_height_rays"] += invalid * valid_step
        gait_good = torch.ones_like(good)
        if self.cfg.walking:
            if hasattr(self, "dynamic_gait_reference"):
                desired, swing_height = self.dynamic_gait_reference()
            else:
                desired, swing_height = trot_reference(
                    self.phase, self.gait_amplitude, self.cfg.duty_factor, self.cfg.foot_clearance
                )
            clearance = data.body_pos_w.torch[:, self.wheel_ids, 2] - ground - 0.081
            _, quality, _, _ = gait_scores(contact, desired, clearance, swing_height)
            rolling = contact_wheel_speed(data, self.wheel_joint_ids, contact)
            gait_good = (quality >= 0.60) & (rolling <= 0.05) & (valid_rays.float().mean(dim=1) >= 0.90)
            gait_active = moving & (self.gait_amplitude >= 0.95)
            self.walking_steps += gait_active
            self.walking_good_steps += gait_good & gait_active
            self.metrics["walking_pass"] += gait_good & gait_active
            self.metrics["contact_wheel_speed"] += rolling * gait_active
            swing = (~desired) & gait_active[:, None]
            stance = desired & gait_active[:, None]
            self.swing_steps += swing.sum(dim=1)
            self.stance_steps += stance.sum(dim=1)
            self.metrics["swing_lift"] += (~contact & swing).sum(dim=1)
            self.metrics["stance_contact"] += (contact & stance).sum(dim=1)
            self.metrics["trot_contact_match"] += (contact == desired).float().mean(dim=1) * moving
            for i, leg in enumerate(("fl", "fr", "hl", "hr")):
                mask = swing[:, i]
                self.advanced_counts[f"{leg}_swing_steps"] += mask
                self.metrics[f"{leg}_swing_clearance"] += clearance[:, i] * mask
                self.metrics[f"{leg}_swing_height_error"] += (clearance[:, i] - swing_height[:, i]).abs() * mask
                self.metrics[f"{leg}_swing_lift_fraction"] += (~contact[:, i]) & mask
        self.near_limit_good += near & good & gait_good
        if self.cfg.advanced_curriculum:
            linear_good, yaw_good = error <= linear_tolerance, yaw_error <= yaw_tolerance
            translating = self.vel_command_b[:, :2].norm(dim=1) >= 0.05
            rotating = self.vel_command_b[:, 2].abs() >= 0.10
            masks = {
                "forward": (self.vel_command_b[:, 0] >= 0.05) & ~rotating,
                "backward": (self.vel_command_b[:, 0] <= -0.05) & ~rotating,
                "turn": ~translating & rotating,
                "combined": translating & rotating,
                "sideways": (self.vel_command_b[:, 0].abs() < 0.05) & translating & ~rotating,
                "left": self.vel_command_b[:, 2] >= 0.10,
                "right": self.vel_command_b[:, 2] <= -0.10,
            }
            for group, mask in masks.items():
                mask &= moving
                self.advanced_counts[f"{group}_steps"] += mask
                for name, passed in (("tracking_pass", good), ("linear_pass", linear_good), ("yaw_pass", yaw_good)):
                    self.metrics[f"{group}_{name}"] += mask & passed
            linear_near = moving & ~rotating & (self.vel_command_b[:, 0].abs() >= 0.8 * self.limits[0, 1])
            yaw_near = moving & ~translating & (self.vel_command_b[:, 2].abs() >= 0.8 * self.limits[2, 1])
            for group, mask, passed in (("linear", linear_near, good), ("yaw", yaw_near, good)):
                self.advanced_counts[f"{group}_steps"] += mask
                self.advanced_counts[f"{group}_good"] += mask & passed & gait_good
            # 낮은 요철은 실제 지면 변화, 경사는 중앙 평탄부 이탈을 측정합니다.
            types = getattr(self._env.scene.terrain, "terrain_types", torch.zeros_like(self.step_count))
            generator = self._env.scene.terrain.cfg.terrain_generator
            flat_columns = round(generator.num_cols * generator.sub_terrains["flat"].proportion)
            exposed = (types < flat_columns) | ((ground.amax(1) - ground.amin(1)) > 0.002)
            exposed |= relative.abs().amax(1) > 1.10
            self.advanced_counts["exposure_steps"] += exposed & moving & valid_rays.float().mean(1).ge(0.90)
            wheels = data.joint_vel.torch[:, self.wheel_joint_ids].abs().mean(1) * 0.081
            self.metrics["stop_wheel_speed"] += wheels * standing

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        if not len(ids):
            return {}
        extras = {}
        for name, values in self.metrics.items():
            denominator = self.moving_steps if name in {"tracking_pass", "trot_contact_match"} else self.step_count
            if name in {"stop_drift", "standing_pass", "standing_contacts"}:
                denominator = self.stopped_steps
            if name == "stop_wheel_speed":
                denominator = self.stopped_steps
            if name in self.metric_denominators:
                denominator = self.advanced_counts[self.metric_denominators[name]]
            if name in {"walking_pass", "contact_wheel_speed"}:
                denominator = self.walking_steps
            if name == "swing_lift":
                denominator = self.swing_steps
            if name == "stance_contact":
                denominator = self.stance_steps
            # 정지 구간이 없는 에피소드를 0점으로 섞어 drift를 낮추지 않습니다.
            extras[name] = values[ids].sum() / denominator[ids].sum().clamp_min(1)
            values[ids] = 0
        for buffer in (
            self.step_count,
            self.moving_steps,
            self.stopped_steps,
            self.standing_good_steps,
            self.walking_steps,
            self.walking_good_steps,
            self.swing_steps,
            self.stance_steps,
            self.traversed,
            self.near_limit_steps,
            self.near_limit_good,
            self.distance,
            self.target_distance,
            self.phase,
            self.gait_amplitude,
        ):
            buffer[ids] = 0
        for buffer in self.advanced_counts.values():
            buffer[ids] = 0
        self.rest_age[ids] = 0
        self.start_ready[ids] = False
        if self.cfg.advanced_curriculum and self.cfg.walking:
            self.phase[ids] = (torch.rand(len(ids), device=self.device) >= 0.5).float() * 0.5
        self.vel_command_b[ids] = 0
        if self.cfg.improved_control:
            self.rest_episode[ids] = torch.rand(len(ids), device=self.device) < self.cfg.rest_episode_probability
        self.command_counter[ids] = 0
        self._resample(ids)
        return extras


@configclass
class Stage1VelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = Stage1VelocityCommand
    initial_ranges: tuple = ((-0.5, 0.5), (0.0, 0.0), (-0.4, 0.4))
    walking: bool = False
    ramp_time: float = 0.30
    abrupt_probability: float = 0.20
    gait_frequency: float = 2.0
    duty_factor: float = 0.60
    foot_clearance: float = 0.05
    gait_transition_time: float = 0.30
    curriculum_enabled: bool = True
    initial_progress: float = 0.0
    advanced_curriculum: bool = False
    improved_control: bool = False
    rest_episode_probability: float = 0.10
    keyboard_raw: bool = False
    keyboard_untrained: bool = False
    initial_yaw_progress: float = 0.0
    initial_disturbance_progress: float = 0.0
    initial_abrupt_probability: float = 0.05
    initial_push_fraction: float = 0.10
    confirmed_rest_time: float = 0.50


def stage1_curriculum(env, env_ids, command_name="base_velocity", window_size=200):
    """이동 추종·정지 유지·실제 타일 통과를 구분하여 승급합니다."""
    term = env.command_manager.get_term(command_name)
    if term.cfg.advanced_curriculum:
        from .curriculum import update_curriculum

        return update_curriculum(env, env_ids, command_name, window_size)
    ids = indices(env, env_ids)
    eligible = (term.moving_steps[ids] > 0) | (term.stopped_steps[ids] > 0) | env.termination_manager.terminated[ids]
    valid = ids[eligible]
    failed = env.termination_manager.terminated[valid]
    term.window += torch.stack(
        (
            eligible.sum(),
            (~failed).sum(),
            term.near_limit_steps[valid].sum(),
            term.near_limit_good[valid].sum(),
            term.stopped_steps[ids].sum(),
            term.standing_good_steps[ids].sum(),
            term.walking_steps[valid].sum(),
            term.walking_good_steps[valid].sum(),
        )
    )
    if term.cfg.curriculum_enabled and term.window[0] >= window_size:
        survival = term.window[1] / term.window[0].clamp_min(1)
        tracking = term.window[3] / term.window[2].clamp_min(1)
        standing = term.window[5] / term.window[4].clamp_min(1)
        walking = term.window[7] / term.window[6].clamp_min(1) if term.cfg.walking else standing.new_tensor(1.0)
        term.last_window[:] = torch.stack((survival, tracking, standing, walking))
        if (
            survival >= 0.90
            and tracking >= 0.80
            and standing >= 0.80
            and term.window[2] >= 100
            and term.window[4] >= 100
            and (not term.cfg.walking or (walking >= 0.80 and term.window[6] >= 100))
        ):
            span = float(term.final[0, 1] - term.initial[0, 1])
            term.progress = min(1.0, round(term.progress + 0.1 / span, 6)) if span > 0 else 1.0
        term.window.zero_()
    # 지형은 각 환경에서 별도로 승급·강등합니다. 속도 상한은 정책 전체가 공유합니다.
    terrain = env.scene.terrain
    moving = term.target_distance[ids] > 0.25
    advance = moving & term.traversed[ids] & (term.distance[ids] >= 0.80 * term.target_distance[ids])
    advance &= ~env.termination_manager.terminated[ids]
    if term.cfg.walking:
        advance &= (term.walking_steps[ids] >= 100) & (term.walking_good_steps[ids] >= 0.80 * term.walking_steps[ids])
    retreat = moving & (
        env.termination_manager.terminated[ids] | (term.distance[ids] < 0.50 * term.target_distance[ids])
    )
    if term.cfg.curriculum_enabled and terrain.cfg.terrain_generator.curriculum:
        terrain.update_env_origins(ids, advance, retreat)
    return {
        "limit": term.limits[0, 1],
        "progress": term.progress,
        "terrain_level": terrain.terrain_levels.float().mean(),
        "window_survival": term.last_window[0],
        "window_tracking": term.last_window[1],
        "window_standing": term.last_window[2],
        "window_walking": term.last_window[3],
    }


def gait_observation(env, command_name="base_velocity"):
    term = env.command_manager.get_term(command_name)
    angle = 2 * math.pi * term.phase
    return torch.stack((angle.sin(), angle.cos()), dim=1)


def curriculum_push(env, env_ids, command_name="base_velocity", max_delta=0.2):
    term = env.command_manager.get_term(command_name)
    ids = indices(env, env_ids)
    asset = env.scene["robot"]
    velocity = asset.data.root_vel_w.torch[ids].clone()
    delta = torch.rand(len(ids), 2, device=env.device) * 2 - 1
    fraction = (
        term.cfg.initial_push_fraction + (1 - term.cfg.initial_push_fraction) * term.disturbance_progress
        if term.cfg.advanced_curriculum
        else term.progress
    )
    velocity[:, :2] += delta * max_delta * fraction
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
