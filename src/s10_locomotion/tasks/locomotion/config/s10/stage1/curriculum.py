"""Stage1 커리큘럼 구현. 각 env_cfg가 사용할 함수·클래스를 선택합니다."""

import torch

from isaaclab.utils.math import quat_apply

from s10_locomotion.task_curriculum import (
    CapabilityTaskSampler,
    FrontierTerrainTaskSampler,
    IndependentTerrainTaskSampler,
    TaskSampler,
    TransitionTaskSampler,
    build_tasks,
)

from .commands import (
    Stage1VelocityCommand,
    gait_period_steps,
    gait_reference,
    gait_stance_time,
    indices,
    stopped,
)
from .signals import gait_scores, planar_velocity, roll_pitch, wheel_ground, yaw_velocity


def update_curriculum(env, env_ids, command_name="base_velocity", window_size=200):
    term = env.command_manager.get_term(command_name)
    ids = indices(env, env_ids)
    failed = env.termination_manager.terminated[ids]
    eligible = (term.moving_steps[ids] > 0) | (term.stopped_steps[ids] > 0) | failed
    valid = ids[eligible]
    counts = term.advanced_counts
    term.window += torch.stack(
        (
            eligible.sum(),
            (~failed[eligible]).sum(),
            term.moving_steps[valid].sum(),
            term.metrics["tracking_pass"][valid].sum(),
            term.stopped_steps[valid].sum(),
            term.standing_good_steps[valid].sum(),
            term.walking_steps[valid].sum(),
            term.walking_good_steps[valid].sum(),
        )
    )
    term.advanced_window += torch.stack(
        (
            counts["linear_steps"][valid].sum(),
            counts["linear_good"][valid].sum(),
            counts["yaw_steps"][valid].sum(),
            counts["yaw_good"][valid].sum(),
            counts["combined_steps"][valid].sum(),
            term.metrics["combined_tracking_pass"][valid].sum(),
        )
    )
    if term.cfg.curriculum_enabled and term.window[0] >= window_size:
        survival = term.window[1] / term.window[0].clamp_min(1)
        tracking = term.window[3] / term.window[2].clamp_min(1)
        standing = term.window[5] / term.window[4].clamp_min(1)
        walking = term.window[7] / term.window[6].clamp_min(1) if term.cfg.walking else survival.new_tensor(1.0)
        term.last_window[:] = torch.stack((survival, tracking, standing, walking))
        gait_ready = not term.cfg.walking or (walking >= 0.80 and term.window[6] >= 100)
        for axis, attribute, component, increment in ((0, "progress", 0, 0.10), (1, "yaw_progress", 2, 0.10)):
            samples, successes = term.advanced_window[2 * axis : 2 * axis + 2]
            rate = successes / samples.clamp_min(1)
            term.last_advanced[axis] = rate
            if samples < 100:
                continue
            value = getattr(term, attribute)
            span = float(term.final[component, 1] - term.initial[component, 1])
            delta = increment / span if span > 0 else 1.0
            if survival >= 0.90 and rate >= 0.80 and gait_ready:
                value += delta
                term.bad_windows[axis] = 0
            elif survival < 0.80 or rate < 0.50:
                term.bad_windows[axis] += 1
                if term.bad_windows[axis] >= 2:
                    value -= delta
                    term.bad_windows[axis] = 0
            else:
                term.bad_windows[axis] = 0
            setattr(term, attribute, round(max(0.0, min(1.0, value)), 6))
        if survival >= 0.95 and tracking >= 0.70 and standing >= 0.70 and gait_ready:
            term.disturbance_progress = min(1.0, round(term.disturbance_progress + 0.05, 6))
        elif survival < 0.80:
            term.disturbance_progress = max(0.0, round(term.disturbance_progress - 0.10, 6))
        if term.cfg.improved_control:
            # 명령 전환 난도를 외란 승급과 분리합니다. 초기에도 10% 즉시 전환이 있습니다.
            if survival >= 0.90 and tracking >= 0.60 and gait_ready:
                term.transition_progress = min(1.0, round(term.transition_progress + 0.05, 6))
            elif survival < 0.80:
                term.transition_progress = max(0.0, round(term.transition_progress - 0.10, 6))
        term.window.zero_()
        term.advanced_window.zero_()

    # 경계 통과 대신 실제 지형 노출 2초와 명령 방향의 유효 진행량을 요구합니다.
    moving = (term.target_distance[ids] >= 0.50) & (term.moving_steps[ids] >= 100)
    advance = moving & (counts["exposure_steps"][ids] >= 100) & ~failed
    advance &= term.distance[ids] >= 0.80 * term.target_distance[ids]
    if term.cfg.improved_control:
        advance &= term.metrics["tracking_pass"][ids] >= 0.60 * term.moving_steps[ids]
        for group in ("turn", "combined"):
            samples = counts[f"{group}_steps"][ids]
            advance &= (samples < 25) | (term.metrics[f"{group}_yaw_pass"][ids] >= 0.60 * samples)
    if term.cfg.walking:
        advance &= (term.walking_steps[ids] >= 100) & (term.walking_good_steps[ids] >= 0.80 * term.walking_steps[ids])
    retreat = (failed & (term.step_count[ids] >= 25)) | (
        moving & (term.distance[ids] < 0.50 * term.target_distance[ids])
    )
    terrain = env.scene.terrain
    if term.cfg.curriculum_enabled and terrain.cfg.terrain_generator.curriculum:
        terrain.update_env_origins(ids, advance, retreat)
    return {
        "limit": term.limits[0, 1],
        "progress": term.progress,
        "yaw_limit": term.limits[2, 1],
        "yaw_progress": term.yaw_progress,
        "disturbance_progress": term.disturbance_progress,
        "transition_progress": term.transition_progress,
        "terrain_level": terrain.terrain_levels.float().mean(),
        "window_survival": term.last_window[0],
        "window_tracking": term.last_window[1],
        "window_standing": term.last_window[2],
        "window_walking": term.last_window[3],
        "window_linear_tracking": term.last_advanced[0],
        "window_yaw_tracking": term.last_advanced[1],
    }


def tracking_tolerances(command):
    # 작은 회전 명령에서 정지가 통과하지 않도록 v7의 yaw floor 0.10을 0.05로 줄입니다.
    return (0.20 * command[:, :2].norm(dim=1)).clamp_min(0.05), (0.20 * command[:, 2].abs()).clamp_min(0.05)


class TaskVelocityCommand(Stage1VelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if (
            cfg.bin_edges[0] != 0
            or cfg.bin_edges[-1] != 1
            or any(a >= b for a, b in zip(cfg.bin_edges, cfg.bin_edges[1:], strict=False))
        ):
            raise ValueError("속도 bin 경계는 0부터 1까지 엄격하게 증가해야 합니다.")
        if cfg.motion_end_s <= cfg.motion_start_s + cfg.ramp_time + 0.5:
            raise ValueError("과제 점수를 계산할 명령 유지 구간이 필요합니다.")
        generator = env.scene.terrain.cfg.terrain_generator
        terrain_contract = dict(
            size=generator.size,
            horizontal_scale=generator.horizontal_scale,
            vertical_scale=generator.vertical_scale,
            # 생성 함수·경사 범위·중앙 평탄부까지 대조해 이전 경사판 통계를 재사용하지 않습니다.
            sub_terrains={name: terrain.to_dict() for name, terrain in generator.sub_terrains.items()},
        )
        command_contract = cfg.to_dict()
        # 파일 정리 전 v8 체크포인트의 경로 표기만 호환합니다. 파라미터 차이는 계속 거부합니다.
        previous_command = command_contract | {
            "class_type": "s10_locomotion.tasks.locomotion.config.s10.stage1.curriculum_v8:TaskVelocityCommand"
        }
        self.sampler = TaskSampler(
            build_tasks(cfg.walking, len(cfg.bin_edges) - 1, generator.num_rows),
            self.device,
            cfg.lp_temperature,
            cfg.exploration_fraction,
            cfg.rehearsal_fraction,
            cfg.score_ema,
            task_contract={"command": command_contract, "terrain": terrain_contract},
            previous_task_contracts=({"command": previous_command, "terrain": terrain_contract},),
        )
        self.task_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.motion_target = torch.zeros_like(self.vel_command_b)
        self.task_score_sum = torch.zeros(self.num_envs, device=self.device)
        self.task_valid_steps = torch.zeros_like(self.task_score_sum)
        self.task_tracking_steps = torch.zeros_like(self.task_score_sum)
        self.task_exposure_steps = torch.zeros_like(self.task_score_sum)
        self.table_terrain = torch.tensor([t.terrain for t in self.sampler.tasks], device=self.device)
        self.table_level = torch.tensor([t.level for t in self.sampler.tasks], device=self.device)
        directions = []
        for task in self.sampler.tasks:
            group = task.group
            x = -1 if group.startswith("backward") else int(group.startswith("forward"))
            y = (1 if group == "left_side" else -1) if group.endswith("side") else 0
            yaw = (1 if "left" in group else -1) if ("turn" in group or "_left" in group or "_right" in group) else 0
            directions.append((x, y, yaw))
        self.table_direction = torch.tensor(directions, device=self.device, dtype=torch.float)
        self.table_linear_bin = torch.tensor([t.linear_bin for t in self.sampler.tasks], device=self.device)
        self.table_yaw_bin = torch.tensor([t.yaw_bin for t in self.sampler.tasks], device=self.device)
        # 상한은 이 버전의 목표 범위입니다. 도달한 성능을 뜻하지 않습니다.
        self.progress = self.yaw_progress = 1.0

    def assign_tasks(self, ids):
        chosen = self.sampler.sample(len(ids))
        self.task_ids[ids] = chosen
        terrain = self._env.scene.terrain
        terrain.terrain_levels[ids] = self.table_level[chosen]
        terrain.terrain_types[ids] = self.table_terrain[chosen]
        terrain.env_origins[ids] = terrain.terrain_origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]

    def _resample_command(self, env_ids):
        ids = indices(self._env, env_ids)
        chosen = self.task_ids[ids]
        direction = self.table_direction[chosen]
        edges = self.target.new_tensor(self.cfg.bin_edges)
        linear_bin, yaw_bin = self.table_linear_bin[chosen], self.table_yaw_bin[chosen]
        axis_max = self.final[:, 1].abs()
        # 횡보행은 별도의 vy 상한을 사용합니다.
        linear_max = torch.where(direction[:, 1] != 0, axis_max[1], axis_max[0])
        linear_low = (edges[linear_bin] * linear_max).clamp_min(self.cfg.minimum_linear_command)
        linear_high = torch.maximum(edges[linear_bin + 1] * linear_max, linear_low)
        linear = torch.lerp(linear_low, linear_high, torch.rand(len(ids), device=self.device))
        yaw_low = (edges[yaw_bin] * axis_max[2]).clamp_min(self.cfg.minimum_yaw_command)
        yaw_high = torch.maximum(edges[yaw_bin + 1] * axis_max[2], yaw_low)
        yaw = torch.lerp(yaw_low, yaw_high, torch.rand(len(ids), device=self.device))
        self.motion_target[ids, :2] = direction[:, :2] * linear[:, None]
        self.motion_target[ids, 2] = direction[:, 2] * yaw
        self.target[ids] = 0
        self.ramp_start[ids] = 0
        self.ramp_age[ids] = 0
        self.segment_age[ids] = 0
        self.ramp_duration[ids] = self.cfg.ramp_time
        self.is_heading_env[ids] = False

    def _update_command(self):
        age = self._env.episode_length_buf * self._env.step_dt
        motion = (age >= self.cfg.motion_start_s) & (age < self.cfg.motion_end_s)
        requested = self.motion_target * motion[:, None]
        changed = (requested != self.target).any(1)
        self.ramp_start[changed] = self.vel_command_b[changed]
        self.target[changed] = requested[changed]
        self.ramp_age[changed] = 0
        self.segment_age[changed] = 0
        super()._update_command()

    def _update_metrics(self):
        super()._update_metrics()
        data = self.robot.data
        linear_error = (planar_velocity(data) - self.command[:, :2]).norm(dim=1)
        yaw_error = (yaw_velocity(data) - self.command[:, 2]).abs()
        linear_tolerance, yaw_tolerance = tracking_tolerances(self.command)
        good = (linear_error <= linear_tolerance) & (yaw_error <= yaw_tolerance)
        # 보존된 v5/v7 지표와 동일한 키도 v8에서는 더 엄격한 yaw 기준으로 기록합니다.
        old_good = (linear_error <= linear_tolerance) & (yaw_error <= yaw_tolerance.clamp_min(0.10))
        settled = (self.segment_age > self.cfg.ramp_time + 0.5) & (self._env.episode_length_buf > 0)
        moving = settled & ~stopped(self.command)
        self.metrics["tracking_pass"] += (good.float() - old_good.float()) * moving
        translating = self.command[:, :2].norm(dim=1) >= 0.05
        rotating = self.command[:, 2].abs() >= 0.10
        masks = {
            "forward": (self.command[:, 0] >= 0.05) & ~rotating,
            "backward": (self.command[:, 0] <= -0.05) & ~rotating,
            "turn": ~translating & rotating,
            "combined": translating & rotating,
            "sideways": (self.command[:, 0].abs() < 0.05) & translating & ~rotating,
            "left": self.command[:, 2] >= 0.10,
            "right": self.command[:, 2] <= -0.10,
        }
        yaw_delta = (yaw_error <= yaw_tolerance).float() - (yaw_error <= yaw_tolerance.clamp_min(0.10)).float()
        for group, mask in masks.items():
            self.metrics[f"{group}_tracking_pass"] += (good.float() - old_good.float()) * mask * moving
            self.metrics[f"{group}_yaw_pass"] += yaw_delta * mask * moving

        age = self._env.episode_length_buf * self._env.step_dt
        valid = (age > self.cfg.motion_start_s + self.cfg.ramp_time + 0.5) & (age < self.cfg.motion_end_s)
        # 명령 크기로 정규화한 연속 점수. 요청된 축에서 완전 정지는 0점입니다.
        linear_quality = 1 - (linear_error / self.command[:, :2].norm(dim=1).clamp_min(0.05)).clamp(max=1)
        yaw_quality = 1 - (yaw_error / self.command[:, 2].abs().clamp_min(0.05)).clamp(max=1)
        quality = linear_quality * yaw_quality
        if self.cfg.walking:
            contact = self._env.scene["contact_forces"].data.net_forces_w_history.torch
            contact = contact[:, :, self.contact_ids].norm(dim=-1).amax(dim=1) > 3
            desired, target_height = gait_reference(self)
            ground = wheel_ground(self._env, self.wheel_ids)
            clearance = data.body_pos_w.torch[:, self.wheel_ids, 2] - ground - 0.081
            _, gait_quality, _, _ = gait_scores(contact, desired, clearance, target_height)
            rolling = (data.joint_vel.torch[:, self.wheel_joint_ids].abs() * contact).sum(1) * 0.081
            rolling /= contact.sum(1).clamp_min(1)
            gait_quality *= torch.exp(-(rolling / 0.05).square())
            quality *= torch.where(stopped(self.command), 1.0, gait_quality)
        stationary = stopped(self.command)
        wheel_speed = data.joint_vel.torch[:, self.wheel_joint_ids].abs().amax(1) * 0.081
        quality *= torch.where(stationary, torch.exp(-(wheel_speed / 0.02).square()), 1.0)
        quality *= torch.exp(-(roll_pitch(data).abs().amax(1) / self.cfg.score_tilt_scale_rad).square())
        self.task_score_sum += quality * valid
        self.task_valid_steps += valid
        self.task_tracking_steps += good * valid
        ground = wheel_ground(self._env, self.wheel_ids)
        exposed = self.table_terrain[self.task_ids].eq(0) | (ground.amax(1) - ground.amin(1)).gt(0.002)
        self.task_exposure_steps += exposed & valid

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        result = super().reset(ids)
        for buffer in (self.task_score_sum, self.task_valid_steps, self.task_tracking_steps, self.task_exposure_steps):
            buffer[ids] = 0
        return result


def task_curriculum(env, env_ids, command_name="base_velocity"):
    term = env.command_manager.get_term(command_name)
    ids = indices(env, env_ids)
    valid = env.episode_length_buf[ids] > 0
    finished = ids[valid]
    duration = term.cfg.motion_end_s - term.cfg.motion_start_s - term.cfg.ramp_time - 0.5
    expected_steps = duration / env.step_dt
    scores = (term.task_score_sum[finished] / expected_steps).clamp(0, 1)
    # 실지형을 보지 않은 표본으로 해당 지형을 습득했다고 기록하지 않습니다.
    exposure = term.task_exposure_steps[finished] / term.task_valid_steps[finished].clamp_min(1)
    scores *= exposure
    survived = ~env.termination_manager.terminated[finished]
    # 추종 구간 뒤 제동 중에 넘어진 에피소드도 점수에서 구분합니다.
    scores *= torch.where(survived, 1.0, term.cfg.failed_episode_score_factor)
    if term.cfg.curriculum_enabled:
        term.sampler.update(term.task_ids[finished], scores, survived)
        term.assign_tasks(ids)
    result = {
        "task_coverage": (term.sampler.count > 0).float().mean(),
        "terrain_level_sampled": env.scene.terrain.terrain_levels.float().mean(),
    }
    for group, name in enumerate(term.sampler.groups):
        mask = term.sampler.group_ids == group
        counts = term.sampler.count[mask]
        result[f"{name}/sampled_score"] = (term.sampler.score[mask] * counts).sum() / counts.sum().clamp_min(1)
        result[f"{name}/episodes"] = counts.sum()
    return result


class CapabilityVelocityCommand(TaskVelocityCommand):
    """성능에 따른 명령 상한과 지형 난도, 불규칙한 정지/재출발/전환."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sampler = CapabilityTaskSampler(
            self.sampler.tasks,
            self.device,
            cfg.lp_temperature,
            cfg.exploration_fraction,
            cfg.rehearsal_fraction,
            cfg.score_ema,
            task_contract={"command": cfg.to_dict(), "terrain": env.scene.terrain.cfg.terrain_generator.to_dict()},
            capability_cfg=cfg.capability,
        )
        self.assigned_stages = torch.zeros(self.num_envs, 2, dtype=torch.long, device=self.device)
        self.transition_target = torch.zeros_like(self.motion_target)
        self.schedule = torch.zeros(self.num_envs, 3, device=self.device)
        self.planned_steps = torch.ones(self.num_envs, device=self.device)
        self.task_gait_sum = torch.zeros_like(self.task_score_sum)
        self.task_support_sum = torch.zeros_like(self.task_score_sum)
        self.task_quiet_sum = torch.zeros_like(self.task_score_sum)
        self.progress = self.yaw_progress = 0.0

    def assign_tasks(self, ids):
        super().assign_tasks(ids)
        groups = self.sampler.group_ids[self.task_ids[ids]]
        self.assigned_stages[ids, 0] = self.sampler.speed_stage[groups]
        self.assigned_stages[ids, 1] = self.sampler.terrain_stage_for(self.task_ids[ids])
        self.disturbance_progress = float(self.sampler.robustness_progress)
        self.progress = self.yaw_progress = self.disturbance_progress

    def _sample_targets(self, tasks):
        direction = self.table_direction[tasks]
        fraction = self.sampler.speed_stage[self.sampler.group_ids[tasks]].float() / self.cfg.capability["stages"]
        maximum = torch.lerp(self.initial[:, 1][None], self.final[:, 1][None], fraction[:, None]).abs()
        linear_max = torch.where(direction[:, 1] != 0, maximum[:, 1], maximum[:, 0])
        edges = self.target.new_tensor(self.cfg.bin_edges)
        i, j = self.table_linear_bin[tasks], self.table_yaw_bin[tasks]
        # 비정지 최소값부터 상한까지 나누므로 작은 횡속도 bin도 연속 범위를 가집니다.
        minimum = torch.minimum(torch.full_like(linear_max, self.cfg.minimum_linear_command), linear_max)
        lower = minimum + edges[i] * (linear_max - minimum)
        upper = minimum + edges[i + 1] * (linear_max - minimum)
        linear = torch.lerp(lower, upper, torch.rand(len(tasks), device=self.device))
        minimum_yaw = torch.minimum(torch.full_like(linear_max, self.cfg.minimum_yaw_command), maximum[:, 2])
        lower_yaw = minimum_yaw + edges[j] * (maximum[:, 2] - minimum_yaw)
        upper_yaw = minimum_yaw + edges[j + 1] * (maximum[:, 2] - minimum_yaw)
        yaw = torch.lerp(lower_yaw, upper_yaw, torch.rand(len(tasks), device=self.device))
        return torch.cat((direction[:, :2] * linear[:, None], direction[:, 2:3] * yaw[:, None]), 1)

    def _resample_command(self, env_ids):
        ids = indices(self._env, env_ids)
        tasks = self.task_ids[ids]
        self.motion_target[ids] = self._sample_targets(tasks)
        first = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.start_time_range)
        first_end = first + torch.empty_like(first).uniform_(*self.cfg.first_hold_range)
        second = first_end + torch.empty_like(first).uniform_(*self.cfg.middle_hold_range)
        self.schedule[ids] = torch.stack((first, first_end, second), 1)
        self.planned_steps[ids] = (
            first_end - first + self.cfg.motion_end_s - second - 2 * self.cfg.score_settle_s
        ) / self._env.step_dt
        self.transition_target[ids] = 0
        # 초기에는 정지→재출발, 숙달 이후에는 이동→다른 이동도 경험합니다.
        changing = (
            torch.rand(len(ids), device=self.device) < self.cfg.transition_probability * self.disturbance_progress
        )
        groups = self.sampler.group_ids[tasks]
        probabilities = self.sampler.probabilities()
        for group in range(len(self.sampler.groups)):
            selected = changing & (groups == group)
            if selected.any():
                allowed = probabilities * (self.sampler.group_ids != group)
                other = torch.multinomial(allowed, int(selected.sum()), replacement=True)
                self.transition_target[ids[selected]] = self._sample_targets(other)
        self.target[ids] = self.ramp_start[ids] = 0
        self.ramp_age[ids] = self.segment_age[ids] = 0
        self.ramp_duration[ids] = self.cfg.ramp_time
        self.is_heading_env[ids] = False

    def _update_command(self):
        age = self._env.episode_length_buf * self._env.step_dt
        first, first_end, second = self.schedule.unbind(1)
        primary = ((age >= first) & (age < first_end)) | ((age >= second) & (age < self.cfg.motion_end_s))
        middle = (age >= first_end) & (age < second)
        requested = self.motion_target * primary[:, None] + self.transition_target * middle[:, None]
        changed = (requested != self.target).any(1)
        self.ramp_start[changed] = self.command[changed]
        self.target[changed] = requested[changed]
        self.ramp_age[changed] = self.segment_age[changed] = 0
        Stage1VelocityCommand._update_command(self)

    def _update_metrics(self):
        # v8의 고정된 시각과 곱셈 점수를 사용하지 않습니다.
        Stage1VelocityCommand._update_metrics(self)
        age = self._env.episode_length_buf * self._env.step_dt
        first, first_end, second = self.schedule.unbind(1)
        valid = ((age > first + self.cfg.score_settle_s) & (age < first_end)) | (
            (age > second + self.cfg.score_settle_s) & (age < self.cfg.motion_end_s)
        )
        self._accumulate_capability_metrics(valid)

    def _record_task_step(self, values):
        for name, value in values.items():
            getattr(self, name).add_(value)

    def _accumulate_capability_metrics(self, valid):
        data = self.robot.data
        velocity_error = (planar_velocity(data) - self.command[:, :2]).norm(dim=1)
        yaw_error = (yaw_velocity(data) - self.command[:, 2]).abs()
        linear_tolerance, yaw_tolerance = tracking_tolerances(self.command)
        good = (velocity_error <= linear_tolerance) & (yaw_error <= yaw_tolerance)
        linear_quality = 1 / (1 + (velocity_error / linear_tolerance).square())
        yaw_quality = 1 / (1 + (yaw_error / yaw_tolerance).square())
        forces = self._env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, self.contact_ids]
        contacts = forces.norm(dim=-1).amax(1) > 3
        support = contacts.all(1)
        stationary = stopped(self.command)
        tilt = roll_pitch(data).abs().amax(1)
        settled_stop = support & (tilt <= self.cfg.support_tilt_rad)
        settled_stop &= data.joint_vel.torch[:, self.leg_ids].abs().amax(1) <= self.cfg.support_joint_speed
        settled_stop &= (planar_velocity(data).norm(dim=1) <= self.cfg.support_linear_speed) & (
            yaw_velocity(data).abs() <= self.cfg.support_yaw_speed
        )
        quiet = (planar_velocity(data).norm(dim=1) <= self.cfg.quiet_linear_speed) & (
            yaw_velocity(data).abs() <= self.cfg.quiet_yaw_speed
        )
        quality = 0.5 * (linear_quality + yaw_quality)
        gait_good = torch.ones_like(valid)
        if self.cfg.walking:
            expected, height = gait_reference(self)
            ground = wheel_ground(self._env, self.wheel_ids)
            clearance = data.body_pos_w.torch[:, self.wheel_ids, 2] - ground - 0.081
            _, gait_quality, _, _ = gait_scores(contacts, expected, clearance, height)
            rolling = (
                (data.joint_vel.torch[:, self.wheel_joint_ids].abs() * contacts).sum(1)
                * 0.081
                / contacts.sum(1).clamp_min(1)
            )
            gait_good = (gait_quality >= self.cfg.gait_quality_threshold) & (rolling <= self.cfg.walk_wheel_speed)
            quality = torch.where(stationary, quality, 0.8 * quality + 0.2 * gait_quality)
        flat = self.table_terrain[self.task_ids].eq(0)
        stop_good = settled_stop & torch.where(flat, quiet, torch.ones_like(quiet))
        adaptive_support = None
        if getattr(self.cfg, "support_profile", None):
            from .signals import adaptive_support_state

            adaptive_support = adaptive_support_state(self._env, contacts)
            stop_good = settled_stop = adaptive_support["supported"]
            quiet = adaptive_support["quiet"]
        good = torch.where(stationary, stop_good, good & gait_good)
        quality = torch.where(stationary, 0.5 * quality + 0.5 * contacts.float().mean(1), quality)
        if adaptive_support is not None:
            quality = torch.where(stationary, adaptive_support["quality"], quality)
        ground = wheel_ground(self._env, self.wheel_ids)
        exposed = flat | ((ground.amax(1) - ground.amin(1)) > self.cfg.exposure_height)
        self._record_task_step(
            {
                "task_score_sum": quality * valid,
                "task_valid_steps": valid,
                "task_tracking_steps": good * valid,
                "task_support_sum": settled_stop * valid,
                "task_quiet_sum": quiet * valid,
                "task_gait_sum": torch.where(stationary, settled_stop, gait_good) * valid,
                "task_exposure_steps": exposed & valid,
            }
        )
        # TensorBoard도 승급과 같은 엄격한 yaw 허용 오차를 사용합니다.
        moving = (self.segment_age > self.cfg.score_settle_s) & ~stationary & (self._env.episode_length_buf > 0)
        old = yaw_error <= yaw_tolerance.clamp_min(0.10)
        tracking_good = (velocity_error <= linear_tolerance) & (yaw_error <= yaw_tolerance)
        correction = (tracking_good.float() - ((velocity_error <= linear_tolerance) & old).float()) * moving
        self.metrics["tracking_pass"] += correction
        translating = self.command[:, :2].norm(dim=1) >= 0.05
        rotating = self.command[:, 2].abs() >= 0.10
        masks = {
            "forward": (self.command[:, 0] >= 0.05) & ~rotating,
            "backward": (self.command[:, 0] <= -0.05) & ~rotating,
            "turn": ~translating & rotating,
            "combined": translating & rotating,
            "sideways": (self.command[:, 0].abs() < 0.05) & translating & ~rotating,
            "left": self.command[:, 2] >= 0.10,
            "right": self.command[:, 2] <= -0.10,
        }
        yaw_delta = ((yaw_error <= yaw_tolerance).float() - old.float()) * moving
        for group, mask in masks.items():
            self.metrics[f"{group}_tracking_pass"] += correction * mask
            self.metrics[f"{group}_yaw_pass"] += yaw_delta * mask

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        result = super().reset(ids)
        for buffer in (self.task_gait_sum, self.task_support_sum, self.task_quiet_sum):
            buffer[ids] = 0
        return result


def capability_curriculum(env, env_ids, command_name="base_velocity"):
    term = env.command_manager.get_term(command_name)
    ids = indices(env, env_ids)
    finished = ids[env.episode_length_buf[ids] > 0]
    denominator = term.planned_steps[finished].clamp_min(1)
    tracking = (term.task_tracking_steps[finished] / denominator).clamp(0, 1)
    score = (term.task_score_sum[finished] / denominator).clamp(0, 1)
    exposure = (term.task_exposure_steps[finished] / denominator).clamp(0, 1)
    gait = (term.task_gait_sum[finished] / denominator).clamp(0, 1)
    survived = ~env.termination_manager.terminated[finished]
    finished_groups = term.sampler.group_ids[term.task_ids[finished]].clone()
    finished_terrains = term.table_terrain[term.task_ids[finished]].clone()
    if term.cfg.curriculum_enabled:
        current = (term.assigned_stages[finished, 0] == term.sampler.speed_stage[finished_groups]) & (
            term.assigned_stages[finished, 1] == term.sampler.terrain_stage[finished_groups]
        )
        term.sampler.update(term.task_ids[finished][current], score[current], survived[current])
        term.sampler.update_capabilities(
            term.task_ids[finished], tracking, survived, exposure, gait, term.assigned_stages[finished]
        )
        term.assign_tasks(ids)
    result = {"disturbance_progress": term.disturbance_progress}
    for group, name in enumerate(term.sampler.groups):
        result[f"{name}/speed_stage"] = term.sampler.speed_stage[group].float()
        result[f"{name}/terrain_stage"] = term.sampler.terrain_stage[group].float()
        mask = finished_groups == group
        if mask.any():
            result[f"{name}/tracking_fraction"] = tracking[mask].mean()
            result[f"{name}/survival"] = survived[mask].float().mean()
            result[f"{name}/terrain_exposure"] = exposure[mask].mean()
            for terrain, label in enumerate(("flat", "rough", "slope", "slope_inv")):
                selected = mask & (finished_terrains == terrain)
                if selected.any():
                    result[f"{name}/{label}/tracking_fraction"] = tracking[selected].mean()
                    result[f"{name}/{label}/survival"] = survived[selected].float().mean()
    return result


class ProgressiveVelocityCommand(CapabilityVelocityCommand):
    """명령별 숙달도와 실제 전환 성적으로 중간 변경을 0~3회 허용합니다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sampler = TransitionTaskSampler(
            self.sampler.tasks,
            self.device,
            cfg.lp_temperature,
            cfg.exploration_fraction,
            cfg.rehearsal_fraction,
            cfg.score_ema,
            task_contract={"command": cfg.to_dict(), "terrain": env.scene.terrain.cfg.terrain_generator.to_dict()},
            capability_cfg=cfg.capability,
            transition_cfg=cfg.transitions,
        )
        if tuple(cfg.changes_per_stage) != (0, 1, 1, 2, 3):
            raise ValueError("전환 단계별 변경 횟수는 0, 1, 1, 2, 3입니다.")
        if (cfg.motion_end_s - cfg.start_time_range[1]) / 4 <= cfg.score_settle_s + 2 * cfg.boundary_jitter_s:
            raise ValueError("각 명령을 평가할 충분한 유지 시간이 필요합니다.")
        shape = (self.num_envs, 4)
        self.sequence_tasks = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.sequence_targets = torch.zeros((*shape, 3), device=self.device)
        self.sequence_starts = torch.zeros(shape, device=self.device)
        self.sequence_ends = torch.zeros(shape, device=self.device)
        self.sequence_planned = torch.zeros(shape, device=self.device)
        self.sequence_stages = torch.zeros((*shape, 2), dtype=torch.long, device=self.device)
        self.sequence_scores = {
            name: torch.zeros(shape, device=self.device)
            for name in (
                "task_score_sum",
                "task_valid_steps",
                "task_tracking_steps",
                "task_support_sum",
                "task_quiet_sum",
                "task_gait_sum",
                "task_exposure_steps",
            )
        }
        self.assigned_transition_stage = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.sequence_crossed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.active_segment = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.metrics["outside_task_tile"] = torch.zeros(self.num_envs, device=self.device)

    def _next_tasks(self, ids, previous, profiles, slot, probabilities):
        groups = self.sampler.group_ids
        primary = self.task_ids[ids]
        terrain = self.table_terrain[primary]
        level = self.table_level[primary]
        same_tile = (self.table_terrain[None] == terrain[:, None]) & (self.table_level[None] == level[:, None])
        previous_group = groups[previous]
        same = same_tile & (groups[None] == previous_group[:, None])
        same &= torch.arange(len(groups), device=self.device)[None] != previous[:, None]
        cross = same_tile & (groups[None] != previous_group[:, None])
        cross &= groups[None] != self.sampler.groups.index("stop")
        cross &= (self.sampler.speed_stage[groups] >= self.cfg.cross_speed_stage)[None]
        cross &= (self.sampler.transition_stage[groups] >= 1)[None]
        # probabilities는 상대 명령의 현재 지형 상한도 반영합니다.
        same = same * probabilities[None]
        cross = cross * probabilities[None]
        want_cross = profiles >= 2
        want_cross &= self.sampler.speed_stage[previous_group] >= self.cfg.cross_speed_stage
        if slot > 1:
            want_cross &= torch.rand(len(ids), device=self.device) < self.cfg.cross_probability
        want_cross &= cross.sum(1) > 0
        weights = torch.where(want_cross[:, None], cross, same)
        return torch.multinomial(weights, 1).squeeze(1)

    def _resample_command(self, env_ids):
        ids = indices(self._env, env_ids)
        tasks = self.task_ids[ids]
        groups = self.sampler.group_ids[tasks]
        profiles = self.sampler.transition_stage[groups].clone()
        stationary = groups == self.sampler.groups.index("stop")
        profiles[stationary] = 0
        self.assigned_transition_stage[ids] = profiles
        counts = torch.tensor(self.cfg.changes_per_stage, device=self.device)[profiles] + 1
        # 0단계의 이동 과제는 기존 정지·재출발 경험을 유지합니다.
        baseline = (profiles == 0) & ~stationary
        counts[baseline] = 2
        self.sequence_tasks[ids] = tasks[:, None]
        self.sequence_targets[ids] = 0
        self.sequence_targets[ids, 0] = self._sample_targets(tasks)
        probabilities = self.sampler.probabilities()
        for slot in range(1, 4):
            chosen = ids[(counts > slot) & ~baseline]
            if len(chosen):
                other = self._next_tasks(
                    chosen,
                    self.sequence_tasks[chosen, slot - 1],
                    self.assigned_transition_stage[chosen],
                    slot,
                    probabilities,
                )
                self.sequence_tasks[chosen, slot] = other
                self.sequence_targets[chosen, slot] = self._sample_targets(other)
        self.sequence_targets[ids[baseline], 1] = self.sequence_targets[ids[baseline], 0]
        first = torch.empty(len(ids), device=self.device).uniform_(*self.cfg.start_time_range)
        end = self.cfg.motion_end_s
        self.sequence_starts[ids] = end
        self.sequence_ends[ids] = end
        self.sequence_starts[ids, 0] = first
        for slot in range(1, 4):
            selected = counts > slot
            chosen = ids[selected]
            jitter = torch.empty(len(chosen), device=self.device).uniform_(
                -self.cfg.boundary_jitter_s, self.cfg.boundary_jitter_s
            )
            boundary = first[selected] + (end - first[selected]) * slot / counts[selected] + jitter
            self.sequence_starts[chosen, slot] = boundary
            self.sequence_ends[chosen, slot - 1] = boundary
        self.sequence_ends[ids, counts - 1] = end
        first_end = first + torch.empty_like(first).uniform_(*self.cfg.first_hold_range)
        restart = first_end + torch.empty_like(first).uniform_(*self.cfg.middle_hold_range)
        self.sequence_ends[ids[baseline], 0] = first_end[baseline]
        self.sequence_starts[ids[baseline], 1] = restart[baseline]
        self.sequence_planned[ids] = (
            self.sequence_ends[ids] - self.sequence_starts[ids] - self.cfg.score_settle_s
        ).clamp_min(0) / self._env.step_dt
        active = torch.arange(4, device=self.device)[None] < counts[:, None]
        self.sequence_planned[ids] *= active
        sequence_groups = self.sampler.group_ids[self.sequence_tasks[ids]]
        self.sequence_stages[ids, :, 0] = self.sampler.speed_stage[sequence_groups]
        self.sequence_stages[ids, :, 1] = self.sampler.terrain_stage_for(self.sequence_tasks[ids])
        self.sequence_crossed[ids] = ((sequence_groups != groups[:, None]) & active).any(1)
        self.motion_target[ids] = self.sequence_targets[ids, 0]
        self.planned_steps[ids] = self.sequence_planned[ids].sum(1)
        self.schedule[ids] = torch.stack((first, first_end, restart), 1)
        self.target[ids] = self.ramp_start[ids] = 0
        self.ramp_age[ids] = self.segment_age[ids] = 0
        self.ramp_duration[ids] = self.cfg.ramp_time
        self.is_heading_env[ids] = False
        self.active_segment[ids] = 0

    def _update_command(self):
        age = self._env.episode_length_buf * self._env.step_dt
        active = (age[:, None] >= self.sequence_starts) & (age[:, None] < self.sequence_ends)
        requested = (self.sequence_targets * active[:, :, None]).sum(1)
        self.active_segment = active.long().argmax(1)
        changed = (requested != self.target).any(1)
        self.ramp_start[changed] = self.command[changed]
        self.target[changed] = requested[changed]
        self.ramp_age[changed] = self.segment_age[changed] = 0
        Stage1VelocityCommand._update_command(self)

    def _record_task_step(self, values):
        super()._record_task_step(values)
        rows = torch.arange(self.num_envs, device=self.device)
        for name, value in values.items():
            self.sequence_scores[name][rows, self.active_segment] += value

    def _update_metrics(self):
        Stage1VelocityCommand._update_metrics(self)
        age = self._env.episode_length_buf * self._env.step_dt
        rows = torch.arange(self.num_envs, device=self.device)
        start = self.sequence_starts[rows, self.active_segment]
        end = self.sequence_ends[rows, self.active_segment]
        relative = self.robot.data.root_pos_w.torch[:, :2] - self._env.scene.env_origins[:, :2]
        half = relative.new_tensor(self._env.scene.terrain.cfg.terrain_generator.size) / 2
        inside = (relative.abs() < half - self.cfg.tile_margin).all(1)
        self.metrics["outside_task_tile"] += ~inside & (self._env.episode_length_buf > 0)
        valid = (age > start + self.cfg.score_settle_s) & (age < end) & inside
        self._accumulate_capability_metrics(valid)

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        # 명령 종류별 관측 구간이 없는 종료 묶음은 0% 실패로 기록하지 않습니다.
        denominators = list(dict.fromkeys(self.metric_denominators.values()))
        present = torch.stack([self.advanced_counts[key][ids].sum() for key in denominators]).gt(0).tolist()
        missing = {key for key, found in zip(denominators, present, strict=True) if not found}
        absent = {name for name, denominator in self.metric_denominators.items() if denominator in missing}
        result = super().reset(ids)
        for values in self.sequence_scores.values():
            values[ids] = 0
        return {name: value for name, value in result.items() if name not in absent}


def progressive_curriculum(env, env_ids, command_name="base_velocity"):
    term = env.command_manager.get_term(command_name)
    ids = indices(env, env_ids)
    finished = ids[env.episode_length_buf[ids] > 0]
    tasks = term.task_ids[finished]
    groups = term.sampler.group_ids[tasks]
    terrains = term.table_terrain[tasks]
    planned = term.sequence_planned[finished]
    anchor = (term.sequence_tasks[finished] == tasks[:, None]) & (planned > 0)
    denominator = (planned * anchor).sum(1).clamp_min(1)

    def primary(name):
        return ((term.sequence_scores[name][finished] * anchor).sum(1) / denominator).clamp(0, 1)

    def worst(name):
        rates = term.sequence_scores[name][finished] / planned.clamp_min(1)
        return torch.where(planned > 0, rates, 1.0).amin(1).clamp(0, 1)

    tracking, exposure, gait = primary("task_tracking_steps"), primary("task_exposure_steps"), primary("task_gait_sum")
    survived = ~env.termination_manager.terminated[finished]
    transition_tracking, transition_gait = worst("task_tracking_steps"), worst("task_gait_sum")
    assigned_transitions = term.assigned_transition_stage[finished].clone()
    if term.cfg.curriculum_enabled:
        current = (term.assigned_stages[finished, 0] == term.sampler.speed_stage[groups]) & (
            term.assigned_stages[finished, 1] == term.sampler.terrain_stage[groups]
        )
        term.sampler.update(tasks[current], primary("task_score_sum")[current], survived[current])
        sequence_groups = term.sampler.group_ids[term.sequence_tasks[finished]]
        sequence_current = term.sequence_stages[finished, :, 0] == term.sampler.speed_stage[sequence_groups]
        sequence_current &= term.sequence_stages[finished, :, 1] == term.sampler.terrain_stage[sequence_groups]
        sequence_current = (sequence_current | (planned == 0)).all(1)
        term.sampler.update_transitions(
            tasks[sequence_current],
            transition_tracking[sequence_current],
            survived[sequence_current],
            transition_gait[sequence_current],
            term.assigned_stages[finished][sequence_current],
            assigned_transitions[sequence_current],
            term.sequence_crossed[finished][sequence_current],
        )
        term.sampler.update_capabilities(tasks, tracking, survived, exposure, gait, term.assigned_stages[finished])
        term.assign_tasks(ids)
    result = {"disturbance_progress": term.disturbance_progress}
    for group, name in enumerate(term.sampler.groups):
        result[f"{name}/speed_stage"] = term.sampler.speed_stage[group].float()
        result[f"{name}/terrain_stage"] = term.sampler.terrain_stage[group].float()
        result[f"{name}/transition_stage"] = term.sampler.transition_stage[group].float()
        mask = groups == group
        if mask.any():
            result[f"{name}/tracking_fraction"] = tracking[mask].mean()
            result[f"{name}/survival"] = survived[mask].float().mean()
            result[f"{name}/terrain_exposure"] = exposure[mask].mean()
            result[f"{name}/transition_tracking_fraction"] = transition_tracking[mask].mean()
            for terrain, label in enumerate(("flat", "rough", "slope", "slope_inv")):
                selected = mask & (terrains == terrain)
                if selected.any():
                    result[f"{name}/{label}/tracking_fraction"] = tracking[selected].mean()
                    result[f"{name}/{label}/survival"] = survived[selected].float().mean()
    return result


class PostureDiagnosticVelocityCommand(ProgressiveVelocityCommand):
    """자세 진단만 추가합니다. 기존 과제 점수와 승급 기준은 유지합니다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.diagnostic_prefix = getattr(cfg, "diagnostic_prefix", "v10_1")
        names = {
            "stop": (
                "linear_pass",
                "yaw_pass",
                "wheel_pass",
                "leg_speed_pass",
                "posture_pass",
                "tilt_pass",
                "height_pass",
                "all_contact_pass",
                "valid_rays_pass",
                "geometry_pass",
            ),
            "move": (),
            "cycle": ("linear_pass", "yaw_pass", "tracking_pass", "linear_error", "yaw_error"),
        }
        common = (
            "geometry_x_error_m",
            "geometry_y_error_m",
            "stance_length_m",
            "front_width_m",
            "rear_width_m",
            "relative_wheel_radps",
            "absolute_wheel_radps",
            "wheel_center_mps",
        )
        for phase, extra in names.items():
            counter = f"{self.diagnostic_prefix}_{phase}_steps"
            self.advanced_counts[counter] = torch.zeros_like(self.ramp_age)
            for name in common + extra if phase != "cycle" else extra:
                key = f"{self.diagnostic_prefix}_{phase}_{name}"
                self.metrics[key] = torch.zeros_like(self.ramp_age)
                self.metric_denominators[key] = counter
        self.cycle_count = torch.zeros_like(self.ramp_age, dtype=torch.long)
        self.cycle_command = torch.zeros_like(self.command)
        self.cycle_velocity = torch.zeros_like(self.command)

    def _diagnostic_record(self, phase, mask, values):
        self.advanced_counts[f"{self.diagnostic_prefix}_{phase}_steps"] += mask
        for name, value in values.items():
            self.metrics[f"{self.diagnostic_prefix}_{phase}_{name}"] += value * mask

    def _update_metrics(self):
        super()._update_metrics()
        from .signals import (
            adaptive_support_state,
            nominal_wheel_xy_tensor,
            wheel_centers_body_xy,
            wheel_motion_diagnostics,
        )

        env, data = self._env, self.robot.data
        settled = (env.episode_length_buf > 0) & (self.segment_age > self.cfg.ramp_time + 0.5)
        rest = stopped(self.command)
        local = wheel_centers_body_xy(data, self.wheel_ids)
        nominal = nominal_wheel_xy_tensor(self, local)
        error = (local - nominal).abs()
        relative, absolute, center = wheel_motion_diagnostics(data, self.wheel_ids, self.wheel_joint_ids)
        values = {
            "geometry_x_error_m": error[..., 0].mean(1),
            "geometry_y_error_m": error[..., 1].mean(1),
            "stance_length_m": local[:, :2, 0].mean(1) - local[:, 2:, 0].mean(1),
            "front_width_m": local[:, 0, 1] - local[:, 1, 1],
            "rear_width_m": local[:, 2, 1] - local[:, 3, 1],
            "relative_wheel_radps": relative.abs().mean(1),
            "absolute_wheel_radps": absolute.abs().mean(1),
            "wheel_center_mps": center.mean(1),
        }
        ground = wheel_ground(env, self.wheel_ids)
        forces = env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, self.contact_ids]
        contacts = forces.norm(dim=-1).amax(1) > 3.0
        support = adaptive_support_state(env, contacts, ground)
        stop_values = dict(values)
        for i, name in enumerate(("linear", "yaw", "wheel", "leg_speed", "posture", "tilt", "height")):
            stop_values[f"{name}_pass"] = support["ratios"][:, i] <= 1
        hits = env.scene["height_scanner"].data.ray_hits_w.torch
        valid_rays = (torch.isfinite(hits).all(-1) & (hits.abs().amax(-1) < 1e6)).float().mean(1)
        stop_values["all_contact_pass"] = contacts.all(1)
        stop_values["valid_rays_pass"] = valid_rays >= self.cfg.support_profile["valid_ray_fraction"]
        from .rewards_v10_1 import geometry_tolerances

        # 보상 전용 계수는 성공 판정의 허용 범위를 바꾸지 않습니다.
        params = {
            name: env.cfg.rewards.support_width.params[name]
            for name in (
                "stop_xy",
                "drive_xy",
                "turn_extra",
                "walk_xy",
                "terrain_extra",
                "terrain_span",
            )
        }
        tolerance = geometry_tolerances(
            self.command,
            nominal,
            ground.amax(1) - ground.amin(1),
            self.cfg.walking,
            gait_stance_time(self),
            **params,
        )
        stop_values["geometry_pass"] = (error <= tolerance).all(dim=-1).all(dim=-1)
        self._diagnostic_record("stop", settled & rest, stop_values)
        self._diagnostic_record("move", settled & ~rest, values)

        # 비중첩 1주기 평균. 명령이 바뀌거나 ramp/정지/reset이면 이전 표본을 폐기합니다.
        active = settled & ~rest & (self.gait_amplitude >= 0.999) & self.cfg.walking
        changed = (self.cycle_command != self.command).any(1)
        discard = ~active | changed
        self.cycle_count[discard] = 0
        self.cycle_velocity[discard] = 0
        self.cycle_command.copy_(self.command)
        velocity = torch.cat((planar_velocity(data), yaw_velocity(data)[:, None]), 1)
        self.cycle_velocity += velocity * active[:, None]
        self.cycle_count += active
        period = gait_period_steps(self)
        complete = active & (self.cycle_count >= period)
        mean = self.cycle_velocity / self.cycle_count.clamp_min(1)[:, None]
        linear_error = (mean[:, :2] - self.command[:, :2]).norm(dim=1)
        yaw_error = (mean[:, 2] - self.command[:, 2]).abs()
        linear_tol, yaw_tol = tracking_tolerances(self.command)
        linear_good, yaw_good = linear_error <= linear_tol, yaw_error <= yaw_tol
        self._diagnostic_record(
            "cycle",
            complete,
            {
                "linear_pass": linear_good,
                "yaw_pass": yaw_good,
                "tracking_pass": linear_good & yaw_good,
                "linear_error": linear_error,
                "yaw_error": yaw_error,
            },
        )
        self.cycle_count[complete] = 0
        self.cycle_velocity[complete] = 0

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        result = super().reset(ids)
        self.cycle_count[ids] = 0
        self.cycle_command[ids] = 0
        self.cycle_velocity[ids] = 0
        return result


def settled_gait_observation(env, command_name="base_velocity"):
    """이동 clock은 유지하고 완전 정지는 (sin, cos)=(0, 1)로 보간합니다."""
    term = env.command_manager.get_term(command_name)
    angle = 2 * torch.pi * term.phase
    amplitude = term.gait_amplitude
    return torch.stack((amplitude * angle.sin(), 1 - amplitude + amplitude * angle.cos()), 1)


def posture_episode_timeout(env):
    term = env.command_manager.get_term("base_velocity")
    duration = getattr(term, "episode_duration", env.cfg.episode_length_s)
    return env.episode_length_buf * env.step_dt >= duration


def terrain_tracking_tolerances(term):
    table = term.command.new_tensor(term.cfg.terrain_tracking)
    ratio, linear_floor, yaw_floor = table[term.table_terrain[term.task_ids]].unbind(1)
    linear = term.command[:, :2].norm(dim=1)
    yaw = term.command[:, 2].abs()
    # 비정지 명령에서 완전 정지가 허용 오차를 통과하지 않도록 상한도 둡니다.
    linear_tol = torch.maximum(ratio * linear, linear_floor)
    yaw_tol = torch.maximum(ratio * yaw, yaw_floor)
    return (
        torch.where(linear >= 0.05, linear_tol.minimum(0.60 * linear), linear_tol),
        torch.where(yaw >= 0.10, yaw_tol.minimum(0.60 * yaw), yaw_tol),
    )


class AdaptiveTerrainVelocityCommand(PostureDiagnosticVelocityCommand):
    """자세 진단은 유지하고 속도·지형별 순간/주기/보행 성적을 분리합니다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sampler = IndependentTerrainTaskSampler(
            self.sampler.tasks,
            self.device,
            cfg.lp_temperature,
            cfg.exploration_fraction,
            cfg.rehearsal_fraction,
            cfg.score_ema,
            task_contract={"command": cfg.to_dict(), "terrain": env.scene.terrain.cfg.terrain_generator.to_dict()},
            capability_cfg=cfg.capability,
            transition_cfg=cfg.transitions,
        )
        self.episode_duration = torch.full((self.num_envs,), cfg.ordinary_episode_s, device=self.device)
        self.mastery_period = max(1, round(1 / (cfg.gait_frequency * env.step_dt)))
        self.mastery_history = torch.zeros(self.num_envs, self.mastery_period, 3, device=self.device)
        self.mastery_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.mastery_command = torch.zeros_like(self.command)
        for name in ("task_instant_sum", "task_cycle_sum", "task_gait_separate", "task_progress_sum"):
            setattr(self, name, torch.zeros_like(self.task_score_sum))
            self.sequence_scores[name] = torch.zeros_like(self.sequence_planned)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = indices(self._env, env_ids)
        stationary = self.sampler.group_ids[self.task_ids[ids]] == self.sampler.groups.index("stop")
        long = stationary & (torch.rand(len(ids), device=self.device) < self.cfg.long_stop_probability)
        self.episode_duration[ids] = torch.where(long, self.cfg.long_stop_episode_s, self.cfg.ordinary_episode_s)
        # 정지 전용 과제는 초기 정착 후 전체 예정 구간으로 성적을 계산합니다.
        resting = ids[stationary]
        self.sequence_starts[resting, 0] = 0
        self.sequence_ends[resting, 0] = self.episode_duration[resting]
        self.sequence_planned[resting] = 0
        self.sequence_planned[resting, 0] = (
            self.episode_duration[resting] - self.cfg.score_settle_s
        ) / self._env.step_dt

    def _accumulate_capability_metrics(self, valid):
        super()._accumulate_capability_metrics(valid)
        from .signals import adaptive_support_state

        data = self.robot.data
        velocity = torch.cat((planar_velocity(data), yaw_velocity(data)[:, None]), 1)
        linear_tol, yaw_tol = terrain_tracking_tolerances(self)
        instant = (velocity[:, :2] - self.command[:, :2]).norm(dim=1) <= linear_tol
        instant &= (velocity[:, 2] - self.command[:, 2]).abs() <= yaw_tol
        stationary = stopped(self.command)
        support = adaptive_support_state(self._env)
        instant = torch.where(stationary, support["supported"], instant)

        changed = (self.mastery_command != self.command).any(1)
        discard = ~valid | changed
        self.mastery_history[discard] = 0
        self.mastery_count[discard] = 0
        self.mastery_command.copy_(self.command)
        self.mastery_history = torch.roll(self.mastery_history, -1, 1)
        self.mastery_history[:, -1] = velocity * valid[:, None]
        self.mastery_count = torch.where(valid, (self.mastery_count + 1).clamp_max(self.mastery_period), 0)
        period = gait_period_steps(self)
        if isinstance(period, torch.Tensor):
            recent = torch.arange(self.mastery_period, device=self.device)[None] >= (
                self.mastery_period - period[:, None]
            )
            mean = (self.mastery_history * recent[:, :, None]).sum(1) / period[:, None]
        else:
            mean = self.mastery_history.mean(1)
        averaged = (mean[:, :2] - self.command[:, :2]).norm(dim=1) <= linear_tol
        averaged &= (mean[:, 2] - self.command[:, 2]).abs() <= yaw_tol
        averaged = torch.where(stationary, support["supported"], averaged)
        averaged &= self.mastery_count >= period

        cfg = self.command.new_tensor(self.cfg.terrain_gait)[self.table_terrain[self.task_ids]]
        forces = self._env.scene["contact_forces"].data.net_forces_w_history.torch[:, :, self.contact_ids]
        contacts = forces.norm(dim=-1).amax(1) > 3
        gait = torch.ones_like(valid)
        if self.cfg.walking:
            expected, height = gait_reference(self)
            ground = wheel_ground(self._env, self.wheel_ids)
            clearance = data.body_pos_w.torch[:, self.wheel_ids, 2] - ground - 0.081
            _, quality, _, _ = gait_scores(contacts, expected, clearance, height, height_scale=cfg[:, 2:3])
            rolling = (data.joint_vel.torch[:, self.wheel_joint_ids].abs() * contacts).sum(1) * 0.081
            rolling /= contacts.sum(1).clamp_min(1)
            gait = (quality >= cfg[:, 0]) & (rolling <= cfg[:, 1])
        gait = torch.where(stationary, support["supported"], gait)
        linear_size = self.command[:, :2].square().sum(1)
        linear_progress = (velocity[:, :2] * self.command[:, :2]).sum(1) / linear_size.clamp_min(1e-6)
        yaw_progress = velocity[:, 2] * self.command[:, 2] / self.command[:, 2].square().clamp_min(1e-6)
        # 역방향 이동은 음수로 누적해 되돌아간 만큼 진행 성적에서 뺍니다.
        progress = torch.minimum(
            torch.where(linear_size >= 0.05**2, linear_progress, 1.0),
            torch.where(self.command[:, 2].abs() >= 0.10, yaw_progress, 1.0),
        ).clamp(max=1)
        progress = torch.where(stationary, support["supported"].float(), progress)
        self._record_task_step(
            {
                "task_instant_sum": instant * valid,
                "task_cycle_sum": averaged * valid,
                "task_gait_separate": gait * valid,
                "task_progress_sum": progress * valid,
            }
        )

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        result = super().reset(ids)
        self.mastery_history[ids] = 0
        self.mastery_count[ids] = 0
        self.mastery_command[ids] = 0
        for name in ("task_instant_sum", "task_cycle_sum", "task_gait_separate", "task_progress_sum"):
            getattr(self, name)[ids] = 0
        return result


def adaptive_terrain_curriculum(env, env_ids, command_name="base_velocity"):
    term = env.command_manager.get_term(command_name)
    ids = indices(env, env_ids)
    finished = ids[env.episode_length_buf[ids] > 0]
    tasks = term.task_ids[finished].clone()
    groups, terrains = term.sampler.group_ids[tasks], term.table_terrain[tasks]
    planned = term.sequence_planned[finished]
    anchor = (term.sequence_tasks[finished] == tasks[:, None]) & (planned > 0)

    def primary(name, cycle=False):
        periods = getattr(term, "sequence_cycle_periods", term.mastery_period)
        if isinstance(periods, torch.Tensor):
            periods = periods[finished]
        expected = (planned - periods + 1).clamp_min(0) if cycle else planned
        return ((term.sequence_scores[name][finished] * anchor).sum(1) / (expected * anchor).sum(1).clamp_min(1)).clamp(
            0, 1
        )

    def worst(name):
        rates = term.sequence_scores[name][finished] / planned.clamp_min(1)
        return torch.where(planned > 0, rates, 1.0).amin(1).clamp(0, 1)

    instant, cycle = primary("task_instant_sum"), primary("task_cycle_sum", cycle=True)
    gait, exposure, progress = (
        primary("task_gait_separate"),
        primary("task_exposure_steps"),
        primary("task_progress_sum"),
    )
    survived = ~env.termination_manager.terminated[finished]
    if term.cfg.curriculum_enabled:
        current = term.assigned_stages[finished, 0] == term.sampler.speed_stage[groups]
        current &= term.assigned_stages[finished, 1] == term.sampler.terrain_stage_for(tasks)
        term.sampler.update(tasks[current], primary("task_score_sum")[current], survived[current])
        sequence_tasks = term.sequence_tasks[finished]
        sequence_groups = term.sampler.group_ids[sequence_tasks]
        valid_sequence = term.sequence_stages[finished, :, 0] == term.sampler.speed_stage[sequence_groups]
        valid_sequence &= term.sequence_stages[finished, :, 1] == term.sampler.terrain_stage_for(sequence_tasks)
        valid_sequence = (valid_sequence | (planned == 0)).all(1)
        term.sampler.update_transitions(
            tasks[valid_sequence],
            worst("task_instant_sum")[valid_sequence],
            survived[valid_sequence],
            worst("task_gait_separate")[valid_sequence],
            term.assigned_stages[finished][valid_sequence],
            term.assigned_transition_stage[finished][valid_sequence],
            term.sequence_crossed[finished][valid_sequence],
        )
        term.sampler.update_mastery(
            tasks, instant, cycle, survived, exposure, gait, progress, term.assigned_stages[finished]
        )
        term.assign_tasks(ids)
    result = {"disturbance_progress": term.disturbance_progress}
    for group, name in enumerate(term.sampler.groups):
        result[f"{name}/speed_stage"] = term.sampler.speed_stage[group].float()
        result[f"{name}/terrain_stage"] = term.sampler.terrain_stage[group].float()
        result[f"{name}/transition_stage"] = term.sampler.transition_stage[group].float()
        for terrain, label in enumerate(("flat", "rough", "slope", "slope_inv")):
            if terrain:
                result[f"{name}/{label}_terrain_stage"] = term.sampler.terrain_stages[group, terrain].float()
            selected = (groups == group) & (terrains == terrain)
            if selected.any():
                for metric, values in (
                    ("instant_pass", instant),
                    ("cycle_pass", cycle),
                    ("gait_pass", gait),
                    ("progress", progress),
                    ("survival", survived.float()),
                    ("terrain_exposure", exposure),
                ):
                    result[f"{name}/{label}/{metric}"] = values[selected].mean()
    return result


class RecoveryVelocityCommand(AdaptiveTerrainVelocityCommand):
    """20초 안에서 일부 이동 과제의 마지막 4~8초를 자세 복원에 배분합니다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        lo, hi = cfg.recovery_hold_range
        minimum_end = cfg.ordinary_episode_s - hi
        minimum_segment = (minimum_end - cfg.start_time_range[1]) / 4 - 2 * cfg.boundary_jitter_s
        if not (0 < lo <= hi < cfg.ordinary_episode_s) or minimum_segment <= cfg.score_settle_s:
            raise ValueError("복원 구간 이후에도 각 이동 명령을 평가할 시간이 필요합니다.")
        if not 0 <= cfg.recovery_probability <= 1:
            raise ValueError("복원 에피소드 비율은 0~1입니다.")
        self.recovery_episode = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.recovery_hold_s = torch.zeros(self.num_envs, device=self.device)
        self.stop_anchor = torch.zeros(self.num_envs, 2, device=self.device)
        self.stop_heading = torch.zeros(self.num_envs, device=self.device)
        self.stop_anchor_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.stop_path = torch.zeros(self.num_envs, device=self.device)
        self.stop_previous_xy = torch.zeros_like(self.stop_anchor)
        names = (
            "position_drift_m",
            "heading_drift_rad",
            "path_m",
            "joint_outward_radps",
            "geometry_outward_mps",
        )
        for name in names:
            key = f"{self.diagnostic_prefix}_stop_{name}"
            self.metrics[key] = torch.zeros(self.num_envs, device=self.device)
            self.metric_denominators[key] = f"{self.diagnostic_prefix}_stop_steps"

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = indices(self._env, env_ids)
        stationary = self.sampler.group_ids[self.task_ids[ids]] == self.sampler.groups.index("stop")
        selected = ~stationary & (torch.rand(len(ids), device=self.device) < self.cfg.recovery_probability)
        chosen = ids[selected]
        hold = torch.empty(len(chosen), device=self.device).uniform_(*self.cfg.recovery_hold_range)
        end = self.cfg.ordinary_episode_s - hold
        first = self.sequence_starts[chosen, 0].clone()
        ratio = (end - first) / (self.cfg.motion_end_s - first)
        self.sequence_starts[chosen] = first[:, None] + (self.sequence_starts[chosen] - first[:, None]) * ratio[:, None]
        self.sequence_ends[chosen] = first[:, None] + (self.sequence_ends[chosen] - first[:, None]) * ratio[:, None]
        # 실제로 사용하던 슬롯만 재계산합니다. 과제·전환 수·지형·속도는 유지합니다.
        active = self.sequence_planned[chosen] > 0
        self.sequence_planned[chosen] = (
            (self.sequence_ends[chosen] - self.sequence_starts[chosen] - self.cfg.score_settle_s).clamp_min(0)
            * active
            / self._env.step_dt
        )
        self.planned_steps[chosen] = self.sequence_planned[chosen].sum(1)
        self.recovery_episode[ids] = selected
        self.recovery_hold_s[ids] = self.cfg.ordinary_episode_s - self.cfg.motion_end_s
        self.recovery_hold_s[chosen] = hold

    def _update_metrics(self):
        super()._update_metrics()
        from .signals import nominal_wheel_xy_tensor, wheel_centers_body_velocity_xy, wheel_centers_body_xy

        data = self.robot.data
        settled = (
            (self._env.episode_length_buf > 0) & stopped(self.command) & (self.segment_age > self.cfg.ramp_time + 0.5)
        )
        xy = data.root_link_pos_w.torch[:, :2]
        forward = quat_apply(data.root_link_quat_w.torch, xy.new_tensor([[1.0, 0.0, 0.0]]).expand(self.num_envs, -1))
        heading = torch.atan2(forward[:, 1], forward[:, 0])
        new = settled & ~self.stop_anchor_valid
        self.stop_anchor[new], self.stop_heading[new] = xy[new], heading[new]
        self.stop_previous_xy[new] = xy[new]
        self.stop_path[new] = 0
        self.stop_path += (xy - self.stop_previous_xy).norm(dim=1) * settled
        self.stop_previous_xy.copy_(xy)
        self.stop_anchor_valid.copy_(settled)
        angles = heading - self.stop_heading
        q = data.joint_pos.torch[:, self.leg_ids] - data.default_joint_pos.torch[:, self.leg_ids]
        qd = data.joint_vel.torch[:, self.leg_ids]
        local = wheel_centers_body_xy(data, self.wheel_ids)
        velocity = wheel_centers_body_velocity_xy(data, self.wheel_ids)
        outward = (local - nominal_wheel_xy_tensor(self, local)).sign() * velocity
        values = {
            "position_drift_m": (xy - self.stop_anchor).norm(dim=1),
            "heading_drift_rad": torch.atan2(angles.sin(), angles.cos()).abs(),
            "path_m": self.stop_path,
            "joint_outward_radps": (q.sign() * qd).clamp_min(0).mean(1),
            "geometry_outward_mps": outward.clamp_min(0).mean((1, 2)),
        }
        # 위 super가 stop_steps를 이미 증가시켰으므로 분모를 다시 더하지 않습니다.
        for name, value in values.items():
            self.metrics[f"{self.diagnostic_prefix}_stop_{name}"] += value * settled

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        result = super().reset(ids)
        self.stop_anchor_valid[ids] = False
        self.stop_path[ids] = 0
        return result


def command_gait_frequency(command, nominal, frequency_range, speed_range):
    """각 발 위치에서 필요한 평면 속력으로 clock 주파수를 정합니다 [Hz]."""
    vx, vy, yaw = command.unbind(-1)
    local_x = vx[..., None] - yaw[..., None] * nominal[:, 1]
    local_y = vy[..., None] + yaw[..., None] * nominal[:, 0]
    speed = torch.stack((local_x, local_y), -1).norm(dim=-1).amax(-1)
    fraction = ((speed - speed_range[0]) / (speed_range[1] - speed_range[0])).clamp(0, 1)
    return frequency_range[0] + fraction * (frequency_range[1] - frequency_range[0])


class SensorVelocityCommand(RecoveryVelocityCommand):
    """센서 PPO용: 가변 주기, 이중 지지에서 정지, 상한 경험과 추정 진단."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from s10_locomotion.assets.stage1_model import nominal_wheel_xy

        if not (0.5 < cfg.duty_factor < 1):
            raise ValueError("정지 전 이중 지지를 확보하려면 duty가 0.5보다 커야 합니다.")
        if not (0 < cfg.gait_frequency_range[0] <= cfg.gait_frequency_range[1]):
            raise ValueError("보행 주파수 범위가 잘못되었습니다.")
        if not (0 <= cfg.gait_speed_range[0] < cfg.gait_speed_range[1]) or cfg.frequency_filter_s <= 0:
            raise ValueError("주파수 전환 속도 범위 또는 평활화 시간이 잘못되었습니다.")
        if cfg.gait_frequency_range[0] != cfg.gait_frequency or not 0 <= cfg.capability["frontier_fraction"] <= 1:
            raise ValueError("기본 주기 또는 frontier 경험 비율이 잘못되었습니다.")
        self.nominal_xy = self.command.new_tensor(nominal_wheel_xy())
        self.gait_frequency = torch.full_like(self.phase, cfg.gait_frequency)
        self.posture_settle_age = torch.zeros_like(self.phase)
        if cfg.walking:
            self.posture_blend = torch.zeros_like(self.phase)
        self.sequence_cycle_periods = torch.full_like(self.sequence_planned, self.mastery_period)
        self.sampler = FrontierTerrainTaskSampler(
            self.sampler.tasks,
            self.device,
            cfg.lp_temperature,
            cfg.exploration_fraction,
            cfg.rehearsal_fraction,
            cfg.score_ema,
            task_contract={"command": cfg.to_dict(), "terrain": env.scene.terrain.cfg.terrain_generator.to_dict()},
            capability_cfg=cfg.capability,
            transition_cfg=cfg.transitions,
        )
        for name in ("gait_frequency_hz", "gait_amplitude", "posture_settle_blend"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    def frequency_for(self, command):
        if not self.cfg.walking:
            return torch.full_like(command[..., 0], self.cfg.gait_frequency)
        return command_gait_frequency(
            command, self.nominal_xy, self.cfg.gait_frequency_range, self.cfg.gait_speed_range
        )

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = indices(self._env, env_ids)
        frequency = self.frequency_for(self.sequence_targets[ids])
        self.sequence_cycle_periods[ids] = (1 / (frequency * self._env.step_dt)).round().clamp_min(1)

    def _advance_gait(self):
        dt = self._env.step_dt
        rest = stopped(self.command)
        if not self.cfg.walking:
            super()._advance_gait()
        else:
            # clock의 속도만 연속 변경합니다. 이동 명령 변경 때 위상을 재설정하지 않습니다.
            restart = ~rest & self.start_ready & (self.gait_amplitude <= 0)
            chosen = (torch.rand_like(self.phase) >= 0.5).float() * 0.5
            self.phase = torch.where(restart, chosen, self.phase)
            self.start_ready &= rest
            alpha = 1 - torch.exp(self.phase.new_tensor(-dt / self.cfg.frequency_filter_s))
            self.gait_frequency.lerp_(self.frequency_for(self.command), alpha)
            half_phase = self.phase.remainder(0.5)
            # duty 경계도 높이/접촉 보상과 정확히 같은 판정을 사용합니다.
            double_support = gait_reference(self)[0].all(1)
            desired_amplitude = (~rest | ~double_support).float()
            change = dt / self.cfg.gait_transition_time
            self.gait_amplitude += (desired_amplitude - self.gait_amplitude).clamp(-change, change)
            step = dt * self.gait_frequency * torch.where(rest, 1.0, self.gait_amplitude)
            # 스윙 중 정지 명령이면 다음 이중 지지까지 진행한 뒤 phase를 고정합니다.
            step = torch.where(rest & ~double_support, torch.minimum(step, 0.5 - half_phase), step)
            step = torch.where(rest & double_support, 0.0, step)
            self.phase = (self.phase + step).remainder(1.0)
            self.rest_age = torch.where(rest, self.rest_age + dt, 0.0)
            self.is_standing_env[:] = rest & (self.gait_amplitude <= 0)
            self.start_ready |= (self.rest_age >= self.cfg.confirmed_rest_time) & (self.gait_amplitude <= 0)
        settled = rest & (self.gait_amplitude <= 0)
        self.posture_settle_age = torch.where(settled, self.posture_settle_age + dt, 0.0)
        if self.cfg.walking:
            self.posture_blend = torch.where(
                settled,
                (self.posture_settle_age / self.cfg.posture_settle_s).clamp(0, 1),
                torch.minimum(self.posture_blend, 1 - self.gait_amplitude),
            )

    def _update_metrics(self):
        super()._update_metrics()
        self.metrics["gait_frequency_hz"] = self.gait_frequency
        self.metrics["gait_amplitude"] = self.gait_amplitude
        self.metrics["posture_settle_blend"] = getattr(
            self, "posture_blend", (self.posture_settle_age / self.cfg.posture_settle_s).clamp(0, 1)
        )

    def estimator_context(self):
        rest = stopped(self.command)
        moving = ~rest
        transition = (self.segment_age < self.cfg.estimator_transition_s) | (
            self.cfg.walking & (self.gait_amplitude > 0) & (self.gait_amplitude < 0.999)
        )
        turn = moving & (self.command[:, 2].abs() >= 0.10)
        terrain = self.table_terrain[self.task_ids]
        speed = self.command[:, :2].norm(dim=1)
        edges = self.cfg.estimator_speed_bins
        return {
            "stop": rest,
            "straight": moving & ~turn,
            "turn": turn,
            "transition": transition,
            **{name: terrain == i for i, name in enumerate(("flat", "rough", "slope", "slope_inv"))},
            "speed_low": speed < edges[0],
            "speed_mid": (speed >= edges[0]) & (speed < edges[1]),
            "speed_high": speed >= edges[1],
        }

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        result = super().reset(ids)
        self.gait_frequency[ids] = self.cfg.gait_frequency
        self.posture_settle_age[ids] = 0
        if self.cfg.walking:
            self.posture_blend[ids] = 0
        return result
