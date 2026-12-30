"""Training-only preparation and disturbances for Drive stop sequences."""

import math

import torch

from isaaclab.envs.mdp.observations import base_ang_vel, joint_vel_rel, projected_gravity
from isaaclab.utils.math import quat_apply

from s10_locomotion.sensor_measurements import boundary_snapshot, wheel_contact_forces

from ..events import joint_pos_without_wheel
from .commands import indices, stopped
from .sensor_control import SensorControlCommand, StopSequenceCommand, tensor


def mixed_policy_sensor(env, sensor, amplitude, asset_cfg=None, wheel_asset_cfg=None):
    """Use the original clean sensor and corrupt only the newly acquired frame."""
    if sensor == "joint_pos":
        value = joint_pos_without_wheel(env, asset_cfg, wheel_asset_cfg)
    elif sensor == "joint_vel":
        value = joint_vel_rel(env, asset_cfg)
    elif sensor == "base_ang_vel":
        value = base_ang_vel(env)
    elif sensor == "projected_gravity":
        value = projected_gravity(env)
    else:
        raise ValueError(f"Unknown policy sensor {sensor}")
    term = env.command_manager.get_term("base_velocity")
    if env.cfg.observations.policy.enable_corruption:
        scale = getattr(term, "sensor_noise_factor", None)
        noise = torch.empty_like(value).uniform_(-amplitude, amplitude)
        if getattr(env.cfg, "_evaluation_noise_sensor", sensor) == sensor:
            value = value + (noise if scale is None else noise * scale[:, None])
    tau = getattr(env.cfg, "_evaluation_rate_tau_s", getattr(env.cfg, "holding_rate_tau_s", 0.0))
    if tau and sensor in ("base_ang_vel", "joint_vel"):
        return filtered_rate(term, sensor, value, env.common_step_counter, env.step_dt, tau)
    return value


def filtered_rate(term, sensor, value, step, dt, tau):
    """Filter new actor measurements only. Guard, PD and critic inputs bypass this function."""
    active = term.stop & term.controller.holding
    if not getattr(term.full_hold, "active_legs", False):
        active = active & ~term.full_hold.active & ~term.full_hold.released
    state = term.rate_history.get(sensor)
    if state is None:
        old, prior, last = value, torch.zeros_like(active), -1
    else:
        old, prior, last = state
    if last == step:
        # Observation queries must not advance the filter twice.
        return torch.where((prior & active)[:, None], old, value)
    use = active & prior & (last + 1 == step)
    out = torch.where(use[:, None], torch.lerp(old, value, -math.expm1(-dt / tau)), value)
    term.rate_history[sensor] = (out.clone(), active.clone(), step)
    return out


DRIVE_ONLY, DRIVE_STOP, INITIAL_STOP, HOLD_ONLY, PUSH_STOP, PUSH_RESTART = range(6)


class StopTrainingCommand(StopSequenceCommand):
    stop_training = True

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.preparing = torch.zeros_like(self.stop)
        self.prepared_entry = torch.zeros_like(self.stop)
        self.stop_origin_kind = torch.zeros_like(self.command_counter)
        self.preparation_steps = torch.zeros_like(self.command_counter)
        self.support_steps = torch.zeros_like(self.command_counter)
        self.min_preparation_steps = math.ceil(cfg.preparation_min_s / env.step_dt - 1e-7)
        self.min_support_steps = math.ceil(cfg.preparation_dwell_s / env.step_dt - 1e-7)
        self.max_preparation_steps = math.ceil(cfg.preparation_timeout_s / env.step_dt - 1e-7)
        self.disturbance_kind = torch.zeros_like(self.command_counter)
        self.pending_disturbance = torch.zeros_like(self.command_counter)
        self.disturbance_steps = torch.zeros_like(self.command_counter)
        self.disturbance_observe_steps = math.ceil(cfg.disturbance_observe_s / env.step_dt - 1e-7)
        self.restart_on_recovery = torch.zeros_like(self.stop)

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        result = super().reset(ids)
        self.prepared_entry[ids] = False
        probability = self.cfg.prepared_stop_fraction / self.cfg.command_allocation[0]
        prepared = self.stop[ids] & (torch.rand(len(ids), device=self.device) < probability)
        self.preparing[ids] = prepared
        self.stop_origin_kind[ids] = prepared.long()
        self.preparation_steps[ids] = 0
        self.support_steps[ids] = 0
        self.pending_disturbance[ids] = 0
        self.disturbance_steps[ids] = 0
        weak, strong = self.cfg.disturbance_fractions
        draw = torch.rand(len(ids), device=self.device)
        self.disturbance_kind[ids] = torch.where(draw < weak, 1, torch.where(draw < weak + strong, 2, 0))
        self.restart_on_recovery[ids] = torch.rand(len(ids), device=self.device) < self.cfg.recovery_restart_fraction
        self._events(prepared_selected=self._row_mask(ids, prepared))
        return result

    def _row_mask(self, ids, values):
        mask = torch.zeros_like(self.stop)
        mask[ids] = values
        return mask

    def _events(self, **events):
        ones = torch.ones_like(self.time_left)
        self.diagnostics.add({f"Stop/Training/{name}": (ones, mask) for name, mask in events.items()})

    def _walk_commands(self, ids, stop, count):
        previous = self.requested[ids]
        vx, vy, yaw = previous.unbind(1)
        turn = 4 + (yaw < 0).long() + 2 * (previous[:, :2].norm(dim=1) >= 0.05).long()
        straight = torch.where(vx.abs() >= 0.05, 2 + (vx < 0).long(), 8 + (vy < 0).long())
        origin = torch.where(yaw.abs() >= 0.10, turn, straight)
        self.stop_origin_kind[ids] = torch.where(
            stop & (count == 1) & ~stopped(previous), origin, self.stop_origin_kind[ids]
        )
        cdf = previous.new_tensor(self.cfg.command_allocation[1:]).cumsum(0)
        choice = torch.searchsorted(cdf, torch.rand(len(ids), device=self.device) * cdf[-1], right=True).clamp_max(3)
        bounds = self.cfg.ranges
        axes = torch.stack(
            [
                self._sample_active_axis(len(ids), limits, threshold)
                for limits, threshold in ((bounds.lin_vel_x, 0.05), (bounds.lin_vel_y, 0.05), (bounds.ang_vel_z, 0.1))
            ],
            1,
        )
        mask = previous.new_tensor(((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)))[choice]
        command = self.feasible_command(axes * mask)
        self.requested[ids] = torch.where(stop[:, None], 0.0, command)

    def _resample_command(self, env_ids):
        ids = indices(self._env, env_ids)
        if self.cfg.walking:
            count = self.command_counter[ids]
            initial = torch.rand(len(ids), device=self.device) < self.cfg.command_allocation[0]
            stop = ((count == 0) & initial) | ((count == 1) & ~stopped(self.requested[ids]))
            self._walk_commands(ids, stop, count)
            duration = self.time_left.new_empty(len(ids)).uniform_(*self.cfg.stop_resampling_time_range)
            self.time_left[ids] = torch.where(stop, duration, self.time_left[ids])
            return
        previous = self.requested[ids].clone()
        super()._resample_command(ids)
        after_motion = (self.command_counter[ids] > 0) & stopped(self.requested[ids]) & ~stopped(previous)
        vx, _, yaw = previous.unbind(1)
        forward_class = torch.where(vx >= 0, 2, 3)
        yaw_class = torch.where(yaw >= 0, 4, 5) + 2 * (vx.abs() >= 0.05).long()
        origin = torch.where(yaw.abs() >= 0.10, yaw_class, forward_class)
        self.stop_origin_kind[ids] = torch.where(after_motion, origin, self.stop_origin_kind[ids])

    def compute(self, dt):
        # Keep the full zero-command interval after a scripted preparation.
        self.time_left += self.preparing * dt
        super().compute(dt)

    def _metrics_valid(self):
        return super()._metrics_valid() & ~self.preparing

    def _update_controller(self, **inputs):
        dt = inputs["dt"]
        sampling = self.preparing & (self._env.episode_length_buf > 0)
        self.preparation_steps += sampling
        loads = wheel_contact_forces(self)[:, :, 2]
        supported = (torch.isfinite(loads) & (loads > 3.0)).sum(1) >= 3
        quiet = (
            supported
            & (inputs["gyro"].norm(dim=1) < 0.30)
            & (inputs["roll_pitch"].abs().amax(1) < self.cfg.stop_profile["entry_tilt"])
            & (inputs["leg_velocity"].abs().amax(1) < 1.0)
            & (tensor(self.robot.data.root_lin_vel_w)[:, 2].abs() < 0.10)
        )
        self.support_steps.copy_(torch.where(sampling & quiet, self.support_steps + 1, 0))
        self.prepared_entry.copy_(
            sampling
            & (self.preparation_steps >= self.min_preparation_steps)
            & (self.support_steps >= self.min_support_steps)
        )
        timeout = sampling & ~self.prepared_entry & (self.preparation_steps >= self.max_preparation_steps)
        self.controller.update(**inputs, preparing=self.preparing, prepared_entry=self.prepared_entry)
        self.preparing &= ~(self.prepared_entry | timeout)
        # A failed warm-up hands control back to the ordinary entry guard.
        self.stop_origin_kind.masked_fill_(timeout, 0)
        self._events(prepared_entered=self.prepared_entry, preparation_timeout=timeout)
        self.diagnostics.add({"Stop/Training/preparation_seconds": (torch.full_like(self.time_left, dt), sampling)})

    def _sample_diagnostics(self, snapshot, valid):
        super()._sample_diagnostics(snapshot, valid)
        self.diagnostics.sample_stop_training(snapshot, valid, self.stop_origin_kind, self._env.step_dt)

    def _record_transition(self, previous_state, causes):
        c = self.controller
        natural = c.holding & (previous_state == c.DECELERATION) & ~self.prepared_entry
        recovery = (previous_state == c.HOLDING) & (c.state == c.RECOVERY)
        weak = self.pending_disturbance == 1
        strong = self.pending_disturbance == 2
        self.disturbance_steps += weak | strong
        observed = self.disturbance_steps >= self.disturbance_observe_steps
        interrupt = recovery & strong & self.restart_on_recovery
        self._events(
            natural_initial_entered=natural & (self.command_counter == 1),
            natural_after_motion_entered=natural & (self.command_counter > 1),
            weak_stayed_holding=weak & observed & c.holding,
            weak_recovery=weak & recovery,
            strong_recovery=strong & recovery,
            strong_restart_requested=interrupt,
        )
        self.pending_disturbance.masked_fill_(recovery | observed | ~self.stop, 0)
        # Some recoveries are interrupted by a new command; the rest have time to re-enter.
        self.time_left.copy_(torch.where(interrupt, self.time_left.clamp_max(0.12), self.time_left))
        snapshot = boundary_snapshot(self)
        snapshot["stop"] = self.stop & ~self.preparing
        self.diagnostics.transition(snapshot, previous_state, causes, origin=self.stop_origin_kind)
        self._apply_disturbance()

    def _sample_disturbance_directions(self, ids):
        # Forward, lateral, roll, pitch and yaw disturbance directions in body axes.
        axis = torch.randint(5, (len(ids),), device=self.device)
        axis += (axis >= 2).long()
        sign = torch.where(torch.rand(len(ids), device=self.device) < 0.5, -1.0, 1.0)
        return axis, sign

    def _apply_disturbance(self):
        target = (
            self.controller.holding
            & (self.disturbance_kind > 0)
            & (self.diagnostics.hold_age + 1e-6 >= self.cfg.disturbance_after_holding_s)
            & (self.time_left > self.cfg.disturbance_observe_s)
        )
        if hasattr(self, "late_push"):
            p = self._env.cfg.settling_training
            self.full_push_age.copy_(
                torch.where(
                    self.full_hold.active & ~self.full_hold.entered, self.full_push_age + self._env.step_dt, 0.0
                )
            )
            due = (self.full_push_age + 1e-6 >= p["late_push_wait_s"]) | (
                self.diagnostics.hold_age >= p["late_push_timeout_s"]
            )
            target &= ~self.late_push | due
        ids = target.nonzero().flatten()
        if not len(ids):
            return
        kind = self.disturbance_kind[ids]
        axis, sign = self._sample_disturbance_directions(ids)
        angular = axis >= 3
        weak = kind == 1
        linear_strength = torch.where(weak, self.cfg.weak_disturbance[0], self.cfg.strong_disturbance[0])
        angular_strength = torch.where(weak, self.cfg.weak_disturbance[1], self.cfg.strong_disturbance[1])
        velocity = tensor(self.robot.data.root_vel_w)[ids].clone()
        delta = torch.zeros_like(velocity)
        delta.scatter_(1, axis[:, None], (sign * torch.where(angular, angular_strength, linear_strength))[:, None])
        quat = tensor(self.robot.data.root_quat_w)[ids]
        world_delta = torch.cat((quat_apply(quat, delta[:, :3]), quat_apply(quat, delta[:, 3:])), dim=1)
        self.robot.write_root_velocity_to_sim_index(root_velocity=velocity + world_delta, env_ids=ids)
        self.pending_disturbance[ids] = kind
        self.disturbance_kind[ids] = 0
        self.disturbance_steps[ids] = 0
        self._events(weak_applied=self._row_mask(ids, weak), strong_applied=self._row_mask(ids, ~weak))


class BalancedStopTrainingCommand(StopTrainingCommand):
    """Share one policy across movement, natural stops, prepared holds and recovery."""

    def __init__(self, cfg, env):
        from .stop_coverage import StopCoverage

        super().__init__(cfg, env)
        self._deceleration_noise_scale = env.cfg.deceleration_noise_scale
        self._noise_by_state = self.time_left.new_tensor((env.cfg.leg_noise_scales, (1.0, 1.0, 1.0, 1.0)))
        if self._deceleration_noise_scale is not None:
            self._noise_by_state[:, self.controller.DECELERATION] = self._deceleration_noise_scale
        self._taper = env.cfg.recovery_noise_taper and self._deceleration_noise_scale is not None
        self._recovery_motion = torch.ones_like(self.time_left)
        self.scenario = torch.zeros_like(self.command_counter)
        self.next_scenario = self.scenario.clone()
        self.spawn_surface_pending = torch.zeros_like(self.stop)
        self.surface = torch.full_like(self.scenario, StopCoverage.UNKNOWN)
        self.stop_surface = self.surface.clone()
        self.push_surface = self.surface.clone()
        self.yaw_disturbance = torch.zeros_like(self.stop)
        self.recovered_stop = torch.zeros_like(self.stop)
        self.return_hold_recorded = torch.zeros_like(self.stop)
        self.push_recovering = torch.zeros_like(self.stop)
        self.returned_from_push = torch.zeros_like(self.stop)
        self.coverage = StopCoverage(env)
        if getattr(env.cfg, "stage1_revision", 0) in (22, 23, 24, 25, 26, 27, 28):
            self.noise_group = torch.zeros_like(self.scenario)
            self.sensor_noise_factor = torch.ones_like(self.time_left)
            self._group_cdf = self.time_left.new_tensor(env.cfg.stop_noise_mix["fractions"]).cumsum(0)
        if hasattr(self, "full_hold"):
            self._previous_full = torch.zeros_like(self.stop)
            self.late_push = torch.zeros_like(self.stop)
            self.full_push_age = torch.zeros_like(self.time_left)

    def plan_episode(self, ids):
        cumulative = self.time_left.new_tensor(self._env.cfg.scenario_fractions).cumsum(0)
        self.next_scenario[ids] = torch.searchsorted(cumulative, torch.rand(len(ids), device=self.device)).clamp_max(5)
        return self.next_scenario[ids]

    def record_spawn(self, ids, terrain, bank, requested, qualified, xy):
        # The spawn changes the reporting window. Close the previous push before switching.
        if self.coverage.enabled:
            self.coverage.add(
                "push_reset",
                self.scenario[ids],
                self.push_surface[ids],
                self.coverage.episode_window[ids],
                self.push_recovering[ids],
            )
        self.coverage.spawn(ids, self.next_scenario[ids], terrain, bank, requested, qualified, xy)

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        manager = self._env.termination_manager
        if self.coverage.enabled and hasattr(self.coverage, "segments"):
            self.coverage.segments.close(ids)
            if hasattr(getattr(self.coverage, "motion", None), "reset"):
                self.coverage.motion.reset(ids)
            if hasattr(self.coverage, "quality"):
                self.coverage.quality.reset(ids)
        if self.coverage.enabled and "bad_orientation_2" in getattr(manager, "active_terms", ()):
            ended = (self._env.episode_length_buf[ids] > 0) & manager.get_term("bad_orientation_2")[ids]
            self.coverage.live["bad_orientation_count"] += ended.sum()
        if hasattr(self, "full_hold"):
            self.late_push[ids] = (
                torch.rand(len(ids), device=self.device) < self._env.cfg.settling_training["late_push_fraction"]
            )
            self.full_push_age[ids] = 0.0
            self._previous_full[ids] = False
        self._recovery_motion[ids] = 1.0
        self.scenario[ids] = self.next_scenario[ids]
        if hasattr(self, "noise_group"):
            # Never redraw a group at a mode transition or change an unaffected row.
            draw = torch.rand(len(ids), device=self.device)
            group = torch.searchsorted(self._group_cdf, draw, right=True).clamp_max(3)
            self.noise_group[ids] = torch.where(self.scenario[ids] == DRIVE_ONLY, 0, group)
            self.sensor_noise_factor[ids] = 1.0
        result = SensorControlCommand.reset(self, ids)
        scenario = self.scenario[ids]
        prepared = scenario >= HOLD_ONLY
        self.preparing[ids] = prepared
        self.prepared_entry[ids] = False
        self.stop_origin_kind[ids] = prepared.long()
        self.preparation_steps[ids] = 0
        self.support_steps[ids] = 0
        self.pending_disturbance[ids] = 0
        self.disturbance_steps[ids] = 0
        self.recovered_stop[ids] = False
        self.return_hold_recorded[ids] = False
        self.push_recovering[ids] = False
        self.returned_from_push[ids] = False
        self.spawn_surface_pending[ids] = True
        self.surface[ids] = self.coverage.UNKNOWN
        self.stop_surface[ids] = self.coverage.UNKNOWN
        self.push_surface[ids] = self.coverage.UNKNOWN
        draw = torch.rand(len(ids), device=self.device)
        yaw_fraction, other_strong, _ = self._env.cfg.recovery_push_fractions
        restart = scenario == PUSH_RESTART
        strong = (scenario == PUSH_STOP) & (draw < yaw_fraction + other_strong)
        levels = torch.where(strong | restart, 2, torch.where(scenario == PUSH_STOP, 1, 0))
        self.disturbance_kind[ids] = levels
        self.yaw_disturbance[ids] = ((scenario == PUSH_STOP) & (draw < yaw_fraction)) | restart
        self.restart_on_recovery[ids] = restart
        self._events(prepared_selected=self._row_mask(ids, prepared))
        wants_push = levels > 0
        push_ids = ids[wants_push]
        self.coverage.add(
            "push_assigned", self.scenario[push_ids], self.surface[push_ids], self.coverage.episode_window[push_ids]
        )
        return result

    def _update_controller(self, **inputs):
        super()._update_controller(**inputs)
        if self._taper:
            # Reuse the transition IMU readings. No dwell or already-quiet legs required.
            gyro = inputs["gyro"]
            p = self.cfg.stop_profile
            xy = (gyro[:, :2].norm(dim=1) - p["entry_gyro_xy"]) / (p["exit_gyro"] - p["entry_gyro_xy"])
            yaw = (gyro[:, 2].abs() - p["entry_gyro_z"]) / (p["exit_gyro"] - p["entry_gyro_z"])
            tilt = (inputs["roll_pitch"].abs().amax(1) - p["entry_tilt"]) / (p["exit_tilt"] - p["entry_tilt"])
            self._recovery_motion.copy_(torch.maximum(torch.maximum(xy, yaw), tilt).clamp(0.0, 1.0))

    def _hold_fade(self):
        p = self._env.cfg.settling_training
        return ((self.full_hold.seconds - p["taper_start_s"]) / (p["taper_end_s"] - p["taper_start_s"])).clamp(0, 1)

    def action_noise_scales(self):
        # Reset starts the controller in Deceleration even with a movement command.
        state = torch.where(self.stop, self.controller.state, self.controller.MOVING)
        scales = self._noise_by_state[:, state]
        if self._taper:
            floor = scales.clamp_max(self._deceleration_noise_scale)
            tapered = torch.lerp(floor, scales, self._recovery_motion[None, :])
            scales = torch.where((state == self.controller.RECOVERY)[None, :], tapered, scales)
        if hasattr(self, "full_hold"):
            p = self._env.cfg.settling_training
            fade = self._hold_fade()
            floor = torch.full_like(fade, p["noise_floor"])
            if hasattr(self, "noise_group"):
                factor = self._env.cfg.stop_noise_mix["action_factor"]
                floor = torch.where((self.noise_group % 2) == 1, floor * factor, floor)
            reduced = torch.lerp(scales[0], floor, fade)
            scales[0] = torch.where(state == self.controller.HOLDING, reduced, scales[0])
        return scales

    def _resample_command(self, env_ids):
        ids = indices(self._env, env_ids)
        if not len(ids):
            return
        count = self.command_counter[ids]
        scenario = self.scenario[ids]
        stop = ((count == 0) & (scenario >= INITIAL_STOP)) | ((count == 1) & (scenario == DRIVE_STOP))
        hold_only = scenario == HOLD_ONLY
        stop |= hold_only
        if self.cfg.walking:
            self._walk_commands(ids, stop, count)
            duration = self.time_left.new_empty(len(ids)).uniform_(*self.cfg.stop_resampling_time_range)
            self.time_left[ids] = torch.where(stop, duration, self.time_left[ids])
            self.time_left[ids] = torch.where(hold_only, self._env.cfg.episode_length_s + 1, self.time_left[ids])
            return
        long, yaw, combined = (self.cfg.command_allocation[i] for i in (1, 3, 4))
        allocation = self.requested.new_tensor((long, yaw, combined)).cumsum(0)
        category = torch.searchsorted(allocation, torch.rand(len(ids), device=self.device) * allocation[-1], right=True)
        vx = self._sample_active_axis(len(ids), self.cfg.ranges.lin_vel_x, 0.05)
        wz = self._sample_active_axis(len(ids), self.cfg.ranges.ang_vel_z, 0.10)
        old_vx, _, old_yaw = self.requested[ids].unbind(1)
        after_motion = stop & (scenario == DRIVE_STOP) & (count == 1)
        origin = torch.where(
            old_yaw.abs() >= 0.10,
            torch.where(old_yaw >= 0, 4, 5) + 2 * (old_vx.abs() >= 0.05).long(),
            torch.where(old_vx >= 0, 2, 3),
        )
        self.stop_origin_kind[ids] = torch.where(after_motion, origin, self.stop_origin_kind[ids])
        self.requested[ids, 0] = torch.where(~stop & (category != 1), vx, 0.0)
        self.requested[ids, 1] = 0.0
        self.requested[ids, 2] = torch.where(~stop & (category != 0), wz, 0.0)
        duration = self.time_left.new_empty(len(ids)).uniform_(*self.cfg.stop_resampling_time_range)
        self.time_left[ids] = torch.where(stop, duration, self.time_left[ids])
        self.time_left[ids] = torch.where(hold_only, self._env.cfg.episode_length_s + 1, self.time_left[ids])

    def _sample_disturbance_directions(self, ids):
        axis, sign = super()._sample_disturbance_directions(ids)
        # The other strong cases cover roll, pitch and both linear axes.
        other_strong = (self.disturbance_kind[ids] == 2) & ~self.yaw_disturbance[ids]
        replacement = torch.randint(4, (len(ids),), device=self.device)
        replacement += (replacement >= 2).long()
        return torch.where(self.yaw_disturbance[ids], 5, torch.where(other_strong, replacement, axis)), sign

    def _sample_diagnostics(self, snapshot, valid):
        super()._sample_diagnostics(snapshot, valid)
        observed = self._env.episode_length_buf > 0
        self.surface.copy_(self.coverage.surface_label(self, snapshot))
        supported = observed & self.spawn_surface_pending & (self.surface != self.coverage.UNKNOWN)
        # Initial stops are commanded at spawn, often while still airborne. Move the
        # existing event to its first known support without counting a second stop.
        if self.coverage.enabled:
            reclassify = (
                supported
                & (self.scenario == INITIAL_STOP)
                & self.diagnostics.active
                & ~self.diagnostics.seen_hold
                & (self.stop_surface == self.coverage.UNKNOWN)
            )
            self.coverage.event(
                "natural_stop", self, reclassify, -torch.ones_like(self.time_left), surface=self.stop_surface
            )
            self.coverage.event("natural_stop", self, reclassify)
            self.stop_surface.copy_(torch.where(reclassify, self.surface, self.stop_surface))
        self.coverage.event("first_support", self, supported)
        self.spawn_surface_pending &= ~supported
        if self.coverage.enabled:
            self.coverage.sample(self, snapshot, valid)
        # Some drive-to-stop cases trigger on actual rough or sloped support.
        distance = (snapshot["position"][:, :2] - self.start_position).norm(dim=1)
        target_reached = (
            valid
            & (self.scenario == DRIVE_STOP)
            & (self.command_counter == 1)
            & (distance >= self._env.cfg.stop_surface_min_travel_m)
            & ((self.surface == self.coverage.SLOPE) | (self.surface == self.coverage.ROUGH))
        )
        self._surface_stop(target_reached)

    def _surface_stop(self, target_reached):
        self.time_left.masked_fill_(target_reached, 0.0)

    def _record_transition(self, previous_state, causes):
        c = self.controller
        before = self.pending_disturbance.clone()
        started = self.stop & ~self.diagnostics.active
        natural = c.holding & (previous_state == c.DECELERATION) & ~self.prepared_entry
        recovery = (c.state == c.RECOVERY) & (previous_state == c.HOLDING)
        returned = c.holding & (previous_state == c.RECOVERY)
        restarted = ~self.stop & (previous_state == c.RECOVERY)
        stable_return = self.recovered_stop & c.holding & (self.diagnostics.hold_age + 1e-6 >= 0.5)
        self.stop_surface.copy_(torch.where(started, self.surface, self.stop_surface))
        self.coverage.event("natural_stop", self, started & ~self.preparing & ~self.prepared_entry)
        self.coverage.event("natural_hold", self, natural, surface=self.stop_surface)
        self.coverage.event("entry_time", self, natural, self.diagnostics.stop_age, surface=self.stop_surface)
        self.coverage.event("prepared_hold", self, self.prepared_entry)
        self.coverage.event(
            "slope_to_flat",
            self,
            natural & (self.stop_surface == self.coverage.SLOPE) & (self.surface == self.coverage.FLAT),
        )
        self.coverage.event(
            "slope_to_slope",
            self,
            natural & (self.stop_surface == self.coverage.SLOPE) & (self.surface == self.coverage.SLOPE),
        )
        push_recovery = recovery & (before > 0)
        self.coverage.event("push_recovery", self, push_recovery, surface=self.push_surface)
        self.coverage.event(
            "same_stop_recovery",
            self,
            push_recovery & ~(self.restart_on_recovery & (before == 2)),
            surface=self.push_surface,
        )
        self.coverage.event("recovery", self, recovery)
        self.coverage.event("returned", self, returned)
        self.coverage.event("return_time", self, returned, self.diagnostics.recovery_age)
        self.coverage.event("returned_stable", self, stable_return & ~self.return_hold_recorded)
        from_push = returned & self.push_recovering
        self.coverage.event("push_returned", self, from_push, surface=self.push_surface)
        self.coverage.event(
            "push_return_time", self, from_push, self.diagnostics.recovery_age, surface=self.push_surface
        )
        self.coverage.event(
            "push_returned_stable",
            self,
            stable_return & ~self.return_hold_recorded & self.returned_from_push,
            surface=self.push_surface,
        )
        self.coverage.event(
            "restart_during_recovery", self, restarted & self.push_recovering, surface=self.push_surface
        )
        self.push_recovering.copy_((self.push_recovering | push_recovery) & (c.state == c.RECOVERY) & self.stop)
        self.returned_from_push.copy_((self.returned_from_push | from_push) & c.holding)
        self.return_hold_recorded |= stable_return
        self.return_hold_recorded &= ~returned
        self.recovered_stop.copy_(c.holding & (self.recovered_stop | returned))
        super()._record_transition(previous_state, causes)
        pushed = (before == 0) & (self.pending_disturbance > 0)
        self.push_surface.copy_(torch.where(pushed, self.surface, self.push_surface))
        self.coverage.event("push_applied", self, pushed)
        if hasattr(self, "full_hold"):
            h = self.full_hold
            if hasattr(self, "noise_group"):
                if self.coverage.enabled:
                    self.coverage.live["slow_releases"].add_(h.slow_release.sum())
                factor = self._env.cfg.stop_noise_mix["sensor_factor"]
                self.sensor_noise_factor.copy_(
                    torch.where(c.holding & (self.noise_group >= 2), 1.0 - (1.0 - factor) * self._hold_fade(), 1.0)
                )
            self.coverage.event("full_entries", self, h.entered)
            self.coverage.event("leg_releases", self, h.released)
            self.coverage.event("full_pushes", self, h.active & pushed)
            self.coverage.event("full_recoveries", self, recovery & self._previous_full)
            self.coverage.event("full_restarts", self, ~self.stop & self._previous_full)
            self._previous_full.copy_(h.active)
