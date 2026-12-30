"""Drive/Walk commands. The same hand-off runs in training, keyboard play and evaluation."""

import torch

from s10_locomotion.command_shape import ACCEL_SAMPLES, CommandShape

from ..stage1.commands import effective_stop_command, indices, stopped
from ..stage1.sensor_control import SensorControlCommand
from ..stage1.stop_training import DRIVE_STOP, HOLD_ONLY, INITIAL_STOP, BalancedStopTrainingCommand
from .curriculum import REPEAT, TO_DRIVE, TO_WALK, WALK, schedule
from .mode_transition import ModeTransition


class UnifiedControl(SensorControlCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.diagnostics.stage2 = True
        self.mode = ModeTransition(self.command)
        self.walk_target = self.mode.target
        self.walk_requested = self.mode.request
        self.transition_active = self.mode.active
        self.extended_play = False
        if getattr(env.cfg, "stage2_revision", None) == 3:
            self.v3_command_filter = CommandShape(self.requested, env.cfg.command_profile)

    def set_walk_mode(self, walk):
        """Accept a bool or a vector for independent, simultaneous requests."""
        if isinstance(walk, bool):
            self.walk_target.fill_(walk)
        else:
            self.walk_target.copy_(torch.as_tensor(walk, dtype=torch.bool, device=self.device))

    def set_command(self, value):
        # The target may belong to the other mode. Resolve it at the policy boundary.
        self.requested.copy_(torch.as_tensor(value, device=self.device, dtype=self.requested.dtype))

    def _update_command(self):
        if not hasattr(self, "v3_command_filter"):
            return super()._update_command()
        # The stop deadband belongs to the user's intent. A small ramp sample
        # must not restart the stop timer or freeze the wheels during a reversal.
        request = self.requested
        if not self.extended_play:
            bounds = torch.where(self.walk_target[:, None], self.mode.walk, self.mode.drive)
            request = request.clamp(-bounds, bounds)
        else:
            request = request.clone()
            request[:, 1].masked_fill_(~self.walk_target, 0.0)
        # Keep the original lateral intent until ModeTransition has retired
        # the last Walk swing. A parked Drive ignores a lateral-only command.
        side_exit = ~self.walk_target & (self.mode.request | self.mode.active) & ~stopped(self.mode.previous)
        request[:, 1] = torch.where(side_exit, self.requested[:, 1], request[:, 1])
        command, stop = self.v3_command_filter.update(effective_stop_command(request))
        self.vel_command_b.copy_(command)
        self.stop.copy_(stop)
        retiring = ~self.walk_target & (self.gait_amplitude > 0)
        self._advance_sensor_control()
        # A fast Drive→Walk hand-off overrides all axes. Walk→Drive can
        # limit only some axes until the final swing has retired.
        slowdown = self.mode.request & (self.mode.remaining > 0)
        clipped = retiring[:, None] & ((command - self.command).abs() > 1e-6)
        self.v3_command_filter.sync_overridden_axes(slowdown[:, None] | clipped, self.command)

    def _reset_profile(self, ids):
        if hasattr(self, "v3_command_filter"):
            self.v3_command_filter.reset(ids)
            # An explicit env.reset() can expose an observation before the
            # first compute(). Preview its first sample without advancing peers.
            self.vel_command_b[ids] = self.vel_command_b[ids] / ACCEL_SAMPLES

    def _update_gait(self, dt):
        command, stop = self.mode.update(
            self.command, self.gait, dt, self.feasible_command, self.extended_play, stop_request=self.stop
        )
        self.vel_command_b.copy_(command)
        self.stop.copy_(stop)

    def reset(self, env_ids=None):
        # Keyboard/evaluation only. BalancedStopTrainingCommand.reset bypasses this
        # method and calls SensorControlCommand.reset directly after planning a spawn.
        ids = indices(self._env, env_ids)
        self.mode.reset(ids)
        extras = super().reset(ids)
        self._reset_profile(ids)
        return extras


class UnifiedCommand(BalancedStopTrainingCommand, UnifiedControl):
    """Keep the six V28 scenarios independent of the selected movement route."""

    def __init__(self, cfg, env):
        from .metrics import ModeMetrics

        super().__init__(cfg, env)
        self.mode_levels = env.scene.terrain.terrain_levels[:, None].repeat(1, 2)
        self.route = torch.zeros_like(self.scenario)
        self.distance_along_command = torch.zeros_like(self.time_left)
        self.switch_in = torch.zeros_like(self.time_left)
        self.switches_left = torch.zeros_like(self.scenario)
        self.switch_at_rest = torch.zeros_like(self.stop)
        self.stop_during_switch = torch.zeros_like(self.stop)
        self.shared_speed = torch.zeros_like(self.stop)
        self.mode_stats = ModeMetrics(
            self.time_left, env.step_dt, self.coverage.live, active_legs=getattr(self.full_hold, "active_legs", False)
        )
        # Command probabilities conditioned on a nonzero request (x, y, yaw, mixed).
        self.drive_cdf = self.requested.new_tensor((0.50, 0.0, 0.15, 0.15)).cumsum(0)
        self.walk_cdf = self.requested.new_tensor(cfg.command_allocation[1:]).cumsum(0)
        self.axis_masks = self.requested.new_tensor(((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)))

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        if self.coverage.enabled:
            self.mode_stats.reset(ids, self._env.termination_manager.terminated, self._env.episode_length_buf > 0)
        _, complex_cases = schedule(self._env)
        route = self.route[ids]
        count = len(ids)
        draws = torch.rand((4, count), device=self.device)
        walk = (route == WALK) | (route == TO_DRIVE) | ((route == REPEAT) & (draws[0] < 0.5))
        self.mode.reset(ids, walk)
        self.distance_along_command[ids] = 0
        # In the first transition phase use only common speeds, with no y.
        mixed = (route >= TO_WALK) & (self.next_scenario[ids] != HOLD_ONLY)
        repeated = (route == REPEAT) & complex_cases
        self.switches_left[ids] = mixed.long() * (1 + repeated.long())
        self.switch_in[ids] = 1.0 + draws[1] * 2.0
        self.shared_speed[ids] = mixed & ((draws[2] < 0.5) | (not complex_cases))
        # Include a change requested at rest and a stop interrupting an ongoing
        # hand-off. Never shorten a prepared stop or replace a scripted push.
        one_stop = mixed & ~repeated & complex_cases & (self.next_scenario[ids] == DRIVE_STOP)
        self.switch_at_rest[ids] = one_stop & (draws[3] < 0.25)
        self.stop_during_switch[ids] = one_stop & (draws[3] >= 0.25) & (draws[3] < 0.50)
        extras = super().reset(ids)
        self._reset_profile(ids)
        # The reset observation precedes compute() on the first physical episode.
        self.mode.previous[ids] = self.command[ids]
        return extras

    def _resample_command(self, env_ids):
        ids = indices(self._env, env_ids)
        if not len(ids):
            return
        count, scenario = self.command_counter[ids], self.scenario[ids]
        stop = ((count == 0) & (scenario >= INITIAL_STOP)) | ((count == 1) & (scenario == DRIVE_STOP))
        stop |= scenario == HOLD_ONLY
        previous = self.command[ids]
        vx, vy, yaw = previous.unbind(1)
        turn = 4 + (yaw < 0).long() + 2 * (previous[:, :2].norm(dim=1) >= 0.05).long()
        straight = torch.where(vx.abs() >= 0.05, 2 + (vx < 0).long(), 8 + (vy < 0).long())
        origin = torch.where(yaw.abs() >= 0.10, turn, straight)
        self.stop_origin_kind[ids] = torch.where(
            stop & (count == 1) & ~stopped(previous), origin, self.stop_origin_kind[ids]
        )
        walk, paired = self.walk_target[ids], self.shared_speed[ids]
        cdf = torch.where((walk & ~paired)[:, None], self.walk_cdf, self.drive_cdf)
        draw = torch.rand(len(ids), device=self.device) * cdf[:, -1]
        kind = torch.searchsorted(cdf, draw[:, None], right=True).squeeze(1).clamp_max(3)
        # Drive cannot carry a pure lateral request. Reserve those commands
        # for Walk-only motion and switches explicitly requested while stopped.
        to_drive = walk & (self.switches_left[ids] > 0) & ~self.switch_at_rest[ids]
        kind = torch.where(to_drive & (kind == 1), 3, kind)
        bounds = torch.where((walk | paired)[:, None], self.mode.walk, self.mode.drive)
        lower = bounds.new_tensor((0.05, 0.05, 0.10))
        uniform = torch.rand_like(bounds) * 2.0 - 1.0
        axes = torch.copysign(lower + (bounds - lower) * uniform.abs(), uniform)
        axes = axes * self.axis_masks[kind] * (bounds > 0)
        axes[:, 1].masked_fill_(paired, 0)
        command = torch.where((walk | paired)[:, None], self.feasible_command(axes), axes)
        self.requested[ids] = torch.where(stop[:, None], 0.0, command)
        duration = self.time_left.new_empty(len(ids)).uniform_(*self.cfg.stop_resampling_time_range)
        self.time_left[ids] = torch.where(stop, duration, self.time_left[ids])
        self.time_left[ids] = torch.where(
            scenario == HOLD_ONLY, self._env.cfg.episode_length_s + 1, self.time_left[ids]
        )

    def _surface_stop(self, target_reached):
        # CommandManager resamples immediately after diagnostics. For scheduled
        # interruptions, start the hand-off now and let its short timer expire.
        due = target_reached & self.stop_during_switch & (self.switches_left > 0)
        self.switch_in.masked_fill_(due, 0.0)
        self.time_left.masked_fill_(due, 0.14 + self._env.step_dt)
        super()._surface_stop(target_reached & ~self.stop_during_switch)

    def _update_command(self):
        parked = stopped(self.requested)
        # Use time in motion, not elapsed episode time, for moving switches.
        moving = ~parked & ~self.stop & ~self.preparing
        self.switch_in.sub_(moving * self._env.step_dt)
        at_rest = self.switch_at_rest & parked & (self.full_hold.active | (self.diagnostics.stop_age >= 3.0))
        due = (self.switches_left > 0) & (at_rest | (moving & (self.switch_in <= 0) & ~self.switch_at_rest))
        self.walk_target.logical_xor_(due)
        self.switches_left.sub_(due.long())
        self.switch_in.masked_fill_(due, 3.0)
        interrupt = due & self.stop_during_switch & (self.command_counter == 1)
        self.time_left.copy_(torch.where(interrupt, self.time_left.clamp_max(0.14), self.time_left))
        super()._update_command()
        if self.coverage.enabled:
            self.mode_stats.boundary(self)

    def _sample_diagnostics(self, snapshot, valid):
        super()._sample_diagnostics(snapshot, valid)
        direction = torch.nn.functional.normalize(self.command[:, :2], dim=1)
        progress = (snapshot["velocity"][:, :2] * direction).sum(1)
        self.distance_along_command.add_(torch.where(valid, progress * self._env.step_dt, 0))
        if self.coverage.enabled:
            self.mode_stats.sample(self, snapshot, valid)
