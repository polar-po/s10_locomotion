"""Command sampling and sensor-only control for the independent baseline Tasks.

No estimator, mastery sampler, or privileged measurement participates in mode
selection. Privileged quantities below are confined to metrics/curriculum.
"""

import torch

from isaaclab.managers import ActionTerm, CommandTerm

from s10_locomotion.sensor_measurements import boundary_snapshot, sample_snapshot, terrain_labels
from s10_locomotion.sensor_metrics import SensorMetrics
from s10_locomotion.wheel_control import CommandGait, HoldingWheelHandover, make_wheel_reference_controller

from .commands import effective_stop_command, indices, stopped
from .gait_scheduler import smooth_reference, stance_rate
from .signals import roll_pitch


def tensor(value):
    return value.torch if hasattr(value, "torch") else value


class SensorControlCommand(CommandTerm):
    stop_training = False

    @staticmethod
    def _first_entry_rule(env_cfg):
        return "window" if getattr(env_cfg, "walk_entry_window", False) else "original"

    def __init__(self, cfg, env):
        env.cfg.validate_control_contract()
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.leg_ids = self.robot.find_joints(env.cfg.leg_joint_names, preserve_order=True)[0]
        self.wheel_joint_ids = self.robot.find_joints(env.cfg.wheel_joint_names, preserve_order=True)[0]
        self.wheel_ids = self.robot.find_bodies(
            [f"{leg}_wheel" for leg in ("fl", "fr", "hl", "hr")], preserve_order=True
        )[0]
        self.contact_ids = env.scene["contact_forces"].find_bodies(
            [f"{leg}_wheel" for leg in ("fl", "fr", "hl", "hr")], preserve_order=True
        )[0]
        q = tensor(self.robot.data.joint_pos)[:, self.wheel_joint_ids]
        self.controller = make_wheel_reference_controller(
            q,
            env.cfg.sim.dt,
            cfg.reference_delay_s,
            cfg.stop_profile,
            cfg.transition_rule,
            first_entry=self._first_entry_rule(env.cfg),
        )
        self.gait = CommandGait(
            q,
            cfg.gait_scheduler,
            cfg.nominal_xy,
            cfg.frequency_filter_s,
            cfg.gait_transition_time,
            cfg.confirmed_rest_time,
        )
        self.rate_history = {}
        self.requested = q.new_zeros((env.num_envs, 3))
        self.vel_command_b = self.requested.clone()
        self.stop = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.commanded_distance = q.new_zeros(env.num_envs)
        self.start_position = tensor(self.robot.data.root_pos_w)[:, :2].clone()
        self._settle_age = q.new_zeros(env.num_envs)
        self.metric_samples = q.new_zeros(env.num_envs)
        self.metrics = {
            key: q.new_zeros(env.num_envs)
            for key in (
                "error_vel_xy",
                "error_vel_yaw",
                "holding_fraction",
                "recovery_fraction",
                "front_width_m",
                "rear_width_m",
                "hip_torque_abs_nm",
                "scheduler_feasible",
            )
        }
        terrain_names, self._diagnostic_terrain_columns = terrain_labels(env)
        turn_bounds = None
        if getattr(env.cfg, "stage1_revision", None) in (20, 21, 22, 23, 24, 25, 26, 27, 28):
            bounds = env.cfg.rewards.turn_geometry.params
            turn_bounds = (bounds["min_span_m"], bounds["max_skew_m"])
        self.diagnostics = SensorMetrics(
            q,
            terrain_names,
            posture_detail=getattr(env.cfg, "posture_diagnostics", False),
            stop_training=self.stop_training,
            turn_bounds=turn_bounds,
            walking=cfg.walking,
        )

        if getattr(env.cfg, "stage1_revision", None) in (21, 22, 23, 24, 25, 26, 27, 28):
            from .full_holding import FullHolding, LoadAwareFullHolding

            latch = LoadAwareFullHolding if env.cfg.stage1_revision in (23, 24, 25, 26, 27, 28) else FullHolding
            if getattr(env.cfg, "stage2_revision", None) == 3:
                from ..stage2.stable_holding import StableHolding

                latch = StableHolding
            self.full_hold = latch(q, env.step_dt, env.cfg.full_hold)
            self.diagnostics.full_detail = True
            self.diagnostics.revision = env.cfg.stage1_revision
            self.full_hold.smooth_enabled = env.cfg.stage1_revision in (22, 23, 24, 25, 26, 27, 28)

    @property
    def command(self):
        return self.vel_command_b

    @property
    def phase(self):
        return self.gait.phase

    @property
    def gait_amplitude(self):
        return self.gait.amplitude

    @property
    def gait_frequency(self):
        return self.gait.frequency

    @property
    def gait_duty(self):
        return self.gait.duty

    def dynamic_gait_reference(self):
        return smooth_reference(self.phase, self.gait_amplitude, self.gait_duty, self.cfg.foot_clearance)

    def feasible_command(self, command):
        if not self.cfg.walking:
            return command
        # Homogeneous stance-rate bound. Scale the combined command together;
        # keep all direction ratios and never exceed f_max or minimum swing time.
        p = self.cfg.gait_scheduler
        duty = torch.linspace(*p["duty_range"], p["duty_candidates"], device=command.device)
        maximum = (
            torch.minimum(duty.new_tensor(p["frequency_range"][1]), (1 - duty) / p["minimum_swing_s"]) / duty
        ).amax()
        rate = stance_rate(command, self.gait.nominal, p["half_travel_m"])
        # Leave a floating-point margin at the exact feasibility boundary.
        return command * ((maximum * (1 - 1e-6)) / rate.clamp_min(1e-9)).clamp_max(1)[:, None]

    def set_command(self, value):
        value = self.requested.new_tensor(value).expand_as(self.requested)
        bounds = self.requested.new_tensor(
            [
                self.cfg.ranges.lin_vel_x,
                self.cfg.ranges.lin_vel_y,
                self.cfg.ranges.ang_vel_z,
            ]
        )
        self.requested.copy_(self.feasible_command(value.clamp(bounds[:, 0], bounds[:, 1])))

    def _resample_command(self, env_ids):
        ids = indices(self._env, env_ids)
        if not len(ids):
            return
        ranges = (self.cfg.ranges.lin_vel_x, self.cfg.ranges.lin_vel_y, self.cfg.ranges.ang_vel_z)
        for axis, bounds in enumerate(ranges):
            self.requested[ids, axis] = torch.empty(len(ids), device=self.device).uniform_(*bounds)
        # Fixed allocation: stop, longitudinal, lateral, yaw, combined.
        allocation = self.requested.new_tensor(self.cfg.command_allocation).cumsum(0)
        category = torch.searchsorted(allocation, torch.rand(len(ids), device=self.device))
        mask = self.requested.new_tensor(((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)))
        self.requested[ids] *= mask[category]
        self.requested[ids] = self.feasible_command(self.requested[ids])

    def _update_command(self):
        self.vel_command_b.copy_(effective_stop_command(self.requested))
        self.stop.copy_(stopped(self.vel_command_b))
        self._advance_sensor_control()

    def _update_gait(self, dt):
        if self.cfg.walking:
            self.gait.update(self.command, self.stop, dt)

    def _advance_sensor_control(self):
        dt = self._env.step_dt
        self._update_gait(dt)
        data = self.robot.data
        previous_state = self.controller.state.clone()
        previous_exit_age = self.controller.exit_age
        gyro = tensor(data.root_ang_vel_b)
        angles = roll_pitch(data)
        leg_velocity = tensor(data.joint_vel)[:, self.leg_ids]
        leg_position = tensor(data.joint_pos)[:, self.leg_ids]
        wheels = tensor(data.joint_pos)[:, self.wheel_joint_ids]
        guard_scale = getattr(self, "guard_noise_scale", 0.0)
        if guard_scale:
            # Evaluation-only stress, independent of the actor noise stream.
            # Keep actual PD feedback and the capture reference unchanged.
            if not hasattr(self, "_guard_rng"):
                self._guard_rng = torch.Generator(device=gyro.device).manual_seed(self._env.cfg.seed + 29)

            def noisy(x, amplitude):
                return x + torch.empty_like(x).uniform_(-amplitude, amplitude, generator=self._guard_rng) * guard_scale

            gyro = noisy(gyro, 0.2)
            angles = noisy(angles, 0.05)
            leg_position = noisy(leg_position, 0.01)
            leg_velocity = noisy(leg_velocity, 1.5)
            wheels = noisy(wheels, 0.01)
        exit_flags = self.controller.recovery_guard_flags(
            tensor(data.joint_pos)[:, self.wheel_joint_ids],
            tensor(data.joint_vel)[:, self.wheel_joint_ids],
            gyro,
        )
        # Diagnose the exact active dwell guards before update() clears their ages.
        causes = torch.cat(
            (
                exit_flags & (previous_exit_age + dt + 1e-7 >= gyro.new_tensor(self.cfg.stop_profile["exit_dwell_s"])),
                (angles.abs().amax(1) > self.cfg.stop_profile["exit_tilt"])[:, None],
            ),
            1,
        )
        self._update_controller(
            stop=self.stop,
            gait_settled=self.gait_amplitude <= 0,
            q=tensor(data.joint_pos)[:, self.wheel_joint_ids],
            wheel_velocity=tensor(data.joint_vel)[:, self.wheel_joint_ids],
            leg_velocity=leg_velocity,
            gyro=gyro,
            roll_pitch=angles,
            dt=dt,
        )
        if hasattr(self, "full_hold"):
            h = self.full_hold
            if h.leg_action is not None:
                h.advance(
                    previous_state == self.controller.HOLDING,
                    self.controller.holding,
                    leg_position,
                    h.leg_action.applied_target,
                    gyro=gyro,
                    leg_velocity=leg_velocity,
                    roll_pitch=angles,
                    wheels=wheels,
                )
        settled = self.stop & (self.gait_amplitude <= 0)
        self._settle_age = torch.where(settled, self._settle_age + dt, 0.0)
        self._record_transition(previous_state, causes)

    def _update_controller(self, **inputs):
        self.controller.update(**inputs)

    def _record_transition(self, previous_state, causes):
        self.diagnostics.transition(boundary_snapshot(self), previous_state, causes)

    def _metrics_valid(self):
        return self._env.episode_length_buf > 0

    def _update_metrics(self):
        data = self.robot.data
        # All velocity errors use body-frame XYZ, matching the vanilla rewards.
        error = tensor(data.root_lin_vel_b)[:, :2] - self.command[:, :2]
        wheels = tensor(data.body_pos_w)[:, self.wheel_ids]
        from isaaclab.utils.math import quat_apply_inverse

        relative = wheels - tensor(data.root_pos_w)[:, None, :]
        quat = tensor(data.root_quat_w)[:, None, :].expand(-1, 4, -1)
        local = quat_apply_inverse(quat.reshape(-1, 4), relative.reshape(-1, 3)).reshape(-1, 4, 3)
        values = {
            "error_vel_xy": error.norm(dim=1),
            "error_vel_yaw": (tensor(data.root_ang_vel_b)[:, 2] - self.command[:, 2]).abs(),
            "holding_fraction": self.controller.holding.float(),
            "recovery_fraction": (self.controller.state == self.controller.RECOVERY).float(),
            "front_width_m": (local[:, 0, 1] - local[:, 1, 1]).abs(),
            "rear_width_m": (local[:, 2, 1] - local[:, 3, 1]).abs(),
            "hip_torque_abs_nm": tensor(data.applied_torque)[:, self.leg_ids[::3]].abs().mean(1),
            "scheduler_feasible": self.gait.feasible.float(),
        }
        valid = self._metrics_valid()
        self.metric_samples += valid
        for key, value in values.items():
            self.metrics[key][valid] += (value[valid] - self.metrics[key][valid]) / self.metric_samples[valid]
        self._sample_diagnostics(sample_snapshot(self, local), valid)

    def _sample_diagnostics(self, snapshot, valid):
        self.diagnostics.sample(snapshot, valid, self._env.step_dt)

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        manager = self._env.termination_manager
        diagnostic_extras = self.diagnostics.reset(
            ids,
            tensor(manager.terminated),
            tensor(manager.time_outs) if hasattr(manager, "time_outs") else None,
            real_episode=self._env.episode_length_buf > 0,
        )
        extras = super().reset(ids)
        extras.update(diagnostic_extras)
        self.controller.reset(ids, tensor(self.robot.data.joint_pos)[ids][:, self.wheel_joint_ids])
        self.gait.reset(ids)
        for _, previous, _ in self.rate_history.values():
            previous[ids] = False
        if hasattr(self, "full_hold"):
            self.full_hold.reset(ids)
        self.commanded_distance[ids] = 0
        self.start_position[ids] = tensor(self.robot.data.root_pos_w)[ids, :2]
        self._settle_age[ids] = 0
        self.metric_samples[ids] = 0
        self.vel_command_b[ids] = effective_stop_command(self.requested[ids])
        self.stop[ids] = stopped(self.vel_command_b[ids])
        return extras


class StopSequenceCommand(SensorControlCommand):
    """Give each full Drive episode a deliberate stop and a restart."""

    def _sample_active_axis(self, size, bounds, deadband):
        low, high = bounds
        negative_width = max(0.0, min(high, -deadband) - low)
        positive_start = max(low, deadband)
        positive_width = max(0.0, high - positive_start)
        draw = torch.rand(size, device=self.device) * (negative_width + positive_width)
        return torch.where(draw < negative_width, low + draw, positive_start + draw - negative_width)

    def _resample_command(self, env_ids):
        ids = indices(self._env, env_ids)
        count = self.command_counter[ids]
        size = len(ids)
        initial_stop, longitudinal, _, yaw, combined = self.cfg.command_allocation
        stop = ((count == 0) & (torch.rand(size, device=self.device) < initial_stop)) | (
            (count == 1) & ~stopped(self.requested[ids])
        )
        # The first two phases cover both motion and stop; all later phases move.
        allocation = self.requested.new_tensor((longitudinal, yaw, combined)).cumsum(0)
        category = torch.searchsorted(allocation, torch.rand(size, device=self.device) * allocation[-1], right=True)
        vx = self._sample_active_axis(size, self.cfg.ranges.lin_vel_x, 0.05)
        wz = self._sample_active_axis(size, self.cfg.ranges.ang_vel_z, 0.10)
        self.requested[ids, 0] = torch.where(~stop & (category != 1), vx, 0.0)
        self.requested[ids, 1] = 0.0
        self.requested[ids, 2] = torch.where(~stop & (category != 0), wz, 0.0)
        duration = self.requested.new_empty(size).uniform_(*self.cfg.stop_resampling_time_range)
        self.time_left[ids] = torch.where(stop, duration, self.time_left[ids])


class RelativeWheelAction(ActionTerm):
    """Four wheel actions, with one reference snapshot per policy interval.

    A=velocity/velocity, B=velocity/position-hold, C=relative-position/position-hold.
    There is no absolute encoder-position clip and no velocity feedforward in C.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.joint_ids, _ = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        self._raw_actions = torch.zeros((env.num_envs, 4), device=env.device)
        self._processed_actions = self._raw_actions.clone()
        self.reference_used = self._raw_actions.clone()
        self.target_jump = self._raw_actions.clone()
        self._previous = self._raw_actions.clone()
        self._valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.position_mapping = torch.ones_like(self._valid)
        self._previous_mapping = self.position_mapping.clone()
        self.torque_target_jump = self._raw_actions.clone()

    @property
    def action_dim(self):
        return 4

    @property
    def raw_actions(self):
        return self._raw_actions

    @property
    def processed_actions(self):
        return self._processed_actions

    def process_actions(self, actions):
        term = self._env.command_manager.get_term("base_velocity")
        # Count the command before physics so the final interval is included
        # when the terrain curriculum runs BEFORE command-manager reset.
        term.commanded_distance += term.command[:, :2].norm(dim=1) * self._env.step_dt
        self._raw_actions.copy_(actions)
        self.reference_used.copy_(action_reference(term))
        variant = self.cfg.controller_variant
        self.position_mapping.copy_(
            torch.ones_like(self._valid)
            if variant == "C"
            else term.controller.holding
            if variant == "B"
            else torch.zeros_like(self._valid)
        )
        self._processed_actions.copy_(
            torch.where(
                self.position_mapping[:, None],
                self.reference_used + self.cfg.position_scale * actions,
                self.cfg.velocity_scale * actions,
            )
        )
        # Mixed position/velocity transitions must not be subtracted as radians.
        same = self._valid & (self.position_mapping == self._previous_mapping)
        self.target_jump.copy_(torch.where(same[:, None], self._processed_actions - self._previous, 0.0))
        q = tensor(self._asset.data.joint_pos)[:, self.joint_ids]
        qd = tensor(self._asset.data.joint_vel)[:, self.joint_ids]
        actuator = self._asset.actuators["wheel"]
        new_torque = torch.where(
            self.position_mapping[:, None],
            actuator.stiffness * (self._processed_actions - q) - actuator.random_damping * qd,
            actuator.random_damping * (self._processed_actions - qd),
        )
        old_torque = torch.where(
            self._previous_mapping[:, None],
            actuator.stiffness * (self._previous - q) - actuator.random_damping * qd,
            actuator.random_damping * (self._previous - qd),
        )
        self.torque_target_jump.copy_(torch.where(self._valid[:, None], new_torque - old_torque, 0.0))
        self._previous.copy_(self._processed_actions)
        self._previous_mapping.copy_(self.position_mapping)
        self._valid.fill_(True)

    def apply_actions(self):
        if getattr(self._env, "_physics_handles_decimation", False):
            raise RuntimeError("The wheel reference requires an external actuator update every physics step.")
        term = self._env.command_manager.get_term("base_velocity")
        q = tensor(self._asset.data.joint_pos)[:, self.joint_ids]
        term.controller.sample_before_physics(q)
        # Per-environment stiffness selects the velocity comparison without a
        # second actuator. Gains are identical in moving/holding for primary C.
        actuator = self._asset.actuators["wheel"]
        actuator.random_stiffness.copy_(torch.where(self.position_mapping[:, None], actuator.stiffness, 0.0))
        self._asset.set_joint_position_target(
            self._position_target(term.controller, q, actuator.stiffness), joint_ids=self.joint_ids
        )
        self._asset.set_joint_velocity_target(
            torch.where(self.position_mapping[:, None], 0.0, self._processed_actions), joint_ids=self.joint_ids
        )

    def _position_target(self, controller, q, kp):
        return torch.where(self.position_mapping[:, None], self._processed_actions, q)

    def reset(self, env_ids=None):
        ids = indices(self._env, env_ids)
        self._raw_actions[ids] = 0
        self._processed_actions[ids] = 0
        self.reference_used[ids] = 0
        self.target_jump[ids] = 0
        self.torque_target_jump[ids] = 0
        self._previous[ids] = 0
        self._valid[ids] = False


def wheel_action_slice(manager):
    index = manager.active_terms.index("wheel")
    dims = manager.action_term_dim
    offset = sum(dims[:index])
    return slice(offset, offset + dims[index])


def applied_last_action(env):
    """Use the residual that the wheel term actually accepted in the last interval."""
    manager = env.action_manager
    result = manager.action.clone()
    result[:, wheel_action_slice(manager)] = manager.get_term("wheel").raw_actions
    if getattr(env.cfg, "stage1_revision", None) in (21, 22, 23, 24, 25, 26, 27, 28):
        result[:, :12] = manager.get_term("joint_pos").raw_actions
    return result


class HoldingWheelAction(RelativeWheelAction):
    """Wheel PD in Holding and the original Actor wheel action in other states."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Latch at action processing, before the command advances to its next state.
        self.held = torch.zeros_like(self._valid)
        self.previously_held = torch.zeros_like(self._valid)
        self.holding_handover = HoldingWheelHandover(
            self._processed_actions,
            env.cfg.sim.dt,
            cfg.holding_blend_s,
            quintic=getattr(env.cfg, "stage1_revision", 0) in (23, 24, 25, 26, 27, 28),
        )

    @property
    def applied_position_target(self):
        return self.holding_handover.target

    def process_actions(self, actions):
        term = self._env.command_manager.get_term("base_velocity")
        self.previously_held.copy_(self.held)
        self.held.copy_(term.controller.holding)
        super().process_actions(actions.masked_fill(self.held[:, None], 0.0))

    def _position_target(self, controller, q, kp):
        return self.holding_handover.update(controller, q, self._processed_actions, kp)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = indices(self._env, env_ids)
        self.held[ids] = False
        self.previously_held[ids] = False
        self.holding_handover.reset(ids)


def wheel_mapping(env):
    term = env.command_manager.get_term("base_velocity")
    return term.controller.mapping_observation(term.cfg.controller_variant != "A")


def wheel_reference_error(env):
    term = env.command_manager.get_term("base_velocity")
    q = tensor(term.robot.data.joint_pos)[:, term.wheel_joint_ids]
    # A has no frozen reference. Its unused reference channels retain delayed q.
    return action_reference(term) - q


def action_reference(term):
    return term.controller.history[:, 0] if term.cfg.controller_variant == "A" else term.controller.reference


def distance_terrain_levels(env, env_ids):
    """Original distance progression, excluding episodes without linear exposure.

    Integrating commands gives a meaningful expected distance in episodes with
    transitions. Resets during stop/pure yaw do not change terrain level.
    No reward threshold, gait mastery, LP, or DR coupling.
    """
    ids = indices(env, env_ids)
    term = env.command_manager.get_term("base_velocity")
    terrain = env.scene.terrain
    position = tensor(term.robot.data.root_pos_w)[ids, :2]
    distance = (position - term.start_position[ids]).norm(dim=1)
    eligible = (term.commanded_distance[ids] > 0.05) & (term.command[ids, :2].norm(dim=1) >= 0.05)
    up = eligible & (distance > terrain.cfg.terrain_generator.size[0] / 2)
    down = eligible & ~up & (distance < term.commanded_distance[ids] * 0.5)
    terrain.update_env_origins(ids, up, down)
    return terrain.terrain_levels.float().mean()
