"""Evaluation-only leg and wheel interventions for the original Actor."""

import math

import torch

from s10_locomotion.wheel_control import HoldingWheelHandover

HOLDING_BLEND_CONTROLLERS = ("holding_blend_pd", "holding_blend_xy_pd", "holding_blend_recovery_pd")
STOP_CONTROLLERS = ("baseline", "holding_pd", *HOLDING_BLEND_CONTROLLERS, "fixed_pd", "soft_pd", "soft_reanchor_pd")
LEG_CONTROLLERS = ("actor", "nominal_pd")
BLEND_S = 0.15
RECOVERY_KP_SCALE = 0.25
RECOVERY_GYRO_XY = 0.5


class NominalStopLegs:
    """Blend the leg position residual to zero only during a stop command."""

    def __init__(self, env, leg, command):
        if not leg.cfg.use_default_offset:
            raise ValueError("The nominal leg comparison requires default-offset position actions.")
        self.command = command
        self.process_original = leg.process_actions
        self.reset_original = leg.reset
        self.actor_weight = command.controller.reference.new_zeros((env.num_envs, 1))
        self.delta = env.step_dt / BLEND_S
        leg.process_actions = self.process_actions
        leg.reset = self.reset

    def process_actions(self, actions):
        target = (~self.command.stop[:, None]).to(self.actor_weight.dtype)
        self.actor_weight += (target - self.actor_weight).clamp(-self.delta, self.delta)
        self.process_original(actions * self.actor_weight)

    def reset(self, env_ids=None):
        self.reset_original(env_ids)
        self.actor_weight[slice(None) if env_ids is None else env_ids] = 0


class EvaluationWheelBrake:
    """Leave the action manager and checkpoint intact, change the applied wheel target."""

    def __init__(
        self, name, env, wheel, command, *, recovery_kp=RECOVERY_KP_SCALE, gyro_xy=RECOVERY_GYRO_XY, tilt_deg=0.0
    ):
        from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import tensor
        from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import roll_pitch

        self.wheel, self.controller = wheel, command.controller
        self.tensor = tensor
        self.process_original = wheel.process_actions
        self.holding_only = name == "holding_pd" or name in HOLDING_BLEND_CONTROLLERS
        self.blends = name != "holding_pd"
        self.blend_recovery = name == "holding_blend_recovery_pd"
        wheel.process_actions = self.process_actions
        if not self.blends:
            return
        if getattr(env, "_physics_handles_decimation", False):
            raise RuntimeError("The wheel brake needs an external actuator update every physics step.")

        self.dt = env.cfg.sim.dt
        self.reference = wheel.reference_used.clone()
        self.kp_scale = self.reference.new_zeros(len(self.reference))
        self.reset_original = wheel.reset
        wheel.apply_actions = self.apply_actions
        wheel.reset = self.reset
        if self.holding_only:
            self.handover = HoldingWheelHandover(self.reference, self.dt, BLEND_S)
            self.target = self.handover.target
            self.previous_state = self.handover.previous_state
            self.age = self.handover.age
            self.spring = self.handover.spring
            if name == "holding_blend_xy_pd":
                self.guards_original = self.controller.recovery_guard_flags
                self.controller.recovery_guard_flags = self.recovery_guard_flags
            return

        self.target = wheel.processed_actions.clone()
        self.previous_state = self.controller.state.clone()
        self.age = self.target.new_zeros(len(self.previous_state))
        self.spring = torch.zeros_like(self.target)
        self.spring_at_transition = torch.zeros_like(self.target)
        self.reanchor = name == "soft_reanchor_pd"
        self.recovery_kp = 1.0 if name == "fixed_pd" else recovery_kp
        self.gyro_xy = gyro_xy
        self.tilt_rad = math.radians(tilt_deg)
        self.roll_pitch = roll_pitch
        self.body = command.robot.data
        self.last_tilt = roll_pitch(self.body).clone()
        self.settled_tilt = self.last_tilt.clone()
        self.anchor = self.controller.hold.clone()
        state = self.controller.state
        self.anchored = (state == self.controller.HOLDING) | (state == self.controller.RECOVERY)
        self.update_original = self.controller.update
        self.guards_original = self.controller.recovery_guard_flags
        self.controller.update = self.update_reference
        self.controller.recovery_guard_flags = self.recovery_guard_flags

    def process_actions(self, actions):
        state = self.controller.state
        brake = self.controller.holding if self.holding_only else state != self.controller.MOVING
        self.process_original(actions.masked_fill(brake[:, None], 0.0))

    def recovery_guard_flags(self, q, wheel_velocity, gyro):
        flags = self.guards_original(q, wheel_velocity, gyro)
        if self.holding_only:
            flags[:, 0] = gyro[:, :2].norm(dim=1) > self.controller.profile["exit_gyro"]
            return flags

        flags[:, 0] = gyro[:, :2].norm(dim=1) > self.gyro_xy
        if self.tilt_rad > 0:
            tilt = self.roll_pitch(self.body)
            deviation = tilt - self.settled_tilt
            increasing = (deviation * (tilt - self.last_tilt)).sum(1) > 0
            flags[:, 0] &= (deviation.abs().amax(1) > self.tilt_rad) & increasing
        flags[:, 1:] = False
        return flags

    def update_reference(self, stop, gait_settled, q, wheel_velocity, leg_velocity, gyro, roll_pitch, dt):
        c = self.controller
        recovering = c.state == c.RECOVERY
        self.update_original(stop, gait_settled, q, wheel_velocity, leg_velocity, gyro, roll_pitch, dt)
        stable = c.holding & (~self.anchored | recovering)
        self.settled_tilt[stable] = roll_pitch[stable]
        self.last_tilt.copy_(roll_pitch)
        capture = c.holding & (~self.anchored | (recovering & self.reanchor))
        self.anchor[capture] = q[capture]
        self.anchored |= capture
        self.anchored &= stop
        c.hold[self.anchored] = self.anchor[self.anchored]
        # Keep the Actor's reference error and diagnostics in the same frame
        # as the intervention, including when the old anchor survives Recovery.
        c.reference[stop] = torch.where(self.anchored[:, None], self.anchor, q)[stop]

    def reset(self, env_ids=None):
        self.reset_original(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.kp_scale[ids] = 0
        self.reference[ids] = 0
        if self.holding_only:
            self.handover.reset(ids)
            return

        self.previous_state[ids] = -1
        self.age[ids] = 0.0
        self.spring[ids] = 0
        self.spring_at_transition[ids] = 0
        self.target[ids] = 0
        self.anchored[ids] = False
        self.last_tilt[ids] = 0
        self.settled_tilt[ids] = 0

    def apply_actions(self):
        wheel, c = self.wheel, self.controller
        robot, ids = wheel._asset, wheel.joint_ids
        actuator = robot.actuators["wheel"]
        q = self.tensor(robot.data.joint_pos)[:, ids]
        c.sample_before_physics(q)

        state = c.state
        kp = actuator.stiffness
        if self.holding_only:
            self.kp_scale.fill_(1.0)
            self.reference.copy_(wheel.reference_used)
            self.handover.update(c, q, wheel.processed_actions, kp, blend_recovery=self.blend_recovery)
        else:
            moving = state == c.MOVING
            self.kp_scale.copy_(torch.where(state == c.RECOVERY, self.recovery_kp, (moving | c.holding).float()))
            self.reference.copy_(
                torch.where(moving[:, None], wheel.reference_used, torch.where(self.anchored[:, None], self.anchor, q))
            )
            goal = torch.where(moving[:, None], wheel.processed_actions, self.reference)
            entering = state != self.previous_state
            spring_goal = kp * self.kp_scale[:, None] * (goal - q)
            self.spring_at_transition[entering] = self.spring[entering]
            self.age.copy_(torch.where(entering, 0.0, (self.age + self.dt).clamp_max(BLEND_S)))
            blend = self.age[:, None] / BLEND_S
            self.spring.copy_(torch.lerp(self.spring_at_transition, spring_goal, blend))
            self.target.copy_(torch.where(moving[:, None] & (blend >= 1), goal, q + self.spring / kp))
            self.previous_state.copy_(state)
        # The actuator computes -Kd*qd every physics step.
        actuator.random_stiffness.copy_(kp)
        robot.set_joint_position_target(self.target, joint_ids=ids)
        robot.set_joint_velocity_target(torch.zeros_like(q), joint_ids=ids)
