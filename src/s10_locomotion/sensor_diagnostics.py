"""Sensor-controller telemetry. Body truth is diagnostic only, never an actor input."""

import csv
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch

from s10_locomotion.sensor_measurements import sample_snapshot
from s10_locomotion.tasks.locomotion.config.s10.stage1.sensor_control import action_reference, tensor
from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import roll_pitch


def control_snapshot(env):
    term = env.command_manager.get_term("base_velocity")
    d = term.robot.data
    q = tensor(d.joint_pos)[:, term.wheel_joint_ids]
    wheels = tensor(d.body_pos_w)[:, term.wheel_ids]
    relative = wheels - tensor(d.root_pos_w)[:, None, :]
    from isaaclab.utils.math import quat_apply_inverse

    quat = tensor(d.root_quat_w)[:, None, :].expand(-1, 4, -1)
    local = quat_apply_inverse(quat.reshape(-1, 4), relative.reshape(-1, 3)).reshape(-1, 4, 3)
    snapshot = {
        "command_body": term.command.clone(),
        "requested": term.requested.clone(),
        "velocity_body": torch.cat((tensor(d.root_lin_vel_b)[:, :2], tensor(d.root_ang_vel_b)[:, 2:3]), 1).clone(),
        "root_position": tensor(d.root_pos_w).clone(),
        "roll_pitch": roll_pitch(d).clone(),
        "wheel_q": q.clone(),
        "wheel_qd": tensor(d.joint_vel)[:, term.wheel_joint_ids].clone(),
        "wheel_reference": action_reference(term).clone(),
        "mode": term.controller.state[:, None].clone(),
        "leg_error": (tensor(d.joint_pos)[:, term.leg_ids] - tensor(d.default_joint_pos)[:, term.leg_ids]).clone(),
        "hip_torque": tensor(d.applied_torque)[:, term.leg_ids[::3]].clone(),
        "width": torch.stack((local[:, 0, 1] - local[:, 1, 1], local[:, 2, 1] - local[:, 3, 1]), 1),
        "gait": torch.stack((term.phase, term.gait_amplitude, term.gait_frequency, term.gait_duty), 1),
    }
    if hasattr(term, "walk_target"):
        snapshot.update(
            walk_target=term.walk_target.clone(),
            walk_requested=term.walk_requested.clone(),
            transition_active=term.transition_active.clone(),
        )
    if hasattr(term, "v3_command_filter"):
        # A small ramp sample can be a real movement request below the stop deadband.
        snapshot["trial_stop"] = term.stop.clone()
    # Prefix additions to preserve existing trace fields and before/after timing.
    snapshot.update({f"diagnostic_{key}": value.clone() for key, value in sample_snapshot(term, local).items()})
    snapshot["diagnostic_recovery_causes"] = term.diagnostics.last_causes.clone()
    return snapshot


class SensorControlTelemetry:
    def __init__(self, env, output=None):
        if env.num_envs != 1:
            raise ValueError("Keyboard telemetry requires one environment.")
        self.env = env
        self.stable_holding = getattr(getattr(env, "cfg", None), "stage2_revision", None) == 3
        self.output = Path(output).expanduser().resolve() if output is not None else None
        self._file = None
        if self.output is not None:
            self.output.mkdir(parents=True, exist_ok=False)
            self._file = (self.output / "trace.csv").open("x", newline="")
            (self.output / "schema.json").write_text(
                json.dumps(
                    {
                        "schema": "s10_sensor_control_1",
                        "coordinate_frame": "body",
                        "command_velocity_axes": ["vx_body_mps", "vy_body_mps", "yaw_body_radps"],
                        "velocity_estimator": False,
                        "modes": {"0": "Moving", "1": "Deceleration", "2": "Holding", "3": "Recovery"},
                        **(
                            {"diagnostic_full_holding_0": "Stable Holding (wheel PD, legs controlled by actor)"}
                            if self.stable_holding
                            else {}
                        ),
                        "wheel_reference_units": "rad, unwrapped encoder",
                        "target_units": "rad for position_mapping=1; rad/s otherwise",
                        "torque_target_jump": (
                            "unclipped requested torque change at the same q/qd; not applied torque jump"
                        ),
                        "timing": (
                            "unprefixed fields before action; after fields final physics substep; reset rows after=NaN"
                        ),
                        "diagnostic_fields": (
                            "diagnostic_* are passive pre-action measurements; see docs/sensor_metrics.md"
                        ),
                    },
                    indent=2,
                )
            )
        self._writer = None
        self.values = {}
        self._pending = None
        self.rows = 0
        self._speed_history = deque(maxlen=math.ceil(10.0 / env.step_dt) + 1)

    def begin(self, obs, action, policy=None):
        if self._pending is not None:
            raise RuntimeError("Finish previous telemetry row before beginning the next.")
        row = {"time_s": self.env.common_step_counter * self.env.step_dt}
        for name, value in control_snapshot(self.env).items():
            for i, number in enumerate(value[0].detach().cpu().flatten().tolist()):
                row[f"{name}_{i}"] = number
        for i, number in enumerate(action[0].detach().cpu().tolist()):
            row[f"action_{i}"] = number
        self._pending = row

    def end(self, dones):
        row = self._pending
        if row is None:
            raise RuntimeError("Telemetry begin() is required.")
        reset = bool(dones[0])
        row["reset"] = int(reset)
        action = self.env.action_manager.get_term("wheel")
        actuator = self.env.scene["robot"].actuators["wheel"]
        after = {
            "target": getattr(action, "applied_position_target", action.processed_actions),
            "reference_used": action.reference_used,
            "target_jump": action.target_jump,
            "torque_target_jump": action.torque_target_jump,
            "position_mapping": action.position_mapping[:, None],
            "torque_request": actuator.computed_effort,
            "torque_applied": actuator.applied_effort,
        }
        for name, value in after.items():
            for i, number in enumerate(value[0].detach().cpu().flatten().tolist()):
                row[f"after_{name}_{i}"] = math.nan if reset else number
        self.values = row
        if reset:
            self._speed_history.clear()
        else:
            self._speed_history.append(
                [row["time_s"]]
                + [row[f"{name}_{axis}"] for axis in range(3) for name in ("command_body", "velocity_body")]
            )
        if self._file is not None:
            if self._writer is None:
                self._writer = csv.DictWriter(self._file, fieldnames=list(row))
                self._writer.writeheader()
            self._writer.writerow(row)
            if self.rows % 50 == 0:
                self._file.flush()
        self.rows += 1
        self._pending = None

    def attach_live_plots(self):
        charts = {}
        for i, axis in enumerate(("vx_body_mps", "vy_body_mps", "yaw_body_radps")):
            for j, name in enumerate(("command_body", "velocity_body")):
                charts[f"{axis}[{j}]"] = lambda key=f"{name}_{i}": self.values.get(key, math.nan)
        for i, leg in enumerate(("fl", "fr", "hl", "hr")):
            for j, prefix in enumerate(("wheel_reference", "wheel_q", "after_target")):
                charts[f"{leg}_wheel_target_units_by_mapping[{j}]"] = lambda key=f"{prefix}_{i}": self.values.get(
                    key, math.nan
                )
            charts[f"{leg}_torque_Nm"] = lambda key=f"after_torque_applied_{i}": self.values.get(key, math.nan)
        charts["mode_0move_1decel_2hold_3recover"] = lambda: self.values.get("mode_0", math.nan)
        for viz in self.env.sim.visualizers:
            viz.add_live_plots({}, scalars={"s10_sensor_control": charts})
            if viz.cfg.visualizer_type == "newton_gl" and hasattr(viz, "register_ui_callback"):
                viz.register_ui_callback(self.draw_speed_panel, position="panel")

    def draw_speed_panel(self, imgui, plotter=None):
        """Default-open speed/status panel, using recorded data only."""
        imgui.set_next_item_open(True, imgui.Cond_.once)
        if not imgui.collapsing_header("S10 Speed"):
            return
        imgui.text("Body frame: cmd / act. act = simulator truth, diagnostic only.")
        state = self.values.get("mode_0")
        if state is not None and math.isfinite(state) and 0 <= int(state) < 4:
            modes = ("Moving", "Deceleration", "Holding", "Recovery")
            label = modes[int(state)]
            if state == 2 and "diagnostic_full_holding_0" in self.values:
                final_phase = "Stable Holding" if self.stable_holding else "Full Holding"
                label = final_phase if self.values["diagnostic_full_holding_0"] else "Wheel Holding"
            imgui.text(f"State: {label} ({int(state)})")
        errors = [abs(self.values.get(f"diagnostic_hold_error_{i}", math.nan)) for i in range(4)]
        if state == 2 and all(math.isfinite(value) for value in errors):
            kind = "wheel hold" if self.stable_holding else "frozen-angle"
            imgui.text(f"Max {kind} error: {max(errors):.3f} rad")
        if not self._speed_history:
            imgui.text("Waiting for first completed step...")
            return
        if plotter is None:
            try:
                from imgui_bundle import implot

                plotter = implot if implot.get_current_context() is not None else None
            except ImportError:
                plotter = None
        history = np.asarray(self._speed_history, dtype=np.float32)
        times = np.ascontiguousarray(history[:, 0])
        for axis, (name, unit) in enumerate((("vx", "m/s"), ("vy", "m/s"), ("yaw", "rad/s"))):
            title = f"{name} body [{unit}]##s10_sensor_speed"
            pair = history[:, 1 + 2 * axis : 3 + 2 * axis]
            if plotter:
                if plotter.begin_plot(title, imgui.ImVec2(-1, 120)):
                    plotter.setup_axes(
                        "time [s]", unit, plotter.AxisFlags_.auto_fit.value, plotter.AxisFlags_.auto_fit.value
                    )
                    plotter.setup_finish()
                    for j, label in enumerate(("cmd", "act")):
                        values = np.ascontiguousarray(pair[:, j])
                        if np.isfinite(values).any():
                            plotter.plot_line(label, times, values)
                    plotter.end_plot()
            else:
                finite = pair[np.isfinite(pair)]
                low = min(float(finite.min()), 0.0) if finite.size else 0.0
                high = max(float(finite.max()), low + 0.1) if finite.size else 0.1
                imgui.text(f"{name} body [{unit}]")
                for j, label in enumerate(("cmd", "act")):
                    values = np.ascontiguousarray(pair[:, j])
                    if np.isfinite(values).any():
                        imgui.plot_lines(
                            f"{label}##{title}", values, scale_min=low, scale_max=high, graph_size=imgui.ImVec2(-1, 55)
                        )

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None
        if self.output is not None:
            (self.output / "summary.json").write_text(json.dumps({"rows": self.rows, "schema": "s10_sensor_control_1"}))
