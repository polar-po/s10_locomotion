"""재생/회전 진단의 수동 계측. 관측 이력·정책·제어 명령을 변경하지 않습니다."""

from __future__ import annotations

import csv
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import planar_velocity, roll_pitch, yaw_velocity

LEGS = ("fl", "fr", "hl", "hr")
LEG_JOINTS = ("hipx", "hipy", "knee")
SPEED_CHARTS = (
    ("vx (heading)", "m/s", ("cmd", "act", "est"), ("command_vx", "heading_true_vx", "heading_estimate_vx")),
    ("vy (heading)", "m/s", ("cmd", "act", "est"), ("command_vy", "heading_true_vy", "heading_estimate_vy")),
    ("wz (world z)", "rad/s", ("cmd", "act", "est"), ("command_yaw", "yaw_true", "yaw_estimate")),
    (
        "Estimator RMSE (body, last 1s)",
        "m/s",
        ("vx", "vy", "vz"),
        ("estimator_rmse_vx", "estimator_rmse_vy", "estimator_rmse_vz"),
    ),
)
PLOT_HELP = """왼쪽 상단 S10 Speed에 vx / vy / wz / 추정기 RMSE 네 그래프가 기본 표시됩니다.
vx/vy: cmd·act·est, 모두 수평 heading 좌표계입니다. 몸통 선속도 추정치를 같은 좌표계로 변환합니다.
wz: cmd·act. 현재 추정기는 선속도만 출력하므로 wz est는 N/A입니다.
추정기 RMSE: 최근 1초의 몸통 vx/vy/vz 오차 [m/s]. reset 시 구간을 비웁니다.
추정기가 없는 교사/Oracle/기존 정책은 est·RMSE가 N/A입니다. 실제값으로 대신 그리지 않습니다.
상세 제어값은 Live Plots에서 다음 항목을 펼치세요(단위는 제목에 표시).
vx_body_mps / vy_body_mps / vz_body_mps: [0] 실제, [1] 추정
vx_heading_mps / vy_heading_mps: [0] 명령, [1] 실제, [2] 추정
yaw_world_radps: [0] 명령, [1] 실제, [2] 추정(N/A)
estimator_rmse_mps: [0] 몸통 vx, [1] 몸통 vy, [2] 몸통 vz (최근 1초)
vz_world_mps: [0] 0 기준선, [1] 실제
*_wheel_radps: [0] 기구학 기준, [1] 정책 보정, [2] 최종 목표, [3] 실제(동작 전)
*_wheel_response_radps: [0] 최종 목표, [1] 실제(동작 후)
*_torque_Nm: [0] 모터 요청, [1] 모터 제한 후 출력(마지막 물리 substep)
*_hipx_rad / *_hipy_rad / *_knee_rad: [0] 이번 목표각(지연 전), [1] 동작 후 실제각
*_hipx_torque_Nm 등: [0] 다리 모터 요청, [1] 모터 제한 후 출력(마지막 물리 substep)
*_wheel_position_body_m: [0] 몸통 기준 x, [1] y, [2] z (바퀴 링크 원점)
센서·추정·명령 그래프는 action 직전의 같은 시점입니다. 바퀴 응답은 별도 동작 후 시점입니다.
"""


def _array(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()


def _put(row, prefix, values, names):
    row.update({f"{prefix}_{name}": float(value) for name, value in zip(names, _array(values), strict=True)})


def _put_leg_joints(row, prefix, values):
    for leg, joints in zip(LEGS, _array(values).reshape(4, 3), strict=True):
        _put(row, f"{prefix}_{leg}", joints, LEG_JOINTS)


class ControlTelemetry:
    """로봇 한 대의 action 전 상태와 해당 action 뒤 응답을 명시적으로 구분합니다.

    begin()은 관측/추정/명령/관절 상태를 복사합니다. end()는 처리된 목표와
    모터 출력을 기록합니다. 자동/수동 reset이 있었던 행의 동작 후 값은 NaN으로
    두므로 새 에피소드의 값을 이전 action의 응답으로 해석하지 않습니다.
    """

    def __init__(self, env, output=None):
        if env.num_envs != 1:
            raise ValueError("제어 계측은 로봇 한 대를 대상으로 합니다.")
        self.env = env
        self.term = env.command_manager.get_term("base_velocity")
        self.robot = env.scene["robot"]
        self.wheel_action = env.action_manager.get_term("joint_vel")
        self.leg_action = env.action_manager.get_term("joint_pos")
        self.values = {}
        self._pending = None
        self._file = None
        self._writer = None
        self.rows = 0
        self._speed_history = deque(maxlen=max(1, round(10.0 / env.step_dt)))
        self._estimation_errors = deque(maxlen=max(1, round(1.0 / env.step_dt)))
        self.output = Path(output).expanduser().resolve() if output is not None else None
        if self.output is not None:
            self.output.mkdir(parents=True, exist_ok=False)
            self._file = (self.output / "trace.csv").open("x", newline="")

    def begin(self, obs, action, policy=None):
        if self._pending is not None:
            raise RuntimeError("이전 계측 행을 end()로 완료해야 합니다.")
        d, term = self.robot.data, self.term
        row = {"time_before_s": self.env.common_step_counter * self.env.step_dt}
        if getattr(self.env.cfg, "stage1_revision", None) in (12, 13, 14, 15, 16):
            # 장시간 정지의 누적 변위·방향 변화와 clock 상태를 재생 없이 분석합니다.
            _put(row, "base_position_world", d.root_link_pos_w.torch[0], ("x", "y", "z"))
            forward = quat_apply(d.root_quat_w.torch[:1], d.root_quat_w.torch.new_tensor([[1.0, 0.0, 0.0]]))[0]
            row["base_heading_rad"] = float(torch.atan2(forward[1], forward[0]))
            row["gait_phase"] = float(term.phase[0])
            row["gait_amplitude"] = float(term.gait_amplitude[0])
        if getattr(self.env.cfg, "stage1_revision", None) in (14, 15, 16):
            row["gait_frequency_hz"] = float(term.gait_frequency[0])
            row["gait_duty_factor"] = (
                float(term.gait_duty[0]) if hasattr(term, "gait_duty") else float(term.cfg.duty_factor)
            )
            row["posture_settle_age_s"] = float(term.posture_settle_age[0])
            row["posture_settle_blend"] = float(
                term.posture_blend[0]
                if hasattr(term, "posture_blend")
                else (term.posture_settle_age[0] / term.cfg.posture_settle_s).clamp(0, 1)
            )
            row["assigned_terrain_kind"] = float(term.table_terrain[term.task_ids[0]])
        row["command_age_s"] = float(term.segment_age[0])
        _put(row, "command", term.command[0], ("vx", "vy", "yaw"))
        truth = obs["velocity_target"][0] if "velocity_target" in obs else d.root_lin_vel_b.torch[0]
        _put(row, "body_true", truth, ("vx", "vy", "vz"))
        estimate = np.full(3, np.nan)
        if policy is not None and hasattr(policy, "estimate_velocity"):
            with torch.inference_mode():
                estimate = _array(policy.estimate_velocity(obs)[0])
        _put(row, "body_estimate", estimate, ("vx", "vy", "vz"))
        row["estimator_available"] = float(np.isfinite(estimate).all())
        rotation = d.root_quat_w.torch[:1]
        estimate_b = torch.as_tensor(estimate, device=rotation.device, dtype=rotation.dtype).reshape(1, 3)
        estimate_heading = quat_apply_inverse(yaw_quat(rotation), quat_apply(rotation, estimate_b))
        _put(row, "heading_estimate", estimate_heading[0, :2], ("vx", "vy"))
        _put(row, "heading_true", planar_velocity(d)[0], ("vx", "vy"))
        row["vertical_reference_vz"] = 0.0  # Stage1 명령은 vx/vy/yaw이며 수직 속도 명령은 없습니다.
        row["vertical_true_vz"] = float(d.root_lin_vel_w.torch[0, 2])
        row["yaw_true"] = float(yaw_velocity(d)[0])
        row["yaw_estimate"] = math.nan  # 현재 학습된 추정기는 선속도만 출력합니다.
        _put(row, "tilt_deg", torch.rad2deg(roll_pitch(d)[0]), ("roll", "pitch"))
        _put(row, "wheel_before", d.joint_vel.torch[0, term.wheel_joint_ids], LEGS)
        _put(row, "action_wheel", action[0, -4:], LEGS)
        q = d.joint_pos.torch[0, term.leg_ids]
        q0 = d.default_joint_pos.torch[0, term.leg_ids]
        _put_leg_joints(row, "action_leg", action[0, :12])
        _put_leg_joints(row, "q_target_before", self.leg_action.processed_actions[0])
        _put_leg_joints(row, "qd_before", d.joint_vel.torch[0, term.leg_ids])
        for index, leg in enumerate(LEGS):
            _put(row, f"q_{leg}", q[index * 3 : index * 3 + 3], ("hipx", "hipy", "knee"))
            _put(row, f"q_error_{leg}", (q - q0)[index * 3 : index * 3 + 3], ("hipx", "hipy", "knee"))
        positions = d.body_pos_w.torch[0, term.wheel_ids] - d.root_pos_w.torch[0]
        local = quat_apply_inverse(d.root_quat_w.torch[0].expand(4, -1), positions)
        row["front_track_m"] = float(local[0, 1] - local[1, 1])
        row["rear_track_m"] = float(local[2, 1] - local[3, 1])
        forces = self.env.scene["contact_forces"].data.net_forces_w_history.torch[0, :, term.contact_ids]
        _put(row, "contact_before", forces.norm(dim=-1).amax(dim=0) > 3.0, LEGS)
        body_forces = quat_apply_inverse(d.root_quat_w.torch[0].expand(4, -1), forces[-1])
        # COM/link 좌표를 섞지 않도록 링크 좌표가 없으면 미기록으로 둡니다.
        if all(hasattr(d, name) for name in ("body_link_pos_w", "root_link_pos_w", "root_link_quat_w")):
            positions = d.body_link_pos_w.torch[0, term.wheel_ids] - d.root_link_pos_w.torch[0]
            link_positions = quat_apply_inverse(d.root_link_quat_w.torch[0].expand(4, -1), positions)
        else:
            link_positions = np.full((4, 3), np.nan)
        for leg, position, force in zip(LEGS, _array(link_positions), _array(body_forces), strict=True):
            _put(row, f"wheel_position_body_{leg}", position, ("x", "y", "z"))
            _put(row, f"contact_force_body_{leg}", force, ("x", "y", "z"))
        row["diagnostic_settled"] = float(
            getattr(term, "diagnostic_settled", row["command_age_s"] > term.cfg.ramp_time + 0.5)
        )
        self._pending = row
        # 렌더링은 물리 step 안에서 수행됩니다. 완료된 이전 행을 계속 표시합니다.

    def end(self, dones):
        if self._pending is None:
            raise RuntimeError("begin() 없이 end()를 호출할 수 없습니다.")
        row = self._pending
        reset = bool(_array(dones).any())
        row.update(time_after_s=self.env.common_step_counter * self.env.step_dt, reset=float(reset))
        target = self.wheel_action.processed_actions[0]
        reference = getattr(self.wheel_action, "base_velocity", torch.zeros_like(target)[None])[0]
        # v5/Walk의 direct wheel action에는 기구학 기준이 없습니다.
        for prefix, values in (("wheel_reference", reference), ("wheel_target", target)):
            _put(row, prefix, np.full(4, np.nan) if reset else values, LEGS)
        for leg in LEGS:
            row[f"wheel_correction_{leg}"] = row[f"wheel_target_{leg}"] - row[f"wheel_reference_{leg}"]
        d = self.robot.data
        _put(row, "wheel_after", np.full(4, np.nan) if reset else d.joint_vel.torch[0, self.term.wheel_joint_ids], LEGS)
        q_after = np.full(12, np.nan) if reset else _array(d.joint_pos.torch[0, self.term.leg_ids])
        q_target = np.full(12, np.nan) if reset else _array(self.leg_action.processed_actions[0])
        _put_leg_joints(row, "q_target", q_target)
        _put_leg_joints(row, "q_after", q_after)
        _put_leg_joints(row, "q_tracking_error", q_target - q_after)
        _put_leg_joints(row, "qd_after", np.full(12, np.nan) if reset else d.joint_vel.torch[0, self.term.leg_ids])
        for prefix, field in (("torque_request", "computed_effort"), ("torque_output", "applied_effort")):
            # articulation manager가 구성한 native joint 순서를 사용합니다.
            values = getattr(self.robot.actuators, field).torch[0]
            _put(row, prefix, np.full(4, np.nan) if reset else values[self.term.wheel_joint_ids], LEGS)
            _put_leg_joints(row, f"leg_{prefix}", np.full(12, np.nan) if reset else values[self.term.leg_ids])
        _put(row, "heading_after", np.full(2, np.nan) if reset else planar_velocity(d)[0], ("vx", "vy"))
        row["yaw_after"] = math.nan if reset else float(yaw_velocity(d)[0])
        reward_mgr = self.env.reward_manager
        for name in reward_mgr.active_terms:
            row[f"reward_{name}"] = math.nan
        # 공개 iterator의 가중치 적용 값은 dt 곱하기 전입니다(단위: reward/s).
        if not reset:
            for name, contribution in reward_mgr.get_active_iterable_terms(env_idx=0):
                row[f"reward_{name}"] = float(np.asarray(contribution).reshape(-1)[0])
        if reset:
            self._estimation_errors.clear()
        else:
            self._estimation_errors.append(
                [(row[f"body_estimate_{axis}"] - row[f"body_true_{axis}"]) ** 2 for axis in ("vx", "vy", "vz")]
            )
        errors = np.asarray(self._estimation_errors, dtype=float).reshape(-1, 3)
        valid_errors = errors[np.isfinite(errors).all(axis=1)]
        rmse = np.sqrt(valid_errors.mean(axis=0)) if len(valid_errors) else np.full(3, np.nan)
        _put(row, "estimator_rmse", rmse, ("vx", "vy", "vz"))
        self.values = row
        self._speed_history.append(
            [row["time_before_s"]] + [row[column] for _, _, _, columns in SPEED_CHARTS for column in columns]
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
        managers = {
            name: getattr(self.env, name)
            for name in (
                "action_manager",
                "observation_manager",
                "command_manager",
                "termination_manager",
                "reward_manager",
                "curriculum_manager",
            )
        }
        scalars = {
            "episode": {
                "mean_reward": lambda: float(self.env.reward_buf.mean()),
                "episode_length": lambda: float(self.env.episode_length_buf.float().mean()),
            },
            "s10": {},
        }

        def add(chart, columns):
            for index, column in enumerate(columns):
                scalars["s10"][f"{chart}[{index}]"] = lambda key=column: self.values.get(key, math.nan)

        for axis in ("vx", "vy", "vz"):
            add(f"{axis}_body_mps", (f"body_true_{axis}", f"body_estimate_{axis}"))
        for axis in ("vx", "vy"):
            add(f"{axis}_heading_mps", (f"command_{axis}", f"heading_true_{axis}", f"heading_estimate_{axis}"))
        add("vz_world_mps", ("vertical_reference_vz", "vertical_true_vz"))
        add("yaw_world_radps", ("command_yaw", "yaw_true", "yaw_estimate"))
        add("estimator_rmse_mps", tuple(f"estimator_rmse_{axis}" for axis in ("vx", "vy", "vz")))
        add("tilt_deg", ("tilt_deg_roll", "tilt_deg_pitch"))
        add("track_width_m", ("front_track_m", "rear_track_m"))
        for leg in LEGS:
            add(
                f"{leg}_wheel_radps",
                tuple(
                    f"{key}_{leg}"
                    for key in (
                        "wheel_reference",
                        "wheel_correction",
                        "wheel_target",
                        "wheel_before",
                    )
                ),
            )
            add(f"{leg}_wheel_response_radps", (f"wheel_target_{leg}", f"wheel_after_{leg}"))
            add(f"{leg}_torque_Nm", (f"torque_request_{leg}", f"torque_output_{leg}"))
            add(f"{leg}_contact", (f"contact_before_{leg}",))
            add(f"{leg}_wheel_position_body_m", tuple(f"wheel_position_body_{leg}_{axis}" for axis in ("x", "y", "z")))
            for joint in LEG_JOINTS:
                add(f"{leg}_{joint}_rad", (f"q_target_{leg}_{joint}", f"q_after_{leg}_{joint}"))
                add(
                    f"{leg}_{joint}_torque_Nm",
                    (f"leg_torque_request_{leg}_{joint}", f"leg_torque_output_{leg}_{joint}"),
                )
        for viz in self.env.sim.visualizers:
            viz.add_live_plots(managers, scalars=scalars)
            if hasattr(viz, "register_ui_callback") and viz.cfg.visualizer_type == "newton_gl":
                # 공개 UI 확장 API만 사용합니다. IsaacLab/다른 프로젝트의 UI는 변경하지 않습니다.
                viz.register_ui_callback(self.draw_speed_panel, position="panel")

    def draw_speed_panel(self, imgui, plotter=None):
        """마지막 10초의 완료된 관측만 그립니다. 추론·관측 갱신은 하지 않습니다."""
        imgui.set_next_item_open(True, imgui.Cond_.once)
        if not imgui.collapsing_header("S10 Speed"):
            return
        imgui.text("vx / vy: cmd / act / est (heading)")
        imgui.text("wz: cmd / act; est N/A (linear-only estimator)")
        imgui.text("RMSE: body vx/vy/vz, last 1s, cleared on reset")
        if not self.values.get("estimator_available", False):
            imgui.text("est / RMSE: N/A (no estimator or invalid output)")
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
        start = 1
        for name, unit, labels, columns in SPEED_CHARTS:
            title = f"{name} [{unit}]##s10_speed"
            if plotter is not None:
                if plotter.begin_plot(title, imgui.ImVec2(-1, 140)):
                    auto = plotter.AxisFlags_.auto_fit.value
                    plotter.setup_axes("time [s]", unit, auto, auto)
                    plotter.setup_finish()
                    for index, label in enumerate(labels, start=start):
                        values = np.ascontiguousarray(history[:, index])
                        if np.isfinite(values).any():
                            plotter.plot_line(label, times, values)
                    plotter.end_plot()
            else:
                # ImPlot이 없을 때도 같은 그래프의 모든 선에 같은 범위를 적용합니다.
                pair = history[:, start : start + len(columns)]
                finite = pair[np.isfinite(pair)]
                low = min(float(finite.min()), 0.0) if finite.size else 0.0
                high = max(float(finite.max()), low + 0.1) if finite.size else 0.1
                imgui.text(f"{name} [{unit}]")
                for index, label in enumerate(labels, start=start):
                    values = np.ascontiguousarray(history[:, index])
                    if np.isfinite(values).any():
                        imgui.plot_lines(
                            f"{label}##{title}",
                            values,
                            scale_min=low,
                            scale_max=high,
                            graph_size=imgui.ImVec2(-1, 65),
                        )
            start += len(columns)

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None


def _write_leg_control_plots(rows, output, plt):
    """새 계측 열이 있는 CSV에만 다리 목표/응답·토크·링크 위치 그림을 추가합니다."""
    plots = (
        (
            "leg_tracking.png",
            "rad",
            "time after action [s]",
            (("q_target", "target (before delay)"), ("q_after", "actual after")),
        ),
        (
            "leg_torque.png",
            "Nm",
            "time after action [s]",
            (("leg_torque_request", "requested"), ("leg_torque_output", "output")),
        ),
        (
            "wheel_positions.png",
            "m",
            "time before action [s]",
            (("wheel_position_body", "wheel link in body frame"),),
        ),
    )
    for filename, unit, xlabel, series in plots:
        labels = ("x", "y", "z") if filename == "wheel_positions.png" else LEG_JOINTS
        columns = [f"{prefix}_{leg}_{joint}" for leg in LEGS for joint in labels for prefix, _ in series]
        if not all(column in rows.dtype.names for column in columns):
            continue
        time = rows["time_before_s" if filename == "wheel_positions.png" else "time_after_s"]
        fig, axes = plt.subplots(4, 3, figsize=(14, 11), constrained_layout=True)
        for leg, leg_axes in zip(LEGS, axes, strict=True):
            for joint, ax in zip(labels, leg_axes, strict=True):
                for prefix, label in series:
                    ax.plot(time, rows[f"{prefix}_{leg}_{joint}"], label=label)
                if filename == "leg_tracking.png":
                    nominal = rows[f"q_{leg}_{joint}"] - rows[f"q_error_{leg}_{joint}"]
                    ax.plot(time, nominal, linestyle="--", color="gray", label="nominal")
                ax.set(xlabel=xlabel, ylabel=f"{leg}/{joint} [{unit}]")
                ax.grid(alpha=0.25)
                ax.legend(fontsize=7)
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)


def summarize_posture_control(rows):
    """저장된 동일 시점 표본만 요약합니다. 접촉 해제를 곧바로 발 들기로 해석하지 않습니다."""
    required = {"base_position_world_x", "base_position_world_y", "base_heading_rad", "wheel_position_body_fl_x"}
    if not required.issubset(rows.dtype.names):
        return None
    valid = (rows["reset"] == 0) & rows["diagnostic_settled"].astype(bool)
    rest = (np.hypot(rows["command_vx"], rows["command_vy"]) < 0.05) & (np.abs(rows["command_yaw"]) < 0.10)
    output = {"stop_segments": [], "phases": {}}
    time = rows["time_before_s"]
    dt = float(np.median(np.diff(time))) if len(rows) > 1 else 0.02
    # reset, 명령 전환 및 정착 구간에서 누적 변위를 분리합니다.
    stop = valid & rest
    edges = np.diff(np.r_[False, stop, False].astype(int))
    for begin, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        xy = np.column_stack([rows[f"base_position_world_{axis}"][begin:end] for axis in "xy"])
        heading = np.unwrap(rows["base_heading_rad"][begin:end])
        output["stop_segments"].append(
            {
                "start_s": float(time[begin]),
                "duration_s": float(time[end - 1] - time[begin] + dt),
                "net_displacement_m": float(np.linalg.norm(xy[-1] - xy[0])),
                "path_m": float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
                "heading_change_rad": float(heading[-1] - heading[0]),
                "front_width_change_m": float(rows["front_track_m"][end - 1] - rows["front_track_m"][begin]),
                "rear_width_change_m": float(rows["rear_track_m"][end - 1] - rows["rear_track_m"][begin]),
            }
        )
    phases = {
        "stop": stop,
        "left": valid & ~rest & (rows["command_yaw"] >= 0.10),
        "right": valid & ~rest & (rows["command_yaw"] <= -0.10),
        "straight": valid & ~rest & (np.abs(rows["command_yaw"]) < 0.10),
    }
    for name, mask in phases.items():
        if not mask.any():
            continue
        phase = {"samples": int(mask.sum()), "legs": {}}
        for leg in LEGS:
            entry = {"position_range_body_m": {}, "torque_Nm": {}}
            for axis in "xyz":
                values = rows[f"wheel_position_body_{leg}_{axis}"][mask]
                values = values[np.isfinite(values)]
                if len(values):
                    entry["position_range_body_m"][axis] = float(np.ptp(values))
            for joint in LEG_JOINTS:
                key = f"leg_torque_output_{leg}_{joint}"
                if key not in rows.dtype.names:
                    continue
                values = rows[key][mask]
                values = values[np.isfinite(values)]
                if len(values):
                    entry["torque_Nm"][joint] = {
                        "rms": float(np.sqrt(np.mean(values**2))),
                        "max_abs": float(np.abs(values).max()),
                    }
            off = mask & (rows[f"contact_before_{leg}"] < 0.5)
            edges = np.diff(np.r_[False, off, False].astype(int))
            durations = [
                float(time[e - 1] - time[b] + dt)
                for b, e in zip(
                    np.flatnonzero(edges == 1),
                    np.flatnonzero(edges == -1),
                    strict=True,
                )
            ]
            entry["contact_loss_runs_ge_0p1s"] = sum(value >= 0.10 - 1e-6 for value in durations)
            phase["legs"][leg] = entry
        output["phases"][name] = phase
    return output


def summarize_velocity_estimator(rows):
    """몸통 좌표계 오차와 지연 후보. 일정 속도만으로 지연을 추정하지 않습니다."""
    axes = ("vx", "vy", "vz")
    needed = {f"body_{kind}_{axis}" for kind in ("true", "estimate") for axis in axes}
    needed |= {"reset", "command_vx", "command_vy", "command_yaw", "command_age_s", "time_before_s"}
    if not needed.issubset(rows.dtype.names):
        return {"available": False}
    truth = np.stack([rows[f"body_true_{axis}"] for axis in axes], 1)
    estimate = np.stack([rows[f"body_estimate_{axis}"] for axis in axes], 1)
    valid = (rows["reset"] == 0) & np.isfinite(truth).all(1) & np.isfinite(estimate).all(1)
    if not valid.any():
        return {"available": False}
    stop = (np.hypot(rows["command_vx"], rows["command_vy"]) < 0.05) & (np.abs(rows["command_yaw"]) < 0.10)
    turn = ~stop & (np.abs(rows["command_yaw"]) >= 0.10)
    speed = np.hypot(truth[:, 0], truth[:, 1])
    contexts = {
        "all": np.ones(len(rows), dtype=bool),
        "stop": stop,
        "straight": ~stop & ~turn,
        "turn": turn,
        "transition": rows["command_age_s"] < 1.5,
        "actual_speed_low": speed < 0.3,
        "actual_speed_mid": (speed >= 0.3) & (speed < 0.7),
        "actual_speed_high": speed >= 0.7,
    }
    if "assigned_terrain_kind" in rows.dtype.names:
        contexts.update(
            {
                f"assigned_{label}": rows["assigned_terrain_kind"] == i
                for i, label in enumerate(("flat", "rough", "slope", "slope_inv"))
            }
        )
    result = {"available": True, "coordinate_frame": "body", "by_context": {}}
    for name, mask in contexts.items():
        selected = valid & mask
        entry = {"samples": int(selected.sum())}
        if selected.any():
            error = estimate[selected] - truth[selected]
            entry["rmse_mps"] = dict(zip(axes, np.sqrt(np.mean(error**2, 0)).tolist(), strict=True))
            entry["bias_mps"] = dict(zip(axes, np.mean(error, 0).tolist(), strict=True))
        result["by_context"][name] = entry
    # 과거 실제 속도와 오차가 최소인 lag를 지연 후보로 기록합니다.
    dt = float(np.median(np.diff(rows["time_before_s"]))) if len(rows) > 1 else 0.0
    result["delay_candidates"] = {}
    if dt <= 0:
        return result
    max_lag = min(round(0.2 / dt), len(rows) - 1)
    resets = np.cumsum(~valid)
    target_indices = np.arange(max_lag, len(rows))
    eligible = valid[target_indices] & valid[target_indices - max_lag]
    eligible &= resets[target_indices] == resets[target_indices - max_lag]
    eligible &= (
        np.abs(rows["time_before_s"][target_indices] - rows["time_before_s"][target_indices - max_lag] - max_lag * dt)
        < dt / 2
    )
    target_indices = target_indices[eligible]
    for i, axis in enumerate(axes):
        if len(target_indices) < 50 or np.std(truth[target_indices, i]) < 0.03:
            result["delay_candidates"][axis] = None
            continue
        errors = [
            np.mean((estimate[target_indices, i] - truth[target_indices - lag, i]) ** 2) for lag in range(max_lag + 1)
        ]
        lag = int(np.argmin(errors))
        result["delay_candidates"][axis] = {
            "seconds": lag * dt,
            "at_search_boundary": lag == max_lag,
            "unshifted_rmse_mps": float(np.sqrt(errors[0])),
            "shifted_rmse_mps": float(np.sqrt(errors[lag])),
        }
    result["delay_note"] = "0~0.2초 오차 최소 후보입니다. 충분한 속도 변화가 필요하며 인과적 지연을 증명하지 않습니다."
    return result


def write_control_report(output):
    """저장된 CSV만 읽어 그림과 요약을 만듭니다. 모델·시뮬레이터는 실행하지 않습니다."""
    import json

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    if not (output / "trace.csv").stat().st_size:
        return
    rows = np.genfromtxt(output / "trace.csv", delimiter=",", names=True, ndmin=1)
    if rows.size == 0:
        return
    valid = rows["reset"] == 0
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), constrained_layout=True)
    t = rows["time_before_s"]
    for axis, ax in zip(("vx", "vy"), axes[0], strict=True):
        ax.plot(t, rows[f"command_{axis}"], label="command (heading)")
        ax.plot(t, rows[f"heading_true_{axis}"], label="actual (heading)")
        ax.set_ylabel(f"{axis} [m/s]")
    axes[1, 0].plot(t, rows["command_yaw"], label="command")
    axes[1, 0].plot(t, rows["yaw_true"], label="actual")
    axes[1, 0].set_ylabel("yaw [rad/s]")
    for axis in ("vx", "vy", "vz"):
        axes[1, 1].plot(t, rows[f"body_estimate_{axis}"] - rows[f"body_true_{axis}"], label=axis)
    axes[1, 1].set_ylabel("velocity estimation error, body [m/s]")
    for leg, ax in zip(LEGS, axes[2:].flat, strict=True):
        for key, label in (
            ("wheel_reference", "reference"),
            ("wheel_correction", "correction"),
            ("wheel_target", "target"),
            ("wheel_before", "actual before"),
        ):
            ax.plot(t, rows[f"{key}_{leg}"], label=label)
        ax.set_ylabel(f"{leg} [rad/s]")
    for ax in axes.flat:
        ax.set_xlabel("time before action [s]")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(output / "control.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for (name, unit, labels, columns), ax in zip(SPEED_CHARTS, axes.flat, strict=True):
        for label, column in zip(labels, columns, strict=True):
            if column in rows.dtype.names:
                ax.plot(t, rows[column], label=label)
            elif column == "vertical_reference_vz":
                ax.plot(t, np.zeros_like(t), label=label)
            else:
                # 과거 CSV에 없는 추정치/좌표계는 실제값으로 대신 쓰지 않습니다.
                ax.text(0.5, 0.5, "Not recorded in this CSV", transform=ax.transAxes, ha="center")
        ax.set(xlabel="time before action [s]", ylabel=f"{name} [{unit}]")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(output / "tracking.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for leg, ax in zip(LEGS, axes.flat, strict=True):
        for key, label in (("torque_request", "requested"), ("torque_output", "limited output")):
            ax.plot(rows["time_after_s"], rows[f"{key}_{leg}"], label=label)
        ax.set(xlabel="time after action [s]", ylabel=f"{leg} torque [Nm]")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(output / "torque.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), constrained_layout=True)
    for axis, ax in zip(("vx", "vy", "vz"), axes, strict=True):
        ax.plot(t, rows[f"body_true_{axis}"], label="actual")
        ax.plot(t, rows[f"body_estimate_{axis}"], label="estimate")
        ax.set(xlabel="time before action [s]", ylabel=f"body {axis} [m/s]")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(output / "estimation.png", dpi=150)
    plt.close(fig)
    _write_leg_control_plots(rows, output, plt)
    summary = {"rows": int(rows.size), "reset_rows": int((~valid).sum()), "directions": {}}
    summary["velocity_estimator"] = summarize_velocity_estimator(rows)
    estimate_valid = valid.copy()
    for axis in ("vx", "vy", "vz"):
        estimate_valid &= np.isfinite(rows[f"body_estimate_{axis}"]) & np.isfinite(rows[f"body_true_{axis}"])
    speed = np.hypot(rows["body_true_vx"], rows["body_true_vy"])
    summary["estimation_by_actual_body_xy_speed_mps"] = {}
    for low, high in ((0.0, 0.1), (0.1, 0.3), (0.3, math.inf)):
        mask = estimate_valid & (speed >= low) & (speed < high)
        entry = {"samples": int(mask.sum())}
        if mask.any():
            entry["rmse_body_mps"] = {
                axis: float(
                    np.sqrt(np.mean((rows[f"body_estimate_{axis}"][mask] - rows[f"body_true_{axis}"][mask]) ** 2))
                )
                for axis in ("vx", "vy", "vz")
            }
        summary["estimation_by_actual_body_xy_speed_mps"][f"{low:g}..{high:g}"] = entry
    for sign, label in ((1, "left"), (-1, "right")):
        mask = valid & (sign * rows["command_yaw"] >= 0.10) & rows["diagnostic_settled"].astype(bool)
        if not mask.any():
            continue
        summary["directions"][label] = {
            "samples": int(mask.sum()),
            "command_yaw_mean": float(rows["command_yaw"][mask].mean()),
            "actual_yaw_mean": float(rows["yaw_after"][mask].mean()),
            "yaw_error_mean": float(np.abs(rows["yaw_after"][mask] - rows["command_yaw"][mask]).mean()),
            "translation_speed_mean": float(
                np.hypot(rows["heading_after_vx"][mask], rows["heading_after_vy"][mask]).mean()
            ),
            "wheel_speed_abs_mean": float(np.mean([np.abs(rows[f"wheel_after_{leg}"][mask]).mean() for leg in LEGS])),
            "wheel_torque_abs_mean": float(
                np.mean([np.abs(rows[f"torque_output_{leg}"][mask]).mean() for leg in LEGS])
            ),
            "wheels": {
                leg: {
                    key: float(rows[f"{key}_{leg}"][mask].mean())
                    for key in ("wheel_reference", "wheel_target", "wheel_after", "torque_request", "torque_output")
                }
                for leg in LEGS
            },
        }
    posture = summarize_posture_control(rows)
    if posture is not None:
        summary["posture_control"] = posture
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
