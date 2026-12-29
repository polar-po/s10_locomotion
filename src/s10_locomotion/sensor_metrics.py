"""Passive, device-resident sensor-history diagnostics and weighted logging.

No control decisions, RNG, reward caches or policy inputs are modified here.
Raw sums/counts/peaks are pooled across completed episodes at each PPO log call.
"""

import json
from pathlib import Path

import torch

RAW_PREFIX = "Metrics/base_velocity/_diagnostic_raw/"
PREFIX = "Metrics/base_velocity/"
MODES = ("Moving", "Deceleration", "Holding", "Recovery")
AXES = ("vx_mps", "vy_mps", "yaw_radps")
LEGS = ("fl", "fr", "hl", "hr")
LEG_JOINTS = ("hipx", "hipy", "knee")
POSTURE_COMMANDS = ("Straight", "PureYawLeft", "PureYawRight", "CombinedLeft", "CombinedRight", "Stop")
TURN_GEOMETRY_FIELDS = ("left_span_m", "right_span_m", "front_skew_m", "rear_skew_m")
TURN_EVENTS = ("stops", "first_entries", "recoveries", "early_recoveries", "returns")
POSTURE_TERRAIN_MANEUVERS = ("PureYaw", "Combined")
STOP_ORIGINS = (
    "InitialNatural",
    "InitialPrepared",
    "Forward",
    "Backward",
    "YawLeft",
    "YawRight",
    "CombinedLeft",
    "CombinedRight",
)
STOP_TRAINING_EVENTS = (
    "prepared_selected",
    "prepared_entered",
    "preparation_timeout",
    "natural_initial_entered",
    "natural_after_motion_entered",
    "weak_applied",
    "strong_applied",
    "weak_stayed_holding",
    "weak_recovery",
    "strong_recovery",
    "strong_restart_requested",
)
POSTURE_TERRAIN_LEG_FIELDS = {
    "lateral_outward_peak_m": "max",
    "lateral_inward_peak_m": "max",
    "hipx_error_abs_deg": "mean",
    "contact_fraction": "mean",
}
POSTURE_COMMAND_LEG_FIELDS = {
    **POSTURE_TERRAIN_LEG_FIELDS,
    **{f"wheel_center_body_{axis}_m": "mean" for axis in "xyz"},
    **{f"{joint}_error_abs_deg": "mean" for joint in LEG_JOINTS[1:]},
    **{f"{joint}_error_peak_deg": "max" for joint in LEG_JOINTS},
    "hipx_torque_rms_nm": "rms",
    "clearance_when_unloaded_peak_approx_m": "max",
}


class SensorMetrics:
    """Packed per-environment sufficient statistics; event clocks use sampled time."""

    def __init__(
        self, reference, terrain_names=(), *, posture_detail=False, stop_training=False, turn_bounds=None, walking=False
    ):
        self.names, self.kinds = [], []
        self.terrain_names = tuple(terrain_names)
        self.posture_detail = posture_detail
        self.stop_origins = STOP_ORIGINS + (("LateralLeft", "LateralRight") if walking else ())
        self.turn_bounds = turn_bounds
        self.turn_detail = turn_bounds is not None
        if self.turn_detail and posture_detail:
            for name in POSTURE_COMMANDS[1:5]:
                prefix = f"Posture/ByCommand/{name}/"
                for field in (*TURN_GEOMETRY_FIELDS, "outside_fraction"):
                    self.register(prefix + field)
                self.register(prefix + "yaw_rmse_radps", "rms")
        self.tracking_groups = (
            "Moving",
            "Forward",
            "Backward",
            "PureYaw",
            "Combined",
            "Speed_0_005",
            "Speed_005_03",
            "Speed_03_06",
            "Speed_06_10",
            "Speed_ge10",
        )
        for group in self.tracking_groups:
            self.register(f"Tracking/{group}/seconds", "sum")
            for axis in AXES:
                for stat in ("command", "actual", "bias", "mae", "rmse"):
                    self.register(f"Tracking/{group}/{axis}/{stat}", "rms" if stat == "rmse" else "mean")
        for group in ("All", "Moving", "Stop", "Holding", "Recovery"):
            for field in (
                "roll_abs_deg",
                "pitch_abs_deg",
                "gyro_norm_radps",
                "height_above_ground_approx_m",
                "front_width_m",
                "rear_width_m",
                "left_right_mirror_error_rad",
            ):
                self.register(f"Posture/{group}/{field}")
            self.register(f"Posture/{group}/tilt_peak_deg", "max")
            for leg in LEGS:
                for joint in LEG_JOINTS:
                    self.register(f"Posture/{group}/{leg}/{joint}_error_abs_rad")
        if posture_detail:
            posture_groups = [
                (f"Posture/ByCommand/{command}", POSTURE_COMMAND_LEG_FIELDS) for command in POSTURE_COMMANDS
            ] + [
                (f"Posture/ByTerrain/{terrain}/{maneuver}", POSTURE_TERRAIN_LEG_FIELDS)
                for terrain in self.terrain_names
                for maneuver in POSTURE_TERRAIN_MANEUVERS
            ]
            for prefix, fields in posture_groups:
                self.register(f"{prefix}/seconds", "sum")
                self.register(f"{prefix}/roll_abs_deg")
                self.register(f"{prefix}/pitch_abs_deg")
                self.register(f"{prefix}/roll_pitch_rate_rms_radps", "rms")
                self.register(f"{prefix}/four_contact_fraction")
                self.register(f"{prefix}/terrain_level_mean")
                for leg in LEGS:
                    for field, kind in fields.items():
                        self.register(f"{prefix}/{leg}/{field}", kind)
        for name in MODES:
            self.register(f"State/{name}/seconds", "sum")
        self.register("Exposure/observed_seconds", "sum")
        self.register("Exposure/stop_seconds", "sum")
        for terrain in self.terrain_names:
            for key, kind in (
                ("seconds", "sum"),
                ("moving_vx_rmse_mps", "rms"),
                ("moving_yaw_rmse_radps", "rms"),
                ("holding_speed_mps", "mean"),
            ):
                self.register(f"Terrain/{terrain}/{key}", kind)
        self.register("Terrain/level_mean")
        for group in ("Command", "Holding", "Recovery"):
            for key in ("speed_mps", "yaw_abs_radps"):
                self.register(f"Stop/{group}/{key}")
            self.register(f"Stop/{group}/speed_peak_mps", "max")
        for guard in ("gait", "wheel", "leg", "gyro_xy", "gyro_z", "tilt"):
            self.register(f"Stop/Entry/blocked_{guard}_fraction")
        self.register("Stop/Entry/dwell_progress_fraction")
        for key in ("first_holding_latency_s", "entry_speed_mps", "entry_wheel_speed_abs_radps", "entry_tilt_deg"):
            self.register(f"Stop/Entry/{key}")
        for key in (
            "segments_started",
            "segments_completed",
            "segments_without_holding",
            "segments_censored_reset",
            "holding_entries",
            "recovery_entries",
            "recovery_returned",
            "recovery_interrupted_move",
            "recovery_censored_reset",
            "holding_exits_move",
        ):
            self.register(f"Stop/Events/{key}", "sum")
        for key in ("gyro", "wheel", "displacement", "tilt"):
            self.register(f"Stop/Recovery/cause_{key}_count", "sum")
        for key in ("duration_s", "max_tilt_deg", "max_displacement_m", "holding_dwell_before_recovery_s"):
            self.register(f"Stop/Recovery/{key}")
        for key in ("duration_s", "final_displacement_m", "path_length_m", "max_displacement_m", "yaw_change_abs_rad"):
            self.register(f"Stop/WholeSegment/{key}")
        for key in ("displacement_from_entry_m", "yaw_change_from_entry_abs_rad"):
            self.register(f"Stop/Holding/{key}")
        self.register("Stop/Holding/displacement_peak_m", "max")
        self.register("Stop/Holding/dwell_completed_s")
        for leg in LEGS:
            for key in ("reference_error_abs_rad", "policy_residual_rad", "policy_residual_abs_rad"):
                self.register(f"Stop/Holding/{leg}/{key}")
        for group, joints in (
            ("Legs", tuple(f"{leg}/{joint}" for leg in LEGS for joint in ("hipx", "hipy", "knee"))),
            ("Wheels", LEGS),
        ):
            for joint in joints:
                for key, kind in (
                    ("torque_rms_nm", "rms"),
                    ("torque_peak_nm", "max"),
                    ("speed_signed_radps", "mean"),
                    ("speed_abs_radps", "mean"),
                    ("torque_clipped_fraction", "mean"),
                    ("torque_static_limit_fraction", "mean"),
                ):
                    self.register(f"Actuation/{group}/{joint}/{key}", kind)
        for key in (
            "action_delta_rms",
            "wheel_target_jump_peak_rad",
            "unclipped_torque_target_jump_peak_nm",
            "sampled_applied_wheel_torque_jump_peak_nm",
        ):
            self.register(f"Actuation/{key}", "rms" if key == "action_delta_rms" else "max")
            self.register(f"Transition/{key}", "rms" if key == "action_delta_rms" else "max")
        self.register("Transition/count", "sum")
        for key in (
            "support_wheels",
            "load_imbalance_fraction",
            "ground_plane_residual_m",
            "ground_slope_approx_deg",
            "body_ground_normal_angle_approx_deg",
            "ground_plane_valid_fraction",
        ):
            self.register(f"Contact/{key}")
        for leg in LEGS:
            self.register(f"Contact/{leg}/force_norm_n")
            self.register(f"Contact/{leg}/tangent_speed_approx_mps")
            self.register(f"Contact/{leg}/holding_tangent_speed_approx_mps")
        self.register("Failure/terminated_count", "sum")
        self.register("Failure/timeout_count", "sum")
        self.register("Failure/reset_count", "sum")
        self.register("Failure/nonfinite_physical_sample_count", "sum")
        if stop_training:
            if self.turn_detail:
                for name in STOP_ORIGINS[4:]:
                    prefix = f"Stop/Training/Origin/{name}/"
                    for key in TURN_EVENTS:
                        self.register(prefix + key, "sum")
                    self.register(prefix + "first_latency_s")
            for event in STOP_TRAINING_EVENTS:
                self.register(f"Stop/Training/{event}", "sum")
            self.register("Stop/Training/preparation_seconds", "sum")
            self.register("Stop/Holding/speed_rms_mps", "rms")
            self.register("Tracking/Turning/four_contact_fraction")
            self.register("Tracking/Turning/min_vertical_load_n")
            self.register("Tracking/Turning/yaw_rmse_radps", "rms")
            self.register("Tracking/Turning/seconds", "sum")
            for group in (
                *[f"Origin/{name}" for name in self.stop_origins],
                *[f"Terrain/{name}" for name in terrain_names],
            ):
                for duration in ("stop_seconds", "holding_seconds", "recovery_seconds"):
                    self.register(f"Stop/Training/{group}/{duration}", "sum")
        self.index = {name: i for i, name in enumerate(self.names)}
        n, m = len(reference), len(self.names)
        self.sums = reference.new_zeros(n, m)
        self.counts = self.sums.clone()
        self.peaks = torch.full_like(self.sums, -torch.inf)
        # Column indices are cached on device, avoiding per-step tensor construction.
        self._column_cache = {}
        self.active = torch.zeros(n, dtype=torch.bool, device=reference.device)
        self.seen_hold = self.active.clone()
        self.pending_transition = self.active.clone()
        self.previous_state = torch.ones(n, dtype=torch.long, device=reference.device)
        self.stop_age = reference.new_zeros(n)
        self.hold_age = self.stop_age.clone()
        self.recovery_age = self.stop_age.clone()
        self.path = self.stop_age.clone()
        self.max_drift = self.stop_age.clone()
        self.recovery_peak_tilt = self.stop_age.clone()
        self.recovery_max_drift = self.stop_age.clone()
        self.stop_origin = reference.new_zeros(n, 2)
        self.hold_origin = self.stop_origin.clone()
        self.recovery_origin = self.stop_origin.clone()
        self.previous_position = self.stop_origin.clone()
        self.stop_yaw = self.stop_age.clone()
        self.hold_yaw = self.stop_age.clone()
        self.previous_yaw = self.stop_age.clone()
        self.previous_wheel_torque = reference.new_zeros(n, 4)
        self.previous_action = reference.new_zeros(n, 16)
        self.have_previous = self.active.clone()
        self.last_causes = torch.zeros(n, 4, dtype=torch.bool, device=reference.device)

    def register(self, name, kind="mean"):
        self.names.append(name)
        self.kinds.append(kind)

    def add(self, entries):
        """entries[name] = (one value per env, condition per env)."""
        if not entries:
            return
        keys = tuple(entries)
        if keys not in self._column_cache:
            self._column_cache[keys] = torch.tensor([self.index[k] for k in keys], device=self.sums.device)
        ids = self._column_cache[keys]
        values = torch.stack([v[0] for v in entries.values()], 1).detach()
        valid = torch.stack([v[1] for v in entries.values()], 1) & torch.isfinite(values)
        safe = torch.where(valid, values, 0.0)
        self.sums[:, ids] += safe
        self.counts[:, ids] += valid
        self.peaks[:, ids] = torch.maximum(self.peaks[:, ids], torch.where(valid, values, -torch.inf))

    def sample(self, s, valid, dt):
        """Observe a completed non-reset policy interval under its OLD command/state."""
        stop, state = s["stop"], s["mode"]
        holding, recovery = state == 2, state == 3
        moving = ~stop
        ones = s["position"].new_ones(len(stop))
        entries = {}

        def put(name, value, mask=valid):
            entries[name] = (value, valid & mask)

        command, velocity = s["command"], s["velocity"]
        error = velocity - command
        error_abs, error_square = error.abs(), error.square()
        leg_abs = s["leg_error"].abs()
        angles_abs_deg = s["roll_pitch"].abs().rad2deg()
        speed = velocity[:, :2].norm(dim=1)
        linear = command[:, :2].norm(dim=1)
        yaw_active = command[:, 2].abs() >= 0.10
        groups = {
            "Moving": moving,
            "Forward": moving & (command[:, 0] >= 0.05) & ~yaw_active,
            "Backward": moving & (command[:, 0] <= -0.05) & ~yaw_active,
            "PureYaw": moving & (linear < 0.05) & yaw_active,
            "Combined": moving & (linear >= 0.05) & yaw_active,
            "Speed_0_005": moving & (linear < 0.05),
            "Speed_005_03": moving & (linear >= 0.05) & (linear < 0.3),
            "Speed_03_06": moving & (linear >= 0.3) & (linear < 0.6),
            "Speed_06_10": moving & (linear >= 0.6) & (linear < 1.0),
            "Speed_ge10": moving & (linear >= 1.0),
        }
        for group, mask in groups.items():
            put(f"Tracking/{group}/seconds", ones * dt * mask)
            for j, axis in enumerate(AXES):
                for stat, value in (
                    ("command", command[:, j]),
                    ("actual", velocity[:, j]),
                    ("bias", error[:, j]),
                    ("mae", error_abs[:, j]),
                    ("rmse", error_square[:, j]),
                ):
                    put(f"Tracking/{group}/{axis}/{stat}", value, mask)
        fields = {
            "roll_abs_deg": angles_abs_deg[:, 0],
            "pitch_abs_deg": angles_abs_deg[:, 1],
            "gyro_norm_radps": s["gyro"].norm(dim=1),
            "height_above_ground_approx_m": s["height"],
            "front_width_m": s["width"][:, 0],
            "rear_width_m": s["width"][:, 1],
            "left_right_mirror_error_rad": s["mirror_error"],
            "tilt_peak_deg": angles_abs_deg.amax(1),
        }
        for group, mask in (
            ("All", valid),
            ("Moving", moving),
            ("Stop", stop),
            ("Holding", holding),
            ("Recovery", recovery),
        ):
            for key, value in fields.items():
                put(f"Posture/{group}/{key}", value, mask)
            for i, leg in enumerate(LEGS):
                for j, joint in enumerate(LEG_JOINTS):
                    put(f"Posture/{group}/{leg}/{joint}_error_abs_rad", leg_abs[:, 3 * i + j], mask)
        if self.posture_detail:
            self._sample_posture(s, groups, leg_abs, dt, put)
        for i, name in enumerate(MODES):
            put(f"State/{name}/seconds", ones * dt * (state == i))
        put("Exposure/observed_seconds", ones * dt)
        put("Exposure/stop_seconds", ones * dt * stop)
        for i, terrain in enumerate(self.terrain_names):
            mask = s["terrain_group"] == i
            put(f"Terrain/{terrain}/seconds", ones * dt * mask)
            put(f"Terrain/{terrain}/moving_vx_rmse_mps", error_square[:, 0], mask & moving)
            put(f"Terrain/{terrain}/moving_yaw_rmse_radps", error_square[:, 2], mask & moving)
            put(f"Terrain/{terrain}/holding_speed_mps", speed, mask & holding)
        put("Terrain/level_mean", s["terrain_level"])
        for group, mask in (("Command", stop), ("Holding", holding), ("Recovery", recovery)):
            put(f"Stop/{group}/speed_mps", speed, mask)
            put(f"Stop/{group}/yaw_abs_radps", velocity[:, 2].abs(), mask)
            put(f"Stop/{group}/speed_peak_mps", speed, mask)
        for i, guard in enumerate(("gait", "wheel", "leg", "gyro_xy", "gyro_z", "tilt")):
            put(f"Stop/Entry/blocked_{guard}_fraction", (~s["entry_guards"][:, i]).float(), stop & ~holding)
        put("Stop/Entry/dwell_progress_fraction", s["entry_progress"], stop & ~holding)
        self.stop_age += dt * (valid & self.active)
        self.hold_age += dt * (valid & holding)
        self.recovery_age += dt * (valid & recovery)
        step_distance = (s["position"][:, :2] - self.previous_position).norm(dim=1)
        self.path += torch.where(valid & self.active, step_distance, 0.0)
        drift = (s["position"][:, :2] - self.stop_origin).norm(dim=1)
        self.max_drift = torch.maximum(self.max_drift, torch.where(valid & self.active, drift, 0.0))
        hold_drift = (s["position"][:, :2] - self.hold_origin).norm(dim=1)
        yaw_delta = torch.atan2(torch.sin(s["yaw"] - self.previous_yaw), torch.cos(s["yaw"] - self.previous_yaw))
        self.stop_yaw += torch.where(valid & self.active, yaw_delta, 0.0)
        self.hold_yaw += torch.where(valid & holding & self.active, yaw_delta, 0.0)
        put("Stop/Holding/displacement_from_entry_m", hold_drift, holding)
        put("Stop/Holding/displacement_peak_m", hold_drift, holding)
        put("Stop/Holding/yaw_change_from_entry_abs_rad", self.hold_yaw.abs(), holding)
        self.recovery_peak_tilt = torch.maximum(
            self.recovery_peak_tilt, torch.where(valid & recovery, fields["tilt_peak_deg"], 0.0)
        )
        self.recovery_max_drift = torch.maximum(
            self.recovery_max_drift,
            torch.where(valid & recovery, (s["position"][:, :2] - self.recovery_origin).norm(dim=1), 0.0),
        )
        for i, leg in enumerate(LEGS):
            put(f"Stop/Holding/{leg}/reference_error_abs_rad", s["hold_error"][:, i].abs(), holding)
            put(f"Stop/Holding/{leg}/policy_residual_rad", s["wheel_residual"][:, i], holding)
            put(f"Stop/Holding/{leg}/policy_residual_abs_rad", s["wheel_residual"][:, i].abs(), holding)
        torque_square, torque_abs = s["torque"].square(), s["torque"].abs()
        joint_speed_abs = s["joint_velocity"].abs()
        for group, joints, offset in (
            ("Legs", tuple(f"{leg}/{joint}" for leg in LEGS for joint in ("hipx", "hipy", "knee")), 0),
            ("Wheels", LEGS, 12),
        ):
            for i, joint in enumerate(joints):
                j = offset + i
                for key, value in (
                    ("torque_rms_nm", torque_square[:, j]),
                    ("torque_peak_nm", torque_abs[:, j]),
                    ("speed_signed_radps", s["joint_velocity"][:, j]),
                    ("speed_abs_radps", joint_speed_abs[:, j]),
                    ("torque_clipped_fraction", s["clipped"][:, j]),
                    ("torque_static_limit_fraction", s["torque_fraction"][:, j]),
                ):
                    put(f"Actuation/{group}/{joint}/{key}", value)
        delta = (s["action"] - self.previous_action).square().mean(1)
        torque_jump = (s["torque"][:, 12:] - self.previous_wheel_torque).abs().amax(1)
        for key, value in (
            ("action_delta_rms", delta),
            ("wheel_target_jump_peak_rad", s["target_jump"].abs().amax(1)),
            ("unclipped_torque_target_jump_peak_nm", s["torque_target_jump"].abs().amax(1)),
            ("sampled_applied_wheel_torque_jump_peak_nm", torque_jump),
        ):
            put(f"Actuation/{key}", value, self.have_previous)
            put(f"Transition/{key}", value, self.have_previous & self.pending_transition)
        put("Transition/count", self.pending_transition.float())
        for key in (
            "support_wheels",
            "load_imbalance_fraction",
            "ground_plane_residual_m",
            "ground_slope_approx_deg",
            "body_ground_normal_angle_approx_deg",
            "ground_plane_valid_fraction",
        ):
            put(f"Contact/{key}", s[key])
        for i, leg in enumerate(LEGS):
            put(f"Contact/{leg}/force_norm_n", s["force_norm"][:, i])
            put(f"Contact/{leg}/tangent_speed_approx_mps", s["slip_approx"][:, i], s["contact"][:, i])
            put(f"Contact/{leg}/holding_tangent_speed_approx_mps", s["slip_approx"][:, i], s["contact"][:, i] & holding)
        physical_finite = torch.isfinite(torch.cat((s["position"], velocity, s["torque"], s["leg_error"]), 1)).all(1)
        put("Failure/nonfinite_physical_sample_count", (~physical_finite).float())
        self.add(entries)
        self.previous_position[valid] = s["position"][valid, :2]
        self.previous_action[valid] = s["action"][valid]
        self.previous_wheel_torque[valid] = s["torque"][valid, 12:]
        self.previous_yaw[valid] = s["yaw"][valid]
        self.have_previous |= valid
        self.pending_transition.zero_()

    def _sample_posture(self, s, tracking, leg_abs, dt, put):
        yaw = s["command"][:, 2]
        command_masks = (
            ~s["stop"] & (yaw.abs() < 0.10),
            tracking["PureYaw"] & (yaw > 0),
            tracking["PureYaw"] & (yaw < 0),
            tracking["Combined"] & (yaw > 0),
            tracking["Combined"] & (yaw < 0),
            s["stop"],
        )
        groups = [
            (f"Posture/ByCommand/{name}", POSTURE_COMMAND_LEG_FIELDS, mask)
            for name, mask in zip(POSTURE_COMMANDS, command_masks, strict=True)
        ] + [
            (
                f"Posture/ByTerrain/{terrain}/{maneuver}",
                POSTURE_TERRAIN_LEG_FIELDS,
                (s["terrain_group"] == i) & tracking[maneuver],
            )
            for i, terrain in enumerate(self.terrain_names)
            for maneuver in POSTURE_TERRAIN_MANEUVERS
        ]
        centers = s["wheel_center_body_m"]
        if self.turn_detail:
            from .sensor_measurements import wheel_longitudinal_geometry

            geometry = wheel_longitudinal_geometry(centers)
            left, right, front, rear = geometry
            min_span, max_skew = self.turn_bounds
            outside = ((torch.minimum(left, right) < min_span) | (torch.maximum(front, rear) > max_skew)).float()
            finite = torch.isfinite(centers[:, :, 0]).all(1)
            yaw_error_sq = (s["velocity"][:, 2] - yaw).square()
            for prefix, _, mask in groups[1:5]:
                for field, metric in zip(TURN_GEOMETRY_FIELDS, geometry, strict=True):
                    put(f"{prefix}/{field}", metric, mask & finite)
                put(f"{prefix}/outside_fraction", outside, mask & finite)
                put(f"{prefix}/yaw_rmse_radps", yaw_error_sq, mask)
        outward = s["wheel_lateral_outward_offset_m"]
        joint_error_deg = leg_abs.reshape(-1, 4, len(LEG_JOINTS)).rad2deg()
        contact = s["contact"]
        force_valid = torch.isfinite(s["force_norm"])
        contact_fraction = torch.where(force_valid, contact.float(), torch.nan)
        four_contact = torch.where(force_valid.all(1), contact.all(1).float(), torch.nan)
        gap = s["wheel_ground_clearance_approx_m"].masked_fill(contact | ~force_valid, torch.nan)
        leg_values = {
            "lateral_outward_peak_m": outward.clamp_min(0.0),
            "lateral_inward_peak_m": (-outward).clamp_min(0.0),
            "contact_fraction": contact_fraction,
            **{f"wheel_center_body_{axis}_m": centers[:, :, j] for j, axis in enumerate("xyz")},
            **{f"{joint}_error_abs_deg": joint_error_deg[:, :, j] for j, joint in enumerate(LEG_JOINTS)},
            **{f"{joint}_error_peak_deg": joint_error_deg[:, :, j] for j, joint in enumerate(LEG_JOINTS)},
            "hipx_torque_rms_nm": s["torque"][:, :12:3].square(),
            "clearance_when_unloaded_peak_approx_m": gap,
        }
        rate_square = s["gyro"][:, :2].square().sum(1)
        step_seconds = torch.full_like(rate_square, dt)
        roll, pitch = s["roll_pitch"].abs().rad2deg().unbind(1)
        for prefix, fields, mask in groups:
            put(f"{prefix}/seconds", step_seconds, mask)
            put(f"{prefix}/roll_abs_deg", roll, mask)
            put(f"{prefix}/pitch_abs_deg", pitch, mask)
            put(f"{prefix}/roll_pitch_rate_rms_radps", rate_square, mask)
            put(f"{prefix}/four_contact_fraction", four_contact, mask)
            put(f"{prefix}/terrain_level_mean", s["terrain_level"], mask)
            for field in fields:
                for i, leg in enumerate(LEGS):
                    put(f"{prefix}/{leg}/{field}", leg_values[field][:, i], mask)

    def sample_stop_training(self, s, valid, origin, dt):
        stop, holding, recovery = s["stop"], s["mode"] == 2, s["mode"] == 3
        elapsed = s["position"].new_full(valid.shape, dt)
        turning = valid & ~stop & (s["command"][:, 2].abs() >= 0.10)
        entries = {
            "Stop/Holding/speed_rms_mps": (s["velocity"][:, :2].square().sum(1), valid & holding),
            "Tracking/Turning/four_contact_fraction": (s["contact"].all(1).float(), turning),
            "Tracking/Turning/min_vertical_load_n": (s["min_vertical_load"], turning),
            "Tracking/Turning/yaw_rmse_radps": ((s["velocity"][:, 2] - s["command"][:, 2]).square(), turning),
            "Tracking/Turning/seconds": (elapsed, turning),
        }
        groups = [(f"Origin/{name}", origin == i) for i, name in enumerate(self.stop_origins)]
        groups += [(f"Terrain/{name}", s["terrain_group"] == i) for i, name in enumerate(self.terrain_names)]
        for group, exposed in groups:
            for name, state in (("stop", stop), ("holding", holding), ("recovery", recovery)):
                entries[f"Stop/Training/{group}/{name}_seconds"] = (elapsed, valid & exposed & state)
        self.add(entries)

    def transition(self, s, previous_state, causes, origin=None):
        """Called AFTER command/controller update, at the boundary of the next interval."""
        stop, mode = s["stop"], s["mode"]
        holding, recovery = mode == 2, mode == 3
        start = stop & ~self.active
        end = ~stop & self.active
        enter = holding & (previous_state != 2)
        returned = enter & (previous_state == 3)
        recover = recovery & (previous_state == 2)
        leave_hold = (previous_state == 2) & ~holding
        ones = self.stop_age.new_ones(len(stop))
        entries = {}

        def event(name, value, mask):
            entries[name] = (value, mask)

        if self.turn_detail and origin is not None:
            first = stop & enter & (~self.seen_hold | start)
            for i, name in enumerate(STOP_ORIGINS[4:], 4):
                selected = origin == i
                prefix = f"Stop/Training/Origin/{name}/"
                event(prefix + "stops", ones, start & selected)
                event(prefix + "first_entries", ones, first & selected)
                event(prefix + "first_latency_s", self.stop_age, first & selected)
                event(prefix + "recoveries", ones, recover & selected)
                event(prefix + "early_recoveries", ones, recover & selected & (self.hold_age <= 0.500001))
                event(prefix + "returns", ones, returned & selected)
        event("Stop/Events/segments_started", ones, start)
        event("Stop/Events/segments_completed", ones, end)
        event("Stop/Events/segments_without_holding", ones, end & ~self.seen_hold)
        for key, value in (
            ("duration_s", self.stop_age),
            ("final_displacement_m", (s["position"][:, :2] - self.stop_origin).norm(dim=1)),
            ("path_length_m", self.path),
            ("max_displacement_m", self.max_drift),
            ("yaw_change_abs_rad", self.stop_yaw.abs()),
        ):
            event(f"Stop/WholeSegment/{key}", value, end)
        event("Stop/Entry/first_holding_latency_s", self.stop_age, enter & ~self.seen_hold & ~start)
        event("Stop/Events/holding_entries", ones, enter)
        event("Stop/Entry/entry_speed_mps", s["velocity"][:, :2].norm(dim=1), enter)
        event("Stop/Entry/entry_wheel_speed_abs_radps", s["joint_velocity"][:, 12:].abs().amax(1), enter)
        event("Stop/Entry/entry_tilt_deg", s["roll_pitch"].abs().amax(1).rad2deg(), enter)
        event("Stop/Holding/dwell_completed_s", self.hold_age, leave_hold)
        event("Stop/Events/holding_exits_move", ones, leave_hold & ~stop)
        event("Stop/Events/recovery_entries", ones, recover)
        event("Stop/Events/recovery_returned", ones, returned)
        event("Stop/Events/recovery_interrupted_move", ones, (previous_state == 3) & ~stop)
        event("Stop/Recovery/holding_dwell_before_recovery_s", self.hold_age, recover)
        for i, key in enumerate(("gyro", "wheel", "displacement", "tilt")):
            event(f"Stop/Recovery/cause_{key}_count", ones, recover & causes[:, i])
        for key, value in (
            ("duration_s", self.recovery_age),
            ("max_tilt_deg", self.recovery_peak_tilt),
            ("max_displacement_m", self.recovery_max_drift),
        ):
            event(f"Stop/Recovery/{key}", value, returned)
        self.add(entries)
        self.stop_origin[start] = s["position"][start, :2]
        self.previous_position[start] = s["position"][start, :2]
        self.previous_yaw[start] = s["yaw"][start]
        self.stop_age[start | end] = 0
        self.path[start | end] = 0
        self.max_drift[start | end] = 0
        self.stop_yaw[start | end] = 0
        self.seen_hold[start | end] = False
        self.seen_hold |= enter
        self.hold_origin[enter] = s["position"][enter, :2]
        self.hold_age[enter | leave_hold] = 0
        self.hold_yaw[enter | leave_hold] = 0
        self.recovery_origin[recover] = s["position"][recover, :2]
        self.recovery_age[recover | returned] = 0
        self.recovery_peak_tilt[recover] = s["roll_pitch"][recover].abs().amax(1).rad2deg()
        self.recovery_max_drift[recover | returned] = 0
        self.pending_transition |= previous_state != mode
        self.previous_state.copy_(mode)
        self.active.copy_(stop)
        self.last_causes.copy_(causes & recover[:, None])

    def reset(self, ids, terminated=None, timeout=None, real_episode=None):
        """Export before clearing. Ongoing stop/recovery events are censored, not failures."""
        observed = self.counts[:, self.index["Exposure/observed_seconds"]] > 0
        if real_episode is not None:
            observed = real_episode
        chosen = torch.zeros_like(observed)
        chosen[ids] = observed[ids]
        ones = self.stop_age.new_ones(len(observed))
        entries = {
            "Stop/Events/segments_censored_reset": (ones, chosen & self.active),
            "Stop/Events/recovery_censored_reset": (ones, chosen & (self.previous_state == 3)),
            "Failure/reset_count": (ones, chosen),
        }
        for name, value in (("terminated", terminated), ("timeout", timeout)):
            if value is not None:
                entries[f"Failure/{name}_count"] = (ones, chosen & value)
        self.add(entries)
        eligible = torch.ones(len(ids), 1, dtype=torch.bool, device=self.sums.device)
        if real_episode is not None:
            eligible = observed[ids, None]
        raw = {
            "_diagnostic_raw/sums": torch.where(eligible, self.sums[ids], 0.0).sum(0),
            "_diagnostic_raw/counts": torch.where(eligible, self.counts[ids], 0.0).sum(0),
            "_diagnostic_raw/peaks": torch.where(eligible, self.peaks[ids], -torch.inf).amax(0)
            if len(ids)
            else self.peaks.new_full((len(self.names),), -torch.inf),
        }
        self.sums[ids] = 0
        self.counts[ids] = 0
        self.peaks[ids] = -torch.inf
        for name in ("active", "seen_hold", "pending_transition", "have_previous"):
            getattr(self, name)[ids] = False
        self.previous_state[ids] = 1
        self.last_causes[ids] = False
        for name in (
            "stop_age",
            "hold_age",
            "recovery_age",
            "path",
            "max_drift",
            "recovery_peak_tilt",
            "recovery_max_drift",
            "stop_yaw",
            "hold_yaw",
        ):
            getattr(self, name)[ids] = 0
        return raw

    def reduce(self, sums, counts, peaks):
        """Single vectorized host transfer per iteration; absent conditions stay absent."""
        means = sums / counts.clamp_min(1)
        values = torch.stack((sums, counts, peaks, means)).detach().cpu()
        result = {}
        for i, (name, kind) in enumerate(zip(self.names, self.kinds, strict=True)):
            count = values[1, i].item()
            result[f"Samples/{name}"] = count
            if kind == "sum":
                result[name] = values[0, i].item()
            elif count:
                value = values[2 if kind == "max" else 3, i].item()
                result[name] = max(value, 0.0) ** 0.5 if kind == "rms" else value
        observed = result.get("Exposure/observed_seconds", 0)
        stopped = result.get("Exposure/stop_seconds", 0)
        for mode in MODES:
            denominator = observed if mode == "Moving" else stopped
            if denominator:
                result[f"State/{mode}/fraction_of_{'observed' if mode == 'Moving' else 'stop'}"] = (
                    result[f"State/{mode}/seconds"] / denominator
                )
        aliases = {
            "Overview/Tracking/vx_rmse_mps": "Tracking/Moving/vx_mps/rmse",
            "Overview/Tracking/yaw_rmse_radps": "Tracking/Moving/yaw_radps/rmse",
            "Overview/Stop/holding_speed_mps": "Stop/Holding/speed_mps",
            "Overview/Stop/segment_final_displacement_m": "Stop/WholeSegment/final_displacement_m",
            "Overview/Transition/first_holding_latency_s": "Stop/Entry/first_holding_latency_s",
            "Overview/Posture/tilt_peak_deg": "Posture/All/tilt_peak_deg",
        }
        for alias, source in aliases.items():
            if source in result:
                result[alias] = result[source]
                result[f"Samples/{alias}"] = result[f"Samples/{source}"]
        if stopped:
            result["Overview/Transition/recovery_per_stop_minute"] = (
                result["Stop/Events/recovery_entries"] / stopped * 60
            )
        recovery = result["Stop/Events/recovery_entries"]
        if recovery:
            result["Stop/Recovery/returned_fraction_of_entries"] = result["Stop/Events/recovery_returned"] / recovery
        completed = result["Stop/Events/segments_completed"]
        if completed:
            result["Stop/Entry/completed_segments_without_holding_fraction"] = (
                result["Stop/Events/segments_without_holding"] / completed
            )
        clip_ids = [i for i, name in enumerate(self.names) if name.endswith("/torque_clipped_fraction")]
        clip_count = values[1, clip_ids].sum().item()
        if clip_count:
            result["Overview/Actuation/torque_clipped_fraction"] = values[0, clip_ids].sum().item() / clip_count
        limit_ids = [i for i, name in enumerate(self.names) if name.endswith("/torque_static_limit_fraction")]
        finite_peaks = values[2, limit_ids]
        finite_peaks = finite_peaks[torch.isfinite(finite_peaks)]
        if len(finite_peaks):
            result["Overview/Actuation/torque_static_limit_peak_fraction"] = finite_peaks.max().item()
        resets = result["Failure/reset_count"]
        if resets:
            result["Overview/Failure/terminated_fraction"] = result["Failure/terminated_count"] / resets
        return result

    def write_schema(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / "sensor_metrics_schema.json").write_text(
            json.dumps(
                {
                    "schema": "s10_passive_metrics_1",
                    "aggregation": (
                        "completed-episode samples/events pooled per PPO logging iteration; counts alongside values"
                    ),
                    "sampling": "policy rate, terminal/reset intervals excluded; detailed physics trace is separate",
                    "missing": "omit scalar when sample count is zero; never replace missing events by zero duration",
                    "metrics": dict(zip(self.names, self.kinds, strict=True)),
                },
                indent=2,
            )
            + "\n"
        )


_LIVE_CONSOLE = (
    "after_motion_natural_hold",
    "recovery",
    "returned",
    "terminated_count",
    "full_entries",
    "leg_releases",
    "full_seconds",
)

# These rollout counters are additive. Keep all other events (including a
# representative peak-torque example), overview, PPO and rewards at full rate.
_WINDOW_COUNTERS = ("gait_leg_", "knee_", "capture_detail_", "shape_", "stride_", "lateral_")


class SensorMetricsLogger:
    """Delegate PPO logging unchanged; pool diagnostics and print overview only."""

    def __init__(self, logger, metrics):
        self.wrapped = logger
        self.metrics = metrics
        self.ppo = None
        self.coverage = None
        self._last_raw = None
        self.detail_period = 25 if getattr(metrics, "revision", 0) in (26, 27, 28) else 1
        self._pending = None
        self._counters = {}
        self._last_iteration = None
        self._first_iteration = None

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def _write_detail(self, detail, iteration):
        for key, value in detail.items():
            if not key.startswith(("Overview/", "Samples/Overview/")):
                self.wrapped.writer.add_scalar(PREFIX + key, value, iteration)

    def flush_diagnostics(self):
        """Flush partial windows on completion or an orderly interruption."""
        if self._pending is not None:
            self._write_detail(self.metrics.reduce(*self._pending), self._last_iteration)
            self._pending = None
        for tag, total in self._counters.items():
            self.wrapped.writer.add_scalar(tag, total, self._last_iteration)
        self._counters.clear()

    def stop_logging_writer(self):
        self.flush_diagnostics()
        return self.wrapped.stop_logging_writer()

    def process_env_step(self, rewards, dones, extras, intrinsic_rewards=None):
        # Lab retains extras['log'] between resets. Count each raw reset batch once,
        # including when the same dictionary survives across PPO iterations.
        key = "episode" if "episode" in extras else "log"
        if key in extras:
            info = extras[key]
            raw = info.get(RAW_PREFIX + "sums")
            if raw is not None:
                if raw is self._last_raw:
                    # The entire reset payload is stale, including rewards and termination flags.
                    retained = (
                        {} if self.ppo is not None else {k: v for k, v in info.items() if not k.startswith(RAW_PREFIX)}
                    )
                    extras = {**extras, key: retained}
                self._last_raw = raw
        return self.wrapped.process_env_step(rewards, dones, extras, intrinsic_rewards)

    def log(self, *args, **kwargs):
        raw = {name: [] for name in ("sums", "counts", "peaks")}
        clean = []
        for ep in self.wrapped.ep_extras:
            clean.append({k: v for k, v in ep.items() if not k.startswith(RAW_PREFIX)})
            for name in raw:
                if RAW_PREFIX + name in ep:
                    raw[name].append(ep[RAW_PREFIX + name])
        detail = {}
        batch = None
        if raw["sums"]:
            batch = (
                torch.stack(raw["sums"]).sum(0),
                torch.stack(raw["counts"]).sum(0),
                torch.stack(raw["peaks"]).amax(0),
            )
            if self.detail_period > 1:
                batch = torch.stack(batch).detach().cpu().double()
            detail = self.metrics.reduce(*batch)
            clean.append({PREFIX + k: v for k, v in detail.items() if k.startswith("Overview/")})
        version = "V20" if getattr(self.metrics, "turn_detail", False) else "V19"
        if getattr(self.metrics, "full_detail", False):
            version = f"V{getattr(self.metrics, 'revision', 21)}"
        if getattr(self.metrics, "stage2", False):
            version = "Stage2"
        live = self.coverage.iteration_events() if self.coverage is not None and self.coverage.enabled else {}
        if live:
            live["terminated_count"] = detail.get("Failure/terminated_count", 0.0)
            live["timeout_count"] = detail.get("Failure/timeout_count", 0.0)
            live["reset_count"] = detail.get("Failure/reset_count", 0.0)
            clean.append({version + "/Events/" + name: value for name, value in live.items() if name in _LIVE_CONSOLE})
        self.wrapped.ep_extras[:] = clean
        if self.ppo is not None and "action_std" in kwargs and "active_std" in self.ppo.update_stats:
            kwargs["action_std"] = torch.tensor([self.ppo.update_stats["active_std"]])
        result = self.wrapped.log(*args, **kwargs)
        if self.wrapped.writer is not None:
            iteration = args[0] if args else kwargs["it"]
            if self.ppo is not None:
                for name, value in self.ppo.update_stats.items():
                    tag = name if name.startswith("Stage2/PPO/") else version + "/PPO/" + name
                    self.wrapped.writer.add_scalar(tag, value, iteration)
            for name, value in live.items():
                if name not in _LIVE_CONSOLE:
                    tag = version + "/Events/" + name
                    if name.startswith("unified/"):
                        tag = "Stage2/" + name.removeprefix("unified/")
                    if self.detail_period > 1 and name.startswith((*_WINDOW_COUNTERS, "unified/")):
                        self._counters[tag] = self._counters.get(tag, 0.0) + value
                    else:
                        self.wrapped.writer.add_scalar(tag, value, iteration)
            for key, value in detail.items():
                if key.startswith("Samples/Overview/"):
                    self.wrapped.writer.add_scalar(PREFIX + key, value, iteration)
            if self.detail_period == 1:
                self._write_detail(detail, iteration)
            else:
                if batch is not None:
                    if self._pending is None:
                        self._pending = batch
                    else:
                        self._pending[:2].add_(batch[:2])
                        torch.maximum(self._pending[2], batch[2], out=self._pending[2])
                if self._first_iteration is None:
                    self._first_iteration = iteration
                self._last_iteration = iteration
                # Episode reports use absolute 500-step bins. Live event reports
                # start at this run's first iteration, including after a resume.
                if (iteration + 1) % self.detail_period == 0 or (iteration + 1 - self._first_iteration) % 500 == 0:
                    self.flush_diagnostics()
        return result
