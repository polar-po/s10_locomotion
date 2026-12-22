"""In-memory training coverage for the V19 stop scenarios."""

import torch

from s10_locomotion.sensor_measurements import tensor

SCENARIOS = ("주행 전용", "주행 후 정지", "초기 자연 정지", "Holding 전용", "외란 후 정지 유지", "외란 후 재출발")
SURFACES = ("평탄", "요철", "경사", "경계·혼합", "미판정")
GUARDS = ("quiet", "joints", "mean", "applied", "alignment", "wheels")
FULL_FIELDS = (
    "guard_seconds",
    *(f"fail_{name}_seconds" for name in GUARDS),
    "full_entries",
    "leg_releases",
    "full_recoveries",
    "full_restarts",
    "full_pushes",
    "full_seconds",
    "full_distance",
    "full_downhill",
    "blocked_seconds",
    "ready_seconds",
    "adjust_leg_torque",
    "adjust_wheel_torque",
    "full_leg_torque",
    "full_wheel_torque",
    "adjust_slip",
    "adjust_slip_seconds",
    "full_slip",
    "full_slip_seconds",
)
FIELDS = (
    "spawn",
    "first_support",
    "slope_requested",
    "slope_spawn",
    "xy_pos_pos",
    "xy_pos_neg",
    "xy_neg_pos",
    "xy_neg_neg",
    "heading_up",
    "heading_cross1",
    "heading_down",
    "heading_cross2",
    "natural_stop",
    "natural_hold",
    "entry_time",
    "prepared_hold",
    "slope_to_flat",
    "slope_to_slope",
    "holding_seconds",
    "hold_distance",
    "hold_downhill",
    "push_assigned",
    "push_applied",
    "push_recovery",
    "same_stop_recovery",
    "recovery",
    "returned",
    "return_time",
    "returned_stable",
    "push_returned",
    "push_return_time",
    "push_returned_stable",
    "push_reset",
    "restart_during_recovery",
    "move_seconds",
    "vx_square_seconds",
    "yaw_square_seconds",
    "turn_seconds",
    "four_contact_turn_seconds",
)


class StopCoverage:
    FLAT, ROUGH, SLOPE, MIXED, UNKNOWN = range(len(SURFACES))

    def __init__(self, env):
        self.env = env
        self.names = FIELDS + FULL_FIELDS if getattr(env.cfg, "stage1_revision", 0) in (21, 22) else FIELDS
        self.values = torch.zeros(
            (len(self.names), 3, len(SCENARIOS) * len(SURFACES)), dtype=torch.float64, device=env.device
        )
        self.episode_window = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.fields = {name: i for i, name in enumerate(self.names)}
        self.enabled = False
        self.live = {"bad_orientation_count": torch.zeros((), device=env.device, dtype=torch.long)}
        if getattr(env.cfg, "stage1_revision", 0) == 22:
            self.mix = torch.zeros(2, 4, dtype=torch.float64, device=env.device)
            for i, name in enumerate(("usual", "action", "sensor", "both")):
                self.live[f"{name}_holding_seconds"] = self.mix[0, i]
                self.live[f"{name}_full_seconds"] = self.mix[1, i]
            for name in ("slow_releases", "full_peak_integral", "adjust_peak_integral"):
                self.live[name] = self.mix.new_zeros(())
        self._previous = None
        self.start_step = 0
        self.total_steps = 1

    def start(self, total_steps):
        self.values.zero_()
        self._previous = None
        for counter in self.live.values():
            counter.zero_()
        self.start_step = self.env.common_step_counter
        self.total_steps = total_steps
        self.enabled = True

    def iteration_events(self):
        """Deltas include unfinished episodes. Counts refer to event time, not reset time."""
        by_scenario = self.values.view(len(self.names), 3, len(SCENARIOS), len(SURFACES)).sum((1, 3))
        values = {
            name: by_scenario[self.fields[name]].sum()
            for name in (
                "prepared_hold",
                "recovery",
                "returned",
                "returned_stable",
                "push_applied",
                "push_recovery",
                "push_returned",
                "push_reset",
                "restart_during_recovery",
                "holding_seconds",
            )
        }
        for prefix, scenario in (("initial", 2), ("after_motion", 1)):
            for name in ("natural_stop", "natural_hold"):
                values[f"{prefix}_{name}"] = by_scenario[self.fields[name], scenario]
        if "full_entries" in self.fields:
            for key in FULL_FIELDS:
                values[key] = by_scenario[self.fields[key]].sum()
        values.update(self.live)
        totals = torch.stack(list(values.values()))
        delta = totals if self._previous is None else totals - self._previous
        self._previous = totals
        return dict(zip(values, delta.tolist(), strict=True))

    def add(self, field, scenario, surface, windows, value=None):
        if not self.enabled:
            return
        bucket = windows * len(SCENARIOS) * len(SURFACES) + scenario * len(SURFACES) + surface
        if value is None:
            value = torch.ones_like(scenario, dtype=self.values.dtype)
        self.values[self.fields[field]].flatten().index_add_(0, bucket, value.to(self.values.dtype))

    def event(self, field, term, mask, value=None, *, surface=None):
        if not self.enabled:
            return
        surface = term.surface if surface is None else surface
        weight = mask.float() if value is None else torch.where(mask, value, 0.0)
        self.add(field, term.scenario, surface, self.episode_window, weight)

    def spawn(self, ids, scenario, terrain, bank, requested, qualified, xy):
        if not self.enabled:
            return
        self.episode_window[ids] = min(2, (self.env.common_step_counter - self.start_step) * 3 // self.total_steps)
        windows = self.episode_window[ids]
        surface = torch.where(qualified, self.SLOPE, torch.where(terrain == 1, self.ROUGH, self.FLAT))
        self.add("spawn", scenario, surface, windows)
        self.add("slope_requested", scenario[requested], surface[requested], windows[requested])
        self.add("slope_spawn", scenario[qualified], surface[qualified], windows[qualified])
        quadrant = 2 * (xy[:, 0] < 0).long() + (xy[:, 1] < 0).long()
        for i, name in enumerate(("xy_pos_pos", "xy_pos_neg", "xy_neg_pos", "xy_neg_neg")):
            use = quadrant == i
            self.add(name, scenario[use], surface[use], windows[use])
        for i, name in enumerate(("heading_up", "heading_cross1", "heading_down", "heading_cross2")):
            use = qualified & (bank == i)
            self.add(name, scenario[use], surface[use], windows[use])

    def surface_label(self, term, snapshot):
        gen = self.env.scene.terrain.cfg.terrain_generator
        wheels = tensor(term.robot.data.body_pos_w)[:, term.wheel_ids, :2]
        size = wheels.new_tensor(gen.size)
        shape = wheels.new_tensor((gen.num_rows, gen.num_cols))
        tile = ((wheels + size * shape / 2) / size).floor().long()
        in_bounds = ((tile >= 0) & (tile < shape)).all(dim=(1, 2))
        same_tile = (tile == tile[:, :1]).all(dim=(1, 2))
        kind = term._diagnostic_terrain_columns[tile[:, 0, 1].clamp(0, gen.num_cols - 1)]
        slope, residual = snapshot["ground_slope_approx_deg"], snapshot["ground_plane_residual_m"]
        valid = in_bounds & torch.isfinite(slope) & torch.isfinite(residual) & (snapshot["contact"].sum(dim=1) >= 3)
        label = torch.where(
            (kind == 1) & (residual >= 0.002),
            self.ROUGH,
            torch.where(residual > 0.01, self.MIXED, torch.where(slope >= 2.0, self.SLOPE, self.FLAT)),
        )
        label = torch.where(same_tile, label, self.MIXED)
        return torch.where(valid, label, self.UNKNOWN)

    def sample(self, term, snapshot, valid):
        dt = self.env.step_dt
        holding = valid & term.controller.holding
        moving = valid & ~term.stop
        turning = moving & (snapshot["command"][:, 2].abs() >= 0.10)
        step = snapshot["position"].new_full(valid.shape, dt)
        velocity_xy = tensor(term.robot.data.root_lin_vel_w)[:, :2]
        downhill = snapshot["ground_downhill_xy"]
        slope = holding & (term.surface == self.SLOPE) & torch.isfinite(downhill).all(dim=1)
        along_slope = (velocity_xy * downhill).sum(dim=1) / downhill.norm(dim=1).clamp_min(1e-6)
        self.event("holding_seconds", term, holding, step)
        self.event("hold_distance", term, holding, velocity_xy.norm(dim=1) * dt)
        self.event("hold_downhill", term, slope, along_slope * dt)
        if hasattr(term, "full_hold"):
            h = term.full_hold
            full = holding & h.active
            self.event("full_seconds", term, full, step)
            self.event("full_distance", term, full, velocity_xy.norm(dim=1) * dt)
            self.event("full_downhill", term, full & slope, along_slope * dt)
            eligible = holding & (h.age >= h.minimum) & (~full | h.entered)
            self.event("guard_seconds", term, eligible, step)
            for i, name in enumerate(GUARDS):
                self.event(f"fail_{name}_seconds", term, eligible & ~h.checks[:, i], step)
            self.event("ready_seconds", term, holding & h.ready_motion, step)
            self.event("blocked_seconds", term, holding & h.ready_motion & (h.span < h.p["min_span_m"]), step)
            torque = snapshot["torque"].abs()
            if hasattr(self, "mix"):
                group = term.noise_group.long()
                self.mix[0].scatter_add_(0, group, holding.double() * dt)
                self.mix[1].scatter_add_(0, group, full.double() * dt)
                peak = torque[:, :12].amax(1)
                self.live["full_peak_integral"].add_((peak * full).sum() * dt)
                self.live["adjust_peak_integral"].add_((peak * (holding & ~full)).sum() * dt)
            slip = torch.nanmean(snapshot["slip_approx"], 1)
            for label, mask in (("adjust", holding & ~full), ("full", full)):
                self.event(label + "_leg_torque", term, mask, torque[:, :12].mean(1) * dt)
                self.event(label + "_wheel_torque", term, mask, torque[:, 12:].mean(1) * dt)
                self.event(label + "_slip", term, mask & torch.isfinite(slip), slip * dt)
                self.event(label + "_slip_seconds", term, mask & torch.isfinite(slip), step)
        self.event("move_seconds", term, moving, step)
        self.event(
            "vx_square_seconds", term, moving, (snapshot["velocity"][:, 0] - snapshot["command"][:, 0]).square() * dt
        )
        self.event(
            "yaw_square_seconds", term, moving, (snapshot["velocity"][:, 2] - snapshot["command"][:, 2]).square() * dt
        )
        self.event("turn_seconds", term, turning, step)
        self.event("four_contact_turn_seconds", term, turning, snapshot["contact"].all(dim=1).float() * dt)

    def report(self):
        values = self.values.transpose(0, 1).detach().cpu()

        def ratio(a, b):
            return f"{a:.0f}/{b:.0f}" if b > 0 else "—"

        def mean(a, b, root=False):
            if b <= 0:
                return "—"
            return f"{(a / b) ** (0.5 if root else 1):.3f}"

        rows = [
            "",
            f"## V{self.env.cfg.stage1_revision} 지지면별 학습 경험",
            "",
            "구간은 에피소드 시작 시점 기준이다. 스폰은 배정 지점, 첫 지지는 접촉 확인 뒤의 지지면이다. "
            "진행 중인 에피소드도 포함한다. 초기 자연 정지는 진입 전 첫 지지면으로 보완하고, "
            "이동 후 정지는 명령 시점의 지지면으로 집계한다.",
            "",
            "| 구간 | 시나리오 | 지지면 | 스폰/첫 지지 | 자연 정지/진입 | 진입 평균 s | 준비 진입 | "
            "Holding s | Holding 이동 m | 경사 아래 변위 m |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        timings = ("초반", "중반", "후반")
        for w, label in enumerate(timings):
            for s, scenario in enumerate(SCENARIOS):
                for g, surface in enumerate(SURFACES):
                    a = values[w, :, s * len(SURFACES) + g]
                    v = dict(zip(self.names, a.tolist(), strict=True))
                    if not any(
                        v[k] for k in ("spawn", "first_support", "natural_stop", "natural_hold", "holding_seconds")
                    ):
                        continue
                    rows.append(
                        f"| {label} | {scenario} | {surface} | {v['spawn']:.0f}/{v['first_support']:.0f} | "
                        f"{v['natural_stop']:.0f}/{v['natural_hold']:.0f} | "
                        f"{mean(v['entry_time'], v['natural_hold'])} | {v['prepared_hold']:.0f} | "
                        f"{v['holding_seconds']:.1f} | {v['hold_distance']:.2f} | {v['hold_downhill']:.2f} |"
                    )
        rows.extend(
            (
                "",
                "| 구간 | 시나리오 | 외란 배정/적용 | 외란 Recovery | 복귀/정지 유지 Recovery | "
                "복귀 평균 s | 복귀 후 0.5초 유지 | 외란 회복 중 재출발 | 리셋 | 관측 중 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            )
        )
        for w, label in enumerate(timings):
            for s, scenario in enumerate(SCENARIOS):
                a = values[w, :, s * len(SURFACES) : (s + 1) * len(SURFACES)].sum(-1)
                v = dict(zip(self.names, a.tolist(), strict=True))
                if not (v["push_assigned"] or v["push_applied"] or v["push_recovery"]):
                    continue
                rows.append(
                    f"| {label} | {scenario} | {v['push_assigned']:.0f}/{v['push_applied']:.0f} | "
                    f"{v['push_recovery']:.0f} | {ratio(v['push_returned'], v['same_stop_recovery'])} | "
                    f"{mean(v['push_return_time'], v['push_returned'])} | {v['push_returned_stable']:.0f} | "
                    f"{v['restart_during_recovery']:.0f} | {v['push_reset']:.0f} | "
                    f"{v['push_recovery'] - v['push_returned'] - v['restart_during_recovery'] - v['push_reset']:.0f} |"
                )
        rows.extend(
            (
                "",
                "| 구간 | 요청 경사/선택 | XY 사분면 스폰 | 경사 방향별 스폰 (오르막·횡·내리막·횡) | "
                "경사 정지→경사/평탄 Holding | 주행 전용 vx/yaw RMS | 주행 전용 회전 네 바퀴 접촉 |",
                "|---|---:|---|---|---:|---:|---:|",
            )
        )
        for w, label in enumerate(timings):
            v = dict(zip(self.names, values[w].sum(-1).tolist(), strict=True))
            move = dict(zip(self.names, values[w, :, : len(SURFACES)].sum(-1).tolist(), strict=True))
            xy_counts = " / ".join(f"{v[k]:.0f}" for k in ("xy_pos_pos", "xy_pos_neg", "xy_neg_pos", "xy_neg_neg"))
            headings = " / ".join(
                f"{v[k]:.0f}" for k in ("heading_up", "heading_cross1", "heading_down", "heading_cross2")
            )
            vx = mean(move["vx_square_seconds"], move["move_seconds"], root=True)
            yaw = mean(move["yaw_square_seconds"], move["move_seconds"], root=True)
            four = mean(move["four_contact_turn_seconds"], move["turn_seconds"])
            rows.append(
                f"| {label} | {v['slope_requested']:.0f}/{v['slope_spawn']:.0f} | {xy_counts} | {headings} | "
                f"{v['slope_to_slope']:.0f}/{v['slope_to_flat']:.0f} | {vx}/{yaw} | {four} |"
            )
        if "full_entries" in self.fields:
            rows.extend(
                (
                    "",
                    f"### V{self.env.cfg.stage1_revision} 다리 PD 인계",
                    "",
                    "진입과 해제는 반복을 포함한다. 조정은 바퀴만 Holding인 구간이다. "
                    "각 쌍은 조정 중 / 다리 고정 후 시간 가중 평균이다. 미끄럼은 유효 접촉점 근사값이다.",
                    "",
                    "| 구간 | 지지면 | 진입 | 다리 해제 / Recovery / 재출발 | 고정 중 외란 | 형상 대기 s | "
                    "조정 / 고정 s | 고정 중 경사 아래 m | 수평 속도 m/s | 접촉점 속도 m/s | "
                    "다리 토크 Nm | 바퀴 토크 Nm |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                )
            )
            for w, label in enumerate(timings):
                for g, surface in enumerate(SURFACES):
                    v = dict(zip(self.names, values[w, :, g :: len(SURFACES)].sum(1).tolist(), strict=True))
                    if v["holding_seconds"] <= 0:
                        continue
                    full = v["full_seconds"]
                    adjusting = v["holding_seconds"] - full
                    cells = [
                        label,
                        surface,
                        f"{v['full_entries']:.0f}",
                        f"{v['leg_releases']:.0f} / {v['full_recoveries']:.0f} / {v['full_restarts']:.0f}",
                        f"{v['full_pushes']:.0f}",
                        f"{v['blocked_seconds']:.1f}",
                        f"{adjusting:.1f} / {full:.1f}",
                        f"{v['full_downhill']:.3f}" if g == self.SLOPE and full else "—",
                        mean(v["hold_distance"] - v["full_distance"], adjusting)
                        + " / "
                        + mean(v["full_distance"], full),
                        mean(v["adjust_slip"], v["adjust_slip_seconds"])
                        + " / "
                        + mean(v["full_slip"], v["full_slip_seconds"]),
                    ]
                    for kind in ("leg_torque", "wheel_torque"):
                        cells.append(mean(v["adjust_" + kind], adjusting) + " / " + mean(v["full_" + kind], full))
                    rows.append("| " + " | ".join(cells) + " |")
        return rows
