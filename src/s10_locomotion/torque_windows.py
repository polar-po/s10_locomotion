"""Bounded 200 Hz event recorder. No simulator imports, training hooks or policy inputs."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .drive_diagnostics import JOINTS, MODES
from .torque_segments import MIN_RUN, SIDE, Burst, EpisodeStats, knee_masks

DT = 0.005
BLOCK = 20
SIZE = 2 * SIDE + BLOCK
LIMIT = 20.0


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def flip_mask(previous, current):
    return (previous * current < 0) & (previous.abs() > LIMIT) & (current.abs() > LIMIT)


class ReversalWindows:
    """Count every pair. Sample first onsets, sustained runs and non-reversing controls separately.

    One row per 5 ms before integration. Row t includes the force at the end of
    interval t-1. The paired reference is a different environment at the same tick.
    """

    def __init__(self, output, num_envs, device, capacity, seed, *, sample_controls=True):
        self.output = Path(output)
        self.directory = self.output / "windows"
        self.directory.mkdir()
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.rows = {}
        self.seen = set()
        self.pool = {"startup": [], "steady": []}
        self.candidates = {key: set() for key in self.pool}
        self.control_rng = np.random.default_rng([seed, 1])
        self.controls = {"hl": [], "hr": []}
        self.control_candidates = {"hl": 0, "hr": 0}
        self.sample_controls = sample_controls
        self.active = []
        self.copied_to = 0
        self.longest = []
        self.burst_count = 0
        self.tick = self.next_center = 0
        self.n = num_envs
        self.device = device
        self.episode = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.age = self.episode.clone()
        self.previous = torch.zeros((num_envs, 12), device=device)
        self.segments = EpisodeStats(self.previous)
        self.last_hit = torch.zeros_like(self.previous, dtype=torch.bool)
        self.hits = torch.zeros((SIZE, num_envs, 12), dtype=torch.bool, device=device)
        self.onsets = torch.zeros_like(self.hits)
        self.total = torch.zeros(12, dtype=torch.long, device=device)
        self.starts = self.total.clone()
        self.peak_run = self.total.clone()
        self.run = torch.zeros_like(self.previous, dtype=torch.long)
        self.comparisons = self.total.new_zeros(())
        self.nonfinite = self.total.new_zeros(())
        self.slices = {}

    def reset_done(self, done):
        """The terminal step is already recorded. Next sample belongs to a new episode."""
        done = done.bool().flatten()
        self.episode.add_(done.long())
        self.age.masked_fill_(done, 0)
        self.previous.masked_fill_(done[:, None], 0)
        self.last_hit.masked_fill_(done[:, None], False)
        self.run.masked_fill_(done[:, None], 0)

    def push(self, fields):
        torque = fields["leg_torque_applied"]
        hit = flip_mask(self.previous, torque)
        onset = hit & ~self.last_hit
        self.segments.add(fields, self.age, self.episode, hit, onset)
        self.run.add_(1).masked_fill_(~hit, 0)
        self.peak_run = torch.maximum(self.peak_run, self.run.amax(0))
        self.comparisons.add_((self.age > 0).sum())
        self.total.add_(hit.sum(0))
        self.starts.add_(onset.sum(0))
        self.previous.copy_(torque)
        self.last_hit.copy_(hit)
        slot = self.tick % SIZE
        self.hits[slot].copy_(hit)
        self.onsets[slot].copy_(onset)
        fields = dict(fields, episode=self.episode, age_ticks=self.age)
        columns = [v.reshape(self.n, -1) for v in fields.values()]
        if not self.slices:
            offset = 0
            for key, column in zip(fields, columns, strict=True):
                self.slices[key] = slice(offset, offset + column.shape[1])
                offset += column.shape[1]
            self.data = torch.empty((SIZE, self.n, offset), device=self.device, dtype=torch.float32)
        torch.cat(columns, dim=1, out=self.data[slot])
        self.nonfinite.add_((~torch.isfinite(self.data[slot])).sum())
        self.age.add_(1)
        self.tick += 1
        if self.tick - SIDE - self.next_center == BLOCK:
            self._harvest(self.tick - SIDE)

    def _harvest(self, end, final=False):
        if end <= self.next_center:
            return
        if self.next_center - SIDE < self.tick - SIZE and self.tick > SIZE:
            raise RuntimeError("Torque history overrun")
        times = torch.arange(self.next_center, end, device=self.device)
        slots = times % SIZE
        delta, env, axis = self.onsets.index_select(0, slots).nonzero(as_tuple=True)
        episodes = self.data[slots[delta], env, self.slices["episode"].start].long()
        age = self.data[slots[delta], env, self.slices["age_ticks"].start].long()
        centers = times[delta]
        qualify = (age >= SIDE) & (centers + MIN_RUN <= self.tick)
        for k in range(1, MIN_RUN):
            qualify &= self.hits[(centers + k) % SIZE, env, axis]
        candidates = torch.stack((centers, env, axis, episodes, age, qualify.long()), 1).cpu().tolist()
        selected = {}
        for t, e, a, episode, elapsed, sustained in candidates:
            if sustained:
                self.active.append(Burst(t, e, a, episode))
                self.burst_count += 1
            key = (e, episode)
            self.seen.add(key)
            group = "steady" if elapsed >= SIDE else "startup"
            if key in self.candidates[group]:
                continue
            self.candidates[group].add(key)
            count = len(self.candidates[group])
            pool = self.pool[group]
            capacity = self.capacity if group == "steady" else min(8, self.capacity)
            if len(pool) < capacity:
                pool.append(sum(map(len, self.pool.values())))
                slot = pool[-1]
            else:
                index = int(self.rng.integers(count))
                if index >= capacity:
                    continue
                slot = pool[index]
            selected[slot] = (t, e, a)
        for slot, (t, e, a) in selected.items():
            self._save(slot, t, e, a)
        self._extend_bursts(final)
        if self.sample_controls:
            self._controls(end)
        self.next_center = end

    def _extend_bursts(self, final):
        continuing = []
        for burst in self.active:
            begin = self.copied_to if burst.chunks else burst.tick - SIDE
            if begin < self.tick - SIZE:
                raise RuntimeError("Sustained run history overrun")
            slots = torch.arange(begin, self.tick, device=self.device) % SIZE
            values = self.data[slots, burst.env].cpu().numpy()
            hits = self.hits[slots, burst.env].cpu().numpy()
            burst.extend(values, hits, self.slices["episode"].start, final)
            if not burst.reason:
                continuing.append(burst)
                continue
            self.longest.append(burst)
            self.longest.sort(key=lambda r: (r.length, r.reason == "complete"), reverse=True)
            del self.longest[min(16, self.capacity) :]
        self.active = continuing
        self.copied_to = self.tick

    def _save_bursts(self):
        rows = []
        for i, burst in enumerate(self.longest):
            path = self.output / "bursts" / f"burst_{i:04d}.npz"
            path.parent.mkdir(exist_ok=True)
            values, mask = burst.arrays()
            valid = np.ones(values.shape[:2], dtype=bool)
            record = self._write(path, burst.tick, burst.axis, [burst.env], values, mask, valid)
            row = describe(path.name, burst.tick, burst.env, burst.axis, -1, record, valid, mask)
            row.update(
                run_ticks=burst.length,
                run_ms=burst.length * 5,
                run_end_observed=burst.ended,
                complete=burst.reason == "complete",
                end_reason=burst.reason,
            )
            rows.append(row)
        if rows:
            save_table(self.output / "bursts.csv", rows)
        return dict(
            minimum_ticks=MIN_RUN,
            qualifying=self.burst_count,
            saved=len(rows),
            complete=sum(row["complete"] for row in rows),
            longest_ticks=rows[0]["run_ticks"] if rows else 0,
        )

    def _controls(self, end):
        # Sample one complete center per block, independently of the event reservoir.
        low, high = max(SIDE, self.next_center), min(end, self.tick - SIDE)
        cap = min(self.capacity, 8)
        if low >= high:
            return
        t = int(self.control_rng.integers(low, high))
        slots = torch.arange(t - SIDE, t + SIDE + 1, device=self.device) % SIZE
        data = self.data[t % SIZE]
        fields = {key: data[:, self.slices[key]] for key in ("mode", "force_w", "gait", "swing", "leg_q", "kd")}
        free, high_gain, extended = knee_masks(fields)
        ep = self.slices["episode"].start
        ok = (data[:, self.slices["age_ticks"].start] >= SIDE) & (self.data[slots[-1], :, ep] == data[:, ep])
        ok &= ~self.hits.index_select(0, slots).any(dim=(0, 2))
        choices = (free & high_gain & extended & ok[:, None]).cpu().numpy()
        for index, (leg, rows) in enumerate(self.controls.items()):
            ids = np.flatnonzero(choices[:, index])
            if not len(ids):
                continue
            self.control_candidates[leg] += 1
            # Uniform over eligible sampled centers, then uniform over
            # eligible environments. Avoid saving only the first gait cycle.
            slot = len(rows) if len(rows) < cap else int(self.control_rng.integers(self.control_candidates[leg]))
            if slot >= cap:
                continue
            e = int(self.control_rng.choice(ids))
            axis = 8 + index * 3
            path = self.output / "controls" / f"control_{leg}_{slot:03d}.npz"
            path.parent.mkdir(exist_ok=True)
            values = self.data[slots, e].cpu().numpy()[:, None]
            mask = self.hits[slots, e].cpu().numpy()[:, None]
            valid = np.ones(values.shape[:2], dtype=bool)
            record = self._write(path, t, axis, [e], values, mask, valid)
            row = describe(path.name, t, e, axis, -1, record, valid, mask)
            if slot == len(rows):
                rows.append(row)
            else:
                rows[slot] = row

    def _reference(self, t, e, axis, slots, in_range):
        # Exclude any large leg reversal over the whole window, even on another axis.
        data = self.data[t % SIZE]
        age = data[:, self.slices["age_ticks"].start]
        ending = self.data[slots[-1], :, self.slices["episode"].start]
        ok = (age >= SIDE) & (ending == data[:, self.slices["episode"].start])
        ok &= ~self.hits.index_select(0, slots).any(dim=(0, 2))
        mode = data[:, self.slices["mode"].start]
        swing = data[:, self.slices["swing"].start + axis // 3]
        ok &= (mode == mode[e]) & (swing == swing[e]) & in_range.all()
        ok[e] = False
        cmd = data[:, self.slices["command"]]
        phase = data[:, self.slices["gait"].start]
        gap = (phase - phase[e]).abs()
        distance = (cmd - cmd[e]).square().sum(1) + 4 * torch.minimum(gap, 1 - gap).square()
        terrain = data[:, self.slices["terrain"]]
        distance += (terrain[:, 1] != terrain[e, 1]).float() * 0.1 + (terrain[:, 0] - terrain[e, 0]).abs() * 0.01
        score, index = distance.masked_fill(~ok, torch.inf).min(0)
        return int(index) if torch.isfinite(score) else -1

    def _save(self, slot, t, e, axis):
        times = torch.arange(t - SIDE, t + SIDE + 1, device=self.device)
        in_range = (times >= 0) & (times < self.tick)
        slots = times.clamp(0, self.tick - 1) % SIZE
        control = self._reference(t, e, axis, slots, in_range)
        ids = [e, control] if control >= 0 else [e]
        ids_gpu = torch.tensor(ids, device=self.device)
        # [time, case, feature]. Never join states across automatic resets.
        values = self.data[slots[:, None], ids_gpu].cpu().numpy()
        episode = values[:, :, self.slices["episode"].start]
        valid = (episode == episode[SIDE]) & in_range.cpu().numpy()[:, None]
        mask = self.hits[slots[:, None], ids_gpu].cpu().numpy() & valid[:, :, None]
        if not mask[SIDE, 0, axis] or not valid[SIDE - 1, 0]:
            raise RuntimeError("Missing trigger pair in captured torque window")
        path = self.directory / f"event_{slot:04d}.npz"
        record = self._write(path, t, axis, ids, values, mask, valid)
        self.rows[slot] = describe(path.name, t, e, axis, control, record, valid, mask)

    def _write(self, path, t, axis, ids, values, mask, valid):
        values[~valid] = np.nan
        record = {key: values[:, :, span] for key, span in self.slices.items()}
        force_valid = valid & (record["age_ticks"][..., 0] > 0)
        record["force_w"][~force_valid] = np.nan
        acceleration = np.full_like(record["leg_qd"], np.nan)
        acceleration[1:] = np.diff(record["leg_qd"], axis=0) / DT
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                tick=t,
                axis=axis,
                env_id=ids,
                offset_ms=(np.arange(len(values)) - SIDE) * 5,
                valid=valid,
                force_valid=force_valid,
                flip=mask,
                leg_qdd_backward=acceleration,
                **record,
            )
        temporary.replace(path)
        return record

    def finish(self, native, metadata):
        self._harvest(self.tick, final=True)
        total = self.total.tolist()
        if int(self.nonfinite):
            raise RuntimeError(f"Non-finite samples in diagnostic inputs: {int(self.nonfinite)}")
        if total != [native[f"flip_{name}"] for name in JOINTS] or sum(total) != native["large_torque_flips"]:
            raise RuntimeError("5 ms reversal counts disagree with native training counters")
        rows = sorted(self.rows.values(), key=lambda row: row["tick"])
        if rows:
            save_table(self.output / "events.csv", rows)
        controls = self.controls["hl"] + self.controls["hr"]
        if controls:
            save_table(self.output / "controls.csv", controls)
        samples = int(self.comparisons)
        segments = self.segments.summary()
        partitions = [segments[k] for k in ("initial", "auto", "steady")]
        if sum(part["valid_pairs_per_axis"] for part in partitions) != samples or any(
            sum(part["by_joint"][name]["hits"] for part in partitions) != count
            for name, count in zip(JOINTS, total, strict=True)
        ):
            raise RuntimeError("Startup and post-startup totals do not match full trace")
        counts = {
            name: {
                "hits": hits,
                "starts": starts,
                "longest_run_ticks": longest,
                "per_million_valid_pairs": hits * 1e6 / max(1, samples),
            }
            for name, hits, starts, longest in zip(
                JOINTS, total, self.starts.tolist(), self.peak_run.tolist(), strict=True
            )
        }
        result = dict(
            metadata,
            **segments,
            bursts=self._save_bursts(),
            controls={leg: len(samples) for leg, samples in self.controls.items()},
            steady_windows=len(self.pool["steady"]),
            ticks=self.tick,
            valid_pairs_per_axis=samples,
            by_joint=counts,
            native=native,
            episodes_with_reversals=len(self.seen),
            windows=len(rows),
            full_windows=sum(row["complete"] for row in rows),
            references=sum(row["reference_env"] >= 0 for row in rows),
        )
        write_json(self.output / "summary.json", result)
        lines = [
            f"# V{metadata.get('revision', 27)} Walk 토크 반전 진단 · {metadata['condition']}",
            "",
            metadata["description"],
            "",
            f"- 5 ms 기준 양쪽 모두 절댓값 20 N·m 초과, 부호 반전 {sum(total):,}건",
            f"- 반전이 발생한 환경별 에피소드 {len(self.seen):,}개, 축별 연속 반전 시작 {int(self.starts.sum()):,}건",
            f"- 첫 반전 표본 {len(rows)}개 중 ±100 ms 완전 기록 {result['full_windows']}개, "
            f"비교 환경 포함 {result['references']}개",
            "- 학습 계측의 12축별 건수와 일치. 아래 분모는 리셋 경계를 제외한 같은 축의 유효한 인접 표본 쌍이다.",
            "",
            "## 초기화와 이후 구간",
            "",
            "시간은 인접 쌍의 두 번째 표본을 기준으로 나눈다. 리셋 직후 구간은 0~95 ms, 이후는 100 ms부터다.",
            "100 ms 이후 집계에는 이동 외에도 정지와 전환이 포함된다. 경계에 걸친 연속 구간은 잘라서 센다.",
            "",
            "| 구간 | 축당 유효 쌍 | 반전 | 첫 목표 전체 0 / 시작 수 | 첫 목표와 요청 불일치 |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, title in (("initial", "명시적 초기화 직후"), ("auto", "자동 리셋 직후"), ("steady", "100 ms 이후")):
            part = segments[key]
            first = segments["first_target"].get(key)
            ratio = f"{first['all_zero']:,} / {first['samples']:,}" if first and first["samples"] else "—"
            mismatch = f"{first['mismatch']:,}" if first and first["samples"] else "—"
            lines.append(f"| {title} | {part['valid_pairs_per_axis']:,} | {part['hits']:,} | {ratio} | {mismatch} |")
        burst = result["bursts"]
        lines.extend(
            [
                "",
                f"100 ms 이후 같은 축 4연속 이상 {burst['qualifying']}건 중 최장순 {burst['saved']}건을 저장했다.",
                f"앞뒤 100 ms가 온전한 구간은 {burst['complete']}건이다. 잘린 구간은 bursts.csv에 사유를 표시한다.",
                "",
                "| 관절 | 전체 반전 | 초기 100 ms | 이후 반전 | 이후 구간 수 | 이후 최장 ms | 이후 100만 쌍당 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, item in segments["steady"]["by_joint"].items():
            hits = counts[name]["hits"]
            rate = item["per_million_valid_pairs"]
            frequency = f"{rate:.2f}" if rate is not None else "—"
            lines.append(
                f"| {name} | {hits} | {hits - item['hits']} | {item['hits']} | {item['starts']} | "
                f"{item['longest_run_ticks'] * 5} | {frequency} |"
            )
        lines.extend(
            ["", "| 100 ms 이후 상태 | 축당 유효 쌍 | 12축 반전 | HL Knee | HR Knee |", "|---|---:|---:|---:|---:|"]
        )
        for mode, part in segments["steady_by_mode"].items():
            axes = part["by_joint"]
            lines.append(
                f"| {mode} | {part['valid_pairs_per_axis']:,} | {part['hits']} | "
                f"{axes['hl_knee']} | {axes['hr_knee']} |"
            )
        lines.extend(
            [
                "",
                "## 100 ms 이후 이동 중 계획 스윙과 직전 접촉력 3 N 이하",
                "",
                "직전 힘과 현재 관절각을 200 Hz로 기록한다. 각 칸은 반전 수 / 축 표본 수와 100만 표본당 빈도다.",
                "50 Hz 접촉 표시를 쓰는 학습 지표는 summary.json의 native에서 확인할 수 있다.",
                f"높은 Kd와 작은 무릎각이 겹치며 ±100 ms에 큰 반전이 없었던 비교 창은 HL {result['controls']['hl']}개, "
                f"HR {result['controls']['hr']}개다. 해당 조건이 없으면 0개다.",
                "",
                "| Kd | 무릎각 절댓값 | HL | HR |",
                "|---|---|---:|---:|",
            ]
        )
        for group, gain in (("low", "< 1.70"), ("high", "≥ 1.70")):
            for bend, angle in (("open", "< 45°"), ("bent", "≥ 45°")):
                cells = []
                for leg in ("hl", "hr"):
                    bucket = segments["steady_knee_bins"][f"{group}_{bend}"][leg]
                    n, h = bucket["ticks"], bucket["hits"]
                    cells.append(f"{h} / {n:,} ({1e6 * h / n:.2f})" if n else "—")
                lines.append(f"| {gain} | {angle} | {cells[0]} | {cells[1]} |")
        motion = metadata.get("motion", {})
        if motion.get("move_seconds"):
            lines.extend(
                [
                    "",
                    "## 전체 이동 구간",
                    "",
                    f"- 추종 RMSE는 vx {motion['vx_rmse']:.4f} m/s, yaw {motion['yaw_rmse']:.4f} rad/s",
                    "",
                    "| 직진 | 다리 | 표본 | 무릎각 절댓값 평균 ° | HipX RMS N·m |",
                    "|---|---|---:|---:|---:|",
                ]
            )
            for direction in ("forward", "backward"):
                for leg in ("hl", "hr"):
                    prefix = f"{direction}_{leg}_"
                    if n := motion[prefix + "frames"]:
                        lines.append(
                            f"| {direction} | {leg} | {n} | {motion[prefix + 'knee_abs_deg']:.2f} | "
                            f"{motion[prefix + 'hipx_rms_nm']:.2f} |"
                        )
        if not result["steady_windows"]:
            lines.extend(["", "100 ms 이후 새로 시작한 큰 반전은 없었다. 원인이나 해결 여부는 판단할 수 없다."])
        else:
            lines.extend(
                [
                    "",
                    "## 100 ms 이후에 시작한 첫 반전 표본",
                    "",
                    "에피소드마다 초기와 이후의 첫 표본을 따로 뽑았다. D 우세는 |D| > |P|이며 원인 판정은 아니다.",
                    "접촉력은 해당 시점 직전 물리 구간의 마지막 센서 표본이다. "
                    "비교 환경은 명령과 위상 등이 가까운 무반전 환경이다.",
                    "",
                    "| 관절 | 표본 | 양쪽 D 우세 | 직전 P 우세, 직후 D 우세 | 목표 유지 | 직후 포화 |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for name in JOINTS:
                subset = [r for r in rows if r["joint"] == name and r["cohort"] == "steady"]
                if subset:
                    numbers = [sum(r[k] for r in subset) for k in ("both_d", "p_to_d", "target_fixed", "clipped")]
                    lines.append(f"| {name} | {len(subset)} | " + " | ".join(map(str, numbers)) + " |")
        (self.output / "report.md").write_text("\n".join(lines) + "\n")
        return result


def save_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe(name, tick, env, axis, control, record, valid, mask):
    def pair(field):
        return record[field][SIDE - 1 : SIDE + 1, 0, axis].astype(float)

    prev, now = pair("leg_torque_applied")
    p, d = pair("leg_p"), pair("leg_d")
    delta = np.diff(pair("leg_target"))[0]
    force = record["force_w"][SIDE, 0].reshape(4, 3)[axis // 3]
    return {
        "file": name,
        "tick": tick,
        "env": env,
        "episode": int(record["episode"][SIDE, 0, 0]),
        "age_ticks": int(record["age_ticks"][SIDE, 0, 0]),
        "cohort": "steady"
        if record["age_ticks"][SIDE, 0, 0] >= SIDE
        else ("initial" if record["episode"][SIDE, 0, 0] == 0 else "auto"),
        "joint": JOINTS[axis],
        "mode": MODES[int(record["mode"][SIDE, 0, 0])],
        "reference_env": control,
        "complete": bool(valid[:, 0].all()),
        "before_nm": prev,
        "after_nm": now,
        "target_delta_rad": delta,
        "target_fixed": bool(abs(delta) <= 1e-5),
        "both_d": bool((abs(d) > abs(p)).all()),
        "p_to_d": bool(abs(p[0]) > abs(d[0]) and abs(d[1]) > abs(p[1])),
        "clipped": bool(abs(pair("leg_requested")[1] * pair("strength")[1] - now) > 1e-5),
        "knee_deg": np.rad2deg(record["leg_q"][SIDE, 0, 3 * (axis // 3) + 2]),
        "force_n": np.linalg.norm(force),
        "kd": pair("kd")[1],
        "kp": pair("kp")[1],
        "hits_in_window": int(mask[:, 0, axis].sum()),
    }
