"""과제별 진행도 기반 표본 배분. 물리 환경에 의존하지 않는 v8 학습 상태입니다.

LP-ACRL의 signed learning progress를 사용하되, 명령 종류별 배분량을 고정하고
쉬운 과제 복습·전체 탐색을 섞습니다. 총 리워드 대신 추종/생존 점수를 받습니다.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class Task:
    group: str
    linear_bin: int
    yaw_bin: int
    terrain: int
    level: int


def build_tasks(walking, bins=3, levels=10):
    groups = {
        "stop": (False, False),
        "forward": (True, False),
        "backward": (True, False),
        "left_turn": (False, True),
        "right_turn": (False, True),
        "forward_left": (True, True),
        "forward_right": (True, True),
        "backward_left": (True, True),
        "backward_right": (True, True),
    }
    if walking:
        groups.update(left_side=(True, False), right_side=(True, False))
    return [
        Task(group, i, j, terrain, level)
        for group, (linear, yaw) in groups.items()
        for i in range(bins if linear else 1)
        for j in range(bins if yaw else 1)
        for terrain in range(4)
        for level in range(levels if terrain else 1)
    ]


class TaskSampler:
    def __init__(
        self,
        tasks,
        device="cpu",
        temperature=0.05,
        exploration=0.10,
        rehearsal=0.20,
        ema=0.20,
        task_contract=None,
        previous_task_contracts=(),
    ):
        if not tasks or temperature <= 0 or not 0 < ema <= 1:
            raise ValueError("과제, 양의 temperature, 0 < EMA <= 1이 필요합니다.")
        if exploration <= 0 or rehearsal < 0 or exploration + rehearsal >= 1:
            raise ValueError("탐색은 양수이며 탐색+복습 비율은 1 미만이어야 합니다.")
        self.tasks = tasks
        self.device = device
        self.temperature, self.exploration, self.rehearsal, self.ema = temperature, exploration, rehearsal, ema
        self.groups = tuple(dict.fromkeys(t.group for t in tasks))
        self.group_ids = torch.tensor([self.groups.index(t.group) for t in tasks], device=device)
        self.group_sizes = torch.bincount(self.group_ids, minlength=len(self.groups))
        self.count = torch.zeros(len(tasks), device=device)
        self.score = torch.zeros_like(self.count)
        self.progress = torch.zeros_like(self.count)
        self.survival = torch.zeros_like(self.count)
        max_bin = max(1, max(max(t.linear_bin, t.yaw_bin) for t in tasks))
        max_level = max(1, max(t.level for t in tasks))
        cost = torch.tensor(
            [(t.linear_bin + t.yaw_bin) / max_bin + t.level / max_level + 0.5 * (t.terrain > 0) for t in tasks],
            device=device,
        )
        self.log_prior = -3.0 * cost
        contract = dict(
            tasks=[asdict(t) for t in tasks],
            temperature=temperature,
            exploration=exploration,
            rehearsal=rehearsal,
            ema=ema,
            task_contract=task_contract,
        )
        self.signature = hashlib.sha256(json.dumps(contract, sort_keys=True, default=str).encode()).hexdigest()
        self.compatible_signatures = {self.signature}
        for previous in previous_task_contracts:
            legacy = contract | {"task_contract": previous}
            self.compatible_signatures.add(
                hashlib.sha256(json.dumps(legacy, sort_keys=True, default=str).encode()).hexdigest()
            )

    def probabilities(self):
        probabilities = torch.zeros_like(self.score)
        # 초기에는 쉬운 과제 prior를 사용하고, 경험이 쌓이면 진행도가 배분을 결정합니다.
        anneal = torch.exp(-self.count.sum() / (10.0 * len(self.tasks)))
        for group in range(len(self.groups)):
            mask = self.group_ids == group
            prior = self.log_prior[mask].softmax(0)
            learning = (self.progress[mask] / self.temperature + anneal * self.log_prior[mask]).softmax(0)
            probabilities[mask] = (
                (1 - self.exploration - self.rehearsal) * learning
                + self.rehearsal * prior
                + self.exploration / mask.sum()
            ) / len(self.groups)
        return probabilities

    def sample(self, count):
        return torch.multinomial(self.probabilities(), count, replacement=True)

    def update(self, task_ids, scores, survived):
        if task_ids.numel() == 0:
            return
        if not torch.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("과제 점수는 유한한 [0, 1] 값이어야 합니다.")
        counts = torch.bincount(task_ids, minlength=len(self.tasks)).to(self.score.dtype)
        totals = torch.zeros_like(self.score).scatter_add_(0, task_ids, scores)
        alive = torch.zeros_like(self.score).scatter_add_(0, task_ids, survived.float())
        mask = counts > 0
        first = mask & (self.count == 0)
        seen = mask & ~first
        mean = totals / counts.clamp_min(1)
        updated = torch.lerp(self.score, mean, self.ema)
        delta = updated - self.score
        self.progress[seen] = torch.lerp(self.progress[seen], delta[seen], self.ema)
        self.score[seen] = updated[seen]
        self.score[first] = mean[first]
        self.survival[mask] = torch.where(
            first[mask],
            alive[mask] / counts[mask],
            torch.lerp(self.survival[mask], alive[mask] / counts[mask], self.ema),
        )
        self.count += counts

    def state_dict(self):
        return {
            "signature": self.signature,
            **{name: getattr(self, name).detach().cpu().clone() for name in ("count", "score", "progress", "survival")},
        }

    def validate_state_dict(self, state):
        if not isinstance(state, dict) or state.get("signature") not in self.compatible_signatures:
            raise ValueError("저장된 과제 공간/표본 배분 설정이 현재 v8과 다릅니다.")
        for name in ("count", "score", "progress", "survival"):
            value = state.get(name)
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != self.score.shape
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"손상된 과제 상태: {name}")
            low, high = (-1, 1) if name == "progress" else (0, math.inf if name == "count" else 1)
            if not ((value >= low) & (value <= high)).all():
                raise ValueError(f"과제 상태 범위 오류: {name}")

    def load_state_dict(self, state):
        self.validate_state_dict(state)
        for name in ("count", "score", "progress", "survival"):
            getattr(self, name).copy_(state[name].to(self.device))


class CapabilityTaskSampler(TaskSampler):
    """실패 횟수로 쉬운 prior를 없애지 않는, 명령 종류별 성능 기반 커리큘럼.

    지형 비율은 task 개수와 무관하게 보장합니다. LP는 현재 허용 난도 안에서만
    사용하며 승급은 계획된 전체 구간의 동시 추종/생존/지형 노출로 판정합니다.
    """

    def __init__(self, *args, capability_cfg, **kwargs):
        super().__init__(*args, **kwargs)
        self.capability_cfg = capability_cfg
        self.signature = hashlib.sha256(
            json.dumps((self.signature, capability_cfg), sort_keys=True).encode()
        ).hexdigest()
        self.compatible_signatures = {self.signature}
        size = len(self.groups)
        self.speed_stage = torch.zeros(size, dtype=torch.long, device=self.device)
        self.terrain_stage = torch.zeros_like(self.speed_stage)
        self.capability_windows = torch.zeros(size, 4, 5, device=self.device)
        self.regression_windows = torch.zeros(size, 4, dtype=torch.long, device=self.device)
        self.table_terrain = torch.tensor([t.terrain for t in self.tasks], device=self.device)
        self.table_level = torch.tensor([t.level for t in self.tasks], device=self.device)
        last_bin = max(max(t.linear_bin, t.yaw_bin) for t in self.tasks)
        self.frontier = torch.tensor(
            [t.group == "stop" or max(t.linear_bin, t.yaw_bin) == last_bin for t in self.tasks], device=self.device
        )

    @property
    def robustness_progress(self):
        return self.speed_stage.float().mean() / self.capability_cfg["stages"]

    def terrain_stage_for(self, task_ids):
        return self.terrain_stage[self.group_ids[task_ids]]

    def probabilities(self):
        result = torch.zeros_like(self.score)
        for group in range(len(self.groups)):
            stage = self.terrain_stage[group]
            maximum = self.capability_cfg["terrain_levels"][int(stage)]
            progress = float(stage) / self.capability_cfg["stages"]
            terrain_weights = [
                a + progress * (b - a)
                for a, b in zip(
                    self.capability_cfg["initial_terrain_weights"],
                    self.capability_cfg["final_terrain_weights"],
                    strict=True,
                )
            ]
            for terrain, weight in enumerate(terrain_weights):
                mask = (self.group_ids == group) & (self.table_terrain == terrain) & (self.table_level <= maximum)
                prior = self.log_prior[mask].softmax(0)
                learning = (self.progress[mask] / self.temperature + self.log_prior[mask]).softmax(0)
                result[mask] = (
                    weight
                    / len(self.groups)
                    * (
                        (1 - self.exploration - self.rehearsal) * learning
                        + self.rehearsal * prior
                        + self.exploration / mask.sum()
                    )
                )
        return result

    def update_capabilities(self, task_ids, tracking, survived, exposed, gait, stages):
        groups = self.group_ids[task_ids]
        terrains = self.table_terrain[task_ids]
        for group in range(len(self.groups)):
            current = (groups == group) & (stages[:, 0] == self.speed_stage[group])
            current &= stages[:, 1] == self.terrain_stage[group]
            frontier_level = self.capability_cfg["terrain_levels"][int(self.terrain_stage[group])]
            for terrain in range(4):
                mask = current & (terrains == terrain)
                if terrain == 0:
                    mask &= self.frontier[task_ids]
                else:
                    mask &= self.table_level[task_ids] == frontier_level
                    # 조기 낙상도 강등 판정에 포함합니다. 노출 없는 생존은 승급에 쓰지 않습니다.
                    mask &= (exposed >= self.capability_cfg["exposure"]) | ~survived
                if not mask.any():
                    continue
                values = torch.stack((tracking[mask], survived[mask].float(), exposed[mask], gait[mask]), 1)
                window = self.capability_windows[group, terrain]
                window[0] += mask.sum()
                window[1:] += values.sum(0)
            windows = self.capability_windows[group]
            for axis in (0, 1):
                selection = slice(0, 1) if axis == 0 else slice(1, 4)
                selected = windows[selection]
                if not (selected[:, 0] >= self.capability_cfg["minimum_episodes"]).all():
                    continue
                rates = selected[:, 1:] / selected[:, :1]
                ready = (rates[:, 0] >= self.capability_cfg["tracking"]).all()
                ready &= (rates[:, 1] >= self.capability_cfg["survival"]).all()
                ready &= (rates[:, 3] >= self.capability_cfg["gait"]).all()
                if axis == 1:
                    ready &= (rates[:, 2] >= self.capability_cfg["exposure"]).all()
                bad = (rates[:, 1] < self.capability_cfg["retreat_survival"]) | (
                    rates[:, 0] < self.capability_cfg["retreat_tracking"]
                )
                previous = self.regression_windows[group, selection]
                self.regression_windows[group, selection] = torch.where(bad, previous + 1, 0)
                current_stage = self.speed_stage if axis == 0 else self.terrain_stage
                ceiling = self.capability_cfg["stages"] if axis == 0 else int(self.speed_stage[group])
                changed = False
                if ready and current_stage[group] < ceiling:
                    current_stage[group] += 1
                    changed = True
                elif (
                    self.regression_windows[group, selection] >= self.capability_cfg["retreat_windows"]
                ).any() and current_stage[group] > 0:
                    current_stage[group] -= 1
                    changed = True
                selected.zero_()
                if changed:
                    # 상한이 바뀐 과제는 새 구간에서 성적을 다시 모읍니다.
                    mask = self.group_ids == group
                    for buffer in (self.score, self.progress, self.count, self.survival):
                        buffer[mask] = 0
                    self.regression_windows[group] = 0
                    windows.zero_()
                    self.terrain_stage[group] = min(self.terrain_stage[group], self.speed_stage[group])
                    break

    def state_dict(self):
        return super().state_dict() | {
            name: getattr(self, name).detach().cpu().clone()
            for name in ("speed_stage", "terrain_stage", "capability_windows", "regression_windows")
        }

    def validate_state_dict(self, state):
        super().validate_state_dict(state)
        for name in ("speed_stage", "terrain_stage", "capability_windows", "regression_windows"):
            value, actual = state.get(name), getattr(self, name)
            if not isinstance(value, torch.Tensor) or value.shape != actual.shape or not torch.isfinite(value).all():
                raise ValueError(f"손상된 capability 상태: {name}")
            if value.dtype != actual.dtype or (value < 0).any():
                raise ValueError(f"잘못된 capability 상태: {name}")
        if (state["speed_stage"] > self.capability_cfg["stages"]).any() or (
            state["terrain_stage"] > state["speed_stage"]
        ).any():
            raise ValueError("속도/지형 승급 범위를 벗어난 상태입니다.")

    def load_state_dict(self, state):
        super().load_state_dict(state)
        for name in ("speed_stage", "terrain_stage", "capability_windows", "regression_windows"):
            getattr(self, name).copy_(state[name].to(self.device))


class TransitionTaskSampler(CapabilityTaskSampler):
    """속도 숙달도가 전환 난도의 상한이며 실제 전환 성적으로 별도 승급합니다."""

    def __init__(self, *args, transition_cfg, **kwargs):
        super().__init__(*args, **kwargs)
        self.transition_cfg = transition_cfg
        self.signature = hashlib.sha256(
            json.dumps((self.signature, transition_cfg), sort_keys=True).encode()
        ).hexdigest()
        self.compatible_signatures = {self.signature}
        self.transition_stage = torch.zeros_like(self.speed_stage)
        self.transition_windows = torch.zeros(len(self.groups), 4, device=self.device)
        self.transition_bad_windows = torch.zeros_like(self.speed_stage)

    def update_capabilities(self, *args, **kwargs):
        before = torch.stack((self.speed_stage, self.terrain_stage), 1).clone()
        super().update_capabilities(*args, **kwargs)
        changed = (before != torch.stack((self.speed_stage, self.terrain_stage), 1)).any(1)
        self.transition_stage.copy_(torch.minimum(self.transition_stage, self.speed_stage))
        self.transition_windows[changed] = 0
        self.transition_bad_windows[changed] = 0

    def update_transitions(self, task_ids, tracking, survived, gait, stages, transition_stages, crossed):
        groups = self.group_ids[task_ids]
        current = (stages[:, 0] == self.speed_stage[groups]) & (stages[:, 1] == self.terrain_stage_for(task_ids))
        current &= transition_stages == self.transition_stage[groups]
        # 다른 종류 전환을 열었어도 실제 가능한 상대가 없었던 표본으로 통과시키지 않습니다.
        current &= (transition_stages < 2) | crossed | ~survived
        for group in range(len(self.groups)):
            mask = current & (groups == group)
            if not mask.any() or self.groups[group] == "stop":
                continue
            window = self.transition_windows[group]
            window += torch.stack((mask.sum(), tracking[mask].sum(), survived[mask].float().sum(), gait[mask].sum()))
            if window[0] < self.transition_cfg["minimum_episodes"]:
                continue
            track, alive, quality = window[1:] / window[0]
            ready = (
                (track >= self.transition_cfg["tracking"])
                & (alive >= self.transition_cfg["survival"])
                & (quality >= self.transition_cfg["gait"])
            )
            bad = (track < self.transition_cfg["retreat_tracking"]) | (alive < self.transition_cfg["retreat_survival"])
            self.transition_bad_windows[group] = torch.where(bad, self.transition_bad_windows[group] + 1, 0)
            ceiling = min(int(self.speed_stage[group]), self.transition_cfg.get("stages", int(self.speed_stage[group])))
            if ready and self.transition_stage[group] < ceiling:
                self.transition_stage[group] += 1
                self.transition_bad_windows[group] = 0
            elif self.transition_bad_windows[group] >= self.transition_cfg["retreat_windows"]:
                self.transition_stage[group] = (self.transition_stage[group] - 1).clamp_min(0)
                self.transition_bad_windows[group] = 0
            window.zero_()

    def state_dict(self):
        return super().state_dict() | {
            name: getattr(self, name).detach().cpu().clone()
            for name in ("transition_stage", "transition_windows", "transition_bad_windows")
        }

    def validate_state_dict(self, state):
        super().validate_state_dict(state)
        for name in ("transition_stage", "transition_windows", "transition_bad_windows"):
            value, actual = state.get(name), getattr(self, name)
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != actual.shape
                or value.dtype != actual.dtype
                or not torch.isfinite(value).all()
                or (value < 0).any()
            ):
                raise ValueError(f"잘못된 전환 커리큘럼 상태: {name}")
        if (state["transition_stage"] > state["speed_stage"]).any():
            raise ValueError("전환 난도가 속도 숙달도를 초과한 상태입니다.")

    def load_state_dict(self, state):
        super().load_state_dict(state)
        for name in ("transition_stage", "transition_windows", "transition_bad_windows"):
            getattr(self, name).copy_(state[name].to(self.device))


class IndependentTerrainTaskSampler(TransitionTaskSampler):
    """v12: 평지 속도와 세 지형의 숙달도를 독립적으로 평가합니다.

    terrain_stage는 재생·요약 호환을 위한 지형 단계 최댓값입니다.
    실제 표본 허용 범위와 승급은 terrain_stages[group, terrain]를 사용합니다.
    """

    EXTRA_STATE = ("terrain_stages", "mastery_windows", "mastery_good_windows", "mastery_bad_windows")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.terrain_stages = torch.zeros(len(self.groups), 4, dtype=torch.long, device=self.device)
        # count / instant / cycle / survival / exposure / gait / directed progress
        self.mastery_windows = torch.zeros(len(self.groups), 4, 7, device=self.device)
        self.mastery_good_windows = torch.zeros_like(self.terrain_stages)
        self.mastery_bad_windows = torch.zeros_like(self.terrain_stages)

    def terrain_stage_for(self, task_ids):
        return self.terrain_stages[self.group_ids[task_ids], self.table_terrain[task_ids]]

    def probabilities(self):
        result = torch.zeros_like(self.score)
        cfg = self.capability_cfg
        for group in range(len(self.groups)):
            progress = float(self.terrain_stages[group, 1:].float().mean()) / (len(cfg["terrain_levels"]) - 1)
            for terrain, (first, last) in enumerate(
                zip(cfg["initial_terrain_weights"], cfg["final_terrain_weights"], strict=True)
            ):
                maximum = cfg["terrain_levels"][int(self.terrain_stages[group, terrain])]
                mask = (self.group_ids == group) & (self.table_terrain == terrain) & (self.table_level <= maximum)
                prior = self.log_prior[mask].softmax(0)
                learning = (self.progress[mask] / self.temperature + self.log_prior[mask]).softmax(0)
                result[mask] = (
                    (first + progress * (last - first))
                    / len(self.groups)
                    * (
                        (1 - self.exploration - self.rehearsal) * learning
                        + self.rehearsal * prior
                        + self.exploration / mask.sum()
                    )
                )
        return result

    def update_mastery(self, task_ids, instant, cycle, survived, exposed, gait, progress, stages):
        cfg = self.capability_cfg
        groups, terrains = self.group_ids[task_ids], self.table_terrain[task_ids]
        for group, name in enumerate(self.groups):
            current = (groups == group) & (stages[:, 0] == self.speed_stage[group])
            current &= stages[:, 1] == self.terrain_stage_for(task_ids)
            for terrain in range(4):
                if terrain == 0 and name == "stop":
                    continue
                maximum = cfg["terrain_levels"][int(self.terrain_stages[group, terrain])]
                mask = current & (terrains == terrain)
                mask &= self.frontier[task_ids] if terrain == 0 else self.table_level[task_ids] == maximum
                if mask.any():
                    values = torch.stack(
                        (instant[mask], cycle[mask], survived[mask].float(), exposed[mask], gait[mask], progress[mask]),
                        1,
                    )
                    self.mastery_windows[group, terrain, 0] += mask.sum()
                    self.mastery_windows[group, terrain, 1:] += values.sum(0)
            for terrain in range(4):
                window = self.mastery_windows[group, terrain]
                if window[0] < cfg["minimum_episodes"]:
                    continue
                track, averaged, alive, exposure, quality, directed = window[1:] / window[0]
                ready = (track >= cfg["tracking"][terrain]) & (averaged >= cfg["cycle"][terrain])
                ready &= (alive >= cfg["survival"]) & (quality >= cfg["gait"][terrain])
                ready &= directed >= cfg["progress"][terrain]
                if terrain:
                    ready &= exposure >= cfg["exposure"]
                bad = (alive < cfg["retreat_survival"]) | (track < cfg["retreat_tracking"])
                self.mastery_good_windows[group, terrain] = torch.where(
                    ready, self.mastery_good_windows[group, terrain] + 1, 0
                )
                self.mastery_bad_windows[group, terrain] = torch.where(
                    bad, self.mastery_bad_windows[group, terrain] + 1, 0
                )
                stage = self.speed_stage if terrain == 0 else self.terrain_stages[:, terrain]
                ceiling = cfg["stages"] if terrain == 0 else len(cfg["terrain_levels"]) - 1
                previous = int(stage[group])
                if self.mastery_good_windows[group, terrain] >= cfg["promotion_windows"]:
                    stage[group] = min(previous + 1, ceiling)
                elif self.mastery_bad_windows[group, terrain] >= cfg["retreat_windows"]:
                    stage[group] = max(previous - 1, 0)
                window.zero_()
                if int(stage[group]) != previous:
                    self.mastery_good_windows[group, terrain] = self.mastery_bad_windows[group, terrain] = 0
                    affected = self.group_ids == group
                    if terrain:
                        affected &= self.table_terrain == terrain
                    for buffer in (self.score, self.progress, self.count, self.survival):
                        buffer[affected] = 0
                    self.transition_windows[group] = 0
                    self.transition_bad_windows[group] = 0
                    self.transition_stage[group] = min(int(self.transition_stage[group]), int(self.speed_stage[group]))
                    if terrain == 0:
                        # 이전 속도에서 모인 지형 성적은 새 상한으로 이전하지 않습니다.
                        self.mastery_windows[group] = 0
                        self.mastery_good_windows[group] = self.mastery_bad_windows[group] = 0
                        break
        self.terrain_stage.copy_(self.terrain_stages.amax(1))

    def state_dict(self):
        return super().state_dict() | {name: getattr(self, name).detach().cpu().clone() for name in self.EXTRA_STATE}

    def validate_state_dict(self, state):
        TaskSampler.validate_state_dict(self, state)
        names = (
            "speed_stage",
            "terrain_stage",
            "capability_windows",
            "regression_windows",
            "transition_stage",
            "transition_windows",
            "transition_bad_windows",
        ) + self.EXTRA_STATE
        for name in names:
            value, expected = state.get(name), getattr(self, name)
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != expected.shape
                or value.dtype != expected.dtype
                or not torch.isfinite(value).all()
                or (value < 0).any()
            ):
                raise ValueError(f"잘못된 독립 지형 커리큘럼 상태: {name}")
        if (state["speed_stage"] > self.capability_cfg["stages"]).any():
            raise ValueError("속도 단계 범위를 벗어났습니다.")
        if (
            (state["terrain_stages"] >= len(self.capability_cfg["terrain_levels"])).any()
            or state["terrain_stages"][:, 0].any()
            or not torch.equal(state["terrain_stage"], state["terrain_stages"].amax(1))
        ):
            raise ValueError("지형 종류별 단계 또는 요약 단계가 잘못되었습니다.")
        if (state["transition_stage"] > state["speed_stage"]).any() or (
            state["transition_stage"] > self.transition_cfg["stages"]
        ).any():
            raise ValueError("전환 단계 범위를 벗어났습니다.")

    def load_state_dict(self, state):
        super().load_state_dict(state)
        for name in self.EXTRA_STATE:
            getattr(self, name).copy_(state[name].to(self.device))


class FrontierTerrainTaskSampler(IndependentTerrainTaskSampler):
    """현재 상한 bin의 경험을 보장하되 명령·지형 비중과 승급 기준은 유지합니다."""

    def probabilities(self):
        result = super().probabilities()
        fraction = self.capability_cfg["frontier_fraction"]
        for group in range(len(self.groups)):
            for terrain in range(4):
                mask = (self.group_ids == group) & (self.table_terrain == terrain)
                available = mask & (result > 0)
                frontier = available & self.frontier
                mass = result[mask].sum()
                result[mask] *= 1 - fraction
                result[frontier] += fraction * mass / frontier.sum().clamp_min(1)
        return result


class PreviewTerrainTaskSampler(IndependentTerrainTaskSampler):
    """숙달 판정은 유지하고 별도 난도 문맥으로 LP·복습·한 단계 탐색을 관리합니다.

    동일 task bin이라도 속도 단계가 다르면 실제 명령 범위가 달라집니다.
    그래서 LP 통계를 [speed stage, terrain stage, task]로 분리합니다.
    """

    CONTEXT_FIELDS = (
        "context_count",
        "context_score",
        "context_progress",
        "context_survival",
        "mastered_speed",
        "mastered_terrain",
        "unlocked_speed",
        "unlocked_terrain",
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.capability_cfg
        weights = cfg["allocation"]
        if len(weights) != 5 or any(w < 0 for w in weights) or abs(sum(weights) - 1) > 1e-6:
            raise ValueError("복습/현재/상한/다음/탐색 배분은 비음수이며 합이 1이어야 합니다.")
        if (
            not 0 <= cfg["preview_speed_fraction"] <= 1
            or not 0 <= cfg["failed_preview_fraction"] <= 1
            or cfg["preview_minimum_episodes"] < 1
            or cfg["preview_failure_episodes"] < 1
            or not 0 <= cfg["preview_survival"] <= 1
        ):
            raise ValueError("사전 탐색 비율/표본 수/생존 조건이 잘못되었습니다.")
        shape = (cfg["stages"] + 1, len(cfg["terrain_levels"]), len(self.tasks))
        for name in self.CONTEXT_FIELDS[:4]:
            setattr(self, name, torch.zeros(shape, device=self.device))
        self.mastered_speed = torch.full_like(self.speed_stage, -1)
        self.mastered_terrain = torch.full_like(self.terrain_stages, -1)
        self.unlocked_speed = self.speed_stage.clone()
        self.unlocked_terrain = self.terrain_stages.clone()

    def probabilities(self):
        speed = self.speed_stage[self.group_ids]
        terrain = self.terrain_stage_for(torch.arange(len(self.tasks), device=self.device))
        ids = torch.arange(len(self.tasks), device=self.device)
        self.progress.copy_(self.context_progress[speed, terrain, ids])
        self.score.copy_(self.context_score[speed, terrain, ids])
        self.count.copy_(self.context_count[speed, terrain, ids])
        self.survival.copy_(self.context_survival[speed, terrain, ids])
        return super().probabilities()

    def sample_context(self, count):
        probability = self.probabilities()
        tasks = torch.multinomial(probability, count, replacement=True)
        groups, terrains = self.group_ids[tasks], self.table_terrain[tasks]
        stages = torch.stack((self.speed_stage[groups], self.terrain_stage_for(tasks)), 1)
        roles = torch.multinomial(probability.new_tensor(self.capability_cfg["allocation"]), count, replacement=True)
        cfg = self.capability_cfg
        for group in range(len(self.groups)):
            for terrain in range(4):
                selected = (groups == group) & (terrains == terrain)
                if not selected.any():
                    continue
                s, t = int(self.speed_stage[group]), int(self.terrain_stages[group, terrain])
                context = (self.group_ids == group) & (self.table_terrain == terrain)
                counts = self.context_count[s, t, context]
                total = counts.sum()
                survival = (counts * self.context_survival[s, t, context]).sum() / total.clamp_min(1)
                probe_safe = (total >= cfg["preview_minimum_episodes"]) & (survival >= cfg["preview_survival"])
                for role in range(5):
                    rows = torch.where(selected & (roles == role))[0]
                    if not len(rows):
                        continue
                    ss = torch.full((len(rows),), s, device=self.device, dtype=torch.long)
                    tt = torch.full_like(ss, t)
                    if role == 0:
                        if s > 0 and self.groups[group] != "stop":
                            ss -= 1
                        elif terrain and t > 0:
                            tt -= 1
                    elif role == 3:
                        if not probe_safe:
                            roles[rows] = 1
                        else:
                            speed_possible = self.groups[group] != "stop" and s < cfg["stages"]
                            terrain_possible = terrain > 0 and t < len(cfg["terrain_levels"]) - 1
                            if speed_possible or terrain_possible:
                                advance_speed = (
                                    torch.rand(len(rows), device=self.device) < cfg["preview_speed_fraction"]
                                )
                                if not terrain_possible:
                                    advance_speed.fill_(True)
                                if not speed_possible:
                                    advance_speed.fill_(False)
                                ss += advance_speed
                                tt += ~advance_speed
                                for pair in torch.stack((ss, tt), 1).unique(dim=0):
                                    probe_s, probe_t = pair.tolist()
                                    probe_count = self.context_count[probe_s, probe_t, context]
                                    seen = probe_count.sum()
                                    alive = (probe_count * self.context_survival[probe_s, probe_t, context]).sum()
                                    if (
                                        seen >= cfg["preview_failure_episodes"]
                                        and alive / seen < cfg["retreat_survival"]
                                    ):
                                        bad = (ss == probe_s) & (tt == probe_t)
                                        bad &= (
                                            torch.rand(len(rows), device=self.device) >= cfg["failed_preview_fraction"]
                                        )
                                        roles[rows[bad]], ss[bad], tt[bad] = 1, s, t
                                self.unlocked_speed[group] = max(int(self.unlocked_speed[group]), int(ss.max()))
                                self.unlocked_terrain[group, terrain] = max(
                                    int(self.unlocked_terrain[group, terrain]), int(tt.max())
                                )
                            else:
                                roles[rows] = 1
                    stages[rows] = torch.stack((ss, tt), 1)
                    for terrain_stage in tt.unique().tolist():
                        chosen = rows[tt == terrain_stage]
                        mask = context & (self.table_level <= cfg["terrain_levels"][terrain_stage])
                        if role == 2 or (role == 3 and bool((roles[chosen] == 3).any())):
                            mask &= self.frontier
                            if terrain_stage > t:
                                mask &= self.table_level == cfg["terrain_levels"][terrain_stage]
                        candidate = torch.where(mask)[0]
                        # 5% 전체 탐색은 문맥의 허용 범위 안에서 균일합니다.
                        weights = (
                            torch.ones_like(candidate, dtype=self.score.dtype)
                            if role == 4
                            else (
                                self.log_prior[candidate]
                                + self.context_progress[stages[chosen, 0, None], terrain_stage, candidate[None]]
                                / self.temperature
                            ).softmax(-1)
                        )
                        if weights.ndim == 1:
                            tasks[chosen] = candidate[torch.multinomial(weights, len(chosen), replacement=True)]
                        else:
                            tasks[chosen] = candidate[torch.multinomial(weights, 1).squeeze(1)]
        return tasks, stages, roles

    def update_context(self, tasks, stages, scores, survived):
        if not len(tasks):
            return
        # 종료 묶음의 동일 문맥을 먼저 평균하여 reset batch 크기에 따른 EMA 편향을 막습니다.
        keys = torch.stack((stages[:, 0], stages[:, 1], tasks), 1)
        for key in keys.unique(dim=0):
            selected = (keys == key).all(1)
            s, t, task = key.tolist()
            count = self.context_count[s, t, task]
            score = scores[selected].mean()
            survival = survived[selected].float().mean()
            old = self.context_score[s, t, task]
            updated = torch.lerp(old, score, self.ema) if count > 0 else score
            if count > 0:
                self.context_progress[s, t, task] = torch.lerp(
                    self.context_progress[s, t, task], updated - old, self.ema
                )
            self.context_score[s, t, task] = updated
            self.context_survival[s, t, task] = (
                torch.lerp(self.context_survival[s, t, task], survival, self.ema) if count > 0 else survival
            )
            self.context_count[s, t, task] += selected.sum()

    def update_mastery(self, *args):
        previous_speed, previous_terrain = self.speed_stage.clone(), self.terrain_stages.clone()
        super().update_mastery(*args)
        promoted = self.speed_stage > previous_speed
        self.mastered_speed[promoted] = torch.maximum(self.mastered_speed[promoted], previous_speed[promoted])
        final_ready = (self.speed_stage == self.capability_cfg["stages"]) & (
            self.mastery_good_windows[:, 0] >= self.capability_cfg["promotion_windows"]
        )
        self.mastered_speed[final_ready] = self.speed_stage[final_ready]
        promoted = self.terrain_stages > previous_terrain
        self.mastered_terrain[promoted] = torch.maximum(self.mastered_terrain[promoted], previous_terrain[promoted])
        final_ready = (self.terrain_stages == len(self.capability_cfg["terrain_levels"]) - 1) & (
            self.mastery_good_windows >= self.capability_cfg["promotion_windows"]
        )
        self.mastered_terrain[final_ready] = self.terrain_stages[final_ready]
        self.unlocked_speed = torch.maximum(self.unlocked_speed, self.speed_stage)
        self.unlocked_terrain = torch.maximum(self.unlocked_terrain, self.terrain_stages)

    def state_dict(self):
        return super().state_dict() | {name: getattr(self, name).detach().cpu().clone() for name in self.CONTEXT_FIELDS}

    def validate_state_dict(self, state):
        super().validate_state_dict(state)
        for name in self.CONTEXT_FIELDS:
            value, actual = state.get(name), getattr(self, name)
            low = -1 if name.startswith("mastered") else 0
            high = (
                self.capability_cfg["stages"]
                if name.endswith("speed")
                else len(self.capability_cfg["terrain_levels"]) - 1
                if name.endswith("terrain")
                else math.inf
                if name == "context_count"
                else 1
            )
            if name == "context_progress":
                low = -1
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != actual.shape
                or value.dtype != actual.dtype
                or not torch.isfinite(value).all()
                or (value < low).any()
                or (value > high).any()
            ):
                raise ValueError(f"잘못된 난도 문맥 상태: {name}")

    def load_state_dict(self, state):
        super().load_state_dict(state)
        for name in self.CONTEXT_FIELDS:
            getattr(self, name).copy_(state[name].to(self.device))


class OpenSpeedTaskSampler(PreviewTerrainTaskSampler):
    """v16: speed_stage is the actual open training ceiling; mastery is independent."""

    OPEN_FIELDS = ("opening_windows", "opening_good_windows", "opening_bad_windows",
                   "strict_speed_windows", "strict_speed_good_windows", "speed_mastered")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.capability_cfg
        shape = (len(self.groups), cfg["stages"] + 1)
        self.opening_windows = torch.zeros(len(self.groups), 5, device=self.device)
        self.opening_good_windows = torch.zeros_like(self.speed_stage)
        self.opening_bad_windows = torch.zeros_like(self.speed_stage)
        self.strict_speed_windows = torch.zeros(*shape, 6, device=self.device)
        self.strict_speed_good_windows = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.speed_mastered = torch.zeros(shape, dtype=torch.bool, device=self.device)

    def sample_context(self, count):
        probability = self.probabilities()
        tasks = torch.multinomial(probability, count, replacement=True)
        groups, terrains = self.group_ids[tasks], self.table_terrain[tasks]
        stages = torch.stack((self.speed_stage[groups], self.terrain_stage_for(tasks)), 1)
        roles = torch.multinomial(probability.new_tensor(self.capability_cfg["allocation"]), count, replacement=True)
        cfg = self.capability_cfg
        for group in range(len(self.groups)):
            for terrain in range(4):
                selected = (groups == group) & (terrains == terrain)
                if not selected.any():
                    continue
                s, t = int(self.speed_stage[group]), int(self.terrain_stages[group, terrain])
                context = (self.group_ids == group) & (self.table_terrain == terrain)
                can_retain_speed = s > 0 and int(self.mastered_speed[group]) >= 0 and self.groups[group] != "stop"
                can_retain_terrain = terrain > 0 and t > 0 and int(self.mastered_terrain[group, terrain]) >= 0
                if not (can_retain_speed or can_retain_terrain):
                    rows = torch.where(selected & (roles == 0))[0]
                    current_fraction = cfg["allocation"][1] / (cfg["allocation"][1] + cfg["allocation"][2])
                    roles[rows] = torch.where(torch.rand(len(rows), device=self.device) < current_fraction, 1, 2)
                counts = self.context_count[s, t, context]
                total = counts.sum()
                survival = (counts * self.context_survival[s, t, context]).sum() / total.clamp_min(1)
                probe_safe = (total >= cfg["preview_minimum_episodes"]) & (survival >= cfg["preview_survival"])
                for role in range(5):
                    rows = torch.where(selected & (roles == role))[0]
                    if not len(rows):
                        continue
                    ss = torch.full((len(rows),), s, device=self.device, dtype=torch.long)
                    tt = torch.full_like(ss, t)
                    if role == 0:
                        if can_retain_speed:
                            ss = torch.randint(min(s - 1, int(self.mastered_speed[group])) + 1, (len(rows),), device=self.device)
                        elif can_retain_terrain:
                            tt = torch.randint(min(t - 1, int(self.mastered_terrain[group, terrain])) + 1, (len(rows),), device=self.device)
                    elif role == 4 and self.groups[group] != "stop":
                        ss = torch.randint(s + 1, (len(rows),), device=self.device)
                    elif role == 3:
                        if not probe_safe:
                            roles[rows] = 1
                        else:
                            speed_possible = self.groups[group] != "stop" and s < cfg["stages"]
                            terrain_possible = terrain > 0 and t < len(cfg["terrain_levels"]) - 1
                            if speed_possible or terrain_possible:
                                advance_speed = (
                                    torch.rand(len(rows), device=self.device) < cfg["preview_speed_fraction"]
                                )
                                if not terrain_possible:
                                    advance_speed.fill_(True)
                                if not speed_possible:
                                    advance_speed.fill_(False)
                                ss += advance_speed
                                tt += ~advance_speed
                                for pair in torch.stack((ss, tt), 1).unique(dim=0):
                                    probe_s, probe_t = pair.tolist()
                                    probe_count = self.context_count[probe_s, probe_t, context]
                                    seen = probe_count.sum()
                                    alive = (probe_count * self.context_survival[probe_s, probe_t, context]).sum()
                                    if (
                                        seen >= cfg["preview_failure_episodes"]
                                        and alive / seen < cfg["retreat_survival"]
                                    ):
                                        bad = (ss == probe_s) & (tt == probe_t)
                                        bad &= (
                                            torch.rand(len(rows), device=self.device) >= cfg["failed_preview_fraction"]
                                        )
                                        roles[rows[bad]], ss[bad], tt[bad] = 1, s, t
                                self.unlocked_terrain[group, terrain] = max(
                                    int(self.unlocked_terrain[group, terrain]), int(tt.max())
                                )
                            else:
                                roles[rows] = 1
                    stages[rows] = torch.stack((ss, tt), 1)
                    for terrain_stage in tt.unique().tolist():
                        chosen = rows[tt == terrain_stage]
                        mask = context & (self.table_level <= cfg["terrain_levels"][terrain_stage])
                        if role == 2 or (role == 3 and bool((roles[chosen] == 3).any())):
                            mask &= self.frontier
                            if terrain_stage > t:
                                mask &= self.table_level == cfg["terrain_levels"][terrain_stage]
                        candidate = torch.where(mask)[0]
                        # 균일 탐색은 열린 단계와 해당 문맥의 허용 지형 안에서만 수행합니다.
                        weights = (
                            torch.ones_like(candidate, dtype=self.score.dtype)
                            if role == 4
                            else (
                                self.log_prior[candidate]
                                + self.context_progress[stages[chosen, 0, None], terrain_stage, candidate[None]]
                                / self.temperature
                            ).softmax(-1)
                        )
                        if weights.ndim == 1:
                            tasks[chosen] = candidate[torch.multinomial(weights, len(chosen), replacement=True)]
                        else:
                            tasks[chosen] = candidate[torch.multinomial(weights, 1).squeeze(1)]
        return tasks, stages, roles

    def update_separated_mastery(self, tasks, instant, cycle, survived, exposed, gait, progress,
                                 stages, roles, opening_cycle, opening_gait):
        cfg = self.capability_cfg
        groups, terrains = self.group_ids[tasks], self.table_terrain[tasks]
        # Keep the original strict, independent terrain gate at the actual current speed.
        current = (stages[:, 0] == self.speed_stage[groups]) & (stages[:, 1] == self.terrain_stage_for(tasks))
        current &= (roles != 0) & (roles != 3) & (terrains != 0)
        super().update_mastery(tasks[current], instant[current], cycle[current], survived[current],
                               exposed[current], gait[current], progress[current], stages[current])
        eligible = (terrains == 0) & self.frontier[tasks] & (roles != 3)
        eligible &= (stages[:, 0] <= self.speed_stage[groups]) & (stages[:, 1] == 0)
        for group, name in enumerate(self.groups):
            if name == "stop":
                continue
            current_stage = int(self.speed_stage[group])
            for stage in range(current_stage + 1):
                mask = eligible & (groups == group) & (stages[:, 0] == stage)
                if not mask.any():
                    continue
                strict = self.strict_speed_windows[group, stage]
                strict[0] += mask.sum()
                strict[1:] += torch.stack((instant[mask], cycle[mask], survived[mask].float(),
                                           gait[mask], progress[mask]), 1).sum(0)
                if strict[0] >= cfg["minimum_episodes"]:
                    track, avg, alive, quality, directed = strict[1:] / strict[0]
                    ready = (track >= cfg["tracking"][0]) & (avg >= cfg["cycle"][0])
                    ready &= (alive >= cfg["survival"]) & (quality >= cfg["gait"][0]) & (directed >= cfg["progress"][0])
                    good = self.strict_speed_good_windows[group, stage]
                    good.copy_(torch.where(ready, good + 1, 0))
                    if good >= cfg["promotion_windows"]:
                        self.speed_mastered[group, stage] = True
                    strict.zero_()
                if stage == current_stage:
                    window = self.opening_windows[group]
                    window[0] += mask.sum()
                    window[1:] += torch.stack((opening_cycle[mask], survived[mask].float(),
                                              opening_gait[mask], progress[mask]), 1).sum(0)
            # Only contiguous strict mastery is reported; opening is not a mastery claim.
            mastered = self.speed_mastered[group].long().cumprod(0).sum() - 1
            self.mastered_speed[group] = mastered
            window = self.opening_windows[group]
            if window[0] < cfg["minimum_episodes"]:
                continue
            active_cycle, alive, safe_gait, directed = window[1:] / window[0]
            ready = (active_cycle >= cfg["opening_cycle"]) & (alive >= cfg["survival"])
            ready &= (safe_gait >= cfg["opening_gait"]) & (directed >= cfg["progress"][0])
            bad = (alive < cfg["retreat_survival"]) | (active_cycle < cfg["retreat_tracking"])
            good_count, bad_count = self.opening_good_windows[group], self.opening_bad_windows[group]
            good_count.copy_(torch.where(ready, good_count + 1, 0))
            bad_count.copy_(torch.where(bad, bad_count + 1, 0))
            next_stage = current_stage
            if good_count >= cfg["promotion_windows"]:
                next_stage = min(current_stage + 1, cfg["stages"])
            elif bad_count >= cfg["retreat_windows"]:
                next_stage = max(current_stage - 1, 0)
            window.zero_()
            if next_stage != current_stage:
                self.speed_stage[group] = next_stage
                good_count.zero_()
                bad_count.zero_()
                self.mastery_windows[group] = 0
                self.mastery_good_windows[group] = self.mastery_bad_windows[group] = 0
                self.transition_windows[group] = 0
                self.transition_bad_windows[group] = 0
                self.transition_stage[group] = min(int(self.transition_stage[group]), next_stage)
        self.unlocked_speed.copy_(self.speed_stage)

    def state_dict(self):
        return super().state_dict() | {name: getattr(self, name).detach().cpu().clone() for name in self.OPEN_FIELDS}

    def validate_state_dict(self, state):
        super().validate_state_dict(state)
        for name in self.OPEN_FIELDS:
            saved, actual = state.get(name), getattr(self, name)
            if (not isinstance(saved, torch.Tensor) or saved.shape != actual.shape or saved.dtype != actual.dtype
                    or not torch.isfinite(saved).all() or (saved < 0).any()):
                raise ValueError(f"잘못된 속도 개방/숙달 상태: {name}")
        if not torch.equal(state["unlocked_speed"], state["speed_stage"]):
            raise ValueError("실제 속도 개방 상한과 기록이 다릅니다.")
        expected = state["speed_mastered"].long().cumprod(1).sum(1) - 1
        if not torch.equal(expected, state["mastered_speed"]):
            raise ValueError("속도 숙달 기록이 일치하지 않습니다.")

    def load_state_dict(self, state):
        super().load_state_dict(state)
        for name in self.OPEN_FIELDS:
            getattr(self, name).copy_(state[name].to(self.device))
